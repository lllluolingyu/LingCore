"""Tool disclosure, authorization, validation, and execution."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

from lingcore.errors import (
    ToolError,
)
from lingcore.message import ToolCall, ToolResult
from lingcore.plugins import (
    ToolCallEvent,
)
from lingcore.plugins.commands import read_only_tools
from lingcore.tools import Tool, ToolOutput
from lingcore.tools._progress import invocation

dispatch_tool_name: ContextVar[str | None] = ContextVar(
    "dispatch_tool_name", default=None
)
dispatch_execution: ContextVar[bool] = ContextVar("dispatch_execution", default=False)

dispatch_source_seq: ContextVar[int | None] = ContextVar(
    "dispatch_source_seq", default=None
)
dispatch_agenda_lookup: ContextVar[Callable[[], None] | None] = ContextVar(
    "dispatch_agenda_lookup", default=None
)

dispatch_agenda_reads: ContextVar[
    Callable[[list[ToolCall]], Awaitable[list[ToolResult]]] | None
] = ContextVar("dispatch_agenda_reads", default=None)
dispatch_authorization: ContextVar[frozenset[str] | None] = ContextVar(
    "dispatch_authorization", default=None
)
dispatch_calendar_reader: ContextVar[Tool | None] = ContextVar(
    "dispatch_calendar_reader", default=None
)

if TYPE_CHECKING:
    from lingcore.agent import Agent


def _effective_tool_schemas(self: Agent) -> list[dict[str, Any]]:
    """Tool schemas for the current step: the initially-enabled tools plus
    any tools granted by active skills (intersected with the profile
    allowlist by SkillState).

    Computed fresh each iteration; the base ToolRegistry is never mutated.
    Tools in the ceiling but neither initial nor granted by an active skill
    are NOT advertised — progressive disclosure (invariant 11).
    """
    authorized = self._authorized_tool_names()

    def schema_for(name: str) -> dict[str, Any]:
        schema = self.tools.get(name).json_schema()
        if self._turn_read_only and name == "memory":
            fn = schema["function"]
            fields = fn["parameters"].get("properties", {})
            if "action" in fields and "read" in fields["action"].get("enum", ()):
                fn["description"] = (
                    "Read saved preferences. Give an optional key for a single entry."
                )
                fn["parameters"]["properties"] = {
                    key: value
                    for key, value in fields.items()
                    if key in {"action", "key"}
                }
                fields["action"]["enum"] = ["read"]
        if name == "task_list" and "episode_read" in authorized:
            schema["function"]["description"] += (
                " 'notes' counts linked episodes. Read them with "
                'episode_read(targets=[{"type":"task","id":"1"}]) using actual IDs.'
            )
        return schema

    base = [
        schema_for(name)
        for name in self.tools.names()
        if name in self.initial_tools and name in authorized
    ]
    if self.skill_state is None:
        return base

    # Disclose available skills in activate_skill's description so the model
    # knows what it can invoke (progressive disclosure via the tool spec).
    if self.skill_state.skills:
        listing = "\n".join(
            f"  - {s.name}: {s.description}" for s in self.skill_state.skills.values()
        )
        for schema in base:
            fn = schema["function"]
            if fn["name"] == "activate_skill":
                fn["description"] = (
                    fn["description"] + "\nAvailable skills:\n" + listing
                )
                break

    if not self.skill_state.active:
        return base
    seen = {s["function"]["name"] for s in base}
    extra_names = authorized - seen
    for name in sorted(extra_names):
        if name in self.tools.names():
            base.append(schema_for(name))
    return base


async def _dispatch(
    self: Agent, calls: list[ToolCall], *, agenda_grants: frozenset[str] | None = None
) -> list[ToolResult]:
    # Authorization is a property of the model request that produced this
    # batch. Snapshot it before any tool runs: activate_skill/deactivation in
    # one call must affect only the next loop iteration, never sibling calls
    # whose schemas were computed under the previous state.
    authorized = self._authorized_tool_names()
    if agenda_grants is not None:
        authorized &= agenda_grants & {
            "calendar_list",
            "task_list",
            "home_status",
            "episode_read",
        }
    # A profile-local plugin may replace the bundled calendar. Capture the
    # authorized provider from this agent's registry alongside its grants.
    calendar_reader = (
        self.tools.get("calendar_list") if "calendar_list" in authorized else None
    )
    producing_request_id = self.request_ledger.last_request_id
    # Even a rejected call can carry private text. Suppress the journal
    # independently of the single valid lookup allowed on an agenda turn.
    if any(call.name in {"episode_read", "episode_update"} for call in calls):
        self._turn_used_episodes = True

    def reserve_lookup() -> None:
        # The reader calls this after checking its filters and grants.
        # No await separates the check and reservation for parallel calls.
        if not self._turn_read_only:
            return
        if self._turn_agenda_episode_read_used:
            raise ToolError("this command allows one episode lookup")
        self._turn_agenda_episode_read_used = True

    async def agenda_reads(batch: list[ToolCall]) -> list[ToolResult]:
        # Reuse dispatch so subreads obey the caller's grants, tool hooks,
        # validation and scheduled budgets. The child set excludes recursion.
        return await _dispatch(self, batch, agenda_grants=authorized)

    async def run_one(call: ToolCall) -> ToolResult:
        phase = dispatch_execution.set(False)
        call_name = dispatch_tool_name.set(call.name)
        authority = dispatch_authorization.set(authorized)
        reads = dispatch_agenda_reads.set(
            agenda_reads if call.name == "agenda_read" else None
        )
        reader = dispatch_calendar_reader.set(calendar_reader)
        source = dispatch_source_seq.set(self._turn_message_seq)
        lookup = dispatch_agenda_lookup.set(
            reserve_lookup
            if (self._turn_read_only or agenda_grants is not None)
            and call.name == "episode_read"
            else None
        )
        progress_call = invocation.set((self.tool_ctx, call.id))
        try:
            return await execute(call)
        finally:
            dispatch_execution.reset(phase)
            dispatch_tool_name.reset(call_name)
            invocation.reset(progress_call)
            dispatch_source_seq.reset(source)
            dispatch_agenda_lookup.reset(lookup)
            dispatch_agenda_reads.reset(reads)
            dispatch_calendar_reader.reset(reader)
            dispatch_authorization.reset(authority)

    async def execute(call: ToolCall) -> ToolResult:
        # Validation and the batch's authorization snapshot precede every
        # hook: plugins cannot make an invalid or forbidden call reachable.
        identity = {
            "tool.name": call.name,
            "tool.call_id": call.id,
            "request_id": producing_request_id,
        }
        with self.recorder.span("tool.dispatch", attributes=identity) as dispatch:
            if self.execution_budget is not None:
                self.execution_budget.reserve_tool()
            try:
                tool = self._resolve_tool(call.name, authorized=authorized)
                if call.invalid_arguments is not None:
                    raise ToolError(
                        "not run: tool arguments must be a complete JSON object; "
                        "submit the call again with valid arguments"
                    )
                args = tool.validate_args(call.arguments)
                if self._turn_read_only:
                    if (
                        call.name == "memory"
                        and getattr(args, "action", None) != "read"
                    ):
                        raise ToolError("this command can only read memory")
                    if call.name == "episode_read" and (
                        getattr(args, "targets", None) is None
                        or getattr(args, "include_detached", False)
                        or getattr(args, "cursor", None) is not None
                    ):
                        raise ToolError(
                            "this command requires one page of live episode targets"
                        )
            except Exception as e:
                dispatch.close(
                    "denied",
                    decision="reject",
                    reason="authorization"
                    if call.name not in authorized
                    else "invalid_arguments",
                )
                msg = str(e) if isinstance(e, ToolError) else f"internal error: {e!r}"
                return ToolResult(
                    call_id=call.id,
                    name=call.name,
                    content=f"ERROR: {msg}",
                    ok=False,
                )
            event = ToolCallEvent(call.id, call.name, call.arguments)
            decision = await self._hooks.before_tool(event)
            if decision is not None and decision.action == "deny":
                dispatch.close("denied", decision="deny", reason="plugin")
                result = ToolResult(
                    call_id=call.id,
                    name=call.name,
                    content=f"ERROR: blocked by plugin {decision.plugin}: {decision.reason}",
                    ok=False,
                )
                return await self._hooks.after_tool(event, result)
            dispatch.attributes["decision"] = "allow"
        self.recorder.event(
            "policy.decision",
            attributes={
                "tool.name": call.name,
                "decision": "allow",
                "policy": "profile_and_plugins",
            },
        )
        with self.recorder.span("tool.execute", attributes=identity) as execution:
            if self.recorder.content == "redacted":
                from pathlib import Path

                try:
                    validated = args.model_dump(mode="json")
                    for key in tool.workspace_path_args:
                        if isinstance(validated.get(key), str):
                            resolved = (
                                self.tool_ctx.workspace / Path(validated[key])
                            ).resolve()
                            validated[key] = (
                                str(
                                    resolved.relative_to(
                                        self.tool_ctx.workspace.resolve()
                                    )
                                )
                                if resolved.is_relative_to(
                                    self.tool_ctx.workspace.resolve()
                                )
                                else "[outside-workspace]"
                            )
                    self._capture_committed(
                        "tool.arguments",
                        {
                            "span_id": execution.context.span_id,
                            "arguments": validated,
                            "workspace_path_args": tool.workspace_path_args,
                        },
                    )
                except Exception:
                    # Unserializable plugin arguments remain executable;
                    # their missing evidence cannot pass an argument grader.
                    self._capture_committed(
                        "tool.arguments",
                        {"span_id": execution.context.span_id, "unavailable": True},
                    )
            end_turn = False
            try:
                phase = dispatch_execution.set(True)
                try:
                    out = await tool.run(args, self.tool_ctx)
                finally:
                    dispatch_execution.reset(phase)
                if isinstance(out, ToolOutput):
                    end_turn = out.end_turn and call.name in self.terminal_tools
                    result = ToolResult(
                        call_id=call.id,
                        name=call.name,
                        content=out.text,
                        attachments=out.attachments,
                        ok=True,
                    )
                else:
                    result = ToolResult(
                        call_id=call.id, name=call.name, content=out, ok=True
                    )
            except Exception as e:
                execution.attributes["error.type"] = type(e).__name__
                msg = str(e) if isinstance(e, ToolError) else f"internal error: {e!r}"
                result = ToolResult(
                    call_id=call.id,
                    name=call.name,
                    content=f"ERROR: {msg}",
                    ok=False,
                )
            execution.close(
                "ok" if result.ok else "error",
                ok=result.ok,
                output_bytes=len(result.content.encode(errors="replace")),
                attachments=len(result.attachments),
            )
            result = await self._hooks.after_tool(event, result)
            result._end_turn = bool(end_turn and result.ok)
            return result

    if self.parallel_tools and len(calls) > 1:
        tasks = [asyncio.create_task(run_one(call)) for call in calls]
        try:
            return list(await asyncio.gather(*tasks))
        except BaseException:
            # A child's CancelledError makes gather return immediately;
            # explicitly reap every sibling before the turn can finalize.
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
    return [await run_one(c) for c in calls]


def _authorized_tool_names(self: Agent) -> frozenset[str]:
    """Currently dispatchable tools, bounded by the profile registry."""
    authorized = self.initial_tools
    if self.skill_state is not None:
        authorized |= self.skill_state.active_effective_tools()
    authorized &= frozenset(self.tools.names())
    if self._turn_command_tools is not None:
        authorized &= self._turn_command_tools
    if self._turn_read_only:
        authorized &= read_only_tools(self._turn_command_tools)
        if self._turn_agenda_episode_read_used:
            authorized -= {"episode_read", "agenda_read"}
    if "episode_read" not in authorized:
        authorized -= {"episode_update"}
    return authorized


def _resolve_tool(
    self: Agent, name: str, *, authorized: frozenset[str] | None = None
) -> Tool:
    """Look up a tool by name, enforcing the permission model at dispatch.

    A tool is dispatchable only when it is currently *authorized*: in the
    initially-enabled set, or granted by an active skill (profile ∩
    requested). A ceiling tool that is neither — advertised or not — is
    refused with the same error an unknown tool would raise, so a model that
    calls a gated-but-not-active tool can't reach it.
    """
    allowed = authorized if authorized is not None else self._authorized_tool_names()
    if name in allowed:
        return self.tools.get(name)
    from lingcore.errors import ToolError

    raise ToolError(f"unknown tool: {name}")
