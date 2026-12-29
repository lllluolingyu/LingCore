"""Tool disclosure, authorization, validation, and execution."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from lingcore.errors import (
    ToolError,
    diagnostic,
)
from lingcore.message import ToolCall, ToolResult
from lingcore.permissions import INSPECTION_TOOLS, AccessMode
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
dispatch_authorization: ContextVar[frozenset[str] | None] = ContextVar(
    "dispatch_authorization", default=None
)


@dataclass(frozen=True)
class DispatchContext:
    """Only the current request's providers and explicitly declared subcalls."""

    provider: Callable[[str], Tool | None]
    subcalls: Callable[[list[ToolCall]], Awaitable[list[ToolResult]]] | None
    parent: str | None
    read_only: bool
    reserve: Callable[[], None]


dispatch_context: ContextVar[DispatchContext | None] = ContextVar(
    "dispatch_context", default=None
)


def authorized_provider(name: str) -> Tool | None:
    batch = dispatch_context.get()
    return batch.provider(name) if batch else None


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

    if self.tool_ctx.options.get("_agenda_only_episodes"):
        authorized = authorized - {"episode_read"}

    def schema_for(name: str) -> dict[str, Any]:
        return self.tools.get(name).schema_for(
            read_only=self._turn_read_only, authorized=authorized
        )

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
    self: Agent,
    calls: list[ToolCall],
    *,
    parent: str | None = None,
    grants: frozenset[str] | None = None,
) -> list[ToolResult]:
    # Authorization is a property of the model request that produced this
    # batch. Snapshot it before any tool runs: activate_skill/deactivation in
    # one call must affect only the next loop iteration, never sibling calls
    # whose schemas were computed under the previous state.
    authorized = self._authorized_tool_names()
    if grants is not None:
        authorized = _with_dependencies(self, authorized & grants)
    producing_request_id = self.request_ledger.last_request_id

    def provider(name: str) -> Tool | None:
        return self.tools.get(name) if name in authorized else None

    async def run_one(call: ToolCall) -> ToolResult:
        current = provider(call.name)
        policy = current.policy if current else None

        def reserve() -> None:
            # Readers reserve after validation and plugin approval. No await
            # separates checking and consuming a parallel batch's allowance.
            group = policy.read_only_group if policy else None
            if not self._turn_read_only or not group:
                return
            if group in self._turn_used_groups:
                raise ToolError(f"this command allows one {group} lookup")
            self._turn_used_groups.add(group)

        async def subcalls(batch: list[ToolCall]) -> list[ToolResult]:
            assert policy is not None
            return await _dispatch(
                self, batch, parent=call.name, grants=authorized & policy.subtools
            )

        context = dispatch_context.set(
            DispatchContext(
                provider,
                subcalls if parent is None and policy and policy.subtools else None,
                parent,
                self._turn_read_only,
                reserve,
            )
        )
        phase = dispatch_execution.set(False)
        call_name = dispatch_tool_name.set(call.name)
        authority = dispatch_authorization.set(authorized)
        source = dispatch_source_seq.set(self._turn_message_seq)
        progress_call = invocation.set((self.tool_ctx, call.id))
        try:
            result = await execute(call)
            # Includes plugin replacements, validation failures and subcalls.
            safe_text = self.tool_ctx.redact(result.content)
            if safe_text != result.content:
                result = result.model_copy(update={"content": safe_text})
            return result
        finally:
            dispatch_execution.reset(phase)
            dispatch_tool_name.reset(call_name)
            invocation.reset(progress_call)
            dispatch_source_seq.reset(source)
            dispatch_context.reset(context)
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
                if (
                    call.name == "episode_read"
                    and self.tool_ctx.options.get("_agenda_only_episodes")
                    and parent != "agenda_read"
                ):
                    raise ToolError("only agenda_read may look up scheduled context")
                tool = self._resolve_tool(call.name, authorized=authorized)
                if call.invalid_arguments is not None:
                    raise ToolError(
                        "not run: tool arguments must be a complete JSON object; "
                        "submit the call again with valid arguments"
                    )
                if self.tool_ctx.steering.is_set():
                    raise ToolError(
                        "tool superseded by new user input before execution"
                    )
                try:
                    args = tool.validate_args(call.arguments)
                except ValidationError as exc:
                    # The default rendering includes input values and validation
                    # context, which may contain private file or message data.
                    issues = exc.errors(
                        include_input=False, include_context=False, include_url=False
                    )
                    internal = tool.args_model.__module__.startswith("lingcore.")
                    details = []
                    for issue in issues[:5]:
                        field = next(
                            (
                                str(key)
                                for key in issue["loc"]
                                if key in tool.args_model.model_fields
                            ),
                            "",
                        )
                        reason = (
                            issue["msg"]
                            if internal and issue["type"] != "extra_forbidden"
                            else issue["type"]
                        )
                        details.append(f"{field}: {reason}" if field else reason)
                    raise ToolError(
                        "invalid arguments: " + "; ".join(details)
                    ) from None
                companion = (
                    tool.policy.companion(call.arguments)
                    if tool.policy.companion
                    else None
                )
                if companion:
                    required, raw = companion
                    if (
                        self._resolve_tool(required.name, authorized=authorized)
                        is not required
                    ):
                        raise ToolError(f"incompatible provider for {required.name}")
                    required.validate_args(raw)
                    if self._turn_read_only:
                        required.policy.validate_read_only(raw)
                if self._turn_read_only:
                    tool.policy.validate_read_only(call.arguments)
            except Exception as e:
                dispatch.close(
                    "denied",
                    decision="reject",
                    reason="authorization"
                    if call.name not in authorized
                    else "invalid_arguments",
                )
                msg = (
                    str(e)
                    if isinstance(e, ToolError)
                    else f"internal error: {diagnostic(e)}"
                )
                return ToolResult(
                    call_id=call.id,
                    name=call.name,
                    content=f"ERROR: {msg}",
                    ok=False,
                )
            event = ToolCallEvent(call.id, call.name, call.arguments)
            decision = await self._hooks.before_tool(event)
            if companion and (decision is None or decision.action != "deny"):
                required, raw = companion
                decision = await self._hooks.before_tool(
                    ToolCallEvent(call.id, required.name, raw)
                )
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
                # A hook can yield to the editor after the initial check.
                if self.tool_ctx.steering.is_set():
                    raise ToolError(
                        "tool superseded by new user input before execution"
                    )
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
                msg = (
                    str(e)
                    if isinstance(e, ToolError)
                    else f"internal error: {diagnostic(e)}"
                )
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
    if self.tool_ctx.access_mode is AccessMode.ASK:
        authorized &= INSPECTION_TOOLS
    if self._turn_command_tools is not None:
        authorized &= self._turn_command_tools
    if self._turn_read_only:
        authorized &= read_only_tools(self._turn_command_tools)
        authorized = frozenset(
            name
            for name in authorized
            if self.tools.get(name).policy.read_only_group not in self._turn_used_groups
        )
    return _with_dependencies(self, authorized)


def _with_dependencies(self: Agent, names: frozenset[str]) -> frozenset[str]:
    while True:
        valid = frozenset(
            name for name in names if self.tools.get(name).policy.requires <= names
        )
        if valid == names:
            return valid
        names = valid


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
