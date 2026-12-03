"""Model-facing entry into the inherited-authority delegation kernel."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from lingcore._agent.dispatch import dispatch_authorization
from lingcore.delegation.models import WorkspaceMode
from lingcore.delegation.schema import compile_schema
from lingcore.errors import ToolError
from lingcore.tools import ToolContext, tool
from lingcore.tools.builtin._offload import offload_text

if TYPE_CHECKING:
    from lingcore.delegation.supervisor import Supervisor


class DelegateArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompt: str = Field(min_length=1, max_length=20000)
    role: str | None = None
    continue_worker: str | None = None
    label: str | None = Field(default=None, max_length=200)
    output: str | dict[str, Any] | None = None
    workspace: Literal["shared", "frozen", "snapshot", "scratch"] | None = None
    tools: list[str] | None = None
    background: bool = False


def _supervisor(ctx: ToolContext) -> Supervisor:
    if ctx.delegation is None:
        raise ToolError("delegation is not configured")
    return cast("Supervisor", ctx.delegation)


def _authorization() -> frozenset[str]:
    snapshot = dispatch_authorization.get()
    if snapshot is None:
        raise ToolError("delegation requires a dispatch authorization snapshot")
    return snapshot


async def _start_worker(
    supervisor: Supervisor,
    prompt: str,
    *,
    role: str | None,
    label: str | None,
    tools: list[str] | None,
    workspace: WorkspaceMode | None = None,
    schema: str | dict[str, Any] | None = None,
    background: bool = False,
    turn_scoped: bool = False,
) -> Any:
    if isinstance(schema, str):
        schema = supervisor.profile.delegation.schemas.get(schema)
        if schema is None:
            raise ToolError("unknown output schema")
    if schema is not None:
        compile_schema(schema)
    role = role or supervisor.profile.delegation.default_role
    envelope = supervisor.envelope(
        role, _authorization(), tools=tools, workspace=workspace
    )
    handle = supervisor.new_run(
        background=background, turn_scoped=turn_scoped, name=label or role
    )
    await supervisor.confirm_run(handle, {role: envelope}, 1)
    return await supervisor.execute(
        handle,
        lambda: supervisor.worker(
            handle, prompt, role, envelope, schema=schema, label=label
        ),
    )


@tool(high_risk=True)
async def delegate(args: DelegateArgs, ctx: ToolContext) -> str:
    """Run a worker to completion or continue a saved worker_id. With background=true, results arrive automatically."""
    supervisor = _supervisor(ctx)
    if args.continue_worker:
        result = await supervisor.continue_worker(
            args.continue_worker,
            args.prompt,
            _authorization(),
            background=args.background,
        )
    else:
        result = await _start_worker(
            supervisor,
            args.prompt,
            role=args.role,
            label=args.label,
            tools=args.tools,
            workspace=args.workspace,
            schema=args.output,
            background=args.background,
        )
    value = result.model_dump(mode="json") if hasattr(result, "model_dump") else result
    return offload_text(
        ctx,
        source="delegate",
        text=json.dumps(value, ensure_ascii=False),
        threshold=16000,
    )


class SpawnAgentArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(
        min_length=1,
        max_length=20000,
        description="Self-contained assignment and expected result.",
    )
    agent_type: str | None = Field(
        default=None,
        description="Configured worker role. Defaults to the profile's default_role.",
    )
    task_name: str | None = Field(default=None, max_length=200)
    tools: list[str] | None = Field(
        default=None, description="Optional subset of the role's tools."
    )


@tool(high_risk=True)
async def spawn_agent(args: SpawnAgentArgs, ctx: ToolContext) -> str:
    """Start an independent worker and return its agent_id immediately after admission. Continue local work, then use wait_agent before ending this turn."""
    result = await _start_worker(
        _supervisor(ctx),
        args.message,
        role=args.agent_type,
        label=args.task_name,
        tools=args.tools,
        turn_scoped=True,
    )
    return json.dumps({"agent_id": result["run_id"], "status": result["status"]})


class WaitAgentArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    agent_ids: list[str] = Field(min_length=1, max_length=64)
    timeout_ms: int = Field(default=30000, ge=1, le=3600000)


@tool()
async def wait_agent(args: WaitAgentArgs, ctx: ToolContext) -> str:
    """Wait for any listed agent to finish and return its report. A timeout leaves agents running. Wait again with the remaining IDs to collect all reports."""
    result = await _supervisor(ctx).wait_agents(args.agent_ids, args.timeout_ms)
    return offload_text(
        ctx,
        source="wait_agent",
        text=json.dumps(result, ensure_ascii=False),
        threshold=16000,
    )


class InterruptAgentArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    agent_id: str


@tool(high_risk=True)
async def interrupt_agent(args: InterruptAgentArgs, ctx: ToolContext) -> str:
    """Interrupt one spawned agent and retain its run record. A finished agent keeps its result."""
    supervisor = _supervisor(ctx)
    record = supervisor.spawned_run(args.agent_id)
    await supervisor.interrupt_spawned(record, reason="interrupted by parent")
    record = supervisor.spawned_run(args.agent_id)
    return json.dumps({"agent_id": record.id, "status": record.status})
