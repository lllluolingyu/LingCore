"""The tool plugin contract.

Third-party tools import only from this module. A tool is an async function
whose first parameter is annotated with a pydantic ``BaseModel`` (its argument
schema) and whose second parameter is a ``ToolContext`` (scoped state such as
the workspace path and a confirmation callback). The ``@tool`` decorator turns
it into a ``Tool`` and registers it in the process-global ``REGISTRY``.

Tools receive their context as a parameter — never via globals — so that
concurrent sessions with different workspaces stay isolated.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Awaitable,
    Callable,
    Protocol,
    get_type_hints,
    runtime_checkable,
)

from pydantic import BaseModel, ValidationError

from lingcore.background import BackgroundInbox
from lingcore.errors import ConfigError, ToolError
from lingcore.message import Attachment
from lingcore.privacy import redact_tool_text

if TYPE_CHECKING:
    from datetime import datetime

    from lingcore.bundled_plugins.calendar.links import CalendarLinkResolver
    from lingcore.changes import FileChanges
    from lingcore.permissions import AccessMode, CommandReviewer
    from lingcore.plugins import PluginHooks
    from lingcore.tracing import TraceRecorder


class AlarmReader(Protocol):
    def __call__(
        self,
        ctx: ToolContext,
        since: datetime,
        now: datetime,
        *,
        pending: dict[str, float],
    ) -> dict[str, tuple[float, str]]: ...


@runtime_checkable
class ConfirmFn(Protocol):
    """A frontend-supplied callback gating risky actions (e.g. run_shell)."""

    def __call__(self, prompt: str, /) -> Awaitable[bool]: ...


class EnvironmentBinding(Protocol):
    """Identity of a trial-scoped environment supplied by a tool binding."""

    @property
    def binding_id(self) -> str: ...


@dataclass(slots=True)
class ToolContext:
    """Scoped state handed to every tool invocation."""

    workspace: Path
    confirm: ConfirmFn | None = None
    options: dict[str, Any] = field(default_factory=dict)
    profile_dir: Path | None = None
    # Parsed values from the selected profile's .env. Kept out of ``options``
    # so callers cannot accidentally serialize or echo secrets with tool config.
    environment: Mapping[str, str] = field(default_factory=dict, repr=False)
    # The owning LingCore conversation. Tools that keep auxiliary durable state
    # use this to avoid leaking context between otherwise independent chats.
    session_id: str | None = None
    plugins: Mapping[str, PluginHooks] = field(default_factory=dict, repr=False)
    background: BackgroundInbox = field(default_factory=BackgroundInbox, repr=False)
    recorder: TraceRecorder | None = field(default=None, repr=False)
    environment_binding: EnvironmentBinding | None = field(default=None, repr=False)

    delegation: Any = field(default=None, repr=False)
    supports_async_confirm: bool = False

    read_history: Callable[[int, int], str] | None = field(default=None, repr=False)

    recall_sessions: Callable[[str | None, int | None, int, str | None], str] | None = (
        field(default=None, repr=False)
    )

    compaction_count: int = 0
    steering: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    changes: FileChanges | None = field(default=None, repr=False)
    access_mode: AccessMode | None = None
    reviewer: CommandReviewer | None = field(default=None, repr=False)

    redact: Callable[[str], str] = field(default=redact_tool_text, repr=False)

    allow_command_grants: bool = True
    background_turn: bool = False

    # Runtime-only grants. No config, trace, delegation or session serialization.
    command_grants: dict[tuple[str, str, bool, str], None] = field(
        default_factory=dict, repr=False
    )

    async def before_command(self) -> None:
        """Record the baseline and yield to steering before launching a process."""
        if self.changes and not self.steering.is_set():
            await self.changes.observe_external()
        if self.steering.is_set():
            raise ToolError("command superseded by new user input before launch")

    def progress(self, payload: dict[str, Any]) -> None:
        """Publish transient progress for this invocation; no-op outside a batch."""
        from lingcore.tools._progress import report

        report(self, payload)

    def getenv(self, name: str, default: str | None = None) -> str | None:
        """Resolve this profile's ``.env``, then the process environment.

        An empty profile value blocks the exported variable but is treated as
        unset (invariant 4): the caller's ``default`` is returned instead.
        """
        if name in self.environment:
            return self.environment[name] or default
        return os.environ.get(name, default)


@dataclass(slots=True)
class ToolOutput:
    """Structured tool output with optional media attachments."""

    text: str
    attachments: list[Attachment] = field(default_factory=list)
    # Honoured only for host-injected tools in Agent.terminal_tools.
    end_turn: bool = False


ToolFn = Callable[..., Awaitable[str | ToolOutput]]


@dataclass(frozen=True, slots=True)
class ToolPolicy:
    """Restrictions applied inside the current grants, never additional grants."""

    requires: frozenset[str] = frozenset()
    subtools: frozenset[str] = frozenset()
    read_only_args: type[BaseModel] | None = None
    read_only_description: str = ""
    read_only_error: str = "arguments unavailable in a read-only command"
    # A reader may consume a shared allowance after its semantic checks.
    read_only_group: str | None = None
    describe: Callable[[frozenset[str]], str] | None = None

    # Atomic writes may include a second operation in the same transaction.
    # Resolve its provider and run its policy before either change is proposed.
    companion: Callable[[dict[str, Any]], tuple[Tool, dict[str, Any]] | None] | None = (
        None
    )

    def validate_read_only(self, raw: dict[str, Any]) -> None:
        if self.read_only_args:
            try:
                self.read_only_args.model_validate(raw)
            except ValidationError:
                raise ToolError(self.read_only_error) from None


@dataclass(slots=True)
class Tool:
    """A registered tool: a name, description, args schema, and async impl."""

    name: str
    description: str
    args_model: type[BaseModel]
    fn: ToolFn
    # Self-declared risk: a tool that can run code or mutate the workspace sets
    # this so skill activation asks for confirmation before granting it, without
    # the core permission model having to know the tool's name.
    high_risk: bool = False
    workspace_path_args: tuple[str, ...] = ()
    calendar_resolver: Callable[[ToolContext], CalendarLinkResolver] | None = None
    calendar_alarms: AlarmReader | None = None

    policy: ToolPolicy = ToolPolicy()

    def json_schema(self) -> dict[str, Any]:
        """Render to an OpenAI function tool spec."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.args_model.model_json_schema(),
            },
        }

    def schema_for(
        self, *, read_only: bool, authorized: frozenset[str]
    ) -> dict[str, Any]:
        """Apply command restrictions to this provider's own schema."""
        schema = self.json_schema()
        fn = schema["function"]
        if read_only and self.policy.read_only_args:
            fn["parameters"] = self.policy.read_only_args.model_json_schema()
        if read_only and self.policy.read_only_description:
            fn["description"] = self.policy.read_only_description
        if self.policy.describe:
            fn["description"] += self.policy.describe(authorized)
        return schema

    def validate_args(self, raw: dict[str, Any]) -> BaseModel:
        return self.args_model.model_validate(raw)

    async def run(self, args: BaseModel, ctx: ToolContext) -> str | ToolOutput:
        return await self.fn(args, ctx)

    async def __call__(self, args: BaseModel, ctx: ToolContext) -> str | ToolOutput:
        """A decorated tool stays directly awaitable: ``await read_file(a, c)``."""
        return await self.fn(args, ctx)


class ToolRegistry:
    """A name -> Tool map. The global ``REGISTRY`` collects all built-ins;
    a profile builds a ``subset`` exposing only its enabled tools."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError:
            raise ToolError(f"unknown tool: {name}") from None

    def names(self) -> list[str]:
        return list(self._tools)

    def subset(self, names: list[str]) -> "ToolRegistry":
        sub = ToolRegistry()
        for n in names:
            if n not in self._tools:
                raise ConfigError(
                    f"profile enables unknown tool {n!r}; "
                    f"available: {sorted(self._tools)}"
                )
            sub.register(self._tools[n])
        return sub

    def schemas(self) -> list[dict[str, Any]]:
        return [t.json_schema() for t in self._tools.values()]

    def __len__(self) -> int:
        return len(self._tools)


REGISTRY = ToolRegistry()


def tool(
    name: str | None = None,
    description: str | None = None,
    registry: ToolRegistry | None = None,
    *,
    high_risk: bool = False,
    policy: ToolPolicy = ToolPolicy(),
    workspace_path_args: tuple[str, ...] = (),
    calendar_resolver: Callable[[ToolContext], CalendarLinkResolver] | None = None,
    calendar_alarms: AlarmReader | None = None,
) -> Callable[[ToolFn], Tool]:
    """Decorator: register an async function as a Tool.

    The function's first parameter must be annotated with a pydantic model;
    that model becomes the argument schema advertised to the LLM.
    ``high_risk=True`` marks a tool whose grant should require confirmation
    when a skill requests it (see ``Tool.high_risk``).
    A ``calendar_list`` provider can supply a fresh per-read link resolver
    through ``calendar_resolver``. Other providers leave links unverified.
    """

    def decorator(fn: ToolFn) -> Tool:
        try:
            hints = get_type_hints(fn)
        except NameError as e:
            raise ConfigError(
                f"could not resolve type hints for tool {fn.__name__!r}: {e}. "
                "Define the args model at module scope, not inside a function."
            ) from None
        params = [p for p in hints if p != "return"]
        if not params:
            raise ConfigError(
                f"tool {fn.__name__!r} must take an args model as its first parameter"
            )
        args_model = hints[params[0]]
        if not (isinstance(args_model, type) and issubclass(args_model, BaseModel)):
            raise ConfigError(
                f"tool {fn.__name__!r} first parameter must be annotated with a "
                f"pydantic BaseModel, got {args_model!r}"
            )
        built = Tool(
            name=name or fn.__name__,
            description=description or (fn.__doc__ or "").strip(),
            args_model=args_model,
            fn=fn,
            high_risk=high_risk,
            policy=policy,
            workspace_path_args=workspace_path_args,
            calendar_resolver=calendar_resolver,
            calendar_alarms=calendar_alarms,
        )
        (registry if registry is not None else REGISTRY).register(built)
        return built

    return decorator
