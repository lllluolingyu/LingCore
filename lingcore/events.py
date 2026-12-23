"""Agent events.

The loop emits a stream of these; frontends render events and never touch
LLM internals. This decoupling is what lets a CLI today and a web/Discord
adapter later drive the exact same ``Agent.run`` without changes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from lingcore.message import ToolCall, ToolResult
from lingcore.session_commands import SessionStatus
from lingcore.todos import TodoItem
from lingcore.usage import DelegatedUsage, TokenUsage, TurnStats


@dataclass(slots=True)
class TextDelta:
    """A streamed chunk of assistant text."""

    text: str


@dataclass(slots=True)
class ToolCallStarted:
    """A tool is about to be executed."""

    call: ToolCall


@dataclass(slots=True)
class ToolResultEvent:
    """A tool finished (successfully or not)."""

    result: ToolResult


@dataclass(frozen=True, slots=True)
class ToolProgress:
    """Transient progress, delivered while the batch runs, never persisted."""

    call_id: str
    payload: dict[str, Any]


@dataclass(frozen=True, slots=True)
class DelegatedUsageReported:
    """Foreground worker spend, separate from own-agent UsageReported."""

    records: tuple[DelegatedUsage, ...]


@dataclass(slots=True)
class Final:
    """The assistant produced its final, tool-free reply for this turn."""

    content: str
    # A local command result is transient and has no assistant transcript row.
    command: str | None = None
    status: SessionStatus | None = None


@dataclass(slots=True)
class StreamRetry:
    """The in-flight model response failed and is being re-requested.

    Whatever this turn had already streamed (``discarded_chars`` of text) is
    void — the reply will be regenerated from scratch, and may differ.
    Frontends should mark the rupture so a user never reads the partial and
    the regenerated text as one continuous reply.
    """

    attempt: int
    max_attempts: int
    reason: str
    discarded_chars: int = 0


@dataclass(slots=True)
class Error:
    """A turn-level error the frontend should surface."""

    message: str
    # Set for a provider-declared incomplete response, never a transport retry.
    finish_reason: str | None = None
    # Authoritative, post-output-guardrail text; replaces streamed deltas.
    # None means no replacement, whereas "" explicitly clears partial text.
    partial_content: str | None = None


@dataclass(slots=True)
class SkillActivated:
    """A skill was activated or deactivated during a turn."""

    name: str
    active: bool


@dataclass(slots=True)
class Compacted:
    """Old history was summarized before a model request.

    The working set reached a token or message threshold, so ``summarized_messages`` older messages were replaced by one
    summary, shrinking the window from ``before_tokens`` to ``after_tokens``.
    Frontends surface it so a user understands why earlier turns now read as a
    summary. The full history is still preserved in the session store.
    """

    summarized_messages: int
    before_tokens: int
    after_tokens: int
    manual: bool = False


@dataclass(slots=True)
class TurnCancelled:
    """The active turn was explicitly stopped by its frontend.

    Cancellation is distinct from a model/tool error: the frontend requested
    it, any partial assistant text is void, and no ``Final`` event follows.
    """

    reason: str = "stopped by user"
    steered: bool = False


@dataclass(slots=True)
class UsageReported:
    """Provider-reported usage of one model request made during the turn.

    Emitted after each request completes — the visible reply, a compaction
    summary, or a vision fallback description — and before
    the turn's terminal event. A request interrupted by Stop never reports;
    ``Agent.drain_usage()`` returns anything recorded but not yet emitted.
    Frontends that do not account for usage can ignore it.
    """

    usage: TokenUsage
    # Secondary wording requests count toward spend, but do not describe the
    # main conversation's context window. Default keeps existing producers.
    purpose: str = "main"

    def __post_init__(self) -> None:
        if self.purpose == "main":
            self.purpose = self.usage.purpose


@dataclass(slots=True)
class TurnStatsReported:
    """The turn's total usage and generation time, just before its outcome.

    Emitted after the turn's last ``UsageReported`` and immediately before
    its ``Final`` or ``Error``. A stopped turn yields none (its stream ends at
    the cancellation), but its stats are still persisted with the session.
    Frontends that do not show per-reply usage can ignore it.
    """

    stats: TurnStats


@dataclass(slots=True)
class TodoUpdated:
    """The model rewrote its task checklist (``todo_write``).

    Carries the complete new list, emitted after the tool batch that changed
    it. Frontends may render it as a checklist or ignore it.
    """

    todos: tuple[TodoItem, ...]


@dataclass(frozen=True, slots=True)
class PluginNotice:
    """A plugin policy decision or value-free hook failure."""

    plugin: str
    hook: str
    action: Literal["denied", "blocked", "asked", "modified", "failed"]
    message: str


AgentEvent = (
    TextDelta
    | ToolCallStarted
    | ToolResultEvent
    | StreamRetry
    | Final
    | Error
    | SkillActivated
    | Compacted
    | TurnCancelled
    | UsageReported
    | TurnStatsReported
    | TodoUpdated
    | PluginNotice
    | ToolProgress
    | DelegatedUsageReported
)
