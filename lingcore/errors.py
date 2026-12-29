"""Typed exception hierarchy for LingCore.

The agent loop branches on these: a ``ToolError`` is an expected, in-domain
failure that gets fed back to the model as a tool result, whereas an
unexpected ``Exception`` receives a safe diagnostic reference. ``ConfigError``
and ``MaxIterationsError`` propagate to the caller/frontend.
"""

from __future__ import annotations

import logging
from typing import Literal
from uuid import uuid4


def diagnostic(exc: BaseException) -> str:
    """Correlate a failure without exporting its message, arguments or stack."""
    reference = uuid4().hex[:12]
    name = type(exc).__name__
    logging.getLogger(__name__).debug("Failure %s (%s)", reference, name)
    if isinstance(exc, SessionLeaseLost):
        return f"Session lease was lost. Reopen the chat or create a fork (ref {reference})."
    return f"{name} (ref {reference})"


ProviderErrorCategory = Literal[
    "transient", "request", "auth", "configuration", "interrupted", "unclassified"
]


class LingCoreError(Exception):
    """Base class for all LingCore-raised errors."""


class ConfigError(LingCoreError):
    """A profile/framework config is invalid or references a missing secret."""


class BudgetExceeded(BaseException):
    """Terminal admission signal, deliberately outside recoverable tool errors.

    Tools, context fallbacks and model-error containment catch Exception. An
    exhausted execution must cross those boundaries without becoming model input.
    Agent.run handles this signal and preserves the frontend Error contract.
    """

    def __init__(self, limit: str) -> None:
        super().__init__(f"execution stopped: {limit}")
        self.limit = limit


class CompactionError(LingCoreError):
    """Conversation history could not be condensed within the request limits."""


class ToolError(LingCoreError):
    """An expected, in-domain tool failure.

    Raised by tools for conditions the model can reasonably recover from
    (missing file, path escaping the workspace, ambiguous edit, etc.). The
    loop converts this into a ``ToolResult(ok=False)`` and feeds it back to
    the model rather than crashing the run.
    """


class LLMStreamError(LingCoreError):
    """A streamed model request failed.

    Part of the LLM-seam contract: any ``LLMClient``-shaped backend raises
    this so the agent loop can react without knowing the SDK underneath.
    ``retryable=True`` means re-requesting the turn is worthwhile — the
    failure interrupted or truncated an in-flight stream, which no SDK-level
    retry ever covers. ``retryable=False`` means retrying cannot help: the
    request itself is invalid, or opening the stream already exhausted the
    backend's own (header-aware) retry budget.

    A provider-declared output/context limit also carries ``finish_reason``
    and the number of dropped tool calls so the agent can preserve an
    actionable incomplete-response diagnostic without retrying.
    """

    def __init__(
        self,
        message: str,
        *,
        retryable: bool,
        finish_reason: str | None = None,
        dropped_tool_calls: int = 0,
        category: ProviderErrorCategory | None = None,
        limit_hint: Literal["thinking", "tools"] | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.finish_reason = finish_reason
        self.dropped_tool_calls = dropped_tool_calls
        self.limit_detail = {
            "thinking": "Increase sampling.max_tokens or reduce the thinking budget",
            "tools": "The tool call response was truncated. Check the context and max_tokens limits",
        }.get(limit_hint or "")
        self.category: ProviderErrorCategory = category or (
            "interrupted" if retryable else "unclassified"
        )

    @property
    def public_message(self) -> str:
        """Safe for events even when a custom client supplies raw errors."""
        return {
            "auth": "Authorization failed. Check the provider sign-in or API key.",
            "configuration": "Check the selected model and provider settings.",
            "request": "The provider rejected the request. Check the input and model limits.",
            "interrupted": "The model stream was interrupted. Check the connection.",
            "transient": "The provider is temporarily unavailable or rate limited. Retry later.",
        }.get(self.category, "Check the connection and provider settings.")


INCOMPLETE_FINISH_REASONS = frozenset({"length", "model_context_window_exceeded"})


def incomplete_response_message(
    reason: str, *, detail: str | None = None, dropped_tool_calls: int = 0
) -> str:
    """One diagnostic for live replies and persisted incomplete responses."""
    if reason == "model_context_window_exceeded":
        message = (
            "Model response incomplete: the context window was exhausted. "
            "Shorten or compact the conversation before continuing."
        )
    else:
        message = (
            "Model response incomplete: the output token limit was reached. "
            "Ask the model to continue, or increase the output token limit."
        )
        # Older clients signal length without a structured limit hint.
        # Keep recovery advice useful without quoting any provider text.
        if not detail:
            message += " If the model supports it, reduce the thinking budget."
    if detail:
        message += f" Provider detail: {detail}."
    if dropped_tool_calls:
        message += f" {dropped_tool_calls} tool call(s) were not run."
    return message


class MaxIterationsError(LingCoreError):
    """The agent loop hit its iteration cap without producing a final reply."""


class SessionError(LingCoreError):
    """A session-store operation failed (unknown/ambiguous id, schema mismatch)."""


class SessionLeaseLost(SessionError):
    """The agent no longer owns its original lease."""


class SessionBusyError(SessionError):
    """A different live agent owns the session lease."""
