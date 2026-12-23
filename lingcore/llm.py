"""Async LLM client — the single seam over the OpenAI SDK.

The agent loop talks only to ``LLMClient`` and never imports ``openai``
directly. That isolation is what preserves the option to swap in a different
backend (or LangGraph) later without touching tools, config, or frontends.

All streaming quirks live here: OpenAI streams tool-call arguments as
index-keyed fragments of a JSON string across many chunks. This client
accumulates them internally and yields a single terminal chunk carrying the
fully-assembled, parsed ``ToolCall`` list — so the loop never sees partial
JSON.

Reasoning state is opt-in (``preserve_reasoning``): a thinking-mode provider
such as DeepSeek streams ``reasoning_content`` beside ``content`` and rejects a
later tool-bearing request whose assistant messages don't carry it back. When
enabled, the client yields those deltas as ``reasoning_delta`` (the loop stores
them on the assistant ``Message``) and renders them back onto the wire.

Transient-failure retry is two-tier. *Opening* the stream is delegated to the
OpenAI SDK rather than hand-rolled: the SDK is header-aware (it honors
``Retry-After`` / ``retry-after-ms`` timing and the ``x-should-retry`` hint)
and retries the right statuses (408/409/429 + 5xx, plus connection/timeout)
with exponential backoff, bounded by ``max_retries`` and a per-attempt
``timeout``. Once the stream is yielding, the SDK never retries — so this
client *classifies* instead of retrying: every failure is raised as a typed
``LLMStreamError``. ``retryable=True`` marks mid-stream interruption, stall,
or truncation (a stream that ends without a finish reason) — failures no
SDK-level retry will ever cover; ``retryable=False`` marks failures where the
open already spent the SDK's budget or the request itself is invalid. The
agent loop owns the recovery for retryable failures (discard the partial
turn, announce it, re-request) — so already-emitted tokens are never silently
replayed or duplicated.

Usage is requested with ``stream_options.include_usage`` (unless the profile
opts out with ``llm.stream_usage: false``) and handed to an optional
``usage_sink`` once per request, including a request whose stream was then
classified as truncated — its tokens were still billed. The sink receives an
SDK-free :class:`~lingcore.usage.TokenUsage`.
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import AsyncIterator, Awaitable, Callable, Collection
from dataclasses import dataclass, field
from typing import Any

import httpx
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    AuthenticationError,
    PermissionDeniedError,
)

from lingcore.errors import (
    INCOMPLETE_FINISH_REASONS,
    LLMStreamError,
    ProviderErrorCategory,
)
from lingcore.llm_payload import (
    DEFAULT_REQUEST_BYTES,
    RequestTooLarge,
    add_session_header,
    check_request_bytes,
    open_media_request,
)
from lingcore.message import NATIVE_MODALITIES, Message, ToolCall
from lingcore.usage import UsageSink, usage_from_openai


def _status_error_category(status: int) -> ProviderErrorCategory:
    """Classify provider statuses from HTTP responses or WebSocket events."""
    if status in {401, 403}:
        return "auth"
    if status == 404:
        return "configuration"
    if status in {408, 409, 429} or status >= 500:
        return "transient"
    return "request"


def _open_error_category(error: Exception) -> ProviderErrorCategory:
    if isinstance(error, (AuthenticationError, PermissionDeniedError)):
        return "auth"
    if isinstance(error, (APIConnectionError, APITimeoutError)):
        return "transient"
    if isinstance(error, APIStatusError):
        return _status_error_category(error.status_code)
    return "unclassified"


# Connect phase fails fast even when ``timeout`` (the read/inactivity window) is
# generous — a black-hole host shouldn't hold a slot for the full read window.
_MAX_CONNECT_SECONDS = 10.0


def _describe(exc: BaseException) -> str:
    """Compact one-line cause description for error messages."""
    name = type(exc).__name__
    msg = " ".join(str(exc).split())
    if len(msg) > 200:
        msg = msg[:200] + "…"
    return f"{name}: {msg}" if msg else name


async def _close_quietly(stream: Any) -> None:
    """Best-effort close of an abandoned stream so its connection is freed
    before a retry opens a new one. Never raises."""
    closer = getattr(stream, "close", None) or getattr(stream, "aclose", None)
    if closer is None:
        return
    try:
        await closer()
    except Exception:
        pass


# Strong references to in-flight stream closes: a close shielded from a
# cancelled consumer keeps running in the background and must not be
# garbage-collected before the transport is released.
_PENDING_CLOSES: set[asyncio.Future[None]] = set()


def _start_close(stream: Any) -> asyncio.Task[None]:
    """Keep shielded cleanup alive if the awaiting caller is cancelled."""
    task = asyncio.create_task(_close_quietly(stream))
    _PENDING_CLOSES.add(task)
    task.add_done_callback(_PENDING_CLOSES.discard)
    return task


@dataclass(slots=True)
class LLMChunk:
    """One unit of streamed output.

    ``text_delta`` carries incremental assistant text for live rendering.
    ``reasoning_delta`` carries incremental ``reasoning_content`` — only when
    the client preserves reasoning; it is state to replay, not reply text.
    ``tool_calls`` is populated only on the final chunk of a turn, once all
    tool-call fragments have been assembled and their arguments parsed.
    ``anthropic_content`` carries a complete signed-thinking response on the
    terminal chunk so the loop can persist and replay its ordered blocks.
    ``responses_content`` likewise carries completed Responses output items,
    including encrypted reasoning, independently of readable reasoning deltas.
    """

    text_delta: str = ""
    reasoning_delta: str = ""
    tool_calls: list[ToolCall] | None = None
    finish_reason: str | None = None
    anthropic_content: list[dict[str, Any]] | None = None
    responses_content: list[dict[str, Any]] | None = None
    # A provider-declared refusal can have arbitrary display text. Structured
    # decisions must never interpret that text as assent.
    refused: bool = False


@dataclass
class _ToolCallAccumulator:
    """Reassembles a streamed tool call keyed by its delta index."""

    id: str = ""
    name: str = ""
    args_fragments: list[str] = field(default_factory=list)

    def build(self, *, cut_off: bool = False) -> ToolCall:
        raw = "".join(self.args_fragments).strip()
        if not raw and not cut_off:
            # Some compatible servers omit the JSON for a no-argument call.
            return ToolCall(id=self.id, name=self.name)
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = None
        if not isinstance(parsed, dict):
            return ToolCall(id=self.id, name=self.name, invalid_arguments=raw)
        return ToolCall(id=self.id, name=self.name, arguments=parsed)


class LLMClient:
    """Thin async wrapper over ``openai.AsyncOpenAI`` (chat completions)."""

    _openai_client_class = AsyncOpenAI

    def __init__(
        self,
        model: str,
        api_key: str | Callable[[], Awaitable[str]],
        base_url: str = "https://api.openai.com/v1",
        sampling: dict[str, Any] | None = None,
        max_retries: int = 10,
        timeout: float = 120.0,
        http_client: Any = None,
        modalities: Collection[str] | None = None,
        prompt_cache_key: str | None = None,
        stream_usage: bool = True,
        usage_sink: UsageSink | None = None,
        preserve_reasoning: bool = False,
        max_request_bytes: int = DEFAULT_REQUEST_BYTES,
        session_id: str | None = None,
    ) -> None:
        self.max_request_bytes = max_request_bytes
        self.session_id = session_id
        self.model = model
        # Capture streamed ``reasoning_content`` and echo it back on assistant
        # messages (DeepSeek thinking mode). Off ⇒ the field is neither read
        # nor sent, so strict servers never see an unknown message key.
        self._preserve_reasoning = preserve_reasoning
        # Ask for the trailing usage-only chunk and report it to ``usage_sink``.
        # A strict OpenAI-compatible server that rejects ``stream_options`` can
        # opt out through ``llm.stream_usage: false``.
        self._stream_usage = stream_usage
        self.usage_sink = usage_sink
        self.sampling = sampling or {}
        # Optional OpenAI prompt-cache routing key (typically the session id):
        # sent with every request so same-key traffic prefers the same warm
        # cache node, lifting the realized hit rate. None ⇒ never sent, so an
        # OpenAI-compatible server that rejects the field is unaffected.
        self._prompt_cache_key = prompt_cache_key or None
        # Attachment kinds this model accepts as native content parts
        # (LLMCfg.modalities). The full set normalizes to None so the common
        # all-native case stays on Message.to_openai's default fast path.
        narrowed = None if modalities is None else frozenset(modalities)
        self._modalities = None if narrowed == NATIVE_MODALITIES else narrowed
        self._max_retries = max(0, max_retries)
        # Hand retrying to the SDK (header-aware, correct status handling). The
        # timeout is httpx's read (inactivity) window, not a total wall-clock
        # cap: it stops a *stalled* attempt from hanging on the SDK's 600s
        # default, but a steadily-streaming response can run longer, and across
        # max_retries attempts + backoff the total wait can still be minutes.
        # Connect is capped shorter so a dead host fails fast, not per attempt.
        sdk_timeout = httpx.Timeout(timeout, connect=min(timeout, _MAX_CONNECT_SECONDS))
        client_kwargs: dict[str, Any] = {
            "api_key": api_key,
            "base_url": base_url,
            "max_retries": self._max_retries,
            "timeout": sdk_timeout,
        }
        if getattr(self, "_siwc", False):
            # The OpenAI SDK imports these ambient settings when they are None.
            # Clear its custom-header environment merge after construction too.
            client_kwargs.update(
                organization="",
                project="",
                admin_api_key="",
                default_headers={},
            )
        if http_client is not None:
            client_kwargs["http_client"] = http_client
        self._client = self._openai_client_class(**client_kwargs)
        if getattr(self, "_siwc", False):
            self._client.organization = None
            self._client.project = None
            self._client._custom_headers = {}

    async def aclose(self) -> None:
        await self._client.close()

    async def _open_stream(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None
    ) -> Any:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            **self.sampling,
        }
        # Only send `tools` when non-empty; some OpenAI-compatible servers
        # reject an empty tools array.
        if tools:
            kwargs["tools"] = tools
        # Route same-session requests to the same warm prompt-cache node.
        if self._prompt_cache_key is not None:
            kwargs["prompt_cache_key"] = self._prompt_cache_key
        if self._stream_usage:
            kwargs["stream_options"] = {"include_usage": True}
        add_session_header(kwargs, self.session_id)
        # The SDK applies the client's retry policy to this request: a transient
        # 429/5xx/connection failure before the stream opens is retried (with
        # backoff that honors Retry-After), and once the stream is yielding
        # tokens it is not — so emitted text is never duplicated.
        check_request_bytes(kwargs, self.max_request_bytes)
        return await self._client.chat.completions.create(**kwargs)

    async def stream(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[LLMChunk]:
        """Stream a single assistant turn.

        Yields text deltas as they arrive, then exactly one terminal chunk
        carrying any assembled tool calls plus the finish reason.

        Failure contract: every failure surfaces as ``LLMStreamError``.
        Opening the request has already been through the SDK's header-aware
        retry policy, so an open failure is raised ``retryable=False``; an
        interruption *after* the stream started — or a stream that ends
        without a finish reason (truncation) — is ``retryable=True``, because
        no SDK retry ever covers it and only the caller can decide to discard
        the partial turn and re-request.
        """

        async def open_request(view: list[Message]) -> Any:
            wire = [
                m.to_openai(
                    attachment_modalities=self._modalities,
                    include_reasoning=self._preserve_reasoning,
                )
                for m in view
            ]
            return await self._open_stream(wire, tools)

        try:
            stream = await open_media_request(messages, self._modalities, open_request)
        except RequestTooLarge:
            raise
        except Exception as e:
            raise LLMStreamError(
                f"request failed: {_describe(e)}",
                retryable=False,
                category=_open_error_category(e),
            ) from e

        accumulators: dict[int, _ToolCallAccumulator] = {}
        finish_reason: str | None = None
        refused = False
        usage: Any = None
        served_model: str | None = None

        usage_reported = False
        close_task: asyncio.Future[None] | None = None

        def report_usage() -> None:
            nonlocal usage_reported
            if usage_reported:
                return
            usage_reported = True
            self._report_usage(served_model, usage)

        async def close_stream() -> None:
            # The SDK's close is shielded: cancelling this await (Stop during
            # cleanup) leaves transport cleanup running to completion, and a
            # later call rejoins the same task instead of skipping it.
            nonlocal close_task
            if close_task is None:
                close_task = _start_close(stream)
            await asyncio.shield(close_task)

        try:
            async for event in stream:
                # The usage block normally rides a trailing chunk with no
                # choices, after the finish reason; keep the last one seen.
                if getattr(event, "usage", None) is not None:
                    usage = event.usage
                model_name = getattr(event, "model", None)
                if isinstance(model_name, str) and model_name:
                    served_model = model_name
                if not event.choices:
                    continue  # e.g. a trailing usage-only chunk
                choice = event.choices[0]
                delta = choice.delta
                refused |= bool(getattr(delta, "refusal", None))

                if self._preserve_reasoning:
                    reasoning = getattr(delta, "reasoning_content", None)
                    if isinstance(reasoning, str) and reasoning:
                        yield LLMChunk(reasoning_delta=reasoning)

                if getattr(delta, "content", None):
                    yield LLMChunk(text_delta=delta.content)

                for tc in getattr(delta, "tool_calls", None) or []:
                    acc = accumulators.setdefault(tc.index, _ToolCallAccumulator())
                    if tc.id:
                        acc.id = tc.id
                    if tc.function and tc.function.name:
                        acc.name = tc.function.name
                    if tc.function and tc.function.arguments:
                        acc.args_fragments.append(tc.function.arguments)

                if choice.finish_reason:
                    finish_reason = choice.finish_reason
        except Exception as e:
            raise LLMStreamError(
                f"stream interrupted: {_describe(e)}", retryable=True
            ) from e
        finally:
            # Runs on normal completion, an in-loop exception, a consumer
            # aclose()/GeneratorExit, or task cancellation. Report any billed
            # usage already observed first — synchronously, so a cancellation
            # landing in the close await below cannot skip it — then close the
            # SDK stream before reuse/retry. A failing usage sink never
            # replaces an exception that is already propagating (notably
            # CancelledError, which Stop finalization depends on).
            propagating = sys.exc_info()[1] is not None
            sink_error: Exception | None = None
            try:
                report_usage()
            except Exception as exc:
                sink_error = exc
            await close_stream()
            if sink_error is not None and not propagating:
                raise sink_error

        if finish_reason is None:
            # The server closed the stream without ever sending a finish
            # reason: a truncated response. Surfacing it beats silently
            # committing a half reply — or running a tool on half its JSON
            # arguments.
            raise LLMStreamError(
                "stream ended without a finish reason (response truncated)",
                retryable=True,
            )

        tool_calls = (
            [
                accumulators[i].build(
                    cut_off=finish_reason in INCOMPLETE_FINISH_REASONS
                )
                for i in sorted(accumulators)
            ]
            if accumulators
            else None
        )
        yield LLMChunk(
            tool_calls=tool_calls, finish_reason=finish_reason, refused=refused
        )

    def _report_usage(self, served_model: str | None, usage: Any) -> None:
        if self.usage_sink is None:
            return
        # Prefer the id the provider says served the request (it may be a
        # dated snapshot of the configured alias).
        parsed = usage_from_openai(served_model or self.model, usage)
        if parsed is not None:
            self.usage_sink(parsed)
