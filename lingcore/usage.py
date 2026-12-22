"""Provider-reported token usage, independent of any SDK.

``LLMClient`` asks the provider to append a usage block to every streamed
response and parses it into a :class:`TokenUsage`. Every client an agent owns
(the main model, the conversation summarizer that reuses it, and the
optional vision fallback) reports into one :class:`UsageMeter`; the loop drains
that meter into ``Usage`` events so a frontend can account for every model
request made on a turn's behalf, not only the visible replies. At the end of
each turn the loop also reports a :class:`TurnStats`: that turn's requests and
how long it spent generating, which session stores persist per turn.

Counts follow the OpenAI chat-completions convention: ``input_tokens``
*includes* ``cached_input_tokens`` and ``output_tokens`` *includes*
``reasoning_tokens``. The values are what the provider reported; LingCore never
estimates them, and a request whose stream failed before its usage block is
simply absent.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Literal, TypeGuard

UsageSink = Callable[["TokenUsage"], None]
request_usage_observer: ContextVar[UsageSink | None] = ContextVar(
    "request_usage_observer", default=None
)
billing_observer: ContextVar[Callable[[dict[str, int], bool], None] | None] = (
    ContextVar("billing_observer", default=None)
)


@dataclass(frozen=True, slots=True)
class RequestUsage:
    request_id: str
    purpose: str
    model: str
    availability: Literal["reported", "missing", "partial"]
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_input_tokens: int | None = None
    reasoning_tokens: int | None = None
    cache_creation_input_tokens: int | None = None
    cache_creation_5m_tokens: int | None = None
    cache_creation_1h_tokens: int | None = None


def _billing(values: dict[str, int], complete: bool) -> None:
    observer = billing_observer.get()
    if observer is not None:
        observer(values, complete)


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Usage of one model request, as reported by the provider."""

    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    reasoning_tokens: int = 0
    # Persisted with turn_stats so replay distinguishes secondary wording work.
    purpose: str = "main"


@dataclass(frozen=True, slots=True)
class DelegatedUsage:
    """Worker spend; never part of the parent's own context or throughput."""

    run_id: str
    worker_id: str
    role: str
    usage: TokenUsage


def _count(value: Any) -> int:
    # bool is an int subclass but never a token count.
    if isinstance(value, bool) or not isinstance(value, int | float):
        return 0
    return max(0, int(value))


def _field(obj: Any, name: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def usage_from_openai(model: str, usage: Any) -> TokenUsage | None:
    """Parse an OpenAI-compatible ``usage`` object (SDK model or plain dict).

    Cached input is read from ``prompt_tokens_details.cached_tokens`` or, for
    servers such as DeepSeek that report it at the top level,
    ``prompt_cache_hit_tokens``. Returns ``None`` when no usage was reported.
    """
    if usage is None:
        return None
    details = _field(usage, "prompt_tokens_details")
    cached = _field(details, "cached_tokens")
    if cached is None:
        cached = _field(usage, "prompt_cache_hit_tokens")
    reasoning = _field(_field(usage, "completion_tokens_details"), "reasoning_tokens")
    input_tokens = _count(_field(usage, "prompt_tokens"))
    output_tokens = _count(_field(usage, "completion_tokens"))
    _billing(
        {},
        _field(usage, "prompt_tokens") is not None
        and _field(usage, "completion_tokens") is not None,
    )
    return TokenUsage(
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_input_tokens=min(_count(cached), input_tokens),
        reasoning_tokens=min(_count(reasoning), output_tokens),
    )


def usage_from_responses(model: str, usage: Any) -> TokenUsage | None:
    """Responses uses inclusive input/output counts with nested cache details."""
    if usage is None:
        return None
    return usage_from_openai(
        model,
        {
            "prompt_tokens": _field(usage, "input_tokens"),
            "completion_tokens": _field(usage, "output_tokens"),
            "prompt_tokens_details": _field(usage, "input_tokens_details"),
            "completion_tokens_details": _field(usage, "output_tokens_details"),
        },
    )


def usage_from_anthropic(model: str, usage: Any) -> TokenUsage | None:
    """Parse Anthropic usage (SDK model or dict) into inclusive token counts.

    Anthropic's input_tokens excludes both cache reads and cache creation;
    TokenUsage includes them. Returns ``None`` when no usage was reported.
    """
    if usage is None:
        return None
    uncached = _count(_field(usage, "input_tokens"))
    cached = _count(_field(usage, "cache_read_input_tokens"))
    created = _count(_field(usage, "cache_creation_input_tokens"))
    output_tokens = _count(_field(usage, "output_tokens"))
    thinking = _field(_field(usage, "output_tokens_details"), "thinking_tokens")
    categories = {"cache_creation_input_tokens": created}
    creation = _field(usage, "cache_creation")
    for source, target in (
        ("ephemeral_5m_input_tokens", "cache_creation_5m_tokens"),
        ("ephemeral_1h_input_tokens", "cache_creation_1h_tokens"),
    ):
        if _field(creation, source) is not None:
            categories[target] = _count(_field(creation, source))
    _billing(
        categories,
        _field(usage, "input_tokens") is not None
        and _field(usage, "output_tokens") is not None,
    )
    return TokenUsage(
        model=model,
        input_tokens=uncached + cached + created,
        output_tokens=output_tokens,
        cached_input_tokens=cached,
        reasoning_tokens=min(_count(thinking), output_tokens),
    )


class UsageMeter:
    """Collects usage reported by an agent's clients until the loop drains it.

    A tally, while open, additionally keeps every record for one turn's
    :class:`TurnStats`, independent of when (or whether) the loop drains.
    """

    def __init__(self) -> None:
        self._pending: list[tuple[TokenUsage, str]] = []
        self._purpose: str | None = None
        self._tally: list[TokenUsage] | None = None
        self._delegated_pending: list[DelegatedUsage] = []
        self._delegated_tally: list[DelegatedUsage] | None = None

    def record_delegated(self, usage: DelegatedUsage) -> None:
        self._delegated_pending.append(usage)
        if self._delegated_tally is not None:
            self._delegated_tally.append(usage)

    def drain_delegated(self) -> list[DelegatedUsage]:
        pending, self._delegated_pending = self._delegated_pending, []
        return pending

    def close_delegated_tally(self) -> tuple[DelegatedUsage, ...]:
        tally, self._delegated_tally = self._delegated_tally or [], None
        return tuple(tally)

    @contextmanager
    def purpose(self, value: str) -> Iterator[None]:
        """Label requests on this agent's shared client, including stopped work."""
        previous, self._purpose = self._purpose, value
        try:
            yield
        finally:
            self._purpose = previous

    def record(self, usage: TokenUsage, *, purpose: str | None = None) -> None:
        purpose = purpose or self._purpose
        if purpose is not None and purpose != usage.purpose:
            usage = replace(usage, purpose=purpose)
        observer = request_usage_observer.get()
        if observer is not None:
            observer(usage)
        self._pending.append((usage, usage.purpose))
        if self._tally is not None:
            self._tally.append(usage)

    def drain(self) -> list[TokenUsage]:
        return [usage for usage, _ in self.drain_with_purpose()]

    def drain_with_purpose(self) -> list[tuple[TokenUsage, str]]:
        pending, self._pending = self._pending, []
        return pending

    def open_tally(self) -> None:
        self._tally = []
        self._delegated_tally = []

    def mark(self) -> int:
        """Position in the turn tally, independent of frontend drains."""
        return len(self._tally) if self._tally is not None else 0

    def single_request_since(self, mark: int) -> TokenUsage | None:
        """Only attribute an unambiguous report to the attempted stream."""
        if self._tally is None or len(self._tally) != mark + 1:
            return None
        return self._tally[mark]

    def close_tally(self) -> tuple[TokenUsage, ...]:
        tally, self._tally = self._tally or [], None
        return tuple(tally)

    def summary_usage(self) -> tuple[TokenUsage, ...]:
        """Manual compaction has no user row to carry a turn_stats event."""
        return tuple(u for u in self._tally or () if u.purpose == "summary")


@dataclass(frozen=True, slots=True)
class TurnStats:
    """What one turn cost and how long it spent generating.

    ``usage`` is every request made by this agent, in order — the
    replies and any compaction or vision request.
    ``model_ms`` is the turn's wall time less the time it spent running tool
    batches (which includes waiting for approvals) and backing off between
    stream retries, so output tokens over ``model_ms`` is the turn's
    throughput. It still includes each request's time to first token.
    ``delegated`` separately records foreground workers' spend; it never
    contributes to this agent's context gauge or throughput.
    """

    usage: tuple[TokenUsage, ...]
    started_at: datetime
    ended_at: datetime
    elapsed_ms: int
    model_ms: int
    delegated: tuple[DelegatedUsage, ...] = ()


def usage_payload(u: TokenUsage) -> dict[str, Any]:
    return {
        "model": u.model,
        "input_tokens": u.input_tokens,
        "output_tokens": u.output_tokens,
        "cached_input_tokens": u.cached_input_tokens,
        "reasoning_tokens": u.reasoning_tokens,
        **({"purpose": u.purpose} if u.purpose != "main" else {}),
    }


def turn_stats_payload(stats: TurnStats) -> dict[str, Any]:
    """JSON payload persisted as a ``turn_stats`` session event."""
    payload = {
        "usage": [usage_payload(u) for u in stats.usage],
        "started_at": stats.started_at.isoformat(),
        "ended_at": stats.ended_at.isoformat(),
        "elapsed_ms": stats.elapsed_ms,
        "model_ms": stats.model_ms,
    }
    if stats.delegated:
        payload["delegated"] = [
            {
                "run_id": d.run_id,
                "worker_id": d.worker_id,
                "role": d.role,
                "usage": usage_payload(d.usage),
            }
            for d in stats.delegated
        ]
    return payload


def _is_ms(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def usage_from_payload(raw_usage: Any) -> tuple[TokenUsage, ...] | None:
    if not isinstance(raw_usage, list):
        return None
    usage: list[TokenUsage] = []
    for item in raw_usage:
        if not isinstance(item, dict) or not isinstance(item.get("model"), str):
            return None
        purpose = item.get("purpose", "main")
        if not isinstance(purpose, str) or not purpose:
            return None
        usage.append(
            TokenUsage(
                model=item["model"],
                input_tokens=_count(item.get("input_tokens")),
                output_tokens=_count(item.get("output_tokens")),
                cached_input_tokens=_count(item.get("cached_input_tokens")),
                reasoning_tokens=_count(item.get("reasoning_tokens")),
                purpose=purpose,
            )
        )
    return tuple(usage)


def turn_stats_from_payload(payload: Any) -> TurnStats | None:
    """Validate a stored payload; ``None`` for anything malformed, never raises."""
    if not isinstance(payload, dict):
        return None
    usage = usage_from_payload(payload.get("usage"))
    if usage is None:
        return None
    raw_delegated = payload.get("delegated", [])
    if not isinstance(raw_delegated, list):
        return None
    delegated = []
    for item in raw_delegated:
        if not isinstance(item, dict) or any(
            not isinstance(item.get(key), str) or not item[key]
            for key in ("run_id", "worker_id", "role")
        ):
            return None
        worker_usage = usage_from_payload([item.get("usage")])
        if worker_usage is None:
            return None
        delegated.append(
            DelegatedUsage(
                item["run_id"], item["worker_id"], item["role"], worker_usage[0]
            )
        )
    try:
        started_at = datetime.fromisoformat(payload["started_at"])
        ended_at = datetime.fromisoformat(payload["ended_at"])
    except (KeyError, TypeError, ValueError):
        return None
    if started_at.tzinfo is None or ended_at.tzinfo is None:
        return None
    elapsed_ms = payload.get("elapsed_ms")
    model_ms = payload.get("model_ms")
    if not (_is_ms(elapsed_ms) and _is_ms(model_ms)):
        return None
    return TurnStats(
        usage=tuple(usage),
        started_at=started_at,
        ended_at=ended_at,
        elapsed_ms=elapsed_ms,
        model_ms=min(model_ms, elapsed_ms),
        delegated=tuple(delegated),
    )


@dataclass(slots=True)
class TurnClock:
    """Measures one turn: wall time, less the spans spent waiting."""

    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    _start: float = field(default_factory=lambda: time.monotonic())
    _waited: float = 0.0

    @contextmanager
    def waiting(self) -> Iterator[None]:
        """Exclude the enclosed span (a tool batch, a retry backoff)."""
        since = time.monotonic()
        try:
            yield
        finally:
            self._waited += time.monotonic() - since

    def finish(
        self, usage: tuple[TokenUsage, ...], delegated: tuple[DelegatedUsage, ...] = ()
    ) -> TurnStats:
        elapsed = max(0.0, time.monotonic() - self._start)
        elapsed_ms = round(elapsed * 1000)
        return TurnStats(
            usage=usage,
            delegated=delegated,
            started_at=self.started_at,
            ended_at=datetime.now(timezone.utc),
            elapsed_ms=elapsed_ms,
            model_ms=min(elapsed_ms, round(max(0.0, elapsed - self._waited) * 1000)),
        )
