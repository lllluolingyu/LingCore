"""Small session counters, independent of the current context window."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from lingcore.usage import TokenUsage

if TYPE_CHECKING:
    from lingcore.events import Compacted
    from lingcore.sessions import SessionStore


@dataclass(frozen=True, slots=True)
class Compactions:
    count: int = 0
    at: datetime | None = None
    before: int | None = None
    after: int | None = None

    def add(self, event: Compacted) -> Compactions:
        return Compactions(
            self.count + 1,
            datetime.now(timezone.utc),
            event.before_tokens,
            event.after_tokens,
        )

    def seconds_ago(self) -> int | None:
        if self.at is None:
            return None
        return max(0, int((datetime.now(timezone.utc) - self.at).total_seconds()))


@dataclass(slots=True)
class SessionMetrics:
    input_tokens: int = 0
    cached_tokens: int = 0
    last_input: TokenUsage | None = None
    compactions: Compactions = Compactions()

    def record(self, reports: tuple[TokenUsage, ...]) -> None:
        # Match the usage bar: sum this agent's reported inputs across all
        # purposes. Only a main request can replace the last chat input.
        for usage in reports:
            if usage.input_tokens > 0:
                self.input_tokens += usage.input_tokens
                self.cached_tokens += min(usage.cached_input_tokens, usage.input_tokens)
                if usage.purpose == "main":
                    self.last_input = usage

    @classmethod
    def restore(cls, store: SessionStore, sid: str) -> SessionMetrics:
        """Read only branch-local stats and compact metadata, once on resume."""
        from lingcore.sessions import CompactionEventPayload

        metrics = cls()
        for stats in store.turn_stats(sid).values():
            metrics.record(stats.usage)
        for event in store.events(sid, kind="compaction"):
            try:
                summary = CompactionEventPayload.model_validate(event.payload)
            except ValueError:
                continue
            metrics.record(event.manual_usage)
            metrics.compactions = Compactions(
                metrics.compactions.count + 1,
                event.created_at if event.created_at.tzinfo else None,
                summary.before_tokens,
                summary.after_tokens,
            )
        return metrics
