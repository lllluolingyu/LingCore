"""Interactive session controls shared by all profiles and frontends."""

from __future__ import annotations

from dataclasses import dataclass

from lingcore.background import BackgroundInput
from lingcore.message import UserInput

SESSION_COMMANDS = {
    "/status": "Show the model, context usage and prompt cache hit rate",
    "/compact": "Summarize older messages and keep the latest exchange",
}


@dataclass(frozen=True, slots=True)
class SessionStatus:
    """A single display-safe snapshot shared by interactive and text clients."""

    model: str
    profile: str
    runtime: str
    session: str | None
    tokens: int
    max_tokens: int
    messages: int
    max_messages: int
    tools: int
    compact_tokens: int | None
    compact_messages: int | None
    input_tokens: int | None
    cached_tokens: int | None
    context_measured: bool | None = None
    session_input_tokens: int | None = None
    session_cached_tokens: int | None = None
    compaction_count: int | None = None
    last_compact_seconds_ago: int | None = None
    last_compact_before_tokens: int | None = None
    last_compact_after_tokens: int | None = None

    @property
    def remaining(self) -> int:
        return max(self.max_tokens - self.tokens, 0)

    @property
    def fraction(self) -> float:
        return self.tokens / max(self.max_tokens, 1)

    @property
    def source(self) -> str:
        measured = self.context_measured
        if measured is None:  # Older Home snapshots only reported anchored usage.
            measured = bool(self.input_tokens)
        return "reported usage + new messages" if measured else "local estimate"

    @property
    def compact_fraction(self) -> float | None:
        if self.compact_tokens is None:
            return None
        return self.compact_tokens / max(self.max_tokens, 1)

    @property
    def headroom(self) -> str:
        if self.compact_tokens is None or self.compact_messages is None:
            return ""
        tokens = self.compact_tokens - self.tokens
        messages = self.compact_messages - self.messages
        if min(tokens, messages) <= 0:
            return "Auto-compact threshold reached"
        return f"{tokens:,} tokens or {messages:,} messages until auto-compact"

    @property
    def cache_rates(self) -> list[tuple[str, str, str]]:
        rows = []
        for name, cached, total in (
            ("Last input", self.cached_tokens, self.input_tokens),
            ("Session average", self.session_cached_tokens, self.session_input_tokens),
        ):
            if total and cached is not None:
                rows.append((name, f"{cached / total:.1%}", f"{cached:,} / {total:,}"))
        return rows

    @property
    def last_compaction(self) -> str:
        parts = []
        seconds = self.last_compact_seconds_ago
        if seconds is not None:
            if seconds < 60:
                parts.append("just now")
            elif seconds < 3600:
                parts.append(f"{seconds // 60} min ago")
            elif seconds < 86400:
                parts.append(f"{seconds // 3600} h ago")
            else:
                parts.append(f"{seconds // 86400} d ago")
        before, after = self.last_compact_before_tokens, self.last_compact_after_tokens
        if before is not None and after is not None:
            parts.append(f"{before:,} → {after:,} tokens")
        return " · ".join(parts)

    def text(self) -> str:
        lines = [
            " · ".join(filter(None, [self.profile, self.model, self.runtime])),
            f"- Context ~{self.tokens:,} / {self.max_tokens:,} tokens ({self.fraction:.1%}) · {self.remaining:,} left",
            f"- {self.messages:,} / {self.max_messages:,} messages · {self.tools} tools · {self.source}",
        ]
        if self.compact_tokens is not None and self.compact_messages is not None:
            lines.append(
                f"- Auto-compact at {self.compact_tokens:,} tokens or {self.compact_messages:,} messages · {self.headroom}"
            )
        else:
            lines.append("- Automatic compaction off · /compact available")
        if rates := self.cache_rates:
            for label, rate, counts in rates:
                lines.append(
                    f"- Cache hit rate · {label} {rate} ({counts} input tokens)"
                )
        else:
            lines.append("- Cache hit rate unavailable until the next measured request")
        if self.compaction_count is not None:
            lines.append(f"- Compactions {self.compaction_count:,}")
            if self.last_compaction:
                lines.append(f"- Last compact · {self.last_compaction}")
        if self.session:
            lines.append(f"- Session {self.session}")
        return "\n".join(lines)


def session_command(incoming: str | UserInput) -> str | None:
    """Only directly submitted commands are controls. A leading space escapes /."""
    if isinstance(incoming, UserInput):
        if (
            isinstance(incoming, BackgroundInput)
            or incoming.display_text is not None
            or incoming.read_only
            or incoming.command_tools is not None
        ):
            return None
        incoming = incoming.text
    if not incoming.startswith("/"):
        return None
    # Telegram also delivers /command@botname in private chats.
    name = incoming.split(None, 1)[0].split("@", 1)[0].lower()
    return name if name in SESSION_COMMANDS else None
