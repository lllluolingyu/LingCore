"""Session history storage — persist conversations per profile and resume them.

A ``SessionStore`` is a small SQLite database (stdlib ``sqlite3``, WAL mode)
that lives *in the profile directory* by default, so every profile keeps its
own separate history — exactly like the memory tool's ``memory.md``. The same
confinement rules apply (invariant 12): a relative ``sessions.path`` may not
escape the profile directory, an absolute one requires
``allow_absolute_path: true``, and a path inside the installed package tree
disables persistence gracefully rather than erroring.

Design notes:

- **Rows are lazy.** ``append`` creates the session row in the same
  transaction as the first message, so an opened-but-never-used session id
  leaves nothing behind (no empty rows from reconnects or instant exits).
- **Messages are stored verbatim** as ``Message.model_dump_json()`` plus a
  denormalized ``role`` column. ``ToolResult.ok`` is not part of ``Message``;
  the loop encodes failures as a ``"ERROR: "`` content prefix (agent.py), and
  display layers may use that same convention.
- **Loading is block-aware.** ``trim_dangling`` drops any assistant message
  whose ``tool_calls`` were never fully answered (a crashed turn) — anywhere
  in the list, not just the tail — because OpenAI rejects unanswered
  ``tool_calls`` and orphaned ``tool`` results alike. A trailing lone user
  message is kept: it is a valid prefix and real user input.
- **Runtime events are durable.** Compaction snapshots and dynamic skill-state
  transitions are anchored to the latest stored message. Resume restores the
  newest valid compaction snapshot, replays its message tail, and restores the
  latest compatible skill state. Rewind/Stop discard events on the removed
  branch. Event ids are monotonic cursors suitable for frontend replay.
- **Forks are explicit copies.** A fork atomically copies one valid transcript
  prefix and the runtime events anchored inside it into a fresh session. Event
  cursors are reminted (never shared between sessions), while provenance in
  ``sessions.meta`` records the immediate parent, root, and source boundary.
- **Exclusive ownership:** attached agents hold renewable SQLite leases. Each
  mutation checks its owner token and epoch in the same write transaction.
  Expired owners cannot write after takeover; Edit fences the old working set.
- **Still deliberately ephemeral:** per-session "allow always" shell patterns
  are not persisted (re-approval after resume is the conservative default).
"""

from __future__ import annotations

import json as json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any
from weakref import WeakValueDictionary

from lingcore._sessions.events import SessionEvents
from lingcore._sessions.forks import fork_session
from lingcore._sessions.models import (
    CompactionEventPayload,
    CompactionSnapshot,
    PersistedSkillState,
    SessionEvent,
    SessionForkMeta,
    SessionMeta,
    StoredMessage,
    _trim_dangling_records,
    is_session_id,
    new_session_id,
    trim_dangling,
)
from lingcore.context import compact_for_request
from lingcore.errors import ConfigError
from lingcore.events import Compacted
from lingcore.message import Message
from lingcore.session_leases import SessionLease

if TYPE_CHECKING:
    from lingcore.config import AgentProfile
    from lingcore.context import ConversationContext, SummarizingContext
    from lingcore.usage import UsageMeter


__all__ = [
    "CompactionEventPayload",
    "CompactionSnapshot",
    "PersistedSkillState",
    "SessionEvent",
    "SessionForkMeta",
    "SessionMeta",
    "StoredMessage",
    "is_session_id",
    "new_session_id",
    "trim_dangling",
    "SessionStore",
    "SessionContext",
    "attach_session",
    "open_store",
]

# The installed package root — a sessions.db inside it is refused (gracefully).
_PACKAGE_DIR = Path(__file__).parent.resolve()


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


class SessionStore(SessionEvents):
    """SQLite-backed session history with lease-fenced writes and replay.

    Each store owns a synchronized connection. Message storage, runtime events,
    and atomic forks live in separate implementation modules.
    """

    def fork_session(
        self,
        session_id: str,
        *,
        through_seq: int | None = None,
        title: str | None = None,
    ) -> SessionMeta:
        return fork_session(self, session_id, through_seq=through_seq, title=title)


class SessionContext:
    """A ``ConversationContext`` that mirrors every ``add`` into a SessionStore.

    Wraps a ``WindowContext``: rendering (and its window trimming) is untouched,
    while the store keeps the *full* history regardless of the window.
    """

    def __init__(
        self,
        inner: "ConversationContext",
        store: SessionStore,
        session_id: str,
        *,
        lease: SessionLease | None = None,
    ) -> None:
        self._inner = inner
        self.usage_window = getattr(inner, "usage_window", None)
        self._store = store
        self._session_id = session_id
        self.lease = lease if lease is not None else store.acquire_session(session_id)
        self._compaction_turn_index: int | None = None
        self._last_sequence: int | None = None
        self.pending_model_selection: dict[str, Any] | None = None
        self.last_user_sequence: int | None = None
        # A turn checkpoint can restore objects removed by mid-turn compaction.
        # Weak values keep their sequence identity without retaining old media.
        self._canonical: WeakValueDictionary[int, Message] = WeakValueDictionary()

    def add(self, message: Message) -> None:
        self._last_sequence = self._store.append(
            self._session_id,
            message,
            lease=self.lease,
            model_selection=self.pending_model_selection,
        )
        self.pending_model_selection = None
        self._canonical[self._last_sequence] = message
        if message.role == "user" and message.name != "media":
            self.last_user_sequence = self._last_sequence
        self._inner.add(message)

    def close(self) -> None:
        """Release ownership after the driver has stopped using this context."""
        self._store.release_session(self.lease)

    def replace(self, messages: list[Message]) -> None:
        # Working-set repair must not append/rewrite the durable transcript;
        # Agent.finalize_cancelled_turn truncates its persisted tail atomically.
        self._inner.replace(messages)

    def render(self, system_prompt: str) -> list[Message]:
        return self._inner.render(system_prompt)

    def recall_sessions(
        self,
        session_id: str | None,
        start_seq: int | None,
        offset: int,
        query: str | None = None,
    ) -> str:
        from lingcore._sessions.recall import recall_sessions

        return recall_sessions(
            self._store, self._session_id, session_id, start_seq, offset, query
        )

    def read_history(self, start_seq: int, offset: int) -> str:
        """Page visible text on this branch, without returning native replay or media bytes."""
        from lingcore.compaction import _render_transcript

        remaining = 6000
        parts = ["Earlier conversation records (quoted history):"]
        for seq in range(start_seq, min(start_seq + 8, 2**63 - 1)):
            record = self._store.visible_record(self._session_id, seq)
            if record is None:
                parts.append("End of transcript.")
                break
            msg, attachment_names = record
            body = _render_transcript([msg])
            if attachment_names:
                body += "\nAttachments: " + attachment_names
            part = body[offset : offset + remaining]
            parts.append(f"[seq {seq}] {part}")
            if offset + len(part) < len(body):
                parts.append(
                    f"Continue with start_seq={seq}, offset={offset + len(part)}."
                )
                break
            offset = 0
            remaining -= len(part)
            if remaining == 0:
                parts.append(f"Continue with start_seq={seq + 1}.")
                break
        else:
            parts.append(f"Continue with start_seq={start_seq + 8}.")
        return "\n".join(parts)

    def set_compaction_turn_index(self, turn_index: int) -> None:
        """Supply the agent's validated iteration count for the next snapshot."""
        self._compaction_turn_index = turn_index

    def set_pinned_note(self, note: str) -> None:
        """Forward live state (todo list) that must survive compaction/eviction."""
        setter = getattr(self._inner, "set_pinned_note", None)
        if callable(setter):
            setter(note)

    async def maybe_compact(self, system_prompt: str = "") -> Compacted | None:
        return await self.compact_for_request(system_prompt, [])

    async def compact_for_request(
        self,
        system_prompt: str,
        tools: list[dict[str, Any]],
        *,
        manual: SummarizingContext | None = None,
        usage_meter: UsageMeter | None = None,
    ) -> Compacted | None:
        # The transcript remains lossless, while the derived working-set
        # snapshot is anchored separately so resume can start from it and replay
        # only messages appended after the compaction watermark.
        turn_index = self._compaction_turn_index
        self._compaction_turn_index = None
        original = self._inner.messages
        from lingcore.context import SummarizingContext

        compactor = manual or self._inner
        if isinstance(compactor, SummarizingContext):
            if compactor.usage_window is not self.usage_window:
                raise ValueError("compactor belongs to another session")
            sequences = None
            if any(
                tool.get("function", {}).get("name") == "history_read" for tool in tools
            ):
                sequences = {id(msg): seq for seq, msg in self._canonical.items()}
            event = await compactor.compact_for_request(
                system_prompt, tools, sequences=sequences, manual=manual is not None
            )
        else:
            event = await compact_for_request(self._inner, system_prompt, tools)
        if event is None:
            return None
        try:
            messages = self._inner.messages
            # Scan backwards so even repeated appends of the same Message object
            # resolve to distinct, monotonically ordered transcript rows.
            wanted = iter(reversed(messages[1:]))
            target = next(wanted, None)
            refs = []
            for seq, message in reversed(sorted(self._canonical.items())):
                if message is target:
                    refs.append(seq)
                    target = next(wanted, None)
                    if target is None:
                        break
            self._store.save_compaction(
                self._session_id,
                messages=messages,
                retained_seqs=list(reversed(refs)) if target is None else None,
                summarized_messages=event.summarized_messages,
                before_tokens=event.before_tokens,
                after_tokens=event.after_tokens,
                manual_usage=usage_meter.summary_usage()
                if manual and usage_meter
                else (),
                turn_index=turn_index,
                lease=self.lease,
            )
        except BaseException:
            self._inner.replace(original)
            raise
        return event

    @property
    def messages(self) -> list[Message]:
        return self._inner.messages

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def last_sequence(self) -> int | None:
        """Exact durable sequence assigned to the most recent ``add``."""
        return self._last_sequence


def attach_session(
    inner: "ConversationContext", store: SessionStore, session_id: str | None
) -> tuple[SessionContext, str, int]:
    """Hydrate ``inner`` from the store and wrap it for recording.

    Returns ``(context, session_id, restored_turn_index)``. A fresh id (or an
    id with no stored row yet) yields an empty replay — the row appears with
    the first appended message. ``restored_turn_index`` is the number of
    stored assistant messages: the loop appends exactly one per iteration, so
    the count restores ``Agent._turn_index``.
    """
    sid = session_id or new_session_id()
    lease = store.acquire_session(sid)
    try:
        return _hydrate_session(inner, store, sid, lease)
    except BaseException:
        store.release_session(lease)
        raise


def _hydrate_session(
    inner: "ConversationContext", store: SessionStore, sid: str, lease: SessionLease
) -> tuple[SessionContext, str, int]:
    snapshot = store.latest_compaction(sid)
    after = snapshot.message_seq if snapshot is not None else -1
    tail = _trim_dangling_records(store.message_records(sid, after_seq=after))
    context = SessionContext(inner, store, sid, lease=lease)
    replayed: list[Message] = []
    turn_index = 0
    if snapshot is not None:
        replayed.extend(snapshot.messages)
        context._canonical.update(
            zip(snapshot.retained_seqs, snapshot.messages[1:], strict=True)
        )
        turn_index = snapshot.turn_index
    for record in tail:
        replayed.append(record.message)
        context._canonical[record.seq] = record.message
        turn_index += record.message.role == "assistant"
    inner.replace(replayed)
    store.heartbeat_session(lease)
    return context, sid, turn_index


def open_store(
    profile: "AgentProfile", *, state_dir: Path | None = None
) -> tuple[SessionStore | None, str | None]:
    """Open the profile's session store, applying the path policy.

    Returns ``(store, notice)``: a usable store with no notice, or ``None``
    with an optional one-line notice explaining why persistence is off
    (a profile directory inside the installed package, or one without a
    source directory).
    Misconfiguration — an escaping relative path, or an absolute path without
    ``allow_absolute_path`` — raises ``ConfigError`` instead.
    """
    cfg = profile.sessions
    if not cfg.enabled:
        return None, None

    raw = Path(cfg.path)
    if raw.is_absolute():
        if not cfg.allow_absolute_path:
            raise ConfigError(
                "sessions.path is absolute; set sessions.allow_absolute_path: true "
                "to permit this"
            )
        db_path = raw.resolve()
    else:
        source_dir = state_dir or getattr(profile, "_source_dir", None)
        if source_dir is None:
            return None, "session persistence disabled: profile has no source directory"
        resolved = (source_dir / raw).resolve()
        if not resolved.is_relative_to(source_dir.resolve()):
            raise ConfigError(f"sessions.path escapes profile directory: {cfg.path}")
        db_path = resolved

    if state_dir is not None and not db_path.is_relative_to(state_dir.resolve()):
        raise ConfigError("sessions.path escapes the explicit state directory")

    # Both relative and absolute paths resolve before this shared package
    # guard, so allow_absolute_path can never create a sessions.db inside
    # installed package code.
    try:
        db_path.relative_to(_PACKAGE_DIR)
        return None, (
            "session persistence disabled: the profile directory is inside "
            "the installed lingcore package — copy it elsewhere, or set "
            "an absolute sessions.path with allow_absolute_path: true"
        )
    except ValueError:
        pass

    try:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        # SQLite's default create mode may be world-readable. New profile
        # stores can hold private transcripts, attachments and original files.
        # Leave permissions on pre-existing operator-managed stores intact.
        try:
            fd = os.open(db_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            pass
        else:
            os.close(fd)
        return SessionStore(db_path, profile_name=profile.name), None
    except (OSError, sqlite3.DatabaseError) as e:
        raise ConfigError(f"cannot open session store at {db_path}: {e}") from None
