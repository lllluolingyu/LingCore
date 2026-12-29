"""Session database implementation."""

from __future__ import annotations

import builtins
import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Self

from lingcore._sessions.models import (
    _PREFIX_RE,
    SessionMeta,
    StoredMessage,
    _message_title,
    _row_to_meta,
    _stored_message,
    _trim_dangling_records,
    is_session_id,
)
from lingcore._sessions.runs import RUN_DDL, detach_locked
from lingcore._sessions.uploads import UPLOAD_DDL, collect_uploads
from lingcore.core_memory import MemorySnapshot
from lingcore.errors import SessionError
from lingcore.message import Message
from lingcore.paths import prepare_private_database
from lingcore.session_leases import LEASE_DDL, SessionLease, SessionLeases

_SCHEMA_VERSION = 6

_DDL = [
    LEASE_DDL,
    """
    CREATE TABLE IF NOT EXISTS sessions (
      id           TEXT PRIMARY KEY,
      title        TEXT NOT NULL DEFAULT '',
      profile_name TEXT NOT NULL DEFAULT '',
      created_at   TEXT NOT NULL,
      updated_at   TEXT NOT NULL,
      meta         TEXT NOT NULL DEFAULT '{}'
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS messages (
      session_id  TEXT    NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
      seq         INTEGER NOT NULL,
      role        TEXT    NOT NULL,
      created_at  TEXT    NOT NULL,
      payload     TEXT    NOT NULL,
      PRIMARY KEY (session_id, seq)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS session_events (
      event_seq    INTEGER PRIMARY KEY AUTOINCREMENT,
      session_id  TEXT    NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
      message_seq INTEGER NOT NULL,
      kind        TEXT    NOT NULL,
      created_at  TEXT    NOT NULL,
      payload     TEXT    NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS file_checkpoints (
      session_id TEXT NOT NULL,
      message_seq INTEGER NOT NULL,
      payload BLOB NOT NULL,
      PRIMARY KEY (session_id, message_seq),
      FOREIGN KEY (session_id, message_seq) REFERENCES messages(session_id, seq)
        ON DELETE CASCADE
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_sessions_updated ON sessions(updated_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_session_events_cursor "
    "ON session_events(session_id, event_seq)",
    "CREATE INDEX IF NOT EXISTS idx_session_events_anchor "
    "ON session_events(session_id, message_seq)",
]

_META_QUERY = """
SELECT s.id, s.title, s.profile_name, s.created_at, s.updated_at, s.meta,
       (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id) AS n
FROM sessions s
"""


class SessionDatabase:
    """Connection ownership, message CRUD, and lease-fenced transactions."""

    def __init__(self, db_path: Path, *, profile_name: str = "") -> None:
        self.db_path = db_path
        self._upload_roots: set[Path] = set()
        self._profile_name = profile_name
        self.cli_identity: dict[str, str] | None = None
        # Synchronous edits and imports hydrate from uncommitted messages.
        # Other threads must never see that view.
        self._lock = threading.RLock()
        self._staging: str | None = None
        self._closed = False
        prepare_private_database(db_path)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._leases = SessionLeases(self._conn, self._lock)
        try:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("PRAGMA busy_timeout=5000")
            version = self._conn.execute("PRAGMA user_version").fetchone()[0]
            if version > _SCHEMA_VERSION:
                raise SessionError(
                    f"session db {db_path} has schema version {version}, newer than "
                    f"this lingcore understands ({_SCHEMA_VERSION}); upgrade lingcore"
                )
            if version < _SCHEMA_VERSION:
                with self._conn:
                    self._conn.execute("BEGIN IMMEDIATE")
                    for stmt in _DDL + RUN_DDL + UPLOAD_DDL:
                        self._conn.execute(stmt)
                    self._conn.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
        except BaseException:
            self._conn.close()
            raise

    @contextmanager
    def _transaction_locked(self, session_id: str) -> Iterator[None]:
        """Staged history, acquisition and heartbeat share one commit."""
        if self._staging is not None:
            if self._staging != session_id:
                raise SessionError("cannot modify another session during handoff")
            yield
            return
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            yield

    @contextmanager
    def _stage_attachment(
        self, sid: str, lease: SessionLease | None = None
    ) -> Iterator[None]:
        """Commit history only with its new owner. Never await inside this block."""
        with self._lock:
            if self._staging is not None or self._leases.owned.get(sid) != lease:
                raise SessionError("edit requires the current session owner")
            try:
                with self._transaction_locked(sid):
                    self._staging = sid
                    yield
                    replacement = self._leases.owned.get(sid)
                    if replacement is None or replacement == lease:
                        raise SessionError(
                            "session handoff did not attach a replacement"
                        )
                    self._leases.check_locked(sid, replacement)
            except BaseException:
                # SQLite rolled back even the lease epoch. Restore the heartbeat
                # owner's matching in-memory token before releasing the lock.
                if lease is None:
                    self._leases.owned.pop(sid, None)
                else:
                    self._leases.owned[sid] = lease
                raise
            finally:
                self._staging = None

    @contextmanager
    def _edit(self, lease: SessionLease, seq: int) -> Iterator[Message]:
        with self._stage_attachment(lease.session_id, lease):
            yield self.rewind_to_user_message(lease.session_id, seq, lease=lease)

    @contextmanager
    def _write(
        self,
        session_id: str,
        lease: SessionLease | None = None,
        *,
        detach: bool = False,
    ) -> Iterator[None]:
        with self._lock:
            with self._transaction_locked(session_id):
                self._leases.check_locked(session_id, lease)
                yield
                if detach:
                    self._conn.execute(
                        "UPDATE session_leases SET owner_token=NULL, heartbeat=0 WHERE session_id=?",
                        (session_id,),
                    )
            if detach:
                self._leases.owned.pop(session_id, None)

    def acquire_session(self, session_id: str) -> SessionLease:
        """Acquire before hydration; release after the agent has stopped."""
        if not is_session_id(session_id):
            raise SessionError(f"invalid session id: {session_id!r}")
        with self._lock:
            with self._transaction_locked(session_id):
                lease = self._leases.acquire_locked(session_id)
            self._leases.owned[session_id] = lease
            self._leases.start_heartbeat()
        return lease

    def core_memory_snapshot(
        self,
        session_id: str,
        lease: SessionLease,
        content: MemorySnapshot,
        live: frozenset[str],
        limit: int,
    ) -> MemorySnapshot:
        """Keep the pinned prefix until one of its entries is removed."""
        with self._write(session_id, lease):
            row = self._conn.execute(
                "SELECT json_extract(meta,'$.core_memory') FROM sessions WHERE id=?",
                (session_id,),
            ).fetchone()
            if row and row[0]:
                try:
                    saved = MemorySnapshot.model_validate_json(row[0])
                except ValueError:
                    pass
                else:
                    if saved.valid_for(live, limit):
                        return saved
            if live and not content.identities:
                # Nothing fit, possibly not even the notice. Discard a stale
                # prefix without pinning this temporary rendering.
                if row and row[0]:
                    self._conn.execute(
                        "UPDATE sessions SET meta=json_remove(meta,'$.core_memory') WHERE id=?",
                        (session_id,),
                    )
                return content
            self._conn.execute(
                "UPDATE sessions SET meta=json_set(meta,'$.core_memory',json(?)) WHERE id=?",
                (content.model_dump_json(), session_id),
            )
        return content

    def heartbeat_session(self, lease: SessionLease) -> None:
        """Validate ownership, including expiry, and renew its heartbeat."""
        with self._write(lease.session_id, lease):
            pass

    def release_session(self, lease: SessionLease) -> None:
        with self._lock:
            try:
                if not self._closed:
                    with self._transaction_locked(lease.session_id):
                        self._leases.release_locked(lease)
            finally:
                # Even if SQLite cannot release it now, a closed owner must
                # stop renewing so the durable lease can expire normally.
                if self._leases.owned.get(lease.session_id) == lease:
                    del self._leases.owned[lease.session_id]

    def model_selection(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT json_extract(meta, '$.model_selection') FROM sessions WHERE id=?",
                (session_id,),
            ).fetchone()
        if not row or row[0] is None:
            return None
        try:
            data = json.loads(row[0])
        except (ValueError, TypeError):
            data = None
        if not isinstance(data, dict):
            raise SessionError("Invalid saved model selection")
        return data

    def set_model_selection(
        self, lease: SessionLease, selection: dict[str, Any]
    ) -> None:
        """Never create an empty session. The first append also carries the choice."""
        with self._write(lease.session_id, lease):
            self._conn.execute(
                "UPDATE sessions SET meta=json_set(meta,'$.model_selection',json(?)) WHERE id=?",
                (json.dumps(selection), lease.session_id),
            )

    def append(
        self,
        session_id: str,
        message: Message,
        *,
        lease: SessionLease | None = None,
        model_selection: dict[str, Any] | None = None,
    ) -> int:
        """Append one message and return its exact committed sequence."""
        if not is_session_id(session_id):
            raise SessionError(f"invalid session id: {session_id!r}")
        now = self._now()
        with self._write(session_id, lease):
            self._conn.execute(
                "INSERT OR IGNORE INTO sessions (id, title, profile_name, created_at, updated_at, meta)"
                " VALUES (?, '', ?, ?, ?, ?)",
                (
                    session_id,
                    self._profile_name,
                    now,
                    now,
                    json.dumps({"cli": self.cli_identity})
                    if self.cli_identity
                    else "{}",
                ),
            )
            if model_selection is not None:
                # Pin new sessions in their first message transaction.
                self._conn.execute(
                    "UPDATE sessions SET meta=json_insert(meta,'$.model_selection',json(?))"
                    " WHERE id=?",
                    (json.dumps(model_selection), session_id),
                )
            (seq,) = self._conn.execute(
                "SELECT COALESCE(MAX(seq), -1) + 1 FROM messages WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            self._conn.execute(
                "INSERT INTO messages (session_id, seq, role, created_at, payload)"
                " VALUES (?, ?, ?, ?, ?)",
                (session_id, seq, message.role, now, message.model_dump_json()),
            )
            self._conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id)
            )
            if self.cli_identity and message.role == "user" and message.name is None:
                self._conn.execute(
                    "UPDATE sessions SET meta=json_set(meta,'$.cli',json(?)) "
                    "WHERE id=? AND json_type(meta,'$.cli') IS NULL",
                    (json.dumps(self.cli_identity), session_id),
                )
            if message.role == "user":
                if message.attachments:
                    self._conn.execute(
                        "UPDATE upload_refs SET seq=? WHERE session_id=? AND seq=-1",
                        (seq, session_id),
                    )
                title = _message_title(message)
                if title:
                    self._conn.execute(
                        "UPDATE sessions SET title = ? WHERE id = ? AND title = ''",
                        (title, session_id),
                    )
        return int(seq)

    def rename(
        self, session_id: str, title: str, *, lease: SessionLease | None = None
    ) -> SessionMeta:
        title = " ".join(title.split())[:200]
        with self._write(session_id, lease):
            cur = self._conn.execute(
                "UPDATE sessions SET title = ? WHERE id = ?", (title, session_id)
            )
            if cur.rowcount == 0:
                raise SessionError(f"no session with id {session_id!r}")
        meta = self.get(session_id)
        assert meta is not None
        return meta

    def delete(
        self,
        session_id: str,
        *,
        lease: SessionLease | None = None,
        workspace: Path | None = None,
    ) -> bool:
        """Delete a session and (via cascade) its messages."""
        with self._write(session_id, lease, detach=True):
            cur = self._conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            roots = [workspace] if workspace is not None else list(self._upload_roots)
        if cur.rowcount:
            for root in roots:
                collect_uploads(self, root)
        return cur.rowcount > 0

    def cleanup_uploads(self, workspace: Path) -> None:
        collect_uploads(self, workspace)

    def check_readable(self) -> bool:
        """Check the live connection without interpreting any stored messages."""
        with self._lock:
            if self._closed or not self.db_path.is_file():
                return False
            try:
                self._conn.execute("SELECT 1 FROM sessions LIMIT 1").fetchone()
                self._conn.execute("SELECT 1 FROM messages LIMIT 1").fetchone()
            except sqlite3.Error:
                return False
            return True

    def get(self, session_id: str) -> SessionMeta | None:
        with self._lock:
            row = self._conn.execute(
                _META_QUERY + "WHERE s.id = ?", (session_id,)
            ).fetchone()
        return _row_to_meta(row) if row else None

    def latest(self) -> SessionMeta | None:
        sessions = self.list(limit=1)
        return sessions[0] if sessions else None

    def list(
        self, *, limit: int = 200, include_delegated: bool = False
    ) -> list[SessionMeta]:
        """All sessions, most recently active first."""
        with self._lock:
            rows = self._conn.execute(
                _META_QUERY
                + (
                    ""
                    if include_delegated
                    else "WHERE json_extract(s.meta, '$.delegation') IS NULL "
                )
                + "ORDER BY s.updated_at DESC, s.id LIMIT ?",
                (limit,),
            ).fetchall()
        return [_row_to_meta(r) for r in rows]

    def resolve_prefix(self, prefix: str) -> SessionMeta:
        """Resolve a unique id prefix (like a short git hash) to its session."""
        if not _PREFIX_RE.fullmatch(prefix):
            raise SessionError(f"invalid session id prefix: {prefix!r}")
        with self._lock:
            rows = self._conn.execute(
                _META_QUERY + "WHERE s.id LIKE ? || '%' LIMIT 6", (prefix,)
            ).fetchall()
        if not rows:
            raise SessionError(f"no session matching {prefix!r}")
        if len(rows) > 1:
            listing = "\n".join(f"  {r[0][:8]}  {r[1] or '(untitled)'}" for r in rows)
            raise SessionError(f"session id prefix {prefix!r} is ambiguous:\n{listing}")
        return _row_to_meta(rows[0])

    def visible_record(self, session_id: str, seq: int) -> tuple[Message, str] | None:
        """Project one recall record without materializing attachment or reasoning payloads."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT json_object(
                    'role', role,
                    'name', json_extract(payload, '$.name'),
                    'content', coalesce(json_extract(payload, '$.content'), ''),
                    'tool_calls', json(coalesce(json_extract(payload, '$.tool_calls'), '[]'))
                ), (
                    SELECT group_concat(coalesce(json_extract(value, '$.name'),
                                                 json_extract(value, '$.media_type')), ', ')
                    FROM json_each(messages.payload, '$.attachments')
                )
                FROM messages WHERE session_id = ? AND seq = ?
            """,
                (session_id, seq),
            ).fetchone()
        if row is None:
            return None
        return _stored_message(session_id, seq, row[0]), row[1] or ""

    def message_records(
        self,
        session_id: str,
        *,
        after_seq: int = -1,
        through_seq: int | None = None,
    ) -> builtins.list[StoredMessage]:
        """Stored messages in a stable inclusive/exclusive sequence window."""
        with self._lock:
            return self._message_records_locked(
                session_id, after_seq=after_seq, through_seq=through_seq
            )

    def _message_records_locked(
        self,
        session_id: str,
        *,
        after_seq: int = -1,
        through_seq: int | None = None,
    ) -> builtins.list[StoredMessage]:
        """Stored messages in a stable inclusive/exclusive sequence window."""
        if after_seq < -1:
            raise SessionError("message replay cursor must be -1 or greater")
        if through_seq is not None and through_seq < 0:
            raise SessionError("message replay boundary must be non-negative")
        sql = "SELECT seq, payload FROM messages WHERE session_id = ? AND seq > ?"
        params: list[Any] = [session_id, after_seq]
        if through_seq is not None:
            sql += " AND seq <= ?"
            params.append(through_seq)
        sql += " ORDER BY seq"
        rows = self._conn.execute(sql, params).fetchall()
        out: list[StoredMessage] = []
        for seq, payload in rows:
            message = _stored_message(session_id, seq, payload)
            out.append(StoredMessage(seq=seq, message=message))
        return out

    def _canonical_record_suffix_locked(
        self, session_id: str, *, through_seq: int, count: int
    ) -> builtins.list[StoredMessage]:
        """Read only enough canonical rows to validate a working-set suffix.

        Rows are fetched newest-first in bounded batches. Once the validated
        history contains ``count`` messages, prepending still-earlier blocks
        cannot change that suffix, so large pre-compaction transcripts are not
        materialized during resume.
        """
        if count <= 0 or through_seq < 0:
            return []
        upper_seq = through_seq
        expected_seq = through_seq
        records: list[StoredMessage] = []
        batch_size = max(32, min(count * 2, 256))
        while True:
            rows = self._conn.execute(
                "SELECT seq, payload FROM messages "
                "WHERE session_id = ? AND seq <= ? "
                "ORDER BY seq DESC LIMIT ?",
                (session_id, upper_seq, batch_size),
            ).fetchall()
            if not rows:
                return []
            parsed_desc: list[StoredMessage] = []
            for seq, payload in rows:
                seq = int(seq)
                if seq != expected_seq:
                    return []  # a damaged sequence is not a canonical suffix
                expected_seq -= 1
                parsed_desc.append(
                    StoredMessage(
                        seq=seq,
                        message=_stored_message(session_id, seq, payload),
                    )
                )
            records = list(reversed(parsed_desc)) + records
            validated = _trim_dangling_records(records)
            if len(validated) >= count:
                return validated[-count:]
            upper_seq = int(rows[-1][0]) - 1

    def messages(self, session_id: str) -> builtins.list[Message]:
        """Stored messages in order; empty list when the session has no row."""
        return [record.message for record in self.message_records(session_id)]

    def next_sequence(self, session_id: str) -> int:
        """Sequence the next append will receive (0 for a fresh session)."""
        with self._lock:
            return self._next_sequence_locked(session_id)

    def _next_sequence_locked(self, session_id: str) -> int:
        """Sequence the next append will receive (0 for a fresh session)."""
        row = self._conn.execute(
            "SELECT COALESCE(MAX(seq), -1) + 1 FROM messages WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        return int(row[0])

    def truncate_after(
        self, session_id: str, seq: int, *, lease: SessionLease | None = None
    ) -> int:
        """Delete messages after ``seq`` and return the number removed.

        This is the stop/cancel cleanup primitive: the current user message is
        kept while any partially committed assistant/tool tail is discarded.
        """
        with self._write(session_id, lease):
            detach_locked(self._conn, session_id, seq, "stopped")
            cur = self._conn.execute(
                "DELETE FROM messages WHERE session_id = ? AND seq > ?",
                (session_id, seq),
            )
            event_cur = self._conn.execute(
                "DELETE FROM session_events WHERE session_id = ? AND message_seq >= ?",
                (session_id, seq),
            )
            if cur.rowcount or event_cur.rowcount:
                self._conn.execute(
                    "UPDATE sessions SET updated_at = ? WHERE id = ?",
                    (self._now(), session_id),
                )
            return cur.rowcount

    def rewind_to_user_message(
        self, session_id: str, seq: int, *, lease: SessionLease | None = None
    ) -> Message:
        """Delete ``seq`` and the later tail, returning the edited user message.

        Only an ordinary user message is a valid branch point. Synthetic user
        messages (tool-media hoists and compaction summaries) cannot be edited.
        The returned attachments let a frontend preserve them on regeneration.
        Success releases the lease: the old working set is invalid and the
        frontend must attach a new agent before regenerating the edited turn.
        """
        if seq < 0:
            raise SessionError("message sequence must be non-negative")
        with self._write(session_id, lease, detach=True):
            row = self._conn.execute(
                "SELECT payload FROM messages WHERE session_id = ? AND seq = ?",
                (session_id, seq),
            ).fetchone()
            if row is None:
                raise SessionError(f"no message {seq} in session {session_id!r}")
            try:
                target = Message.model_validate_json(row[0])
            except Exception as exc:
                raise SessionError(
                    f"cannot edit corrupt message row {session_id[:8]}/{seq}: {exc}"
                ) from None
            if target.role != "user" or target.name is not None:
                raise SessionError("only an ordinary user message can be edited")

            meta = self._conn.execute(
                "SELECT title FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
            current_title = str(meta[0]) if meta is not None else ""
            earlier_user = self._conn.execute(
                "SELECT 1 FROM messages "
                "WHERE session_id = ? AND seq < ? AND role = 'user' LIMIT 1",
                (session_id, seq),
            ).fetchone()
            self._conn.execute(
                "DELETE FROM messages WHERE session_id = ? AND seq >= ?",
                (session_id, seq),
            )
            self._conn.execute(
                "DELETE FROM session_events WHERE session_id = ? AND message_seq >= ?",
                (session_id, seq),
            )
            detach_locked(self._conn, session_id, seq - 1, "edited")
            # If this was the auto-titled first prompt, clear it so appending the
            # edited prompt derives a fresh title. Preserve explicit renames.
            title = current_title
            if earlier_user is None and current_title == _message_title(target):
                title = ""
            self._conn.execute(
                "UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?",
                (title, self._now(), session_id),
            )
        return target

    def close(self) -> None:
        self._leases.stop.set()
        if self._leases.thread is not None:
            self._leases.thread.join()
        with self._lock:
            if self._closed:
                return
            try:
                with self._conn:
                    self._conn.execute("BEGIN IMMEDIATE")
                    for lease in self._leases.owned.values():
                        self._leases.release_locked(lease)
            finally:
                self._closed = True
                self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @staticmethod
    def _now() -> str:
        # The public module owns the clock so callers can inject deterministic
        # timestamps without depending on storage internals.
        from lingcore.sessions import _utcnow

        return _utcnow()
