"""Lease-fenced, bounded file snapshots outside the replayable event stream."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from lingcore.changes import Checkpoint
from lingcore.errors import SessionError
from lingcore.session_leases import SessionLease

if TYPE_CHECKING:
    from lingcore.sessions import SessionStore

_KEEP_TURNS = 100
_KEEP_BYTES = 128 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class Prompt:
    seq: int
    text: str
    saved: bool


class Checkpoints:
    def __init__(self, store: SessionStore, lease: SessionLease) -> None:
        self.store = store
        self.lease = lease
        self.sid = lease.session_id

    def save(self, seq: int, state: Checkpoint) -> None:
        payload = state.model_dump_json().encode()
        db = self.store._conn
        with self.store._write(self.sid, self.lease):
            db.execute(
                "INSERT INTO file_checkpoints VALUES (?, ?, ?)",
                (self.sid, seq, payload),
            )
            rows = db.execute(
                "SELECT message_seq,length(payload) FROM file_checkpoints "
                "WHERE session_id=? ORDER BY message_seq DESC",
                (self.sid,),
            )
            remaining = _KEEP_BYTES
            for index, (anchor, size) in enumerate(rows):
                remaining -= size
                if index >= _KEEP_TURNS or remaining < 0:
                    db.execute(
                        "DELETE FROM file_checkpoints WHERE session_id=? AND message_seq<=?",
                        (self.sid, anchor),
                    )
                    break

    def prompts(self) -> list[Prompt]:
        # Don't hydrate base64 media or hidden reasoning to build a menu.
        with self.store._lock:
            rows = self.store._conn.execute(
                """
                SELECT m.seq,substr(coalesce(json_extract(m.payload, '$.input_text'),
                         json_extract(m.payload, '$.content'),''),1,180), c.message_seq
                FROM messages m LEFT JOIN file_checkpoints c
                  ON m.session_id=c.session_id AND m.seq=c.message_seq
                WHERE m.session_id=? AND m.role='user'
                  AND json_extract(m.payload,'$.name') IS NULL
                ORDER BY m.seq DESC LIMIT ?
                """,
                (self.sid, _KEEP_TURNS),
            ).fetchall()
        return [
            Prompt(seq, " ".join(label.split()) or "(attachment)", saved is not None)
            for seq, label, saved in rows
        ]

    def draft(self, seq: int) -> str:
        """Only offer the original typed text, never expanded or injected context."""
        with self.store._lock:
            row = self.store._conn.execute(
                """
                SELECT json_extract(payload, '$.input_text')
                FROM messages WHERE session_id=? AND seq=? AND role='user'
                AND json_extract(payload, '$.name') IS NULL
                """,
                (self.sid, seq),
            ).fetchone()
        if not row:
            raise SessionError("The selected prompt is no longer available.")
        return row[0] if isinstance(row[0], str) else ""

    def load(self, seq: int) -> list[Checkpoint]:
        """Require uninterrupted coverage, including monitor turns after the target."""
        self.store.heartbeat_session(self.lease)
        with self.store._lock:
            rows = self.store._conn.execute(
                """
                SELECT m.seq, CASE WHEN length(c.payload)<=? THEN c.payload END
                FROM messages m LEFT JOIN file_checkpoints c
                  ON m.session_id=c.session_id AND m.seq=c.message_seq
                WHERE m.session_id=? AND m.role='user'
                  AND coalesce(json_extract(m.payload,'$.name'),'') != 'media'
                  AND m.seq>=? ORDER BY m.seq LIMIT ?
                """,
                (_KEEP_BYTES, self.sid, seq, _KEEP_TURNS + 1),
            )
            result: list[Checkpoint] = []
            remaining = _KEEP_BYTES
            for anchor, payload in rows:
                if (
                    not result
                    and anchor != seq
                    or not isinstance(payload, bytes)
                    or len(payload) > remaining
                    or len(result) >= _KEEP_TURNS
                ):
                    raise SessionError(
                        "File history is incomplete or expired. Choose conversation only."
                    )
                remaining -= len(payload)
                try:
                    result.append(Checkpoint.model_validate_json(payload, strict=True))
                except ValueError:
                    raise SessionError(
                        "Unreadable file checkpoint. Choose conversation only."
                    ) from None
        if not result:
            raise SessionError("No file checkpoint at that prompt.")
        return result

    def mark_restored(self, seq: int, workspace: str) -> None:
        """Code-only rewind keeps the chat but has no remaining edits in this range."""
        with self.store._write(self.sid, self.lease):
            self.store._conn.execute(
                "UPDATE file_checkpoints SET payload=? WHERE session_id=? AND message_seq>=?",
                (
                    Checkpoint(workspace=workspace).model_dump_json().encode(),
                    self.sid,
                    seq,
                ),
            )
