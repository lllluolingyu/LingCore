"""Provenance for workspace copies. Never infer ownership from transcript text.

Only the upload writer can register a new file. References live in the same
database as the messages and follow forks, rewinds and cascaded deletions.
An unreferenced row is the retry queue. Cleanup only runs in an explicitly
supplied workspace, never at an absolute path taken from the database.
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from lingcore._async_io import finish_io
from lingcore.errors import SessionError
from lingcore.paths import ConfinedDirectory, PathEscapeError, confined_directory

if TYPE_CHECKING:
    from lingcore._sessions.database import SessionDatabase
    from lingcore.message import Attachment
    from lingcore.session_leases import SessionLease

UPLOAD_DDL = [
    """CREATE TABLE IF NOT EXISTS managed_uploads (
        id INTEGER PRIMARY KEY, store_id TEXT NOT NULL, folder TEXT NOT NULL,
        name TEXT NOT NULL, identity TEXT NOT NULL, digest TEXT NOT NULL,
        UNIQUE(store_id,folder,name,identity))""",
    """CREATE TABLE IF NOT EXISTS upload_refs (
        session_id TEXT NOT NULL, seq INTEGER NOT NULL, upload INTEGER NOT NULL
        REFERENCES managed_uploads(id) ON DELETE CASCADE,
        PRIMARY KEY(session_id,seq,upload))""",
    "CREATE INDEX IF NOT EXISTS upload_reverse ON upload_refs(upload)",
    """CREATE TRIGGER IF NOT EXISTS release_uploads AFTER DELETE ON messages BEGIN
        DELETE FROM upload_refs WHERE session_id=OLD.session_id AND seq=OLD.seq;
    END""",
    """CREATE TRIGGER IF NOT EXISTS release_pending AFTER UPDATE OF owner_token ON session_leases
       WHEN NEW.owner_token IS NOT OLD.owner_token BEGIN
        DELETE FROM upload_refs WHERE session_id=NEW.session_id AND seq=-1;
    END""",
]


def _file_id(info: os.stat_result) -> str:
    return f"{info.st_dev}:{info.st_ino}"


def _identity(info: os.stat_result) -> str:
    return f"{_file_id(info)}:{info.st_ctime_ns}:{info.st_mtime_ns}:{info.st_size}"


def copy_references(
    db: sqlite3.Connection, parent: str, child: str, through: int
) -> None:
    db.execute(
        "INSERT INTO upload_refs SELECT ?,seq,upload FROM upload_refs"
        " WHERE session_id=? AND seq BETWEEN 0 AND ?",
        (child, parent, through),
    )


class UploadBatch:
    """Held inside one lease-fenced write, including selection and creation."""

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace
        self.db: sqlite3.Connection | None = None
        self.store_id = ""
        self.sid = ""
        self.local: list[tuple[str, str, str, str]] = []

    def save(
        self,
        store: SessionDatabase | None,
        lease: SessionLease | None,
        attachments: list[Attachment],
    ) -> tuple[list[Attachment], list[str]]:
        from lingcore.ingest import ingest_attachments

        if store is None or lease is None or str(store.db_path) == ":memory:":
            return ingest_attachments(attachments, self.workspace, batch=self)
        try:
            with store._write(lease.session_id, lease):
                self.db = store._conn
                self.store_id = _file_id(store.db_path.stat())
                self.sid = lease.session_id
                store._upload_roots.add(self.workspace.resolve())
                self.db.execute(
                    "DELETE FROM upload_refs WHERE session_id=? AND seq=-1", (self.sid,)
                )
                result = ingest_attachments(attachments, self.workspace, batch=self)
        except BaseException:
            # The SQL rollback removed the ownership rows as well. Leave
            # discard() only this batch's in-memory creation receipts.
            self.db = None
            raise
        self.local.clear()
        return result

    def discard(
        self, store: SessionDatabase | None, lease: SessionLease | None
    ) -> None:
        """Release only this lease's uncommitted reservations on Stop or failed append."""
        if self.db is not None:
            if store is not None and lease is not None:
                try:
                    with store._write(self.sid, lease):
                        self.db.execute(
                            "DELETE FROM upload_refs WHERE session_id=? AND seq=-1",
                            (self.sid,),
                        )
                except (sqlite3.Error, SessionError):
                    # A replacement lease releases abandoned reservations.
                    return
                collect_uploads(store, self.workspace)
            return
        # With no durable history only this in-flight batch can own a file.
        for folder, name, identity, digest in self.local:
            try:
                with confined_directory(self.workspace, "attachments") as directory:
                    if _file_id(directory.identity()) == folder:
                        _remove_copy(directory, name, identity, digest)
            except (OSError, PathEscapeError):
                continue

    def reuse(self, directory: ConfinedDirectory, name: str, data: bytes) -> bool:
        if self.db is None:
            return False
        try:
            payload, info = directory.read_regular_with_stat(name, max_bytes=len(data))
        except (OSError, PathEscapeError):
            return False
        if payload != data or info.st_nlink != 1:
            return False
        return self._reserve(directory, name, data, info, created=False)

    def created(
        self, directory: ConfinedDirectory, name: str, data: bytes, info: os.stat_result
    ) -> None:
        self._reserve(directory, name, data, info, created=True)

    def _reserve(
        self,
        directory: ConfinedDirectory,
        name: str,
        data: bytes,
        info: os.stat_result,
        *,
        created: bool,
    ) -> bool:
        values = (
            self.store_id,
            _file_id(directory.identity()),
            name,
            _identity(info),
            hashlib.sha256(data).hexdigest(),
        )
        if created:
            # Record before the first INSERT. Disk-full / constraint failures
            # can occur after writing the file but before committing its row.
            self.local.append(values[1:])
        if self.db is None:
            return created
        if created:
            self.db.execute(
                "INSERT INTO managed_uploads(store_id,folder,name,identity,digest) VALUES(?,?,?,?,?)",
                values,
            )
        row = self.db.execute(
            "SELECT id FROM managed_uploads WHERE store_id=? AND folder=? AND name=? AND identity=? AND digest=?",
            values,
        ).fetchone()
        if row is None:
            return False
        # The user message is appended after optional media conversion. A
        # reservation prevents a concurrent delete from removing a reused file.
        self.db.execute(
            "INSERT OR IGNORE INTO upload_refs VALUES(?,-1,?)", (self.sid, row[0])
        )
        return True


@asynccontextmanager
async def stage_uploads(
    store: SessionDatabase | None,
    lease: SessionLease | None,
    attachments: list[Attachment],
    workspace: Path,
) -> AsyncIterator[tuple[list[Attachment], list[str]]]:
    """Join ingest on Stop and retain copies only after the user message commits."""
    if not attachments:
        yield attachments, []
        return
    batch = UploadBatch(workspace)
    try:
        yield await finish_io(batch.save, store, lease, attachments)
    except BaseException:
        await finish_io(batch.discard, store, lease)
        raise


def _remove_copy(
    directory: ConfinedDirectory, name: str, identity: str, digest: str
) -> None:
    info = directory.entry_stat(name)
    if info is not None and info.st_nlink == 1 and _identity(info) == identity:
        payload, opened = directory.read_regular_with_stat(name, max_bytes=info.st_size)
        if (
            _identity(opened) == identity
            and hashlib.sha256(payload).hexdigest() == digest
        ):
            directory.unlink_if_unchanged(name, opened)


def collect_uploads(store: SessionDatabase, workspace: Path) -> None:
    """Retry after commit. Ambiguous identities are permanently relinquished."""
    try:
        with store._lock:
            if store._closed or store._staging is not None:
                return
            if not store._conn.execute(
                "SELECT 1 FROM managed_uploads LIMIT 1"
            ).fetchone():
                return
            with confined_directory(workspace, "attachments") as directory, store._conn:
                store._conn.execute("BEGIN IMMEDIATE")
                rows = store._conn.execute(
                    "SELECT id,name,identity,digest FROM managed_uploads m"
                    " WHERE store_id=? AND folder=? AND NOT EXISTS"
                    " (SELECT 1 FROM upload_refs r WHERE r.upload=m.id)",
                    (_file_id(store.db_path.stat()), _file_id(directory.identity())),
                ).fetchall()
                for uid, name, identity, digest in rows:
                    try:
                        _remove_copy(directory, name, identity, digest)
                    except (OSError, PathEscapeError):
                        # Retry transient I/O failures later. Never broaden the root.
                        continue
                    store._conn.execute(
                        "DELETE FROM managed_uploads WHERE id=?", (uid,)
                    )
    except (OSError, PathEscapeError, sqlite3.Error):
        # The transcript deletion is already committed. Retain the cleanup queue.
        return
