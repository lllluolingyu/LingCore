"""Principal-local tasks, schedule checkpoints and notification outbox."""

from __future__ import annotations

import hashlib
import sqlite3
import stat
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

from lingcore.errors import ConfigError, ToolError
from lingcore.paths import PathEscapeError, profile_file_directory
from lingcore.tools import ToolContext

if TYPE_CHECKING:
    from lingcore.config import AgentProfile

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks(id INTEGER PRIMARY KEY, title TEXT NOT NULL, due TEXT, done INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS calendar_feeds(name TEXT PRIMARY KEY, source TEXT NOT NULL, fetched REAL NOT NULL, payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS checkpoint(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS schedules(id TEXT PRIMARY KEY, kind TEXT NOT NULL, definition TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS outbox(key TEXT PRIMARY KEY, route TEXT NOT NULL, kind TEXT NOT NULL, body TEXT NOT NULL, created REAL NOT NULL, delivered REAL);
CREATE INDEX IF NOT EXISTS pending_notifications ON outbox(route, created, key) WHERE delivered IS NULL;
CREATE INDEX IF NOT EXISTS local_notifications ON outbox(created DESC, key) WHERE route='local' AND delivered IS NOT NULL;
CREATE INDEX IF NOT EXISTS delivered_notifications ON outbox(delivered) WHERE delivered IS NOT NULL;
"""


# Tables sharing the daily state transaction.
_TASK_TABLES = """
CREATE TABLE IF NOT EXISTS task_meta(
    task_id INTEGER PRIMARY KEY REFERENCES tasks(id), revision INTEGER NOT NULL,
    priority TEXT NOT NULL, cancelled INTEGER NOT NULL, calendar TEXT,
    remind_at REAL, repeat_days INTEGER, repeat_mode TEXT, reminder_days_before INTEGER, reminder_time TEXT, archived INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS task_reminders ON task_meta(remind_at) WHERE remind_at IS NOT NULL;
CREATE TABLE IF NOT EXISTS task_history(
    task_id INTEGER REFERENCES tasks(id), revision INTEGER, changed_at REAL NOT NULL,
    action TEXT NOT NULL, snapshot TEXT NOT NULL, PRIMARY KEY(task_id, revision)
);
CREATE TABLE IF NOT EXISTS sent_tasks(
    task_id INTEGER PRIMARY KEY REFERENCES tasks(id), fired REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS delivery_parts(
    key TEXT PRIMARY KEY REFERENCES outbox(key) ON DELETE CASCADE,
    route TEXT NOT NULL, digest TEXT NOT NULL, sent INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS inbox_state(
    key TEXT PRIMARY KEY REFERENCES outbox(key) ON DELETE CASCADE,
    read_at REAL, cleared INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS delivery_failures(
    key TEXT PRIMARY KEY REFERENCES outbox(key) ON DELETE CASCADE,
    failed_at REAL NOT NULL, attempts INTEGER NOT NULL
);
"""


# Seconds a connection waits for another writer (the home tick, an inbox read).
BUSY_TIMEOUT = 5.0


def context(profile: AgentProfile) -> ToolContext:
    """Use the scoped profile's state paths for both the scheduler and inbox."""
    return ToolContext(
        profile.workspace_path(),
        options=profile.tool_options,
        profile_dir=getattr(profile, "_source_dir", None),
    )


def _enable_wal(conn: sqlite3.Connection) -> None:
    """Switch a new database to WAL, waiting out a concurrent first open.

    Two connections switching at once is a lock deadlock to SQLite, so one gets
    SQLITE_BUSY at once instead of waiting on the busy timeout. Retry until the
    other finishes; switching an already-WAL database is a no-op.
    """
    deadline = time.monotonic() + BUSY_TIMEOUT
    while True:
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            return
        except sqlite3.OperationalError as exc:
            if (
                exc.sqlite_errorcode != sqlite3.SQLITE_BUSY
                or time.monotonic() >= deadline
            ):
                raise
            time.sleep(0.01)


@contextmanager
def database(
    ctx: ToolContext, *, read_only: bool = False
) -> Iterator[sqlite3.Connection]:
    options = ctx.options.get("daily_state", {})
    path = Path(options.get("path", ".lingcore/daily.sqlite3"))
    if path.is_absolute():
        if not options.get("allow_absolute_path"):
            raise ToolError("absolute daily state path requires allow_absolute_path")
    elif ctx.profile_dir is not None and ".." not in path.parts:
        path = ctx.profile_dir / path
    else:
        raise ToolError("daily state needs a confined profile directory")
    try:
        if path.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
            raise ToolError("daily state cannot be inside the installed package")
        with profile_file_directory(
            path, ctx.profile_dir, create=not read_only
        ) as directory:
            target = directory.path / path.name
            for suffix in ("", "-wal", "-shm", "-journal"):
                try:
                    mode = target.with_name(target.name + suffix).lstat().st_mode
                except FileNotFoundError:
                    continue
                if not stat.S_ISREG(mode):
                    raise ToolError(
                        "daily state requires regular files and cannot follow symlinks"
                    )
            if read_only:
                # Service diagnostics must never initialize or upgrade state.
                directory.ensure_anchored()
                with closing(
                    sqlite3.connect(
                        target.as_uri() + "?mode=ro",
                        uri=True,
                        timeout=min(BUSY_TIMEOUT, 1.0),
                    )
                ) as reader:
                    if reader.execute("PRAGMA user_version").fetchone()[0] != 2:
                        raise ToolError("unsupported daily state schema")
                    reader.row_factory = sqlite3.Row
                    reader.execute("BEGIN")
                    yield reader
                return
            try:
                with directory.open_exclusive(path.name, mode=0o600):
                    pass
            except FileExistsError:
                pass
            directory.ensure_anchored()
            with closing(sqlite3.connect(target, timeout=BUSY_TIMEOUT)) as conn:
                conn.execute("PRAGMA foreign_keys=ON")
                version = conn.execute("PRAGMA user_version").fetchone()[0]
                if version == 0:
                    _enable_wal(conn)
                    conn.executescript(
                        "BEGIN IMMEDIATE;\n"
                        + _SCHEMA
                        + _TASK_TABLES
                        + "\nPRAGMA user_version=2; COMMIT;"
                    )
                elif version != 2:
                    raise ToolError(
                        f"unsupported daily state schema version {version}, use a fresh database"
                    )
                elif (
                    conn.execute(
                        "SELECT count(*) FROM sqlite_master WHERE type='table' "
                        "AND name IN ('task_meta', 'task_history', 'delivery_failures')"
                    ).fetchone()[0]
                    != 3
                ):
                    conn.executescript(
                        "BEGIN IMMEDIATE;\n"
                        + _TASK_TABLES
                        + "\nPRAGMA user_version=2; COMMIT;"
                    )
                conn.row_factory = sqlite3.Row
                with conn:
                    yield conn
    except (OSError, sqlite3.Error, PathEscapeError, ConfigError) as exc:
        raise ToolError(f"daily state: {exc}") from exc


class Notification(TypedDict):
    id: str
    created: float
    body: str
    read_at: float | None


def _public_id(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


_LOCAL = """FROM outbox o LEFT JOIN inbox_state i USING(key)
    WHERE route='local' AND delivered IS NOT NULL AND coalesce(i.cleared,0)=0"""


def inbox_page(ctx: ToolContext) -> tuple[list[Notification], int]:
    """One snapshot of the latest visible local messages and total unread."""
    with database(ctx) as db:
        db.execute("BEGIN")
        unread = db.execute(
            "SELECT count(*) " + _LOCAL + " AND read_at IS NULL"
        ).fetchone()[0]
        rows = db.execute(
            "SELECT o.key,created,body,read_at "
            + _LOCAL
            + " ORDER BY created DESC,o.key LIMIT 100"
        )
        return [
            Notification(
                id=_public_id(row["key"]),
                created=row["created"],
                body=row["body"],
                read_at=row["read_at"],
            )
            for row in rows
        ], unread


def local_inbox(ctx: ToolContext) -> list[Notification]:
    return inbox_page(ctx)[0]


def mark_inbox(
    ctx: ToolContext, notification_id: str | None, *, clear: bool = False
) -> int:
    """Hide or acknowledge local deliveries without erasing delivery receipts."""
    with database(ctx) as db:
        db.create_function("public_id", 1, _public_id, deterministic=True)
        return db.execute(
            """INSERT INTO inbox_state(key,read_at,cleared)
               SELECT o.key,coalesce(i.read_at,?),? """
            + _LOCAL
            + """ AND (? IS NULL OR public_id(o.key)=?)
               ON CONFLICT(key) DO UPDATE SET read_at=excluded.read_at,cleared=excluded.cleared""",
            (time.time(), int(clear), notification_id, notification_id),
        ).rowcount


def inbox_status(ctx: ToolContext) -> tuple[int, int, float | None, int | None]:
    """Cheap change detection without reading notification bodies."""
    with database(ctx) as db:
        total, unread, latest, row_id = db.execute(
            "SELECT count(*),count(*) FILTER(WHERE read_at IS NULL),max(delivered),max(o.rowid) "
            + _LOCAL
        ).fetchone()
        return total, unread, latest, row_id
