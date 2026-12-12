"""Principal-local tasks, journal, schedule checkpoints and notification outbox."""

from __future__ import annotations

import sqlite3
import stat
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import TypedDict

from lingcore.errors import ConfigError, ToolError
from lingcore.paths import PathEscapeError, profile_file_directory
from lingcore.tools import ToolContext

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks(id INTEGER PRIMARY KEY, title TEXT NOT NULL, due TEXT, done INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS journal(day TEXT, session TEXT, request TEXT, outcome TEXT, PRIMARY KEY(day, session));
CREATE TABLE IF NOT EXISTS checkpoint(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS schedules(id TEXT PRIMARY KEY, kind TEXT NOT NULL, definition TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS outbox(key TEXT PRIMARY KEY, route TEXT NOT NULL, kind TEXT NOT NULL, body TEXT NOT NULL, created REAL NOT NULL, delivered REAL);
"""


# Additive extension for v1 stores. Older clients still see title, due and
# done. A cancellation is also closed in that view.
_TASK_TABLES = """
CREATE TABLE IF NOT EXISTS task_meta(
    task_id INTEGER PRIMARY KEY REFERENCES tasks(id), revision INTEGER NOT NULL,
    priority TEXT NOT NULL, cancelled INTEGER NOT NULL, calendar TEXT,
    remind_at REAL, repeat_days INTEGER
);
CREATE INDEX IF NOT EXISTS task_reminders ON task_meta(remind_at) WHERE remind_at IS NOT NULL;
CREATE TABLE IF NOT EXISTS task_history(
    task_id INTEGER REFERENCES tasks(id), revision INTEGER, changed_at REAL NOT NULL,
    action TEXT NOT NULL, snapshot TEXT NOT NULL, PRIMARY KEY(task_id, revision)
);
CREATE TABLE IF NOT EXISTS delivery_failures(
    key TEXT PRIMARY KEY REFERENCES outbox(key) ON DELETE CASCADE,
    failed_at REAL NOT NULL, attempts INTEGER NOT NULL
);
"""


# Seconds a connection waits for another writer (the home tick, an inbox read).
BUSY_TIMEOUT = 5.0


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
def database(ctx: ToolContext) -> Iterator[sqlite3.Connection]:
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
        with profile_file_directory(path, ctx.profile_dir, create=True) as directory:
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
                        + "\nPRAGMA user_version=1; COMMIT;"
                    )
                elif version != 1:
                    raise ToolError(f"unsupported daily state schema version {version}")
                elif (
                    conn.execute(
                        "SELECT count(*) FROM sqlite_master WHERE type='table' "
                        "AND name IN ('task_meta', 'task_history', 'delivery_failures')"
                    ).fetchone()[0]
                    != 3
                ):
                    conn.executescript(
                        "BEGIN IMMEDIATE;\n" + _TASK_TABLES + "\nCOMMIT;"
                    )
                conn.row_factory = sqlite3.Row
                with conn:
                    yield conn
    except (OSError, sqlite3.Error, PathEscapeError, ConfigError) as exc:
        raise ToolError(f"daily state: {exc}") from exc


class Notification(TypedDict):
    created: float
    body: str


def local_inbox(ctx: ToolContext) -> list[Notification]:
    """The last 100 delivered local notifications in this principal's store."""
    with database(ctx) as db:
        return [
            {"created": row["created"], "body": row["body"]}
            for row in db.execute(
                "SELECT created,body FROM outbox WHERE route='local' AND delivered IS NOT NULL ORDER BY created DESC,key LIMIT 100"
            )
        ]


def record_handoff(ctx: ToolContext, request: str, outcome: str) -> None:
    from datetime import datetime

    from lingcore.timezones import clock_zone

    zone = clock_zone(ctx.options)
    with database(ctx) as db:
        db.execute(
            "INSERT OR REPLACE INTO journal VALUES(?,?,?,?)",
            (
                datetime.now(zone.tzinfo).date().isoformat(),
                ctx.session_id,
                request[:500],
                outcome[:1000],
            ),
        )
