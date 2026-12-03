"""Principal-local tasks, journal, schedule checkpoints and notification outbox."""

from __future__ import annotations

import sqlite3
import stat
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
            with closing(sqlite3.connect(target, timeout=5)) as conn:
                version = conn.execute("PRAGMA user_version").fetchone()[0]
                if version == 0:
                    conn.execute("PRAGMA journal_mode=WAL")
                    conn.executescript(
                        "BEGIN IMMEDIATE;\n"
                        + _SCHEMA
                        + "\nPRAGMA user_version=1; COMMIT;"
                    )
                elif version != 1:
                    raise ToolError(f"unsupported daily state schema version {version}")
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

    from lingcore.timezones import resolve_zone

    zone = resolve_zone(ctx.options.get("clock", {}).get("timezone"))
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
