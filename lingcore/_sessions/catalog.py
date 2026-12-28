"""CLI discovery across profile stores without loading another profile's code."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from lingcore._sessions.database import _META_QUERY
from lingcore._sessions.models import _PREFIX_RE, _row_to_meta, _stored_message
from lingcore.errors import SessionError
from lingcore.message import Message
from lingcore.paths import PathEscapeError, confined_directory
from lingcore.profiles import state_home
from lingcore.sessions import SessionMeta, SessionStore, new_session_id, trim_dangling


@dataclass(frozen=True, slots=True)
class LocatedSession:
    path: Path
    meta: SessionMeta


@dataclass(frozen=True, slots=True, repr=False)
class PreparedBranch:
    source: SessionMeta
    rows: list[tuple[int, str, str, str]]


def _key(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


class SessionCatalog:
    """User-private directory of database locators, never transcripts or grants.

    Only CLI-tagged rows are visible outside their original store. Legacy
    sessions remain available locally by id but cannot silently win -c.
    """

    def __init__(self, store: SessionStore, profile: Path, workspace: Path) -> None:
        self.store = store
        self.home = state_home()
        self.path = store.db_path.resolve()
        if profile.is_dir():
            profile = profile / "config.yaml"
        self.profile = str(profile.resolve())
        self.workspace = str(workspace.resolve())
        store.cli_identity = {"profile": self.profile, "workspace": self.workspace}
        self.registered = False
        self.warning: str | None = None

    def register(self) -> None:
        if self.registered:
            return
        try:
            self.home.mkdir(mode=0o700, parents=True, exist_ok=True)
            with confined_directory(
                self.home, "cli-stores", create=True, permissions=0o700
            ) as directory:
                raw = str(self.path).encode()
                name = _key(raw)
                if not directory.same_bytes(name, raw):
                    temp = f".{uuid4().hex}.tmp"
                    with directory.open_exclusive(temp, mode=0o600) as stream:
                        try:
                            stream.write(raw)
                            stream.flush()
                            directory.replace(temp, name)
                        finally:
                            directory.unlink(temp, missing_ok=True)
        except (OSError, PathEscapeError, UnicodeError):
            self.warning = "Could not register this store for cross-profile resume. Local history is available."
        self.registered = True

    def _paths(self) -> Iterator[Path]:
        yield self.path
        try:
            with confined_directory(self.home, "cli-stores") as directory:
                for name, _, regular, _ in directory.iter_entries():
                    if not regular or len(name) != 64:
                        continue
                    try:
                        raw = directory.read_regular(name, max_bytes=16_384)
                        if _key(raw) != name:
                            continue
                        path = Path(raw.decode())
                        if (
                            path != self.path
                            and path.is_absolute()
                            and path.resolve(strict=True) == path
                            and path.is_file()
                        ):
                            yield path
                    except (ValueError, OSError, PathEscapeError, RuntimeError):
                        continue
        except FileNotFoundError:
            return
        except (PathEscapeError, OSError):
            self.warning = "Cross-profile history index unavailable."

    @contextmanager
    def _read(self, path: Path) -> Iterator[sqlite3.Connection]:
        if path == self.path:
            with self.store._lock:
                yield self.store._conn
        else:
            with closing(
                sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=1)
            ) as source:
                source.execute("PRAGMA trusted_schema=OFF")
                source.execute("PRAGMA query_only=ON")
                yield source

    def _find(
        self,
        *,
        prefix: str = "",
        all_projects: bool = False,
        legacy: bool = True,
        workers: bool = False,
    ) -> list[LocatedSession]:
        found: list[LocatedSession] = []
        for path in self._paths():
            local = path == self.path
            filters = ["s.id LIKE ? || '%'"]
            args = [prefix]
            if not (local and workers):
                filters.append("json_extract(s.meta, '$.delegation') IS NULL")
            if not local or not legacy:
                filters.append("json_type(s.meta, '$.cli.profile') = 'text'")
                filters.append("json_type(s.meta, '$.cli.workspace') = 'text'")
            if not all_projects:
                filters.append(
                    "(json_extract(s.meta,'$.cli.workspace')=? OR json_extract(s.meta,'$.cli.workspace') IS NULL)"
                )
                args.append(self.workspace)
            try:
                with self._read(path) as db:
                    rows = db.execute(
                        _META_QUERY
                        + "WHERE "
                        + " AND ".join(filters)
                        + " ORDER BY s.updated_at DESC,s.id LIMIT 200",
                        args,
                    ).fetchall()
                found.extend(LocatedSession(path, _row_to_meta(row)) for row in rows)
            except (sqlite3.Error, OSError, ValueError):
                if local:
                    raise SessionError("Cannot read local session history.") from None
                self.warning = "Some registered session stores could not be read."
        return sorted(found, key=lambda item: item.meta.updated_at, reverse=True)

    def list(self, *, include_delegated: bool = False) -> list[SessionMeta]:
        return [
            item.meta
            for item in self._find(
                all_projects=include_delegated, workers=include_delegated
            )[:200]
        ]

    def select(self, prefix: str | None) -> LocatedSession:
        if prefix is None:
            candidates = self._find(legacy=False)
            if not candidates:
                raise SessionError(
                    "no sessions to continue in this workspace. Use --list-sessions to find older chats."
                )
            return candidates[0]
        if not _PREFIX_RE.fullmatch(prefix):
            raise SessionError(f"invalid session id prefix: {prefix!r}")
        candidates = self._find(prefix=prefix, all_projects=True, workers=True)
        if not candidates:
            raise SessionError(f"no session matching {prefix!r}")
        if len(candidates) > 1:
            ids = ", ".join(item.meta.id[:8] for item in candidates[:6])
            raise SessionError(f"session id prefix {prefix!r} is ambiguous: {ids}")
        return candidates[0]

    def needs_branch(self, selected: LocatedSession) -> bool:
        """Check routing without copying anything into the selected profile."""
        source = selected.meta
        if source.workspace is not None and source.workspace != self.workspace:
            raise SessionError(
                f"Session belongs to a different workspace. Resume with -w {source.workspace!r} --resume {source.id[:8]}"
            )
        if selected.path == self.path and source.profile_path in {None, self.profile}:
            return False
        if not source.workspace or not source.profile_path or source.delegation:
            raise SessionError("Only workspace-bound CLI conversations can be copied.")
        return True

    def prepare_branch(
        self, selected: LocatedSession, *, confirm_history: bool
    ) -> PreparedBranch:
        """Read and validate off the host loop, after consent and before any write."""
        if confirm_history is not True or not self.needs_branch(selected):
            raise SessionError(
                "Confirm copying this conversation to the selected profile."
            )
        try:
            return self._read_branch(selected)
        except (OSError, sqlite3.Error, ValueError):
            raise SessionError("Could not copy the selected conversation.") from None

    def _read_branch(self, selected: LocatedSession) -> PreparedBranch:
        """Copy one consistent transcript. No runtime state, grants or native reasoning."""
        source = selected.meta
        messages: list[Message] = []
        timestamps: list[str] = []
        with self._read(selected.path) as db:
            rows = db.execute(
                """SELECT m.seq,m.created_at,m.payload FROM messages m JOIN sessions s
                   ON m.session_id=s.id WHERE m.session_id=? AND s.updated_at=?
                   AND json_extract(s.meta,'$.cli.workspace')=?
                   AND json_extract(s.meta,'$.cli.profile')=? ORDER BY m.seq""",
                (
                    source.id,
                    source.updated_at.isoformat(timespec="microseconds"),
                    self.workspace,
                    source.profile_path,
                ),
            )
            for seq, created, payload in rows:
                if seq != len(messages):
                    raise SessionError("Cannot branch an incomplete conversation.")
                messages.append(_stored_message(source.id, seq, payload))
                timestamps.append(created)
        if not messages or len(messages) != source.message_count:
            raise SessionError("Source changed during resume. Select it again.")
        if trim_dangling(messages) != messages:
            raise SessionError(
                "Cannot branch an incomplete conversation. Finish the source turn first."
            )
        return PreparedBranch(
            source,
            [
                (
                    seq,
                    m.role,
                    timestamps[seq],
                    m.model_dump_json(
                        exclude={
                            "replay_scope",
                            "reasoning_content",
                            "anthropic_content",
                            "responses_content",
                        }
                    ),
                )
                for seq, m in enumerate(messages)
            ],
        )

    @contextmanager
    def stage_branch(self, branch: PreparedBranch) -> Iterator[str]:
        """Publish the copy only if its agent attaches and commits successfully."""
        source = branch.source
        sid, now = new_session_id(), self.store._now()
        meta = {
            "cli": self.store.cli_identity,
            "fork": {
                "parent_session_id": source.id,
                "root_session_id": source.fork.root_session_id
                if source.fork
                else source.id,
                "through_seq": len(branch.rows) - 1,
            },
        }
        try:
            with self.store._stage_attachment(sid):
                self.store._conn.execute(
                    "INSERT INTO sessions(id,title,profile_name,created_at,updated_at,meta) VALUES(?,?,?,?,?,?)",
                    (
                        sid,
                        source.title,
                        self.store._profile_name,
                        now,
                        now,
                        json.dumps(meta),
                    ),
                )
                self.store._conn.executemany(
                    "INSERT INTO messages(session_id,seq,role,created_at,payload) VALUES(?,?,?,?,?)",
                    ((sid, *row) for row in branch.rows),
                )
                yield sid
        except sqlite3.Error:
            raise SessionError("Could not save the copied conversation.") from None
        self.register()
