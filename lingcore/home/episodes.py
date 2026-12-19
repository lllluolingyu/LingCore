"""Principal-local episodes. Tasks and calendar events own live status."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone, tzinfo
from typing import Any

from lingcore.bundled_plugins.calendar.links import (
    CalendarLink,
    CalendarLinkResolver,
    UnavailableCalendar,
)
from lingcore.errors import ToolError
from lingcore.search_text import search_text as search_text
from lingcore.timezones import resolve_zone

# Install only in the same transaction as the first approved mutation.
_SCHEMA = (
    "CREATE TABLE episode_schema(singleton INTEGER PRIMARY KEY CHECK(singleton=1), revision INTEGER NOT NULL)",
    """CREATE TABLE episodes(
        id TEXT PRIMARY KEY, revision INTEGER NOT NULL, kind TEXT NOT NULL,
        summary TEXT NOT NULL, aliases TEXT NOT NULL, search_text TEXT NOT NULL, day TEXT NOT NULL,
        zone TEXT NOT NULL, expires TEXT, expires_at INTEGER,
        created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL,
        source_session TEXT, source_seq INTEGER, content_digest TEXT NOT NULL UNIQUE
    )""",
    """CREATE TABLE episode_links(
        episode_id TEXT NOT NULL REFERENCES episodes(id) ON DELETE CASCADE,
        type TEXT NOT NULL, target_id TEXT NOT NULL, scope TEXT NOT NULL,
        occurrence TEXT NOT NULL, PRIMARY KEY(episode_id,type,target_id,scope,occurrence)
    )""",
    "CREATE INDEX episode_dates ON episodes(day,created_at,id)",
    "CREATE INDEX episode_expiry ON episodes(expires_at) WHERE expires_at IS NOT NULL",
    "CREATE INDEX episode_targets ON episode_links(type,target_id,scope,occurrence,episode_id)",
    "INSERT INTO episode_schema VALUES(1,1)",
)
_ACTIVE = "(expires_at IS NULL OR expires_at > :now)"
MAX_PAGE_BYTES = 8192
PAGE_SIZE = 5


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def available(db: sqlite3.Connection) -> bool:
    if not db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='episode_schema'"
    ).fetchone():
        return False
    row = db.execute("SELECT revision FROM episode_schema WHERE singleton=1").fetchone()
    if not row or row[0] != 1:
        raise ToolError("unsupported episode schema revision")
    return True


def start_write(db: sqlite3.Connection) -> None:
    db.execute("BEGIN IMMEDIATE")
    if not available(db):
        # executescript would implicitly commit the caller's transaction.
        for statement in _SCHEMA:
            db.execute(statement)


def encode(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _digest(value: object) -> str:
    return hashlib.sha256(encode(value).encode()).hexdigest()


def search_terms(query: str) -> list[str]:
    terms = sorted(set(search_text(query).split()))
    if len(terms) > 8:
        raise ToolError("give at most eight distinct search terms")
    return terms


def _zone(name: str) -> tzinfo:
    if name.startswith(("UTC+", "UTC-")):
        offset = datetime.fromisoformat("2000-01-01T00:00" + name[3:]).tzinfo
        assert offset is not None
        return offset
    return resolve_zone(name).tzinfo


@dataclass(frozen=True)
class Episode:
    id: str
    revision: int
    kind: str
    day: str
    summary: str
    zone: str
    expires: str | None
    tasks: tuple[str, ...]
    calendar: tuple[CalendarLink, ...] = ()

    aliases: tuple[str, ...] = ()

    @property
    def digest(self) -> str:
        # Keep the original digest for existing task-only records.
        content = (
            self.kind,
            self.day,
            unicodedata.normalize("NFC", self.summary),
            self.tasks,
        )
        if self.calendar:
            return _digest((*content, [link.key for link in self.calendar]))
        return _digest(content)

    def expiry(self) -> int | None:
        if self.expires is None:
            return None
        end = date.fromisoformat(self.expires)
        if end == date.max:
            return 253402300800
        return int(
            datetime.combine(
                end + timedelta(days=1), time.min, _zone(self.zone)
            ).timestamp()
        )

    def display(
        self, show_tasks: bool, resolver: CalendarLinkResolver | None
    ) -> dict[str, Any]:
        data: dict[str, Any] = dict(
            id=self.id,
            revision=self.revision,
            kind=self.kind,
            day=self.day,
            summary=self.summary,
            zone=self.zone,
            expires=self.expires,
        )
        if self.aliases:
            data["aliases"] = list(self.aliases)
        if show_tasks:
            data["links"] = [{"type": "task", "id": key} for key in self.tasks]
        if resolver and self.calendar:
            resolver.prepare(self.calendar)
            links = data.setdefault("links", [])
            for link in self.calendar:
                entry = link.model_dump(exclude_none=True)
                entry["state"] = resolver.resolve(link).state
                links.append(entry)
        return data


def _record(db: sqlite3.Connection, row: sqlite3.Row) -> Episode:
    tasks = []
    calendar = []
    for kind, target, scope, occurrence in db.execute(
        "SELECT type,target_id,scope,occurrence FROM episode_links WHERE episode_id=? ORDER BY type,target_id,scope,occurrence",
        (row["id"],),
    ):
        if kind == "task":
            tasks.append(target)
        elif kind == "calendar":
            calendar.append(
                CalendarLink(
                    type="calendar",
                    id=target,
                    scope=scope,
                    occurrence=occurrence or None,
                )
            )
    return Episode(
        row["id"],
        row["revision"],
        row["kind"],
        row["day"],
        row["summary"],
        row["zone"],
        row["expires"],
        tuple(tasks),
        tuple(calendar),
        tuple(json.loads(row["aliases"])),
    )


def get(db: sqlite3.Connection, key: str, now: datetime) -> Episode:
    if available(db):
        row = db.execute(
            f"SELECT * FROM episodes WHERE id=:id AND {_ACTIVE}",
            {"id": key, "now": now.timestamp()},
        ).fetchone()
        if row:
            return _record(db, row)
    raise ToolError("no active episode with this id")


def duplicate(db: sqlite3.Connection, proposed: Episode, now: datetime) -> str | None:
    if not available(db):
        return None
    row = db.execute(
        f"SELECT id,revision,expires,zone,aliases FROM episodes WHERE content_digest=:digest AND id<>:id AND {_ACTIVE}",
        {"id": proposed.id, "digest": proposed.digest, "now": now.timestamp()},
    ).fetchone()
    if row is None:
        return None
    identity = f"episode {row['id']} revision {row['revision']}"
    if proposed.revision > 1:
        raise ToolError(f"correction would duplicate {identity}")
    if proposed.aliases and tuple(json.loads(row["aliases"])) != proposed.aliases:
        raise ToolError(
            f"Different aliases for {identity}. Use a confirmed correction."
        )
    if row["expires"] != proposed.expires or (
        proposed.expires and row["zone"] != proposed.zone
    ):
        raise ToolError(
            f"Different retention for {identity}. Read it and propose a confirmed correction."
        )
    return encode(
        {"id": row["id"], "revision": row["revision"], "status": "already saved"}
    )


def task_details(
    db: sqlite3.Connection, required: tuple[str, ...], previous: tuple[str, ...]
) -> dict[str, str]:
    """Labels displayed for approval also fence changes to linked tasks."""
    result = {}
    for key in sorted(set(required) | set(previous)):
        row = db.execute(
            "SELECT title,due,done,cancelled,coalesce(revision,1) as revision FROM tasks LEFT JOIN task_meta ON task_id=id WHERE id=?",
            (key,),
        ).fetchone()
        if row is None:
            if key in required and key not in previous:
                raise ToolError(f"unknown task {key}")
            result[key] = "unavailable"
            continue
        status = (
            "cancelled" if row["cancelled"] else ("done" if row["done"] else "open")
        )
        due = f", due {row['due']}" if row["due"] else ""
        result[key] = (
            f"{encode(row['title'])} ({status}{due}) · revision {row['revision']}"
        )
    return result


def linked_summaries(
    db: sqlite3.Connection, uid: str, occurrence: str | None
) -> list[str]:
    """Bounded preview of notes that will lose their calendar target."""
    if not available(db):
        return []
    rows = db.execute(
        f"""SELECT DISTINCT id,summary,created_at FROM episodes JOIN episode_links
        ON episode_id=id WHERE type='calendar' AND target_id=:uid AND {_ACTIVE}
        AND (:occurrence IS NULL OR occurrence=:occurrence)
        ORDER BY created_at DESC LIMIT 6""",
        {"uid": uid, "occurrence": occurrence, "now": now_utc().timestamp()},
    ).fetchall()
    return [encode(row["summary"][:160]) for row in rows[:5]] + (
        ["more notes omitted"] if len(rows) > 5 else []
    )


def task_counts(db: sqlite3.Connection, ids: list[int]) -> dict[int, int]:
    if not ids or not available(db):
        return {}
    marks = ",".join("?" for _ in ids)
    return {
        int(row[0]): row[1]
        for row in db.execute(
            f"""SELECT l.target_id,count(*) FROM episode_links l JOIN episodes e ON e.id=l.episode_id
        WHERE l.type='task' AND l.target_id IN ({marks}) AND (e.expires_at IS NULL OR e.expires_at>?)
        GROUP BY l.target_id""",
            (*map(str, ids), now_utc().timestamp()),
        )
    }


def publish(
    db: sqlite3.Connection,
    previous: Episode | None,
    proposed: Episode | None,
    now: datetime,
    session: str | None,
    seq: int | None,
) -> str:
    """Called under BEGIN IMMEDIATE after checking the approved record and links."""
    db.execute("DELETE FROM episodes WHERE expires_at<=?", (now.timestamp(),))
    if proposed is None:
        assert previous is not None
        db.execute("DELETE FROM episodes WHERE id=?", (previous.id,))
        return encode({"id": previous.id, "status": "forgotten"})
    stamp = int(now.timestamp() * 1_000_000)
    values = (
        proposed.revision,
        proposed.kind,
        proposed.summary,
        encode(proposed.aliases),
        search_text("\n".join((proposed.summary, *proposed.aliases))),
        proposed.day,
        proposed.zone,
        proposed.expires,
        proposed.expiry(),
        stamp,
        proposed.digest,
        proposed.id,
    )
    if previous is None:
        db.execute(
            """INSERT INTO episodes
            (revision,kind,summary,aliases,search_text,day,zone,expires,expires_at,updated_at,content_digest,id,
             created_at,source_session,source_seq) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (*values, stamp, session, seq),
        )
    else:
        db.execute(
            """UPDATE episodes SET revision=?,kind=?,summary=?,aliases=?,search_text=?,day=?,zone=?,
                   expires=?,expires_at=?,updated_at=?,content_digest=? WHERE id=?""",
            values,
        )
        db.execute("DELETE FROM episode_links WHERE episode_id=?", (proposed.id,))
    db.executemany(
        "INSERT INTO episode_links VALUES(?,'task',?,'','')",
        ((proposed.id, key) for key in proposed.tasks),
    )
    db.executemany(
        "INSERT INTO episode_links VALUES(?,'calendar',?,?,?)",
        ((proposed.id, *link.key) for link in proposed.calendar),
    )
    return encode(
        {
            "id": proposed.id,
            "revision": proposed.revision,
            "status": "corrected" if previous else "saved",
        }
    )


def _targets(
    db: sqlite3.Connection,
    tasks: tuple[str, ...],
    calendar: tuple[CalendarLink, ...],
    resolver: CalendarLinkResolver | None,
    include_detached: bool,
    now: datetime,
) -> tuple[set[tuple[str, str, str, str]], bool]:
    wanted = {("task", task, "", "") for task in tasks}
    incomplete = False
    if resolver:
        resolver.prepare(calendar)
    for link in calendar:
        assert resolver is not None
        state = resolver.resolve(link).state
        if state == "linked":
            wanted.add(("calendar", *link.key))
            if link.scope == "occurrence":
                wanted.add(("calendar", *link.series().key))
        else:
            incomplete = True
        if include_detached:
            # Inspect only original selectors that have active notes. An
            # unsupported rule or cut expansion cannot prove detachment.
            rows = db.execute(
                f"""SELECT DISTINCT occurrence FROM episode_links JOIN episodes
                ON episodes.id=episode_id WHERE type='calendar' AND target_id=:uid
                AND scope='occurrence' AND {_ACTIVE} LIMIT 257""",
                {"uid": link.id, "now": now.timestamp()},
            ).fetchall()
            if len(rows) > 256:
                raise ToolError(
                    "too many historical occurrences to check together, search episodes by date or keyword"
                )
            historical = [
                CalendarLink(
                    type="calendar", id=link.id, scope="occurrence", occurrence=row[0]
                )
                for row in rows
            ]
            resolver.prepare(historical)
            for ref in historical:
                state = resolver.resolve(ref).state
                if state == "detached":
                    wanted.add(("calendar", *ref.key))
                elif state == "unresolved":
                    incomplete = True
    return wanted, incomplete


def _join_targets(
    targets: set[tuple[str, str, str, str]], params: dict[str, Any]
) -> str:
    # Aggregate before joining episodes. A note can match several targets
    # and an exact match outranks series context, even on subsequent pages.
    values = []
    for i, (kind, key, scope, occurrence) in enumerate(sorted(targets)):
        params[f"k{i}"] = kind
        params[f"t{i}"] = key
        params[f"s{i}"] = scope
        params[f"o{i}"] = occurrence
        values.append(f"(:k{i},:t{i},:s{i},:o{i})")
    return f"""
        JOIN (WITH wanted(type,target_id,scope,occurrence) AS (VALUES {",".join(values)})
              SELECT episode_id, max(scope!='series') AS exact
              FROM wanted JOIN episode_links USING(type,target_id,scope,occurrence)
              GROUP BY episode_id) ON episode_id=episodes.id
    """


def read(
    db: sqlite3.Connection,
    *,
    show_tasks: bool,
    key: str | None,
    query: str,
    first: date | None,
    last: date | None,
    tasks: tuple[str, ...] | None,
    cursor: str | None,
    resolver: CalendarLinkResolver | None = None,
    calendar: tuple[CalendarLink, ...] = (),
    include_detached: bool = False,
    agenda: bool = False,
) -> str:
    now = now_utc()
    label = "Untrusted historical data. Check live tasks and calendar before reporting status."
    if show_tasks:
        label += " Linked episodes are the notes counted by task_list. An open task alone cannot establish whether the action happened."
    if key is not None:
        item = get(db, key, now).display(show_tasks, resolver)
        row = db.execute(
            "SELECT source_session,source_seq,created_at,updated_at FROM episodes WHERE id=?",
            (key,),
        ).fetchone()
        item.update(source_session=row["source_session"], source_seq=row["source_seq"])
        for field in ("created_at", "updated_at"):
            item[field] = datetime.fromtimestamp(
                row[field] / 1_000_000, timezone.utc
            ).isoformat()
        return encode({"notice": label, "episode": item})
    terms = search_terms(query)
    binding = _digest(
        [
            terms,
            str(first),
            str(last),
            tasks,
            show_tasks,
            resolver is not None,
            [link.key for link in calendar],
            include_detached,
            agenda,
        ]
    )
    conditions = [_ACTIVE]
    params: dict[str, Any] = {"now": now.timestamp()}
    if first:
        conditions.append("day >= :first")
        params["first"] = first.isoformat()
    if last:
        conditions.append("day <= :last")
        params["last"] = last.isoformat()
    join = ""
    exact = "0"
    initialized = available(db)
    filtered = tasks is not None or bool(calendar)
    if initialized and filtered:
        targets, incomplete = _targets(
            db, tasks or (), calendar, resolver, include_detached, now
        )
        if incomplete:
            label += " Some calendar targets are missing or unresolved. Context may be incomplete."
        if targets:
            join = _join_targets(targets, params)
            exact = "exact"
    matches = []
    for i, term in enumerate(terms):
        params[f"term{i}"] = term
        matches.append(f"(instr(search_text,:term{i})>0)")
    score = "+".join(matches) or "0"
    boundary = ""
    if cursor:
        try:
            digest, count, priority, day, created, ident = cursor.split(":")
            if digest != binding or priority not in {"0", "1"}:
                raise ValueError
            params.update(
                score=int(count),
                priority=int(priority),
                day=date.fromisoformat(day).isoformat(),
                created=int(created),
                ident=ident,
            )
            if not 0 <= params["score"] <= 8 or not 0 <= params["created"] < 2**63:
                raise ValueError
        except ValueError:
            raise ToolError("invalid cursor for these filters") from None
        boundary = "AND (score,priority,day,created_at,id)<(:score,:priority,:day,:created,:ident)"
    rows = []
    if initialized and (not filtered or join):
        # The agenda has no second page. When no meeting can be verified,
        # keep mixed notes from crowding task-only matches out of the limit.
        prefer_tasks = ""
        if agenda and (resolver is None or isinstance(resolver, UnavailableCalendar)):
            prefer_tasks = "EXISTS (SELECT 1 FROM episode_links WHERE episode_id=ranked.id AND type='calendar'),"
        rows = db.execute(
            f"""
          WITH ranked AS (SELECT episodes.*, {score} AS score, {exact} AS priority FROM episodes {join} WHERE {" AND ".join(conditions)})
          SELECT * FROM ranked WHERE score >= {int(bool(terms))} {boundary}
          ORDER BY {prefer_tasks} score DESC,priority DESC,day DESC,created_at DESC,id DESC LIMIT {PAGE_SIZE + 1}
        """,
            params,
        ).fetchall()
    records = [(row, _record(db, row)) for row in rows[:PAGE_SIZE]]
    if resolver:
        resolver.prepare(ref for _, record in records for ref in record.calendar)
    if agenda:
        # A task match cannot establish that its meeting is still live.
        # Without calendar access only task-only notes can be verified.
        visible = [
            (row, record)
            for row, record in records
            if all(
                resolver is not None and resolver.resolve(ref).state == "linked"
                for ref in record.calendar
            )
        ]
        if len(visible) < len(records):
            label += " Some calendar links could not be verified. Context omitted."
            records = visible
    items: list[dict[str, Any]] = []
    page = encode({"notice": label, "episodes": [], "cursor": None})
    for i, (row, record) in enumerate(records):
        items.append(record.display(show_tasks, resolver))
        more = i + 1 < len(records) or len(rows) > PAGE_SIZE
        token = (
            f"{binding}:{row['score']}:{row['priority']}:{row['day']}:{row['created_at']}:{row['id']}"
            if more and not agenda
            else None
        )
        notice = label + " More context omitted." if agenda and more else label
        candidate = encode({"notice": notice, "episodes": items, "cursor": token})
        if len(candidate.encode()) > MAX_PAGE_BYTES:
            if not i:
                raise ToolError("episode exceeds result limit")
            break
        page = candidate
    return page
