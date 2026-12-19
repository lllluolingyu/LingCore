"""Explicit, confirmed episodic memory for the Daily profile."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal, Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from lingcore._agent.dispatch import (
    authorized_provider,
    dispatch_authorization,
    dispatch_context,
    dispatch_source_seq,
)
from lingcore.bundled_plugins.calendar.links import (
    CalendarLink,
    CalendarLinkResolver,
    Resolution,
    UnavailableCalendar,
)
from lingcore.errors import ToolError
from lingcore.home import episodes as store
from lingcore.home.episodes import Episode
from lingcore.home.state import database
from lingcore.timezones import clock_zone
from lingcore.tools import ToolContext, ToolPolicy, tool


class TaskLink(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["task"]
    id: str = Field(pattern=r"^[1-9][0-9]{0,18}$")


Link = TaskLink | CalendarLink


def _links(
    links: list[Link], allowed: frozenset[str]
) -> tuple[tuple[str, ...], tuple[CalendarLink, ...]]:
    tasks = sorted({link.id for link in links if isinstance(link, TaskLink)})
    calendar = sorted(
        {link for link in links if isinstance(link, CalendarLink)},
        key=lambda link: link.key,
    )
    if tasks and "task_list" not in allowed:
        raise ToolError("task links require task_list")
    if calendar and "calendar_list" not in allowed:
        raise ToolError("calendar links require calendar_list")
    if len(tasks) + len(calendar) != len(links) or any(
        int(key) > 2**63 - 1 for key in tasks
    ):
        raise ToolError("give distinct valid task IDs and calendar links")
    return tuple(tasks), tuple(calendar)


class ReadArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str | None = Field(None, max_length=64, min_length=1)
    query: str | None = Field(None, max_length=512)
    from_day: date | None = None
    through_day: date | None = None
    targets: list[Link] | None = Field(None, max_length=100)
    include_detached: bool = Field(
        False,
        description="Only for one series target. Include notes from confirmed missing occurrences.",
    )
    cursor: str | None = Field(None, min_length=1, max_length=256)

    @model_validator(mode="after")
    def id_only(self) -> Self:
        if self.id and any(
            value is not None
            for value in (
                self.query,
                self.targets,
                self.from_day,
                self.through_day,
                self.cursor,
            )
        ):
            raise ValueError("give id alone")
        return self


class UpdateArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["save", "correct", "forget"]
    id: str | None = Field(None, max_length=64, min_length=1)
    expected_revision: int | None = Field(None, ge=1)
    kind: Literal["decision", "observation", "outcome"] | None = None
    day: date | None = None
    summary: str | None = Field(None, min_length=1, max_length=512)
    aliases: list[str] | None = Field(
        None,
        max_length=8,
        description="Optional literal search terms, including other scripts, up to 64 characters each. [] clears.",
    )
    links: list[Link] | None = Field(None, max_length=8)
    expires: date | None = Field(
        None,
        description="Inclusive local date. On correction omit to preserve or send null to clear.",
    )

    @model_validator(mode="after")
    def check_action(self) -> Self:
        changes = self.model_fields_set - {"action", "id", "expected_revision"}
        if self.action == "save":
            if (
                self.id is not None
                or self.expected_revision is not None
                or not self.summary
                or self.kind is None
            ):
                raise ValueError(
                    "save requires summary and kind, without id or expected_revision"
                )
        elif self.id is None or self.expected_revision is None:
            raise ValueError("correct and forget require id and expected_revision")
        elif self.action == "forget" and any(
            getattr(self, key) is not None for key in changes
        ):
            raise ValueError("forget takes only id and expected_revision")
        elif self.action == "correct" and not changes:
            raise ValueError("correct requires at least one change")
        if self.action == "correct" and any(
            getattr(self, key) is None for key in changes - {"expires"}
        ):
            raise ValueError("omit unchanged fields, use [] to clear links")
        if self.aliases is not None:
            if any(not a.strip() or len(a) > 64 or "\x00" in a for a in self.aliases):
                raise ValueError("aliases must be nonempty and at most 64 characters")
            self.aliases = list(dict.fromkeys(a.strip() for a in self.aliases))
        if self.summary is not None and (
            not self.summary.strip() or "\x00" in self.summary
        ):
            raise ValueError("summary cannot be blank or contain NUL")
        return self


def _permissions(write: bool = False) -> frozenset[str]:
    allowed = dispatch_authorization.get() or frozenset()
    if "episode_read" not in allowed or (write and "episode_update" not in allowed):
        raise ToolError("episode access requires episode_read in this batch")
    return allowed


def _calendar_resolver(ctx: ToolContext) -> CalendarLinkResolver:
    reader = authorized_provider("calendar_list")
    if reader is None or reader.calendar_resolver is None:
        return UnavailableCalendar()
    return reader.calendar_resolver(ctx)


class TargetLookup(BaseModel):
    model_config = ConfigDict(extra="forbid")
    targets: list[Link] = Field(max_length=100)
    query: str | None = Field(None, max_length=512)
    from_day: date | None = None
    through_day: date | None = None


@tool(
    policy=ToolPolicy(
        read_only_args=TargetLookup,
        read_only_description="Read one page of linked notes once for the given task or calendar targets.",
        read_only_error="this command requires one page of live episode targets",
        read_only_group="episode",
    )
)
async def episode_read(args: ReadArgs, ctx: ToolContext) -> str:
    """Read saved reasons and task_list notes. Prefer targets=[{"type":"task","id":"42"},{"type":"calendar","id":"uid","scope":"event"}] with no query for known IDs. For one meeting use scope=occurrence with its typed original selector to include series context. Otherwise search a few distinctive literal terms. Dates filter the episode day. Repeat filters with cursor or give id alone."""
    allowed = _permissions()
    tasks, calendar = _links(args.targets or [], allowed)
    if args.include_detached and (
        tasks or len(calendar) != 1 or calendar[0].scope != "series"
    ):
        raise ToolError("include_detached requires a single series target")
    if args.from_day and args.through_day and args.from_day > args.through_day:
        raise ToolError("from_day must not follow through_day")
    if args.query is not None and not args.query.strip():
        raise ToolError("give a nonempty query or omit it")
    batch = dispatch_context.get()
    agenda = bool(batch and (batch.read_only or batch.parent == "agenda_read"))
    if batch and agenda:
        store.search_terms(args.query or "")
        batch.reserve()
    with database(ctx) as db:
        db.execute("BEGIN")
        return store.read(
            db,
            show_tasks="task_list" in allowed,
            resolver=_calendar_resolver(ctx) if "calendar_list" in allowed else None,
            calendar=calendar,
            include_detached=args.include_detached,
            agenda=agenda,
            key=args.id,
            query=args.query or "",
            first=args.from_day,
            last=args.through_day,
            tasks=tasks if args.targets is not None else None,
            cursor=args.cursor,
        )


def _proposal(
    args: UpdateArgs,
    ctx: ToolContext,
    old: Episode | None,
    now: datetime,
    allowed: frozenset[str],
) -> Episode | None:
    if old and old.revision != args.expected_revision:
        raise ToolError("episode revision changed, read it again")
    if args.action == "forget":
        return None
    if old:
        zone_name = old.zone
        day = old.day
    else:
        zone = clock_zone(ctx.options)
        zone_name = zone.name
        day = now.astimezone(zone.tzinfo).date().isoformat()
    expires = args.expires.isoformat() if args.expires else None
    if old and "expires" not in args.model_fields_set:
        expires = old.expires
    tasks, calendar = _links(args.links or [], allowed)
    if old:
        if old.tasks and "task_list" not in allowed:
            raise ToolError("correcting a task-linked episode requires task_list")
        if old.calendar and "calendar_list" not in allowed:
            raise ToolError(
                "correcting a calendar-linked episode requires calendar_list"
            )
        if args.links is None:
            tasks, calendar = old.tasks, old.calendar
    proposed = Episode(
        id=old.id if old else uuid4().hex,
        revision=old.revision + 1 if old else 1,
        kind=args.kind or (old.kind if old else "decision"),
        summary=args.summary.strip() if args.summary else (old.summary if old else ""),
        aliases=tuple(args.aliases)
        if args.aliases is not None
        else (old.aliases if old else ()),
        zone=zone_name,
        day=args.day.isoformat() if args.day else day,
        expires=expires,
        tasks=tasks,
        calendar=calendar,
    )
    if proposed.expires and proposed.expires < proposed.day:
        raise ToolError("expiry cannot precede the episode day")
    return proposed


def _check_active(item: Episode, now: datetime) -> None:
    expiry = item.expiry()
    if expiry is not None and expiry <= now.timestamp():
        raise ToolError("episode expiry has already passed")


def _calendar_details(
    ctx: ToolContext,
    proposed: tuple[CalendarLink, ...],
    previous: tuple[CalendarLink, ...],
) -> dict[CalendarLink, Resolution]:
    if not proposed and not previous:
        return {}
    resolver = _calendar_resolver(ctx)
    # Keep historical links editable, but fence their state across approval.
    links = (*proposed, *previous)
    resolver.prepare(links)
    details = {link: resolver.resolve(link) for link in links}
    for link in proposed:
        if link not in previous and details[link].state != "linked":
            raise ToolError(
                f"calendar target is {details[link].state}, check calendar_list and the original selector"
            )
    return details


def _preview(
    item: Episode, tasks: dict[str, str], calendar: dict[CalendarLink, Resolution]
) -> str:
    retention = (
        f"Keep through {item.expires} ({item.zone})."
        if item.expires
        else "Keep until forgotten."
    )
    lines = [f"{item.day} · {item.kind} · {retention}", store.encode(item.summary)]
    if item.aliases:
        lines.append("Search aliases " + store.encode(item.aliases))
    lines.extend(f"Task {key} · {tasks[key]}" for key in item.tasks if key in tasks)
    for link in item.calendar:
        if detail := calendar.get(link):
            name = store.encode(detail.label) if detail.label else detail.state
            lines.append(
                f"Calendar {link.scope} {store.encode(link.id)} {link.occurrence or ''} · {name}"
            )
    return "\n".join(lines)


@tool(high_risk=True, policy=ToolPolicy(requires=frozenset({"episode_read"})))
async def episode_update(args: UpdateArgs, ctx: ToolContext) -> str:
    """Save a dated decision, observation or outcome only on request. Save needs kind and summary. Link existing tasks or calendar IDs using event, series or occurrence scope for calendar links. Copy the typed occurrence selector from calendar_list. Correct or forget by id and expected_revision. Every change requires confirmation."""
    allowed = _permissions(write=True)
    with database(ctx) as db:
        db.execute("BEGIN")
        now = store.now_utc()
        old = store.get(db, args.id, now) if args.id else None
        proposed = _proposal(args, ctx, old, now, allowed)
        refs = proposed.calendar if proposed else ()
        previous_refs = old.calendar if old and "calendar_list" in allowed else ()
        calendar = _calendar_details(ctx, refs, previous_refs)
        task_ids = proposed.tasks if proposed else ()
        previous_ids = old.tasks if old and "task_list" in allowed else ()
        tasks = store.task_details(db, task_ids, previous_ids)
        if proposed:
            _check_active(proposed, now)
            duplicate = store.duplicate(db, proposed, now)
            if duplicate:
                return duplicate

    audience = ctx.options.get("_home_principal")
    sharing = (
        f"Shared with all linked chats and groups for {audience}."
        if audience
        else "Shared with sessions using this Daily store."
    )
    question = {
        "save": "Save this episode for future chats?",
        "correct": "Correct this saved episode?",
        "forget": "Forget this episode?",
    }
    lines = [question[args.action], sharing]
    if old:
        lines.extend(["Current record", _preview(old, tasks, calendar)])
    if proposed:
        lines.extend(["Proposed record", _preview(proposed, tasks, calendar)])
    else:
        lines.append(
            "Remove the episode and links. Tasks, events, transcripts, traces and backups remain."
        )
    if ctx.confirm is None or not await ctx.confirm("\n".join(lines)):
        raise ToolError("episode update declined")
    # Re-open the calendar after approval, before acquiring the SQLite write
    # lock. The two stores publish separately, so reads revalidate as well.
    if _calendar_details(ctx, refs, previous_refs) != calendar:
        raise ToolError(
            "linked calendar changed during approval, inspect and try again"
        )
    with database(ctx) as db:
        store.start_write(db)
        now = store.now_utc()
        if old and store.get(db, old.id, now) != old:
            raise ToolError("episode changed during approval, read it again")
        if store.task_details(db, task_ids, previous_ids) != tasks:
            raise ToolError(
                "linked task changed during approval, inspect and try again"
            )
        if proposed:
            _check_active(proposed, now)
            duplicate = store.duplicate(db, proposed, now)
            if duplicate:
                return duplicate
        return store.publish(
            db, old, proposed, now, ctx.session_id, dispatch_source_seq.get()
        )
