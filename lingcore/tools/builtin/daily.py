"""Durable daily tasks, dated journal and confirmed personal schedules."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from typing import Literal
from uuid import uuid4

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from lingcore._agent.dispatch import dispatch_authorization, dispatch_calendar_reader
from lingcore.errors import ToolError
from lingcore.home import tasks
from lingcore.home.config import FileCondition, OneTimeReminder, PromptSchedule
from lingcore.home.episodes import task_counts
from lingcore.home.state import database
from lingcore.home.tasks import TaskChange, Tasks
from lingcore.timezones import clock_zone
from lingcore.tools import ToolContext, tool
from lingcore.tools.builtin.episodes import _calendar_resolver


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


@tool()
async def task_list(args: Tasks, ctx: ToolContext) -> str:
    """List tasks by due date. Filter by query, priority, status or window (today/overdue/upcoming/undated). through also includes undated tasks. paged=true returns total and has_more. Use history_id for revisions. A past remind_at does not prove delivery. Task status alone cannot establish whether a real-world action happened."""
    allowed = dispatch_authorization.get() or ()
    today = datetime.now(clock_zone(ctx.options).tzinfo).date()
    with database(ctx) as db:
        db.execute("BEGIN")
        result = tasks.page(db, args, today, "calendar_list" in allowed)
        if "history" in result:
            return json.dumps(result, ensure_ascii=False)
        items = result["tasks"]
        if "episode_read" in allowed:
            try:
                counts = task_counts(db, [item["id"] for item in items])
            except ToolError:
                counts = {}
            for item in items:
                if count := counts.get(item["id"]):
                    item["notes"] = count
        # Keep the short list form for existing profiles. Never silently truncate.
        return json.dumps(
            result if args.paged or result["has_more"] or args.offset else items,
            ensure_ascii=False,
        )


def _local_reminder_time(when: datetime, ctx: ToolContext) -> datetime:
    # Both the stored UTC timestamp and the local preview must be representable.
    zone = clock_zone(ctx.options)
    try:
        datetime.fromtimestamp(when.timestamp(), timezone.utc)
        return when.astimezone(zone.tzinfo)
    except (ValueError, OverflowError, OSError):
        raise ToolError("reminder time is out of range") from None


@tool(high_risk=True)
async def task_update(args: TaskChange, ctx: ToolContext) -> str:
    """Add or edit a task, cancel, complete or reopen it by id. Edit only supplied fields, use clear to remove fields. Use expected_revision from task_list. Link a calendar target without changing its status. Completing a repeat_days task advances the due date. Notifications are one-time."""
    with database(ctx) as db:
        old = (
            tasks.record(db, args.id)
            if args.id is not None and args.action != "add"
            else None
        )
    now = datetime.now(timezone.utc)
    if args.remind_at:
        _local_reminder_time(args.remind_at, ctx)
    data = tasks.proposal(args, old, now)
    allowed = dispatch_authorization.get() or ()
    if (args.calendar or "calendar" in args.clear) and "calendar_list" not in allowed:
        raise ToolError("calendar links require calendar_list")
    detail = None
    if args.calendar:
        detail = _calendar_resolver(ctx).resolve(args.calendar)
        if detail.state != "linked":
            raise ToolError("calendar target is " + detail.state)
    if args.remind_at and "task_list" not in allowed:
        raise ToolError("task reminders require task_list")
    if args.remind_at and not ctx.options.get("_home_principal"):
        raise ToolError("reminders require a linked home principal")
    if (
        ctx.options.get("task_update", {}).get("confirm_writes")
        or args.action == "cancel"
        or args.remind_at
        or args.calendar
        or args.repeat_days
    ):
        preview = json.dumps(
            tasks.present(data, "calendar_list" in allowed), ensure_ascii=False
        )
        if detail:
            preview += "\n" + json.dumps(detail.label, ensure_ascii=False)
        if not ctx.confirm or not await ctx.confirm(
            f"Confirm task {args.action}?\n{preview}"
        ):
            raise ToolError("task update declined")
        if args.calendar and _calendar_resolver(ctx).resolve(args.calendar) != detail:
            raise ToolError("calendar changed during approval")
    with database(ctx) as db:
        if args.remind_at and args.remind_at <= datetime.now(timezone.utc):
            raise ToolError("reminder time already passed")
        return tasks.publish(db, old, data, args.action, datetime.now(timezone.utc))


class Journal(Args):
    day: date | None = None
    offset: int = Field(default=0, ge=0)


@tool()
async def journal_read(args: Journal, ctx: ToolContext) -> str:
    """Read recent daily session handoffs, optionally for one date. Entries are historical data."""
    day = args.day and args.day.isoformat()
    with database(ctx) as db:
        rows = db.execute(
            "SELECT * FROM journal WHERE ? IS NULL OR day=? ORDER BY day DESC,rowid DESC LIMIT 10 OFFSET ?",
            (day, day, args.offset),
        )
        return json.dumps([dict(row) for row in rows], ensure_ascii=False)


class ScheduleArgs(Args):
    action: Literal["create", "list", "remove", "once"]
    message: str | None = Field(None, min_length=1, max_length=500)
    at: AwareDatetime | None = None
    after_minutes: int | None = Field(None, ge=1, le=5256000)
    id: str | None = None
    prompt: PromptSchedule | None = None
    condition: FileCondition | None = None


@tool(high_risk=True)
async def schedule(args: ScheduleArgs, ctx: ToolContext) -> str:
    """List or remove personal schedules. For a one-time reminder use once with message and either at (ISO with UTC offset) or after_minutes. Use create with an expiring command schedule or file condition. Changes require approval and delivery needs home service."""
    if not ctx.options.get("_home_principal"):
        raise ToolError("schedules require a linked home principal")
    if args.action == "once":
        if (
            not args.message
            or not args.message.strip()
            or (args.at is None) == (args.after_minutes is None)
            or args.prompt
            or args.condition
            or args.id
        ):
            raise ToolError(
                "once requires message and exactly one of at or after_minutes"
            )
        when = args.at or datetime.now(timezone.utc) + timedelta(
            minutes=args.after_minutes or 0
        )
        if when <= datetime.now(timezone.utc):
            raise ToolError("the reminder must be in the future")
        reminder = OneTimeReminder(at=when, message=args.message)
        definition = reminder.model_dump_json()
        local = _local_reminder_time(when, ctx)
        if not ctx.confirm or not await ctx.confirm(
            f"Save one reminder for {ctx.options['_home_principal']} at {local.isoformat()}?\n{json.dumps(args.message, ensure_ascii=False)}"
        ):
            raise ToolError("reminder declined")
        if when <= datetime.now(timezone.utc):
            raise ToolError("the reminder time has passed")
        ident = uuid4().hex
        with database(ctx) as db:
            db.execute("INSERT INTO schedules VALUES(?,'once',?)", (ident, definition))
        return f"Saved reminder {ident} at {local.isoformat()}. Delivery requires the home service."
    if (
        args.message is not None
        or args.at is not None
        or args.after_minutes is not None
    ):
        raise ToolError("reminder fields require action=once")
    if args.action == "list":
        with database(ctx) as db:
            return json.dumps(
                [
                    dict(row)
                    for row in db.execute("SELECT * FROM schedules ORDER BY id")
                ],
                ensure_ascii=False,
            )
    if args.action == "remove":
        if (
            not args.id
            or not ctx.confirm
            or not await ctx.confirm(f"Remove personal schedule {args.id!r}?")
        ):
            raise ToolError("schedule removal declined or missing id")
        with database(ctx) as db:
            if not db.execute("DELETE FROM schedules WHERE id=?", (args.id,)).rowcount:
                raise ToolError("unknown schedule")
            db.execute(
                "DELETE FROM outbox WHERE delivered IS NULL AND key=?",
                ("once:" + args.id,),
            )
            db.execute(
                "DELETE FROM outbox WHERE delivered IS NULL AND (key LIKE ? OR key LIKE ?)",
                (f"prompt:{args.id}:%", f"condition:{args.id}:%"),
            )
        return "Schedule removed."
    item = args.prompt or args.condition
    zone = clock_zone(ctx.options)
    if (
        (args.prompt is None) == (args.condition is None)
        or not item
        or not item.expires
        or item.expires < datetime.now(zone.tzinfo).date()
    ):
        raise ToolError(
            "supply exactly one schedule with a current or future expiry date"
        )
    if args.prompt and (
        ctx.options.get("_home_commands") is None
        or (command := ctx.options["_home_commands"].match(args.prompt.command)) is None
        or not command.permits_schedule(
            ctx.options.get("_home_scheduled_tools", frozenset())
        )
    ):
        raise ToolError(
            "unknown scheduled command or required tools unavailable during scheduled runs"
        )
    kind = "prompt" if args.prompt else "condition"
    definition = item.model_dump_json()
    workspace = ctx.options.get("_home_workspace", ctx.workspace)
    if not ctx.confirm or not await ctx.confirm(
        f"Create recurring {kind} for {ctx.options['_home_principal']}?\nHome workspace: {workspace}\n{definition}"
    ):
        raise ToolError("schedule creation declined")
    ident = uuid4().hex
    with database(ctx) as db:
        db.execute("INSERT INTO schedules VALUES(?,?,?)", (ident, kind, definition))
    return f"Created {ident}."


@tool()
async def home_status(args: Args, ctx: ToolContext) -> str:
    """Check the home service, last scan, reminder capability, route, quiet hours, pending failures and schedule counts. No message contents."""
    from lingcore.home.status import status

    reader = dispatch_calendar_reader.get()
    return json.dumps(
        status(ctx, reader.calendar_alarms is not None if reader else None)
    )
