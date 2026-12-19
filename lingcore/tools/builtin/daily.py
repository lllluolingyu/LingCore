"""Durable daily tasks and confirmed personal schedules."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from typing import Literal
from uuid import uuid4

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from lingcore._agent.dispatch import (
    authorized_provider,
    dispatch_authorization,
    dispatch_source_seq,
)
from lingcore.errors import ToolError
from lingcore.home import episodes, tasks
from lingcore.home.config import FileCondition, OneTimeReminder, PromptSchedule
from lingcore.home.episodes import task_counts
from lingcore.home.state import database
from lingcore.home.tasks import TaskChange, Tasks
from lingcore.timezones import clock_zone
from lingcore.tools import Tool, ToolContext, ToolPolicy, tool
from lingcore.tools.builtin.episodes import _calendar_resolver, episode_update


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _notes_description(authorized: frozenset[str]) -> str:
    if "episode_read" not in authorized:
        return ""
    return (
        " 'notes' counts linked episodes. Read them with "
        'episode_read(targets=[{"type":"task","id":"1"}]) using actual IDs.'
    )


@tool(policy=ToolPolicy(describe=_notes_description))
async def task_list(args: Tasks, ctx: ToolContext) -> str:
    """List tasks by due date. archived=true selects archived tasks with status=all. Filter by query, priority, status or window (today/overdue/upcoming/undated). Use window=reminders for outstanding task alerts today. through also includes undated tasks. paged=true returns total and has_more. Use history_id for revisions. A past remind_at does not prove delivery. Task status alone cannot establish whether a real-world action happened."""
    allowed = dispatch_authorization.get() or ()
    zone = clock_zone(ctx.options).tzinfo
    today = datetime.now(zone).date()
    with database(ctx) as db:
        db.execute("BEGIN")
        result = tasks.page(db, args, today, "calendar_list" in allowed, zone)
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


def _linked_decision(raw: dict) -> tuple[Tool, dict] | None:
    if raw.get("decision") is None:
        return None
    return episode_update, dict(action="save", kind="decision", summary=raw["decision"])


@tool(high_risk=True, policy=ToolPolicy(companion=_linked_decision))
async def task_update(args: TaskChange, ctx: ToolContext) -> str:
    """Add or edit a task, cancel, complete or reopen it by id. Edit only supplied fields, use clear to remove fields. Use expected_revision from task_list. Link a calendar target without changing its status. Completing a repeat_days task advances the due date. remind_at is one-time. Use reminder_time for due-relative alerts and repeat_mode=next_future to skip overdue cycles. Archive or unarchive closed tasks by id. On explicit request, add with decision to atomically save a linked reason."""
    with database(ctx) as db:
        old = (
            tasks.record(db, args.id)
            if args.id is not None and args.action != "add"
            else None
        )
    now = datetime.now(timezone.utc)
    if args.remind_at:
        _local_reminder_time(args.remind_at, ctx)
    zone = clock_zone(ctx.options)
    data = tasks.proposal(args, old, now, zone.tzinfo)
    allowed = dispatch_authorization.get() or ()
    if (args.calendar or "calendar" in args.clear) and "calendar_list" not in allowed:
        raise ToolError("calendar links require calendar_list")
    detail = None
    if args.calendar:
        detail = _calendar_resolver(ctx).resolve(args.calendar)
        if detail.state != "linked":
            raise ToolError("calendar target is " + detail.state)
    decision = None
    if args.decision:
        if not {"episode_read", "episode_update", "task_list"}.issubset(allowed):
            raise ToolError(
                "saving a decision requires episode_read, episode_update and task_list"
            )
        decision = episodes.Episode(
            id=uuid4().hex,
            revision=1,
            kind="decision",
            day=now.astimezone(zone.tzinfo).date().isoformat(),
            summary=args.decision.strip(),
            zone=zone.name,
            expires=None,
            tasks=(),
        )
    reminder = data["remind_at"] is not None and (
        not old or old["remind_at"] != data["remind_at"]
    )
    if reminder and "task_list" not in allowed:
        raise ToolError("task reminders require task_list")
    if reminder and not ctx.options.get("_home_principal"):
        raise ToolError("reminders require a linked home principal")
    if (
        ctx.options.get("task_update", {}).get("confirm_writes")
        or args.action in {"cancel", "archive", "unarchive"}
        or decision
        or reminder
        or args.repeat_mode
        or args.reminder_time
        or args.remind_at
        or args.calendar
        or args.repeat_days
    ):
        preview = json.dumps(
            tasks.present(data, "calendar_list" in allowed), ensure_ascii=False
        )
        if detail:
            preview += "\n" + json.dumps(detail.label, ensure_ascii=False)
        if decision:
            preview += (
                "\nAlso save this linked decision indefinitely, shared with all chats using this Daily store?\n"
                + episodes.encode(decision.summary)
            )
        if not ctx.confirm or not await ctx.confirm(
            f"Confirm task {args.action}?\n{preview}"
        ):
            raise ToolError("task update declined")
        if args.calendar and _calendar_resolver(ctx).resolve(args.calendar) != detail:
            raise ToolError("calendar changed during approval")
    with database(ctx) as db:
        if decision:
            episodes.start_write(db)
        stamp = datetime.now(timezone.utc)
        if reminder and data["remind_at"] <= stamp.timestamp():
            raise ToolError("reminder time already passed")
        result = tasks.publish(db, old, data, args.action, stamp)
        if decision:
            linked = replace(decision, tasks=(str(data["id"]),))
            result += "\n" + episodes.publish(
                db, None, linked, stamp, ctx.session_id, dispatch_source_seq.get()
            )
        return result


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

    reader = authorized_provider("calendar_list")
    return json.dumps(
        status(ctx, reader.calendar_alarms is not None if reader else None)
    )


@tool()
async def reminder_list(args: Args, ctx: ToolContext) -> str:
    """List today's local one-time reminders and scheduled command times. Use task_list(window="reminders") for task alerts. Notification delivery and external reminders are unknown."""
    if not ctx.options.get("_home_principal"):
        raise ToolError("reminders require a linked home principal")
    zone = clock_zone(ctx.options).tzinfo
    now = datetime.now(zone)
    day = now.date()
    reminders: list[dict] = []
    with database(ctx) as db:
        db.execute("BEGIN")

        def add(when: datetime, kind: str, label: str) -> None:
            local = when.astimezone(zone)
            if local.date() == day:
                reminders.append(
                    dict(
                        at=local.isoformat(),
                        kind=kind,
                        label=label[:200],
                        state="scheduled"
                        if when.timestamp() > now.timestamp()
                        else "pending",
                    )
                )

        def prompt(ident: str, job: PromptSchedule) -> None:
            if day.weekday() not in job.weekdays or (job.expires and job.expires < day):
                return
            when = datetime.combine(day, job.at, zone).astimezone(timezone.utc)
            if (
                when.timestamp() <= now.timestamp()
                and not db.execute(
                    "SELECT 1 FROM outbox WHERE key=? AND delivered IS NULL",
                    (f"prompt:{ident}:{day}",),
                ).fetchone()
            ):
                return
            add(when, "prompt", job.command.split()[0])

        for name, job in ctx.options.get("_home_status", {}).get("prompts", {}).items():
            prompt("config-" + name, PromptSchedule.model_validate(job))
        for ident, kind, raw in db.execute(
            "SELECT * FROM schedules WHERE kind IN ('once','prompt') ORDER BY id"
        ):
            if kind == "once":
                once = OneTimeReminder.model_validate_json(raw)
                add(once.at, "once", once.message)
            else:
                prompt(ident, PromptSchedule.model_validate_json(raw))
    reminders.sort(key=lambda item: datetime.fromisoformat(item["at"]).timestamp())
    return json.dumps(
        dict(
            day=day.isoformat(),
            items=reminders[:50],
            has_more=len(reminders) > 50,
            delivery_status="unknown",
            external_reminders="unknown",
        ),
        ensure_ascii=False,
    )
