"""Durable daily tasks, dated journal and confirmed personal schedules."""

from __future__ import annotations

import json
from datetime import date, datetime
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from lingcore._agent.dispatch import dispatch_authorization
from lingcore.errors import ToolError
from lingcore.home.config import FileCondition, PromptSchedule
from lingcore.home.episodes import task_counts
from lingcore.home.state import database
from lingcore.timezones import resolve_zone
from lingcore.tools import ToolContext, tool


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Tasks(Args):
    include_done: bool = False
    through: date | None = None
    offset: int = Field(default=0, ge=0)


@tool()
async def task_list(args: Tasks, ctx: ToolContext) -> str:
    """List up to 100 saved tasks by due date, including undated tasks. Open status alone cannot establish whether a real-world action happened."""
    with database(ctx) as db:
        rows = db.execute(
            "SELECT * FROM tasks WHERE (done=0 OR ?) AND (due IS NULL OR ? IS NULL OR due<=?) ORDER BY done,due IS NULL,due,id LIMIT 100 OFFSET ?",
            (
                args.include_done,
                args.through and args.through.isoformat(),
                args.through and args.through.isoformat(),
                args.offset,
            ),
        )
        tasks = [dict(row) for row in rows]
        if "episode_read" in (dispatch_authorization.get() or ()):
            try:
                counts = task_counts(db, [task["id"] for task in tasks])
            except ToolError:
                # A newer episode schema must not make live tasks unavailable.
                counts = {}
            for task in tasks:
                if count := counts.get(task["id"]):
                    task["notes"] = count
        return json.dumps(tasks, ensure_ascii=False)


class TaskChange(Args):
    action: Literal["add", "complete", "reopen"]
    id: int | None = Field(default=None, ge=1)
    title: str | None = Field(default=None, min_length=1, max_length=500)
    due: date | None = None


@tool(high_risk=True)
async def task_update(args: TaskChange, ctx: ToolContext) -> str:
    """Save a commitment (title and optional due date) or mark a task complete/open by id."""
    if ctx.options.get("task_update", {}).get("confirm_writes") and (
        not ctx.confirm
        or not await ctx.confirm(
            f"Update saved task?\n{args.model_dump_json(exclude_none=True)}"
        )
    ):
        raise ToolError("task update declined")
    with database(ctx) as db:
        if args.action == "add":
            if not args.title or not args.title.strip() or args.id is not None:
                raise ToolError("add requires a title and no id")
            cur = db.execute(
                "INSERT INTO tasks(title,due) VALUES(?,?)",
                (args.title.strip(), args.due and args.due.isoformat()),
            )
            return f"Saved task {cur.lastrowid}."
        if args.title is not None or args.due is not None or args.id is None:
            raise ToolError("complete/reopen takes only an id")
        if not db.execute(
            "UPDATE tasks SET done=? WHERE id=?", (args.action == "complete", args.id)
        ).rowcount:
            raise ToolError("unknown task")
        return f"Updated task {args.id}."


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
    action: Literal["create", "list", "remove"]
    id: str | None = None
    prompt: PromptSchedule | None = None
    condition: FileCondition | None = None


@tool(high_risk=True)
async def schedule(args: ScheduleArgs, ctx: ToolContext) -> str:
    """List, create or remove a home schedule. Creation requires confirmation, an expiry date, and one command schedule or workspace file condition."""
    if not ctx.options.get("_home_principal"):
        raise ToolError("schedules require a linked home principal")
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
                "DELETE FROM outbox WHERE delivered IS NULL AND (key LIKE ? OR key LIKE ?)",
                (f"prompt:{args.id}:%", f"condition:{args.id}:%"),
            )
        return "Schedule removed."
    item = args.prompt or args.condition
    zone = resolve_zone(ctx.options.get("clock", {}).get("timezone"))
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
        or ctx.options["_home_commands"].resolve(args.prompt.command, reserved=())
        is None
    ):
        raise ToolError("unknown scheduled command")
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
