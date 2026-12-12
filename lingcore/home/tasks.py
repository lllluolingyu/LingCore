"""Task state and history for a single Daily principal."""

from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, timedelta, timezone
from typing import Any, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from lingcore.bundled_plugins.calendar.links import CalendarLink
from lingcore.errors import ToolError

Priority = Literal["low", "normal", "high"]


class Tasks(BaseModel):
    model_config = ConfigDict(extra="forbid")
    include_done: bool = False
    through: date | None = None
    query: str | None = Field(None, min_length=1, max_length=128)
    status: Literal["open", "completed", "cancelled", "all"] | None = None
    window: Literal["overdue", "today", "upcoming", "undated"] | None = None
    priority: Priority | None = None
    history_id: int | None = Field(None, ge=1, le=2**63 - 1)
    offset: int = Field(default=0, ge=0, le=2**31 - 1)
    limit: int = Field(default=100, ge=1, le=100)
    paged: bool = False


class TaskChange(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["add", "edit", "complete", "reopen", "cancel"]
    id: int | None = Field(None, ge=1, le=2**63 - 1)
    expected_revision: int | None = Field(None, ge=1)
    title: str | None = Field(None, min_length=1, max_length=500)
    due: date | None = None
    priority: Priority | None = None
    calendar: CalendarLink | None = None
    remind_at: AwareDatetime | None = Field(
        None, description="One notification at this ISO timestamp with UTC offset."
    )
    repeat_days: int | None = Field(None, ge=1, le=366)
    clear: list[Literal["due", "remind_at", "calendar", "repeat_days"]] = Field(
        default_factory=list
    )


_SELECT = """SELECT t.id,title,due,done,coalesce(m.revision,1) revision,
 coalesce(m.priority,'normal') priority,coalesce(m.cancelled,0) cancelled,
 m.calendar,m.remind_at,m.repeat_days
 FROM tasks t LEFT JOIN task_meta m ON m.task_id=t.id"""


def record(db: sqlite3.Connection, key: int) -> dict[str, Any]:
    row = db.execute(_SELECT + " WHERE t.id=?", (key,)).fetchone()
    if not row:
        raise ToolError("unknown task")
    return dict(row)


def reminder_key(task_id: int, when: float) -> str:
    return f"task:{task_id}:{when}"


def present(row: dict[str, Any], show_calendar: bool) -> dict[str, Any]:
    data = {k: v for k, v in row.items() if v is not None}
    if "remind_at" in data:
        try:
            data["remind_at"] = datetime.fromtimestamp(
                data["remind_at"], timezone.utc
            ).isoformat()
        except (ValueError, OverflowError, OSError):
            raise ToolError("reminder time is out of range") from None
    if not show_calendar:
        data.pop("calendar", None)
    elif "calendar" in data:
        data["calendar"] = json.loads(data["calendar"])
    if data.pop("cancelled"):
        # v1 stores use done to hide closed tasks from older clients.
        data.pop("done")
        data["status"] = "cancelled"
    else:
        data["status"] = "completed" if data["done"] else "open"
    return data


def page(
    db: sqlite3.Connection, args: Tasks, today: date, show_calendar: bool
) -> dict[str, Any]:
    if args.history_id is not None:
        if (
            args.query
            or args.window
            or args.through
            or args.status
            or args.include_done
            or args.priority
        ):
            raise ToolError("read history with history_id and pagination only")
        history = db.execute(
            "SELECT action,changed_at,snapshot FROM task_history WHERE task_id=? ORDER BY revision DESC LIMIT ? OFFSET ?",
            (args.history_id, args.limit, args.offset),
        ).fetchall()
        total = db.execute(
            "SELECT count(*) FROM task_history WHERE task_id=?", (args.history_id,)
        ).fetchone()[0]
        return {
            "history": [
                dict(
                    action=x["action"],
                    changed_at=datetime.fromtimestamp(
                        x["changed_at"], timezone.utc
                    ).isoformat(),
                    task=present(json.loads(x["snapshot"]), show_calendar),
                )
                for x in history
            ],
            "total": total,
            "offset": args.offset,
            "has_more": args.offset + len(history) < total,
        }
    filters = [
        {
            "all": "1",
            "open": "done=0 AND cancelled=0",
            "completed": "done=1 AND cancelled=0",
            "cancelled": "cancelled=1",
        }[args.status or ("all" if args.include_done else "open")]
    ]
    params: dict[str, Any] = {
        "today": today.isoformat(),
        "limit": args.limit,
        "offset": args.offset,
    }
    if args.through:
        filters.append("(due IS NULL OR due<=:through)")
        params["through"] = args.through.isoformat()
    if args.query:
        filters.append("instr(casefold(title),:query)>0")
        db.create_function("casefold", 1, str.casefold, deterministic=True)
        params["query"] = args.query.casefold()
    if args.priority:
        filters.append("priority=:priority")
        params["priority"] = args.priority
    if args.window:
        filters.append(
            {
                "overdue": "due<:today",
                "today": "due=:today",
                "upcoming": "due>:today",
                "undated": "due IS NULL",
            }[args.window]
        )
    source = " FROM (" + _SELECT + ") WHERE " + " AND ".join(filters)
    total = db.execute("SELECT count(*)" + source, params).fetchone()[0]
    rows = db.execute(
        "SELECT *"
        + source
        + """ ORDER BY done, due IS NULL,due,
       CASE priority WHEN 'high' THEN 0 WHEN 'normal' THEN 1 ELSE 2 END,id
       LIMIT :limit OFFSET :offset""",
        params,
    )
    # Delivery changes the outbox, never a user revision or history snapshot.
    items = []
    reminders = {}
    for row in rows:
        item = present(dict(row), show_calendar)
        items.append(item)
        if row["remind_at"] is not None:
            reminders[reminder_key(row["id"], row["remind_at"])] = item
    if reminders:
        placeholders = ",".join("?" for _ in reminders)
        for (key,) in db.execute(
            f"SELECT key FROM outbox WHERE delivered IS NOT NULL AND key IN ({placeholders})",
            tuple(reminders),
        ):
            reminders[key].pop("remind_at")
    return {
        "tasks": items,
        "total": total,
        "has_more": args.offset + len(items) < total,
        "offset": args.offset,
    }


def proposal(
    args: TaskChange, old: dict[str, Any] | None, now: datetime
) -> dict[str, Any]:
    changes = args.model_dump(
        exclude_none=True, exclude={"action", "id", "expected_revision", "clear"}
    )
    if args.action == "add":
        if (
            not args.title
            or args.id is not None
            or args.expected_revision
            or args.clear
        ):
            raise ToolError("add requires a title and no id")
        data: dict[str, Any] = dict(
            revision=1,
            done=0,
            cancelled=0,
            priority="normal",
            due=None,
            calendar=None,
            remind_at=None,
            repeat_days=None,
        )
    else:
        if not old:
            raise ToolError("provide a task id")
        if args.expected_revision and args.expected_revision != old["revision"]:
            raise ToolError("task revision changed, read it again")
        data = dict(old, revision=old["revision"] + 1)
        if args.action == "reopen" and not old["done"]:
            raise ToolError("task already open")
        if args.action == "edit":
            if not changes and not args.clear:
                raise ToolError("edit requires changes")
        else:
            if changes or args.clear:
                raise ToolError(
                    "complete/reopen/cancel takes only an id and optional expected_revision"
                )
            if args.action == "complete" and old["done"]:
                raise ToolError("task already closed")
            if args.action == "cancel":
                if old["cancelled"]:
                    raise ToolError("task already cancelled")
                if old["done"]:
                    raise ToolError(
                        "task already completed, reopen it before cancelling"
                    )
            data.update(
                done=int(args.action != "reopen"),
                cancelled=int(args.action == "cancel"),
                remind_at=None,
            )
            if args.action == "complete" and old["repeat_days"]:
                try:
                    data.update(
                        done=0,
                        due=(
                            date.fromisoformat(old["due"])
                            + timedelta(days=old["repeat_days"])
                        ).isoformat(),
                    )
                except OverflowError:
                    raise ToolError("next due date is out of range") from None
    for field in args.clear:
        if field in changes:
            raise ToolError("cannot set and clear the same field")
        data[field] = None
    if args.title is not None:
        changes["title"] = args.title.strip()
        if not changes["title"]:
            raise ToolError("title cannot be blank")
    if args.due:
        changes["due"] = args.due.isoformat()
    if args.calendar:
        changes["calendar"] = args.calendar.model_dump_json(exclude_none=True)
    if args.remind_at:
        if args.remind_at <= now or data["done"]:
            raise ToolError("give a future reminder time for an open task")
        changes["remind_at"] = args.remind_at.timestamp()
    data.update(changes)
    if data["repeat_days"] and not data["due"]:
        raise ToolError("repeating tasks require a due date")
    return data


def publish(
    db: sqlite3.Connection,
    old: dict[str, Any] | None,
    data: dict[str, Any],
    action: str,
    now: datetime,
) -> str:
    db.execute("BEGIN IMMEDIATE")
    if old:
        if record(db, old["id"]) != old:
            raise ToolError("task changed during approval, read it again")
        db.execute(
            "UPDATE tasks SET title=:title,due=:due,done=:done WHERE id=:id", data
        )
        if old["remind_at"] != data["remind_at"] or old["title"] != data["title"]:
            db.execute(
                "DELETE FROM outbox WHERE key LIKE ? AND delivered IS NULL",
                (f"task:{old['id']}:%",),
            )
        if old["revision"] == 1:
            db.execute(
                "INSERT OR IGNORE INTO task_history VALUES(?,1,?,'prior',?)",
                (old["id"], now.timestamp(), json.dumps(old, ensure_ascii=False)),
            )
    else:
        data["id"] = db.execute(
            "INSERT INTO tasks(title,due) VALUES(:title,:due)", data
        ).lastrowid
    db.execute(
        "INSERT OR REPLACE INTO task_meta VALUES(:id,:revision,:priority,:cancelled,:calendar,:remind_at,:repeat_days)",
        data,
    )
    db.execute(
        "INSERT INTO task_history VALUES(?,?,?,?,?)",
        (
            data["id"],
            data["revision"],
            now.timestamp(),
            action,
            json.dumps(data, ensure_ascii=False),
        ),
    )
    if action == "complete" and data["repeat_days"]:
        return f"Completed occurrence of task {data['id']}. Next due {data['due']}."
    return f"{'Updated' if old else 'Saved'} task {data['id']}."
