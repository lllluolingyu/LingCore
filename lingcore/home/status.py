"""Read-only service and delivery diagnostics. Never expose route identities or messages."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lingcore.home.state import database
from lingcore.paths import PathEscapeError, confined_directory
from lingcore.timezones import clock_zone
from lingcore.tools import ToolContext

if TYPE_CHECKING:
    from lingcore.config import AgentProfile


def settings_for(profile: AgentProfile, principal: str) -> dict[str, Any]:
    """Carry only this principal's delivery settings into the scoped profile."""
    assert profile.home is not None
    person = profile.home.principals[principal]
    return {
        "route": person.notify.split(":")[0],
        "prompts": {
            name: dict(job.model_dump(mode="json"), command=job.command.split()[0])
            for name, job in person.prompts.items()
        },
        "delivery_attempts": profile.home.delivery_attempts,
        "quiet_hours": [t.isoformat() for t in person.quiet_hours]
        if person.quiet_hours
        else None,
        "alarms": person.alarms and "calendar_list" in profile.initial_tool_set(),
        "expiry": [job.expires for job in person.prompts.values()]
        + [rule.expires for rule in person.conditions.values()],
        "interval": profile.home.tick_seconds,
    }


def service_state(root: Path | None) -> str:
    if root is None:
        return "unknown"
    try:
        import fcntl

        with confined_directory(root, Path(".lingcore/home")) as directory:
            with directory.open_regular("service.lock") as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError:
                    return "running"
                return "offline"
    except FileNotFoundError:
        return "offline"
    except (OSError, PathEscapeError, ImportError) as exc:
        return "offline" if isinstance(exc.__cause__, FileNotFoundError) else "unknown"


def status(ctx: ToolContext, supports_alarms: bool | None) -> dict[str, Any]:
    settings = ctx.options.get("_home_status")
    if not settings:
        return {"service": "not configured for this principal"}
    now = datetime.now(timezone.utc)
    today = now.astimezone(clock_zone(ctx.options).tzinfo).date()
    expiries = list(settings["expiry"])
    with database(ctx) as db:
        checkpoint = dict(
            db.execute(
                "SELECT key,value FROM checkpoint WHERE key IN ('cursor','calendar_available')"
            )
        )
        for row in db.execute("SELECT definition FROM schedules"):
            end = json.loads(row[0]).get("expires")
            expiries.append(date.fromisoformat(end) if end else None)
        pending = db.execute(
            "SELECT count(*) FROM outbox WHERE delivered IS NULL"
        ).fetchone()[0]
        failed = db.execute("SELECT count(*) FROM delivery_failures").fetchone()[0]
        paused = db.execute(
            "SELECT count(*) FROM delivery_failures WHERE attempts>=?",
            (settings.get("delivery_attempts", 8),),
        ).fetchone()[0]
    expired = sum(end is not None and end < today for end in expiries)
    last = (
        datetime.fromtimestamp(float(checkpoint["cursor"]), timezone.utc)
        if "cursor" in checkpoint
        else None
    )
    if supports_alarms is None:
        scanning = "unknown"
    elif not supports_alarms:
        scanning = "unsupported"
    else:
        scanning = "enabled" if settings["alarms"] else "disabled"
    last_alarm_scan = checkpoint.get("calendar_available", "unknown")
    if scanning != "enabled":
        last_alarm_scan = scanning
    elif last_alarm_scan == "disabled":
        last_alarm_scan = "unknown"
    return {
        "service": service_state(ctx.profile_dir),
        "last_scan": last.isoformat() if last else None,
        "scan_recent": bool(
            last
            and 0 <= (now - last).total_seconds() <= max(90, 3 * settings["interval"])
        ),
        "notification_route": settings["route"],
        "quiet_hours": settings["quiet_hours"],
        "calendar_alarm_scanning": scanning,
        "last_alarm_scan": last_alarm_scan,
        "pending_notifications": pending,
        "pending_after_failure": failed,
        "paused_deliveries": paused,
        "active_schedules": len(expiries) - expired,
        "expired_schedules": expired,
        "delivery_history": "unknown",
        "notice": "Pending counts only describe the current queue. You cannot tell whether any notifications were sent or received.",
    }
