"""Discover supported local display alarms, including queued occurrences."""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta, timezone

from lingcore.bundled_plugins.calendar.icalendar import Stored, _key, _split
from lingcore.bundled_plugins.calendar.models import (
    MAX_REMINDER_MINUTES,
    parse_calendar_options,
)
from lingcore.bundled_plugins.calendar.recurrence import _listable, occurrences
from lingcore.bundled_plugins.calendar.storage import _load
from lingcore.tools import ToolContext

UTC = timezone.utc


def alarm_minutes(component: list[str]) -> set[int]:
    # Only display alarms relative to the start. Imported mail, sound and
    # absolute/end-relative alarms have different delivery semantics.
    alarm: dict[str, str] | None = None
    minutes = set()
    for line in component:
        key, params, value = _split(line)
        if key == "BEGIN" and value.upper() == "VALARM":
            alarm = {}
        elif alarm is not None:
            if key == "END" and value.upper() == "VALARM":
                trigger = alarm.get("TRIGGER", "")
                match = re.fullmatch(r"-PT(\d{1,5})M", trigger)
                if alarm.get("ACTION") == "DISPLAY":
                    if trigger == "PT0S":
                        minutes.add(0)
                    elif match and int(match[1]) <= MAX_REMINDER_MINUTES:
                        minutes.add(int(match[1]))
                alarm = None
            elif not params or (key == "TRIGGER" and params == {"RELATED": "START"}):
                alarm[key] = value.upper()
    return minutes


def alarm_offsets(
    records: list[tuple[list[str], Stored | None]],
) -> dict[tuple[str | None, date | datetime | None], set[int] | None]:
    """Use the same unambiguous alarm identities for display and delivery."""
    offsets: dict[tuple[str | None, date | datetime | None], set[int] | None] = {}
    for lines, event in records:
        if (
            not event
            or not event.uid
            or (event.is_override and event.recurrence_id is None)
        ):
            continue
        key = event.uid, event.recurrence_id
        offsets[key] = None if key in offsets else alarm_minutes(lines)
    return offsets


def due_alarms(
    ctx: ToolContext, since: datetime, now: datetime, *, pending: dict[str, float]
) -> dict[str, tuple[float, str]]:
    options, zone = parse_calendar_options(ctx.options)
    calendar, _ = _load(ctx, options)
    records = calendar.events(zone)
    offsets = alarm_offsets(records)
    result = {}
    # Check previously queued alarms at their original fire time, even after
    # an outage longer than the discovery window. Reuse the parsed calendar.
    older: dict[str, set[datetime]] = {}
    for key, fire_time in pending.items():
        if fire_time <= since.timestamp():
            uid = key.removeprefix("alarm:").rsplit(":", 2)[0]
            older.setdefault(uid, set()).add(datetime.fromtimestamp(fire_time, UTC))
    for e in _listable([e for _, e in records if e and e.uid]):
        advances = offsets.get((e.uid, e.recurrence_id))
        if not advances or e.uid is None:
            continue
        windows = [(since, now)]
        windows.extend(
            (fire - timedelta(seconds=1), fire) for fire in older.get(e.uid, set())
        )
        for begin, end in windows:
            window = begin, end + timedelta(minutes=max(advances), microseconds=1)
            for start, _ in occurrences(e, zone, window)[0]:
                instant = _key(start, zone)
                for minutes in advances:
                    fire = instant - timedelta(minutes=minutes)
                    if begin < fire <= end:
                        key = f"alarm:{e.uid}:{instant.timestamp()}:{minutes}"
                        if fire > since or key in pending:
                            result[key] = (
                                fire.timestamp(),
                                f"Calendar reminder · {e.title}\n{instant.astimezone(zone.tzinfo):%Y-%m-%d %H:%M %Z}",
                            )
    return result
