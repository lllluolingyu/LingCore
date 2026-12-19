"""Calendar spans intersecting one civil day in the user's clock zone."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from typing import Any

from lingcore._agent.dispatch import dispatch_authorization
from lingcore.bundled_plugins.calendar.alarms import alarm_offsets
from lingcore.bundled_plugins.calendar.icalendar import Calendar, subscription_id
from lingcore.bundled_plugins.calendar.links import linkable_scopes, original
from lingcore.bundled_plugins.calendar.models import _UTC, _key
from lingcore.bundled_plugins.calendar.recurrence import _listable, occurrences
from lingcore.errors import ToolError
from lingcore.timezones import Zone, clock_zone
from lingcore.tools import ToolContext


def day_view(ctx: ToolContext, calendar: Calendar, zone: Zone, day: date) -> str:
    clock = clock_zone(ctx.options)
    if day in (date.min, date.max):
        raise ToolError("agenda day outside supported range")
    tomorrow = day + timedelta(days=1)
    now = datetime.now(_UTC)
    records = calendar.events(zone)
    scopes = linkable_scopes(records)
    show_refs = "episode_read" in (dispatch_authorization.get() or ())
    alarms = alarm_offsets(records)
    partial = calendar.feeds_missing or any(event is None for _, event in records)
    spans: list[tuple[bool, datetime, datetime, dict[str, Any]]] = []
    for event in _listable([event for _, event in records if event]):
        if event.uncertain_identity:
            # An ordinary imported appointment is still visible using the
            # calendar's fallback zone. Its absolute timing is unverified.
            partial = True
            if event.recurring or event.is_override:
                continue
        if not event.expandable or event.range_override:
            partial = True
            continue
        timed = isinstance(event.start, datetime)
        # An all-day DATE keeps its calendar date. A timed interval is
        # compared to the two local midnights, including 23/25 hour days.
        boundary = clock if timed else zone
        items, cut = occurrences(
            event, zone, (_key(day, boundary), _key(tomorrow, boundary))
        )
        partial |= cut
        offsets = alarms.get((event.uid, event.recurrence_id))
        for start, end in items:
            begin, finish = _key(start, zone), _key(end, zone)
            entry: dict[str, Any] = {
                "title": event.title[:200],
                "start": begin.astimezone(clock.tzinfo).isoformat()
                if timed
                else start.isoformat(),
                "end": finish.astimezone(clock.tzinfo).isoformat()
                if timed
                else end.isoformat(),
                "timing": (
                    "upcoming"
                    if begin > now
                    else "elapsed"
                    if finish <= now
                    else "in_progress"
                )
                if timed
                else "all_day",
                "attendance": "unknown",
                "saved_alarm_minutes": sorted(offsets) if offsets else [],
                "event_alarm_state": "unknown"
                if offsets is None
                else "saved"
                if offsets
                else "no_supported_alarm",
                "conflict": False,
            }
            if subscription_id(event.uid):
                entry.update(
                    source="subscription",
                    read_only=True,
                    event_alarm_state="unknown",
                    alarm_scan="unsupported: read-only subscription",
                )
            if offsets is None:
                entry["alarm_scan"] = "unsupported: missing or ambiguous event identity"
            if event.uncertain_identity:
                entry.update(
                    timing="unknown", conflict=None, assumed_timezone=zone.name
                )
            if event.location:
                entry["location"] = event.location[:160]
            repeating = event.recurring or event.is_override
            if scopes.get(event.uid or "") == ("series" if repeating else "event"):
                entry["id"] = event.uid
                if show_refs:
                    entry["scope"] = "occurrence" if repeating else "event"
                    if repeating:
                        entry["occurrence"] = original(event, start)
            else:
                entry["memory_link"] = "unresolved"
            spans.append((timed, begin, finish, entry))
    spans.sort(key=lambda x: (x[0], x[1], x[2]))
    shown = spans[:60]
    for i, (timed, start, end, entry) in enumerate(shown):
        if timed and end > start and entry["conflict"] is not None:
            for other, begin, finish, previous in shown[:i]:
                if (
                    other
                    and previous["conflict"] is not None
                    and begin < finish
                    and finish > start
                ):
                    previous["conflict"] = entry["conflict"] = True
    return json.dumps(
        dict(
            date=day.isoformat(),
            timezone=clock.name,
            calendar_timezone=zone.name,
            as_of=now.astimezone(clock.tzinfo).isoformat(),
            events=[x[3] for x in shown],
            coverage="incomplete"
            if partial or len(spans) > len(shown)
            else "local_only",
            omitted=None if partial else len(spans) - len(shown),
            notice="Saved data only. End is exclusive. External availability, attendance and alarm delivery are unknown. This calendar section covers only event alarms.",
        ),
        ensure_ascii=False,
    )
