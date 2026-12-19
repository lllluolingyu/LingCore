"""Validate cancellation scope before preview, then recheck the file under lock."""

from __future__ import annotations

from lingcore._agent.dispatch import dispatch_authorization
from lingcore.bundled_plugins.calendar.icalendar import (
    Calendar,
    _properties,
    subscription_id,
)
from lingcore.bundled_plugins.calendar.links import _group, original, selector
from lingcore.bundled_plugins.calendar.models import (
    RemoveArgs,
    parse_calendar_options,
)
from lingcore.bundled_plugins.calendar.patching import (
    _occurrence_component,
    _revision_fields,
    _rewrite_component,
)
from lingcore.bundled_plugins.calendar.recurrence import _entry
from lingcore.bundled_plugins.calendar.storage import _change, _load
from lingcore.errors import ToolError
from lingcore.home.episodes import linked_summaries
from lingcore.home.state import database
from lingcore.tools import ToolContext


async def remove_events(args: RemoveArgs, ctx: ToolContext) -> str:
    options, zone = parse_calendar_options(ctx.options)
    calendar, _ = _load(ctx, options)
    wanted = {uid.strip() for uid in args.ids}
    if any(subscription_id(uid) for uid in wanted):
        raise ToolError("subscription events are read-only")
    if "" in wanted:
        raise ToolError("calendar event IDs cannot be blank")
    missing = sorted(wanted - calendar.uids())
    if missing:
        raise ToolError(
            "no event with id " + ", ".join(missing) + " (nothing was removed)"
        )
    records = calendar.events(zone)
    before: list[list[str]] = []
    removed: list[str] = []
    notes: list[str] = []
    cancelled: list[str] | None = None
    replace: list[str] | None = None
    allowed = dispatch_authorization.get() or ()
    for uid in sorted(wanted):
        matches = [
            (lines, event)
            for lines, event in records
            if _properties(lines).get("UID", ({}, ""))[1].strip() == uid
        ]
        before.extend(lines for lines, _ in matches)
        masters = [(lines, e) for lines, e in matches if e and not e.is_override]
        if len(masters) != 1 or any(e is None for _, e in matches):
            raise ToolError("ambiguous or unreadable calendar event (nothing changed)")
        component, event = masters[0]
        recurring = event.recurring or len(matches) > 1
        if recurring and args.scope not in {"series", "occurrence"}:
            raise ToolError(
                "choose scope=series or scope=occurrence for a repeating event"
            )
        if not recurring and args.scope in {"series", "occurrence"}:
            raise ToolError("this scope requires a recurring event")
        ref = None
        if args.occurrence:
            group = _group([e for _, e in matches])
            if group is None or event.cancelled:
                raise ToolError("cannot cancel an ambiguous or unsupported occurrence")
            source, begin = _occurrence_component(
                component, event, args.occurrence, zone
            )
            ref = selector(begin, event.floating)
            for lines, override in matches:
                if (
                    override
                    and override.is_override
                    and original(override, override.start) == ref
                ):
                    if override.cancelled:
                        raise ToolError("occurrence already cancelled")
                    replace = source = lines
                    event = override
            if replace is None:
                from lingcore.bundled_plugins.calendar.icalendar import _stored

                instance = _stored(source, zone)
                if instance is None:
                    raise ToolError("cannot read occurrence")
                event = instance
            cancelled = _rewrite_component(
                source,
                {**_revision_fields(source), "STATUS": ["STATUS:CANCELLED"]},
                alarms=[],
            )
        removed.append(_entry(event, event.start, event.end, zone))
        if "episode_read" in allowed and "calendar_list" in allowed:
            with database(ctx) as db:
                notes.extend(linked_summaries(db, uid, ref))

    if args.scope in {"series", "occurrence"} or notes:
        scope = {
            "series": "entire series including all exceptions",
            "occurrence": "only this occurrence",
        }.get(args.scope or "", "selected events")
        preview = [f"Remove {scope}?", *removed]
        if notes:
            preview.extend(["These saved notes will remain as history:", *notes])
        if not ctx.confirm or not await ctx.confirm("\n".join(preview)):
            raise ToolError("calendar removal declined")

    def apply(latest: Calendar) -> None:
        current = [
            lines
            for lines, _ in latest.events(zone)
            if _properties(lines).get("UID", ({}, ""))[1].strip() in wanted
        ]
        if sorted(current) != sorted(before):
            raise ToolError("calendar changed during approval, inspect and try again")
        if cancelled is None:
            latest.components = [c for c in latest.components if c not in current]
        elif replace is None:
            latest.components.append(cancelled)
        else:
            latest.components[latest.components.index(replace)] = cancelled

    await _change(ctx, options, zone, apply)
    noun = "occurrence" if cancelled else ("event" if len(wanted) == 1 else "events")
    return "\n".join([f"Removed {len(wanted)} {noun} from the calendar:", *removed])
