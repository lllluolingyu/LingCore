"""Typed references into a single read of the principal's local calendar."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Literal, Protocol, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from lingcore.bundled_plugins.calendar.icalendar import (
    Stored,
    _properties,
    subscription_id,
)
from lingcore.bundled_plugins.calendar.models import _UTC, _key, parse_calendar_options
from lingcore.bundled_plugins.calendar.recurrence import _span, expand_occurrences
from lingcore.bundled_plugins.calendar.storage import _load
from lingcore.errors import ToolError
from lingcore.tools import ToolContext


def selector(value: date | datetime, floating: bool) -> str:
    if not isinstance(value, datetime):
        return "date:" + value.isoformat()
    if floating:
        return "floating:" + value.replace(tzinfo=None).isoformat()
    return "instant:" + value.astimezone(_UTC).isoformat().replace("+00:00", "Z")


def original(event: Stored, start: date | datetime) -> str:
    if event.recurrence_id is not None:
        return selector(event.recurrence_id, event.recurrence_floating)
    return selector(start, event.floating)


def _parse(text: str) -> date | datetime:
    kind, _, value = text.partition(":")
    if kind == "date":
        return date.fromisoformat(value)
    moment = datetime.fromisoformat(value)
    if (
        kind not in {"instant", "floating"}
        or (moment.tzinfo is None) != (kind == "floating")
        or "T" not in value
        or moment.microsecond
    ):
        raise ValueError("use the original typed selector from calendar_list")
    return moment


def _valid_uid(uid: str) -> bool:
    return (
        uid.isprintable()
        and uid == uid.strip()
        and len(json.dumps(uid, ensure_ascii=False).encode()) <= 194
    )


class CalendarLink(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    type: Literal["calendar"]
    id: str = Field(min_length=1, max_length=192)
    scope: Literal["event", "series", "occurrence"]
    occurrence: str | None = Field(
        default=None,
        max_length=48,
        description="For occurrence only, copy the date:, floating: or instant: selector from calendar_list.",
    )

    @field_validator("occurrence")
    @classmethod
    def canonical_selector(cls, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            return selector(_parse(value), value.startswith("floating:"))
        except (ValueError, OverflowError):
            raise ValueError(
                "use the original typed selector from calendar_list"
            ) from None

    @model_validator(mode="after")
    def validate_link(self) -> Self:
        if not _valid_uid(self.id):
            raise ValueError("use a calendar UID of at most 192 encoded bytes")
        if (self.scope == "occurrence") != (self.occurrence is not None):
            raise ValueError("provide occurrence only for scope=occurrence")
        return self

    @property
    def key(self) -> tuple[str, str, str]:
        return self.id, self.scope, self.occurrence or ""

    def series(self) -> CalendarLink:
        return CalendarLink(type="calendar", id=self.id, scope="series")


@dataclass(frozen=True)
class Resolution:
    state: Literal["linked", "detached", "unresolved"]
    label: str = ""
    revision: str = ""


@dataclass(frozen=True)
class _Group:
    master: Stored
    overrides: dict[str, Stored]

    @property
    def repeating(self) -> bool:
        return self.master.recurring or bool(self.overrides)


def _group(events: list[Stored | None]) -> _Group | None:
    """Validate all components before listing or resolving a selector."""
    masters = [e for e in events if e and not e.is_override]
    if len(masters) != 1:
        return None
    master = masters[0]
    overrides: dict[str, Stored] = {}
    for event in events:
        if (
            event is None
            or event.uncertain_identity
            or event.range_override
            or not event.expandable
        ):
            return None
        if not event.is_override:
            continue
        rid = event.recurrence_id
        if (
            event.recurring
            or rid is None
            or event.recurrence_floating != master.floating
            or isinstance(rid, datetime) != isinstance(master.start, datetime)
        ):
            return None
        key = original(event, event.start)
        if key in overrides:
            return None
        overrides[key] = event
    return _Group(master, overrides)


def _groups(
    records: Iterable[tuple[list[str], Stored | None]],
    revisions: dict[str, str] | None = None,
) -> dict[str, _Group | None]:
    groups: dict[str, list[Stored | None]] = {}
    components: dict[str, list[list[str]]] = {}
    for lines, event in records:
        # Unreadable VEVENTs and cancellations still affect UID validity.
        uid = event.uid if event else _properties(lines).get("UID", ({}, ""))[1].strip()
        if not uid:
            continue
        groups.setdefault(uid, []).append(event)
        if revisions is not None:
            components.setdefault(uid, []).append(lines)
    if revisions is not None:
        for uid, parts in components.items():
            revisions[uid] = hashlib.sha256(json.dumps(parts).encode()).hexdigest()
    return {uid: _group(events) for uid, events in groups.items()}


def linkable_scopes(
    records: Iterable[tuple[list[str], Stored | None]],
) -> dict[str, str]:
    """Scopes supported by the complete UID groups behind listed spans."""
    return {
        uid: "series" if group.repeating else "event"
        for uid, group in _groups(records).items()
        if group and not group.master.cancelled and _valid_uid(uid)
    }


class CalendarLinkResolver(Protocol):
    """One read of the calendar provider selected by the agent."""

    def prepare(self, links: Iterable[CalendarLink]) -> None: ...

    def resolve(self, link: CalendarLink) -> Resolution: ...


class UnavailableCalendar:
    """Default for an authorized reader without link verification support."""

    def prepare(self, links: Iterable[CalendarLink]) -> None:
        """Optionally batch the upcoming resolutions."""

    def resolve(self, link: CalendarLink) -> Resolution:
        return Resolution("unresolved")


class CalendarResolver:
    """Lazy per-call snapshot. Never assume that incomplete expansion means absence."""

    def __init__(self, ctx: ToolContext):
        self.ctx = ctx
        self._groups: dict[str, _Group | None] = {}
        self._revisions: dict[str, str] = {}
        self._cache: dict[CalendarLink, Resolution] = {}
        self._pending: dict[str, set[str]] = {}
        self._loaded = False
        self._failed = False

    def _load(self) -> None:
        self._loaded = True
        try:
            options, self.zone = parse_calendar_options(self.ctx.options)
            calendar, _ = _load(self.ctx, options)
            from lingcore.bundled_plugins.calendar.feeds import with_feeds

            calendar = with_feeds(calendar, self.ctx)
            self._feeds_missing = calendar.feeds_missing
            self._groups = _groups(calendar.events(self.zone), self._revisions)
        except (ToolError, ValueError, OverflowError):
            self._failed = True

    def prepare(self, links: Iterable[CalendarLink]) -> None:
        """Group selectors so a series is expanded once per batch, not per note."""
        for link in links:
            if link.occurrence and link not in self._cache:
                self._pending.setdefault(link.id, set()).add(link.occurrence)

    def resolve(self, link: CalendarLink) -> Resolution:
        if not self._loaded:
            self._load()
        if self._failed:
            return Resolution("unresolved")
        if link not in self._cache:
            try:
                self._cache[link] = self._resolve(link)
            except (ValueError, OverflowError):
                return Resolution("unresolved")
        return self._cache[link]

    def _resolve(self, link: CalendarLink) -> Resolution:
        if link.id not in self._groups:
            return Resolution(
                "unresolved"
                if self._feeds_missing and subscription_id(link.id)
                else "detached"
            )
        group = self._groups[link.id]
        unknown = Resolution("unresolved", revision=self._revisions[link.id])
        absent = Resolution("detached", revision=self._revisions[link.id])
        if group is None:
            return unknown
        master = group.master
        if master.cancelled or group.repeating == (link.scope == "event"):
            return absent

        def found(event: Stored, start: date, end: date) -> Resolution:
            label = f"{event.title} · {_span(start, end, self.zone)} ({self.zone.name})"
            return Resolution("linked", label, self._revisions[link.id])

        if link.occurrence is None:
            return found(master, master.start, master.end)
        overrides = group.overrides
        if override := overrides.get(link.occurrence):
            if override.cancelled:
                return absent
            return found(override, override.start, override.end)
        pending = self._pending.pop(link.id, set()) | {link.occurrence}
        pending.difference_update(overrides)
        instants: dict[str, datetime] = {}
        for text in pending:
            when = _parse(text)
            if isinstance(when, datetime) and when.tzinfo is None:
                when = when.replace(tzinfo=self.zone.tzinfo)
            instants[text] = _key(when, self.zone)
        expansion = expand_occurrences(
            master,
            self.zone,
            (
                min(instants.values()),
                max(instants.values()) + timedelta(microseconds=1),
            ),
        )
        by_selector = {
            original(master, begin): (begin, end) for begin, end in expansion.spans
        }
        for text in pending:
            ref = CalendarLink(
                type="calendar", id=link.id, scope="occurrence", occurrence=text
            )
            span = by_selector.get(text)
            if span is not None:
                self._cache[ref] = found(master, *span)
            elif expansion.cut and (
                expansion.through is None or instants[text] > expansion.through
            ):
                self._cache[ref] = unknown
            else:
                self._cache[ref] = absent
        return self._cache[link]
