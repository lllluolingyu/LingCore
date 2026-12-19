"""Principal-local read-only subscriptions. Never merge remote text into the writable file."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from urllib.parse import urlsplit

import httpx

from lingcore.bundled_plugins.calendar.icalendar import (
    Calendar,
    _kind,
    _properties,
    _split,
    _stored,
)
from lingcore.bundled_plugins.calendar.models import parse_calendar_options
from lingcore.errors import ToolError
from lingcore.home.config import Principal
from lingcore.home.state import database
from lingcore.timezones import Zone
from lingcore.tools import ToolContext

_LOG = logging.getLogger(__name__)
_REFRESH = 900


async def _download(url: str) -> str:
    from lingcore.tools.builtin.web import _build_request, _read_capped, _vet_url

    url = urlsplit(url)._replace(scheme="https").geturl()
    target = await _vet_url(url, allow_private_hosts=False)
    if target.non_public or not target.pinned:
        raise ToolError("subscription requires public HTTPS")
    async with httpx.AsyncClient(
        timeout=10, trust_env=False, follow_redirects=False
    ) as client:
        request = _build_request(client, url, target.pinned)
        response = await client.send(request, stream=True)
        try:
            if response.status_code != 200:
                raise ToolError("subscription unavailable")
            raw = await _read_capped(response, 2 * 1024 * 1024 + 1)
            if len(raw) > 2 * 1024 * 1024 or not raw.strip():
                raise ToolError("invalid subscription size")
            return raw.decode("utf-8")
        finally:
            await response.aclose()


def _snapshot(source: str, text: str, zone: Zone) -> str:
    """Validate once at refresh and cache only normalized, alarm-free events."""
    if not text.strip() or "\0" in text:
        raise ValueError("invalid calendar")
    incoming = Calendar.parse(text)
    result: list[list[str]] = []
    for component in incoming.components:
        if _kind(component) != "VEVENT":
            continue
        uid = _properties(component).get("UID", ({}, ""))[1].strip()
        if not uid:
            raise ValueError("missing subscription UID")
        ident = hashlib.sha256((source + "\x00" + uid).encode()).hexdigest()
        clean = ["BEGIN:VEVENT", "UID:feed-" + ident]
        depth = 0
        for line in component[1:-1]:
            key = _split(line)[0]
            if key == "BEGIN":
                depth += 1
            elif key == "END":
                depth -= 1
            elif not depth and key != "UID":
                clean.append(line)
        if len(result) >= 2000:
            raise ValueError("too many subscription events")
        clean.append("END:VEVENT")
        if _stored(clean, zone) is None:
            raise ValueError("invalid subscription event")
        result.append(clean)
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))


async def refresh_feeds(ctx: ToolContext, person: Principal) -> None:
    sources = person.feed_ids()
    with database(ctx) as db:
        for name, source in db.execute(
            "SELECT name,source FROM calendar_feeds"
        ).fetchall():
            if sources.get(name) != source:
                db.execute("DELETE FROM calendar_feeds WHERE name=?", (name,))
    for name, url in person.calendar_feeds.items():
        try:
            async with asyncio.timeout(20):
                text = await _download(url)
            _, zone = parse_calendar_options(ctx.options)
            payload = await asyncio.to_thread(_snapshot, sources[name], text, zone)
            with database(ctx) as db:
                db.execute(
                    "INSERT OR REPLACE INTO calendar_feeds VALUES(?,?,?,?)",
                    (name, sources[name], time.time(), payload),
                )
        except Exception as exc:
            _LOG.warning(
                "Calendar subscription %s unavailable (%s)", name, type(exc).__name__
            )


async def poll_feeds(ctx: ToolContext, person: Principal) -> None:
    while True:
        try:
            await refresh_feeds(ctx, person)
        except ToolError:
            _LOG.warning("Calendar subscription cache unavailable")
        await asyncio.sleep(_REFRESH)


def with_feeds(local: Calendar, ctx: ToolContext) -> Calendar:
    sources = ctx.options.get("_calendar_feeds")
    if not sources:
        return local
    calendars = Calendar(local.properties, local.components.copy())
    with database(ctx) as db:
        for name, source in sources.items():
            row = db.execute(
                "SELECT payload,fetched FROM calendar_feeds WHERE name=? AND source=?",
                (name, source),
            ).fetchone()
            if not row or time.time() - row["fetched"] > 2 * _REFRESH:
                calendars.feeds_missing = True
                continue
            calendars.components.extend(json.loads(row["payload"]))
    return calendars
