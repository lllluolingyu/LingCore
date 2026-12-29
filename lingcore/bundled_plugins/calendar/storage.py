"""Atomic iCalendar storage shared by interactive tools and the home scheduler."""

from __future__ import annotations

import asyncio
import secrets
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import lingcore
from lingcore.bundled_plugins.calendar.icalendar import Calendar
from lingcore.bundled_plugins.calendar.models import OPTION_PATH, CalendarOptions
from lingcore.errors import ToolError
from lingcore.paths import (
    ConfinedDirectory,
    PathEscapeError,
    confined_directory,
    resolve_confined,
)
from lingcore.timezones import Zone
from lingcore.tools import ToolContext

_PACKAGE_DIR = Path(lingcore.__file__).parent.resolve()
_MAX_FILE_BYTES = 2 * 1024 * 1024
_T = TypeVar("_T")


def _calendar_file(ctx: ToolContext, options: CalendarOptions) -> tuple[Path, Path]:
    """``(base, relative file)`` for the profile's calendar, confined like memory."""
    raw = Path(options.path)
    if raw.suffix.lower() != ".ics":
        raise ToolError(f"{OPTION_PATH}.path must name an .ics file")
    if raw.is_absolute():
        if not options.allow_absolute_path:
            raise ToolError(
                f"{OPTION_PATH}.path is absolute; set allow_absolute_path: true "
                "to permit this"
            )
        base, full = raw.parent.resolve(), raw.parent.resolve() / raw.name
    else:
        if ctx.profile_dir is None:
            raise ToolError("the calendar needs a profile directory")
        base = ctx.profile_dir.resolve()
        try:
            full = resolve_confined(base, raw)
        except PathEscapeError:
            raise ToolError(
                f"{OPTION_PATH}.path escapes the profile directory: {options.path}"
            ) from None
    if full.is_relative_to(_PACKAGE_DIR):
        raise ToolError(
            "cannot keep the calendar inside the installed package directory; "
            f"set {OPTION_PATH}.path to an absolute path outside it"
        )
    return base, full.relative_to(base)


def _read(directory: ConfinedDirectory, name: str) -> Calendar:
    try:
        payload = directory.read_regular(name, max_bytes=_MAX_FILE_BYTES)
    except PathEscapeError as exc:
        if isinstance(exc.__cause__, FileNotFoundError):
            return Calendar()
        raise
    try:
        return Calendar.parse(payload.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise ToolError(
            f"{name} is not a valid UTF-8 iCalendar file, so it was left "
            "unchanged; fix or move it"
        ) from None


def _publish(directory: ConfinedDirectory, name: str, payload: bytes) -> None:
    if len(payload) > _MAX_FILE_BYTES:
        raise ToolError(
            f"the calendar would exceed {_MAX_FILE_BYTES // (1024 * 1024)} MiB; "
            "remove old events first"
        )
    part = f".{name}.{secrets.token_hex(8)}.part"
    try:
        with directory.open_exclusive(part, mode=0o600) as handle:
            handle.write(payload)
        directory.replace(part, name)
    finally:
        directory.unlink(part, missing_ok=True)


async def _change(
    ctx: ToolContext,
    options: CalendarOptions,
    zone: Zone,
    edit: Callable[[Calendar], _T],
) -> tuple[_T, Path]:
    """Apply ``edit`` to the calendar under its lock and publish the result."""
    base, rel = _calendar_file(ctx, options)
    try:
        with confined_directory(
            base, rel.parent, create=True, permissions=0o700
        ) as directory:
            with directory.open_lock_file(rel.name + ".lock") as lock:
                while not lock.try_acquire():
                    await asyncio.sleep(0.05)
                calendar = _read(directory, rel.name)
                result = edit(calendar)
                _publish(directory, rel.name, calendar.render(zone))
    except (PathEscapeError, OSError) as exc:
        raise ToolError(f"cannot safely update the calendar: {exc}") from None
    return result, base / rel


def _load(ctx: ToolContext, options: CalendarOptions) -> tuple[Calendar, Path]:
    base, rel = _calendar_file(ctx, options)
    try:
        with confined_directory(base, rel.parent) as directory:
            return _read(directory, rel.name), base / rel
    except FileNotFoundError:
        return Calendar(), base / rel
    except (PathEscapeError, OSError) as exc:
        raise ToolError(f"cannot safely read the calendar: {exc}") from None
