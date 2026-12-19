"""memory — persistent, profile-scoped agent memory.

Stores key/value entries as ``## key`` sections in a Markdown file that lives
in the profile directory (not the workspace).  LayeredComposer frames the core as data and optionally
pins it to a session. This tool handles explicit reads and atomic updates.

Security constraints enforced here:
- Relative paths are confined to profile_dir (no ``../`` escape).
- Absolute paths require ``allow_absolute_path: true`` in options.
- Writing into an installed package directory is blocked.
- ``max_bytes`` is enforced on the *final* file content after each write.
- Duplicate keys are rejected on ``remember``; missing keys on ``modify``/``forget``.
"""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from uuid import uuid4
from weakref import WeakValueDictionary

from pydantic import BaseModel, ConfigDict, Field

from lingcore.core_memory import (
    Entry,
    MemoryOptions,
    active_entries,
    entry,
    memory_date,
    memory_directory,
    read_entries,
    sections,
)
from lingcore.errors import ConfigError, ToolError
from lingcore.paths import PathEscapeError
from lingcore.search_text import search_text
from lingcore.tools import ToolContext, ToolPolicy, tool

# The installed package root — writing memory there is forbidden.
_PACKAGE_DIR = Path(__file__).parent.parent.parent.resolve()

# --------------------------------------------------------------------------- #
# Path resolution                                                              #
# --------------------------------------------------------------------------- #


def _resolve_memory_path(ctx: ToolContext, opts: MemoryOptions) -> Path:
    raw = opts.path

    if raw.is_absolute():
        if not opts.allow_absolute_path:
            raise ConfigError(
                "memory path is absolute; set allow_absolute_path: true to permit this"
            )
        resolved = raw
    else:
        if ctx.profile_dir is None:
            raise ToolError(
                "memory tool requires a profile directory (profile_dir not set)"
            )
        resolved = ctx.profile_dir.resolve() / raw
        if ".." in raw.parts or not resolved.is_relative_to(ctx.profile_dir.resolve()):
            raise ConfigError(f"memory path escapes profile directory: {raw}")

    # Block writes into the installed package tree — for relative paths (which
    # resolve against a profile dir that may sit inside the package) *and*
    # absolute ones (allow_absolute_path must not become a package-write hole).
    try:
        resolved.resolve().relative_to(_PACKAGE_DIR)
    except ValueError:
        return resolved  # not under _PACKAGE_DIR — good
    raise ToolError(
        "cannot write memory into the installed package directory; "
        "set an explicit absolute path outside it, "
        "e.g. path: ${HOME}/.local/state/lingcore/memory.md"
    )


# --------------------------------------------------------------------------- #
# Section helpers                                                              #
# --------------------------------------------------------------------------- #


def _valid_key(key: str | None) -> bool:
    return bool(key and key == key.strip() and key.isprintable() and len(key) <= 256)


def _parse(text: str, *, allow_preamble: bool = False) -> dict[str, str]:
    """Reads can skip unkeyed prose. Writes must never silently drop it."""
    entries: dict[str, str] = {}
    for key, body in sections(text):
        if key is None and allow_preamble:
            continue
        if key is None or not _valid_key(key) or key in entries or "\x00" in body:
            raise ToolError(
                "memory has ambiguous sections; repair or archive the original before updating"
            )
        entries[key] = body
    return entries


def _serialise(entries: dict[str, str]) -> str:
    if not entries:
        return ""
    return "\n\n".join(f"## {k}\n{v}" for k, v in entries.items()) + "\n"


# --------------------------------------------------------------------------- #
# Tool                                                                         #
# --------------------------------------------------------------------------- #


# Confirmation may span a human wait. Serialize local writers across event
# loops, leaving the OS file lock free for other processes until commit.
_write_locks: WeakValueDictionary[Path, threading.Lock] = WeakValueDictionary()
_write_locks_guard = threading.Lock()


@asynccontextmanager
async def _write_turn(path: Path) -> AsyncIterator[None]:
    with _write_locks_guard:
        lock = _write_locks.get(path)
        if lock is None:
            lock = threading.Lock()
            _write_locks[path] = lock
    while not lock.acquire(blocking=False):
        await asyncio.sleep(0.025)
    try:
        yield
    finally:
        lock.release()


class _Lookup(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key: str | None = Field(None, description="Exact key for a full entry.")
    query: str | None = Field(
        None,
        min_length=1,
        max_length=256,
        description="Literal keyword in keys or text.",
    )
    offset: int = Field(
        0, ge=0, description="Use the returned offset for the next page."
    )


class ReadMemory(_Lookup):
    action: Literal["read"]


class MemoryArgs(_Lookup):
    action: Literal["remember", "forget", "modify", "read"]
    key: str | None = Field(
        None, description="Exact section heading. Required for writes."
    )
    content: str | None = Field(None, description="Lasting user fact or preference.")
    pinned: bool | None = Field(
        None,
        description="Prioritize in the prompt on request. Omit to keep the current setting.",
    )


_READ = "Read lasting user facts and preferences. List keys with previews, filter by query, or give an exact key for the full entry."


def _write_guidance(authorized: frozenset[str]) -> str:
    guidance = ""
    if "episode_update" in authorized:
        guidance += " Use episode_update for dated decisions, reasons and outcomes."
    if "task_update" in authorized:
        guidance += " Use task_update for commitments."
    if "write_file" in authorized:
        guidance += " Keep long notes in workspace files."
    return guidance


@tool(
    description=(
        _READ + " Remember new entries, modify text or pin status, or forget a key."
    ),
    policy=ToolPolicy(
        describe=_write_guidance,
        read_only_args=ReadMemory,
        read_only_description=_READ,
        read_only_error="this command can only read memory",
    ),
)
async def memory(args: MemoryArgs, ctx: ToolContext) -> str:
    try:
        return await _memory(args, ctx)
    except (OSError, UnicodeError, ValueError, ConfigError, PathEscapeError) as exc:
        raise ToolError(f"memory: {exc}") from exc


def _read(args: MemoryArgs, text: str, ctx: ToolContext) -> str:
    if args.content is not None or args.pinned is not None:
        raise ToolError("read takes only key, query and offset")
    today = memory_date(ctx.options.get("clock", {}).get("timezone"))
    if args.key is not None:
        if args.query is not None:
            raise ToolError("give key or query, not both")
        body = _parse(text, allow_preamble=True).get(args.key)
        item = entry(args.key, body, today) if body is not None else None
        if item is None or item.expired:
            raise ToolError(f"key {args.key!r} not found")
        end = args.offset + 4000
        more = f"\nContinue with offset={end}." if end < len(item.text) else ""
        return f"## {item.key}\n{item.text[args.offset : end]}{more}"
    query = search_text(args.query or "").strip()
    if args.query is not None and not query:
        raise ToolError("give a nonempty query or omit it")
    matches = [
        e
        for e in active_entries(text, today)
        if e.key is not None
        and (query in search_text(e.key) or query in search_text(e.text))
    ]
    if not matches:
        return "(no matching entries)" if query else "(memory is empty)"
    page = matches[args.offset : args.offset + 10]
    rows = [{"key": e.key, "pinned": e.pinned, "preview": e.text[:100]} for e in page]
    end = args.offset + len(page)
    return json.dumps(
        {"entries": rows, "next_offset": end if end < len(matches) else None},
        ensure_ascii=False,
    )


async def _memory(args: MemoryArgs, ctx: ToolContext) -> str:
    opts = MemoryOptions.parse(ctx.options.get("memory", {}))
    path = _resolve_memory_path(ctx, opts)
    if args.action != "read":
        if not _valid_key(args.key):
            raise ToolError(
                "memory key must be a single printable heading of 1–256 characters"
            )
        if args.query is not None or args.offset:
            raise ToolError("query and offset are only for read")
        if args.content is not None and (
            not args.content.strip()
            or any(
                line.startswith(("## ", "<!-- entry "))
                for line in args.content.splitlines()
            )
            or "\x00" in args.content
        ):
            raise ToolError(
                "memory body cannot be blank or contain a section heading, metadata or NUL"
            )
    with memory_directory(path, ctx.profile_dir, create=True) as directory:
        if args.action == "read":
            return _read(args, read_entries(directory, path.name, opts.read_limit), ctx)

        async with _write_turn(directory.path / path.name):
            existing = read_entries(directory, path.name, opts.read_limit)
            new_content, prompt = _update(args, ctx, existing, opts)
            if opts.confirm_writes:
                if ctx.confirm is None or not await ctx.confirm(prompt):
                    raise ToolError("memory update declined")

            # No model or human wait under the inter-process file lock.
            with directory.open_lock_file(path.name + ".lock") as lock:
                while not lock.try_acquire():
                    await asyncio.sleep(0.025)
                current = read_entries(directory, path.name, opts.read_limit)
                if current != existing:
                    if opts.confirm_writes:
                        raise ToolError(
                            "memory changed during approval; inspect and try again"
                        )
                    if args.key is not None and _parse(current).get(args.key) != _parse(
                        existing
                    ).get(args.key):
                        raise ToolError(
                            f"memory entry {args.key!r} changed during update; inspect and try again"
                        )
                    new_content, _ = _update(args, ctx, current, opts)
                temporary = ".memory-" + uuid4().hex
                try:
                    with directory.open_exclusive(temporary, mode=0o600) as handle:
                        handle.write(new_content.encode())
                    lock.ensure_anchored()
                    directory.replace(temporary, path.name)
                finally:
                    directory.unlink(temporary, missing_ok=True)
                return f"{args.action}: {args.key!r} ok"


def _check_size(content: str, existing: str, max_bytes: int) -> None:
    size = len(content.encode())
    if size > max_bytes and size >= len(existing.encode()):
        raise ToolError(
            f"memory file would exceed max_bytes ({max_bytes}); "
            "shorten the entry or use forget to free space first"
        )


def _preview(item: Entry) -> str:
    return json.dumps({"text": item.text, "pinned": item.pinned}, ensure_ascii=False)


def _update(
    args: MemoryArgs, ctx: ToolContext, existing: str, opts: MemoryOptions
) -> tuple[str, str]:
    entries = _parse(existing)
    key = args.key
    if key is None:
        raise ToolError(f"action {args.action!r} requires a key")
    today = memory_date(ctx.options.get("clock", {}).get("timezone"))
    old = entry(key, entries[key], today) if key in entries else None
    if old and old.dated and args.action != "forget":
        raise ToolError(
            f"key {key!r} is a dated entry. Use forget first to reuse this key for a lasting fact."
        )
    if args.action == "remember" and old:
        raise ToolError(f"key {key!r} already exists; use modify to update it")
    if args.action != "remember" and not old:
        raise ToolError(f"key {key!r} not found")

    prompt = f"{args.action} persistent memory entry {key!r}?"
    expired = [
        k for k, body in entries.items() if k != key and entry(k, body, today).expired
    ]
    if expired:
        for k in expired:
            del entries[k]
        # Measure growth against the surviving file so an oversized new
        # entry cannot use expired bytes to qualify as a shrinking edit.
        existing = _serialise(entries)
        prompt += f"\nAlso remove {len(expired)} expired memory {'entry' if len(expired) == 1 else 'entries'}."
    if old:
        prompt += "\nBefore " + _preview(old)
    if args.action == "forget":
        if args.content is not None or args.pinned is not None:
            raise ToolError("forget takes only a key")
        del entries[key]
        prompt += "\nSession snapshots refresh on next use. Conversation history, traces and backups remain."
    else:
        content = args.content
        if content is None:
            if old is None:
                raise ToolError("remember requires content")
            if args.pinned is None:
                raise ToolError("modify requires content or a change to pinned status")
            content = old.text
        pinned = args.pinned if args.pinned is not None else bool(old and old.pinned)
        item = Entry(
            key,
            content.strip("\n"),
            old.identity if old else uuid4().hex,
            pinned,
        )
        prompt += "\nAfter " + _preview(item)
        entries[key] = item.text
        if opts.metadata or pinned or opts.freeze_per_session:
            stamp = {
                "id": item.identity,
                "updated": today.isoformat(),
                "source": ctx.session_id,
                "pinned": pinned,
            }
            entries[key] = "<!-- entry " + json.dumps(stamp) + " -->\n" + item.text
    updated = _serialise(entries)
    _check_size(updated, existing, opts.max_bytes)
    return updated, prompt
