"""Apply a validated set of text file edits under one workspace."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, Field

from lingcore.changes import FileChanges
from lingcore.errors import ToolError
from lingcore.paths import ConfinedDirectory, PathEscapeError, confined_directory
from lingcore.tools import ToolContext, tool

MAX_FILE_BYTES = 4 * 1024 * 1024


class MultiPatchArgs(BaseModel):
    patch: str = Field(
        min_length=1,
        max_length=1024 * 1024,
        description="A *** Begin Patch / *** End Patch block with Add File, Update File (optional Move to), and Delete File sections. Prefix hunk lines with space, +, or -.",
    )


@dataclass(frozen=True)
class _Line:
    text: str
    ending: str


def _source_lines(text: str) -> list[_Line]:
    # str.splitlines also splits Unicode line/paragraph separators and form
    # feeds inside source literals. Only LF is a patch line delimiter.
    pieces = text.split("\n")
    rows = [
        _Line(piece[:-1], "\r\n") if piece.endswith("\r") else _Line(piece, "\n")
        for piece in pieces[:-1]
    ]
    if pieces[-1]:
        rows.append(_Line(pieces[-1], ""))
    return rows


def _find_context(lines: list[_Line], old: list[str], cursor: int, at_end: bool) -> int:
    # Prefer exact matches, then tolerate ASCII whitespace drift. Never rewrite
    # matched context with the patch's whitespace; retain its original bytes.
    for normalize in (lambda s: s, lambda s: s.rstrip(" \t"), lambda s: s.strip(" \t")):
        start = max(cursor, len(lines) - len(old)) if at_end else cursor
        if len(lines) - start < len(old):
            continue
        remaining = (
            "\n" + "\n".join(normalize(line.text) for line in lines[start:]) + "\n"
        )
        needle = "\n" + "\n".join(map(normalize, old)) + "\n"
        pos = remaining.find(needle)
        if pos >= 0 and (not at_end or pos + len(needle) == len(remaining)):
            if remaining.find(needle, pos + 1) >= 0:
                raise ToolError("Hunk context must match uniquely")
            return start + remaining.count("\n", 0, pos)
    raise ToolError("Hunk context not found; found 0 matches")


def _updated(original: str, body: list[str]) -> str:
    lines = _source_lines(original)
    newline = "\r\n" if original.count("\r\n") > original.count("\n") / 2 else "\n"
    cursor, index, hunks = 0, 0, 0
    while index < len(body):
        header = body[index].removesuffix("\r")
        anchor = ""
        if header == "@@" or header.startswith("@@ "):
            anchor = header[3:]
            index += 1
        elif hunks:
            raise ToolError("Subsequent update hunks must start with @@")
        # The first hunk may start directly with context/add/remove lines.
        if anchor:
            cursor = _find_context(lines, [anchor], cursor, False) + 1
        operations: list[tuple[str, str]] = []
        old, at_end = [], False
        while index < len(body) and not body[index].startswith("@@"):
            line = body[index].removesuffix("\r")
            index += 1
            if line == "*** End of File":
                at_end = True
                break
            if line == "":
                line = " "  # A bare empty line is blank context in Codex patches.
            if line[0] not in " +-":
                raise ToolError(
                    "Prefix hunk lines with space (context), + (add), or - (remove)"
                )
            operations.append((line[0], line[1:]))
            if line[0] in " -":
                old.append(line[1:])
        if not operations:
            raise ToolError("Update requires a nonempty hunk")
        position = (
            _find_context(lines, old, cursor, at_end)
            if old
            else (len(lines) if at_end else cursor)
        )
        matched = iter(lines[position : position + len(old)])
        replacement: list[_Line] = []
        for marker, text in operations:
            if marker == "+":
                replacement.append(_Line(text, newline))
            else:
                existing = next(matched)
                if marker == " ":
                    replacement.append(existing)
        if (
            replacement
            and lines
            and position + len(old) == len(lines)
            and not lines[-1].ending
        ):
            replacement[-1] = replace(replacement[-1], ending="")
        lines[position : position + len(old)] = replacement
        # Appending after a formerly unterminated last line needs a separator.
        lines = [
            replace(line, ending=newline)
            if not line.ending and i < len(lines) - 1
            else line
            for i, line in enumerate(lines)
        ]
        cursor = position + len(replacement)
        hunks += 1
    if not hunks:
        raise ToolError("Update requires at least one hunk")
    return "".join(line.text + line.ending for line in lines)


@dataclass
class Change:
    before: bytes | None
    after: bytes | None
    mode: int | None
    before_mode: int | None = None
    staged: str = ""
    backup: str = ""


def _relative(value: str) -> Path:
    path = Path(value)
    if not path.name or path.is_absolute() or ".." in path.parts or "\0" in value:
        raise ToolError(f"expected a workspace-relative file path: {value!r}")
    return path


def _read(base: Path, path: Path) -> tuple[bytes | None, int | None]:
    try:
        with confined_directory(base, path.parent) as directory:
            if directory.entry_exists(path.name):
                data, info = directory.read_regular_with_stat(
                    path.name, max_bytes=MAX_FILE_BYTES
                )
                return data, info.st_mode & 0o777
    except FileNotFoundError:
        pass
    return None, None


def _plan(base: Path, patch: str) -> tuple[dict[Path, Change], list[str]]:
    lines = patch.replace("\r\n", "\n").strip("\n").split("\n")
    if len(lines) < 3 or lines[0] != "*** Begin Patch" or lines[-1] != "*** End Patch":
        raise ToolError("Expected *** Begin Patch and *** End Patch markers")
    changes: dict[Path, Change] = {}
    labels: list[str] = []
    index = 1
    source_bytes = 0
    while index < len(lines) - 1:
        header, separator, value = lines[index].partition(": ")
        if not separator or header not in (
            "*** Add File",
            "*** Update File",
            "*** Delete File",
        ):
            raise ToolError("Expected Add File, Update File, or Delete File")
        path = _relative(value)
        if path in changes:
            raise ToolError(f"duplicate patch path: {path}")
        before, mode = _read(base, path)
        source_bytes += len(before or b"")
        if source_bytes > 32 * 1024 * 1024 or len(changes) >= 128:
            raise ToolError("split this patch into smaller sets of files")
        index += 1
        destination = None
        if header == "*** Update File" and lines[index].startswith("*** Move to: "):
            destination = _relative(lines[index].removeprefix("*** Move to: "))
            index += 1
        start = index
        while index < len(lines) - 1 and not lines[index].startswith(
            ("*** Add File:", "*** Update File:", "*** Delete File:")
        ):
            index += 1
        body = lines[start:index]
        if header == "*** Add File":
            if before is not None or any(not line.startswith("+") for line in body):
                raise ToolError(
                    f"Add needs a new file and lines starting with +: {path}"
                )
            after = "".join(line[1:] + "\n" for line in body).encode()
        elif header == "*** Delete File":
            if before is None or body:
                raise ToolError(f"Delete needs an existing file and no hunks: {path}")
            after = None
        else:
            if before is None:
                raise ToolError(f"Update needs an existing file: {path}")
            original = before.decode("utf-8")
            after = (
                _updated(original, body) if body or destination is None else original
            ).encode()
            if destination is not None:
                if (
                    destination == path
                    or destination in changes
                    or _read(base, destination)[0] is not None
                ):
                    raise ToolError(f"Move needs a new destination: {destination}")
                changes[destination] = Change(None, after, mode)
                after = None
        changes[path] = Change(before, after, mode)
        labels.append(
            f"{header[4:]}: {path}" + (f" -> {destination}" if destination else "")
        )
    if any(parent in changes for path in changes for parent in path.parents):
        raise ToolError("patch paths overlap as parent and child")
    if any(
        change.after is not None and len(change.after) > MAX_FILE_BYTES
        for change in changes.values()
    ):
        raise ToolError("patched file exceeds the file size limit")
    return changes, labels


def _temp(
    stack: ExitStack, directory: ConfinedDirectory, data: bytes, mode: int | None
) -> str:
    name = f".lingcore-patch-{uuid4().hex}"
    with directory.open_exclusive(
        name, mode=0o644 if mode is None else 0o600
    ) as stream:
        stack.callback(directory.unlink, name, missing_ok=True)
        stream.write(data)
        if mode is not None:
            os.fchmod(stream.fileno(), mode)
    return name


@contextmanager
def locked_workspace(base: Path) -> Iterator[None]:
    """Serialize multi-file writes and checkpoint restores in this checkout."""
    try:
        import fcntl
    except ImportError:
        raise ToolError(
            "Workspace file locking is unavailable on this platform."
        ) from None

    with confined_directory(base) as root:
        fcntl.flock(root._fd, fcntl.LOCK_EX)
        root.ensure_anchored()
        yield


def commit_files(
    base: Path, changes: dict[Path, Change], journal: FileChanges | None = None
) -> None:
    """Stage a checked write set and roll it back on installation failure."""
    with ExitStack() as stack:
        parents: dict[Path, ConfinedDirectory] = {}
        for path, change in changes.items():
            if path.parent not in parents:
                parents[path.parent] = stack.enter_context(
                    confined_directory(base, path.parent, create=True)
                )
            directory = parents[path.parent]
            if change.after is not None:
                change.staged = _temp(stack, directory, change.after, change.mode)
            if change.before is not None:
                old_mode = (
                    change.before_mode
                    if change.before_mode is not None
                    else change.mode
                )
                change.backup = _temp(stack, directory, change.before, old_mode)

        committed = []
        try:
            for path, change in changes.items():
                directory = parents[path.parent]
                directory.ensure_anchored()
                if change.before is None:
                    directory.link_new(change.staged, path.name)
                else:
                    if change.before_mode is not None:
                        data, info = directory.read_regular_with_stat(
                            path.name, max_bytes=MAX_FILE_BYTES
                        )
                        if info.st_mode & 0o777 != change.before_mode:
                            raise ToolError(
                                f"file permissions changed before restore: {path}"
                            )
                        matches = data == change.before
                    else:
                        matches = directory.same_bytes(path.name, change.before)
                    if not matches:
                        raise ToolError(
                            f"file changed before patch could commit: {path}"
                        )
                    if change.after is None:
                        directory.unlink(path.name)
                    else:
                        directory.replace(change.staged, path.name)
                committed.append(path)
        except BaseException:
            for path in reversed(committed):
                change = changes[path]
                directory = parents[path.parent]
                directory.ensure_anchored()
                if change.after is None:
                    directory.link_new(change.backup, path.name)
                elif directory.same_bytes(path.name, change.after):
                    if change.before is None:
                        directory.unlink(path.name)
                    else:
                        directory.replace(change.backup, path.name)
            raise
        if journal is not None:
            for path, change in changes.items():
                journal.written(
                    path, change.before, change.after, change.mode, parents[path.parent]
                )


def _apply(base: Path, patch: str, journal: FileChanges | None = None) -> str:
    with locked_workspace(base):
        changes, labels = _plan(base, patch)
        commit_files(base, changes, journal)
    return "\n".join(labels)


@tool(
    high_risk=True,
    description="Apply one multi-file patch. Add, update, move or delete workspace files. All paths and hunks are checked before edits are installed. Use @@ hunks with unique context.",
)
async def apply_patch(args: MultiPatchArgs, ctx: ToolContext) -> str:
    job = asyncio.create_task(
        asyncio.to_thread(_apply, ctx.workspace, args.patch, ctx.changes)
    )
    try:
        return await asyncio.shield(job)
    except asyncio.CancelledError:
        # Do not leave a background writer running after Stop releases the workspace.
        await asyncio.shield(job)
        raise
    except (OSError, UnicodeError, PathEscapeError) as exc:
        raise ToolError(f"cannot apply patch: {exc}") from None
