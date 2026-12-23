"""Local change accounting. Before images never enter model messages or events."""

from __future__ import annotations

import asyncio
import difflib
import hashlib
import threading
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from lingcore._workspace_scan import Sample, scan
from lingcore.paths import ConfinedDirectory, PathEscapeError

MAX_FILE = 4 * 1024 * 1024
MAX_TURN = 32 * 1024 * 1024
MAX_FILES = 256


def digest(data: bytes | None) -> str | None:
    return hashlib.sha256(data).hexdigest() if data is not None else None


class RestoreFile(BaseModel):
    """The earliest original and the identity required before restoring it."""

    model_config = ConfigDict(
        ser_json_bytes="base64", val_json_bytes="base64", extra="forbid"
    )
    original: bytes | None = Field(max_length=MAX_FILE)
    original_mode: int | None = Field(ge=0, le=0o777)
    expected: str | None = Field(pattern=r"^[a-f0-9]{64}$")
    expected_mode: int | None = Field(ge=0, le=0o777)


class Checkpoint(BaseModel):
    model_config = ConfigDict(extra="forbid")
    workspace: str
    files: dict[str, RestoreFile] = Field(default_factory=dict, max_length=MAX_FILES)
    incomplete: bool = False
    external: bool = False


@dataclass(frozen=True, slots=True)
class Summary:
    path: str
    kind: str
    counts: tuple[int, int] | None
    external: bool = False


def summarize(
    path: str, before: bytes | None, after: bytes | None, *, external: bool = False
) -> Summary:
    kind = "A" if before is None else "D" if after is None else "M"
    old, new = before or b"", after or b""
    return Summary(path, kind, _line_counts(old, new), external)


def _line_counts(old: bytes, new: bytes) -> tuple[int, int] | None:
    # Bound both allocation and quadratic work. Preserve line endings so a
    # change to the last newline counts. Trim equal ends before matching to
    # handle a one-line change even in a large file with repeated lines.
    if b"\x00" in old or b"\x00" in new:
        return None
    if sum(data.count(b"\n") + data.count(b"\r") for data in (old, new)) > 50_000:
        return None
    a, b = old.splitlines(keepends=True), new.splitlines(keepends=True)
    start, stop = 0, min(len(a), len(b))
    while start < stop and a[start] == b[start]:
        start += 1
    end = 0
    while start + end < stop and a[-end - 1] == b[-end - 1]:
        end += 1
    a, b = a[start : len(a) - end], b[start : len(b) - end]
    if not a or not b:
        return len(b), len(a)
    if len(a) * len(b) > 2_000_000:
        return None
    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
    common = sum(m.size for m in matcher.get_matching_blocks())
    return len(b) - common, len(a) - common


@dataclass(slots=True)
class _Edit:
    before: bytes | None
    after: bytes | None
    old_mode: int | None
    new_mode: int | None


class FileChanges:
    """One turn's verified builtin writes, including worker-thread patches."""

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace.resolve()
        self._edits: dict[Path, _Edit] = {}
        self._bytes = 0
        self._lock = threading.Lock()
        self.incomplete = False
        self._scan_lock = asyncio.Lock()
        self._baseline: Sample | None = None
        self._prior: dict[Path, bytes | None] = {}
        self.partial_scan = False

    def previous(
        self, directory: ConfinedDirectory, path: Path
    ) -> tuple[bytes | None, int | None] | None:
        """Capture a write_file overwrite before O_TRUNC. Never impede the write."""
        try:
            if not directory.entry_exists(path.name):
                return None, None
            data, info = directory.read_regular_with_stat(path.name, max_bytes=MAX_FILE)
            return data, info.st_mode & 0o777
        except (OSError, PathEscapeError):
            self.incomplete = True
            return None

    def record(
        self,
        path: Path,
        before: bytes | None,
        after: bytes | None,
        old_mode: int | None,
        new_mode: int | None,
    ) -> None:
        with self._lock:
            existing = self._edits.get(path)
            if existing is not None:
                if existing.after != before or existing.new_mode != old_mode:
                    # Someone else edited this file between our two writes.
                    self.incomplete = True
                    return
                self._bytes -= len(existing.before or b"") + len(existing.after or b"")
                before, old_mode = existing.before, existing.old_mode
                del self._edits[path]
            if (before, old_mode) == (after, new_mode):
                return
            size = len(before or b"") + len(after or b"")
            if (
                max(len(before or b""), len(after or b"")) > MAX_FILE
                or self._bytes + size > MAX_TURN
                or len(self._edits) >= MAX_FILES
                or (before is None) != (old_mode is None)
                or (after is None) != (new_mode is None)
            ):
                self.incomplete = True
                return
            self._bytes += size
            self._edits[path] = _Edit(before, after, old_mode, new_mode)

    def written(
        self,
        path: Path,
        before: bytes | None,
        after: bytes | None,
        mode: int | None,
        directory: ConfinedDirectory,
    ) -> None:
        try:
            new_mode = None
            if after is not None:
                current, info = directory.read_regular_with_stat(
                    path.name, max_bytes=MAX_FILE
                )
                if current != after:
                    self.incomplete = True
                    return
                new_mode = info.st_mode & 0o777
            self.record(
                path, before, after, mode if before is not None else None, new_mode
            )
        except (OSError, PathEscapeError):
            self.incomplete = True

    async def observe_external(self) -> None:
        # One bounded scan only on turns that actually launch commands. These
        # changes may include concurrent edits and never enter a restore plan.
        async with self._scan_lock:
            if self._baseline is None:
                self._baseline = await asyncio.to_thread(scan, self.workspace)
                with self._lock:
                    self._prior = {
                        path: edit.before for path, edit in self._edits.items()
                    }

    def finish(self) -> tuple[Checkpoint, list[Summary]]:
        checkpoint = Checkpoint(
            workspace=str(self.workspace),
            incomplete=self.incomplete,
            external=self._baseline is not None,
        )
        rows: dict[Path, Summary] = {}
        for path, edit in self._edits.items():
            checkpoint.files[str(path)] = RestoreFile(
                original=edit.before,
                original_mode=edit.old_mode,
                expected=digest(edit.after),
                expected_mode=edit.new_mode,
            )
            rows[path] = summarize(str(path), edit.before, edit.after)
        if self._baseline is not None:
            self._merge_observed(rows, self._baseline, scan(self.workspace))
        return checkpoint, [rows[path] for path in sorted(rows)]

    def _merge_observed(
        self, rows: dict[Path, Summary], baseline: Sample, current: Sample
    ) -> None:
        self.partial_scan = baseline.partial or current.partial
        for path in sorted(set(current.files) | set(baseline.files)):
            if path in baseline.skipped or path in current.skipped:
                continue
            # Running out of room for file bytes does not mean the directory
            # listing is incomplete. Avoid false additions/deletions only
            # where we might actually have missed the other side.
            if (current.incomplete_listing and path not in current.files) or (
                baseline.incomplete_listing and path not in baseline.files
            ):
                continue
            # The first shell snapshot may follow one or more direct edits.
            # Report the net result once, without adopting a shell write into
            # the restore plan, even if it overwrote a tracked file.
            old = self._prior.get(path, baseline.files.get(path))
            new = current.files.get(path)
            edit = self._edits.get(path)
            if old == new and not (edit and edit.old_mode != edit.new_mode):
                rows.pop(path, None)
                continue
            if edit and (edit.before, edit.after) == (old, new):
                continue
            if len(rows) >= MAX_FILES and path not in rows:
                self.partial_scan = True
                break
            rows[path] = summarize(str(path), old, new, external=True)
