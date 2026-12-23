"""Local change accounting. Before images never enter model messages or events."""

from __future__ import annotations

import asyncio
import difflib
import hashlib
import threading
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from lingcore._workspace_scan import ABSENT, FileState, Sample, read_state, scan
from lingcore.paths import ConfinedDirectory, PathEscapeError, confined_directory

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
    mode_change: tuple[int, int] | None = None


def summarize(
    path: str,
    before: bytes | None,
    after: bytes | None,
    *,
    external: bool = False,
    old_mode: int | None = None,
    new_mode: int | None = None,
) -> Summary:
    kind = "A" if before is None else "D" if after is None else "M"
    old, new = before or b"", after or b""
    modes = (
        (old_mode, new_mode)
        if old_mode is not None and new_mode is not None and old_mode != new_mode
        else None
    )
    return Summary(path, kind, _line_counts(old, new), external, modes)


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


@dataclass(frozen=True, slots=True)
class _Edit:
    before: FileState
    after: FileState

    def summary(self, path: Path, *, external: bool) -> Summary:
        return summarize(
            str(path),
            self.before.data,
            self.after.data,
            external=external,
            old_mode=self.before.mode,
            new_mode=self.after.mode,
        )

    def restore_file(self) -> RestoreFile:
        return RestoreFile(
            original=self.before.data,
            original_mode=self.before.mode,
            expected=digest(self.after.data),
            expected_mode=self.after.mode,
        )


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
        self.partial_scan = False

    def previous(self, directory: ConfinedDirectory, path: Path) -> FileState | None:
        """Capture a write_file overwrite before O_TRUNC. Never impede the write."""
        try:
            if not directory.entry_exists(path.name):
                return ABSENT
            return read_state(directory, path.name, MAX_FILE)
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
        original = FileState(before, old_mode)
        result = FileState(after, new_mode)
        with self._lock:
            existing = self._edits.get(path)
            if existing is not None:
                if original not in (existing.after, existing.before):
                    # Someone else edited this file between our two writes.
                    self.incomplete = True
                    return
                # A command may already have put the original back.
                self._bytes -= existing.before.size + existing.after.size
                original = existing.before
                del self._edits[path]
            if original == result:
                return
            size = original.size + result.size
            if (
                max(original.size, result.size) > MAX_FILE
                or self._bytes + size > MAX_TURN
                or len(self._edits) >= MAX_FILES
                or (original.data is None) != (original.mode is None)
                or (result.data is None) != (result.mode is None)
            ):
                self.incomplete = True
                return
            self._bytes += size
            self._edits[path] = _Edit(original, result)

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
                current = read_state(directory, path.name, MAX_FILE)
                if current.data != after:
                    self.incomplete = True
                    return
                new_mode = current.mode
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
                baseline = await asyncio.to_thread(scan, self.workspace)
                with self._lock:
                    # The first command can follow edits. Preserve the true
                    # start of the turn, including paths already deleted.
                    for path, edit in self._edits.items():
                        baseline.files[path] = edit.before
                    self._baseline = baseline

    def finish(self) -> tuple[Checkpoint, list[Summary]]:
        baseline = self._baseline
        current = scan(self.workspace) if baseline is not None else None
        checkpoint = Checkpoint(
            workspace=str(self.workspace),
            incomplete=self.incomplete,
            external=baseline is not None,
        )
        rows: dict[Path, Summary] = {}
        for path, edit in self._edits.items():
            net = edit
            if baseline is not None and current is not None:
                # Check every tracked path, even a scratch file created and
                # removed between the two command scans.
                final = self._tracked_state(path, edit, current)
                if final is not None:
                    initial = baseline.state(path)
                    net = _Edit(initial if initial is not None else edit.before, final)
            if net.before == net.after:
                continue
            rows[path] = net.summary(path, external=net != edit)
            # A shell may have undone just the tracked write. Never adopt a
            # different external result as an authorized rewind target.
            if net.after != edit.before:
                checkpoint.files[str(path)] = edit.restore_file()
        if baseline is not None and current is not None:
            self._merge_observed(rows, baseline, current)
        return checkpoint, [rows[path] for path in sorted(rows)]

    def _tracked_state(
        self, path: Path, edit: _Edit, current: Sample
    ) -> FileState | None:
        if path in current.files:
            return current.files[path]
        # Missing from a bounded scan can also mean ignored, too large,
        # or a symlink. Verify the exact path before dropping a checkpoint.
        # Fallback reads across all tracked files stay within MAX_TURN.
        try:
            with confined_directory(self.workspace, path.parent) as directory:
                if not directory.entry_exists(path.name):
                    return ABSENT
                return read_state(
                    directory, path.name, max(edit.before.size, edit.after.size)
                )
        except FileNotFoundError:
            return ABSENT
        except (OSError, PathEscapeError):
            self.partial_scan = True
            return None

    def _merge_observed(
        self, rows: dict[Path, Summary], baseline: Sample, current: Sample
    ) -> None:
        self.partial_scan |= baseline.partial or current.partial
        observed = (current.files.keys() | baseline.files.keys()) - self._edits.keys()
        for path in sorted(observed):
            old = baseline.state(path)
            new = current.state(path)
            if old is None or new is None or old == new:
                continue
            if len(rows) >= MAX_FILES:
                self.partial_scan = True
                break
            rows[path] = _Edit(old, new).summary(path, external=True)
