"""Bounded, transient comparison for shell side effects outside the file tools."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from lingcore.paths import ConfinedDirectory, PathEscapeError, confined_directory

_SKIP = frozenset(
    {
        ".git",
        ".svn",
        ".hg",
        ".lingcore",
        "node_modules",
        "target",
        "dist",
        "build",
        "__pycache__",
        ".venv",
        "venv",
        ".tox",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
        ".cache",
        ".next",
        ".idea",
        ".vscode",
        "coverage",
    }
)
_MAX_BYTES = 32 * 1024 * 1024


class FileState(NamedTuple):
    """Contents and permission bits from a single no-follow descriptor."""

    data: bytes | None
    mode: int | None

    @property
    def size(self) -> int:
        return len(self.data or b"")


ABSENT = FileState(None, None)


def read_state(directory: ConfinedDirectory, name: str, max_bytes: int) -> FileState:
    data, info = directory.read_regular_with_stat(name, max_bytes=max_bytes)
    return FileState(data, info.st_mode & 0o777)


@dataclass(frozen=True)
class Sample:
    files: dict[Path, FileState]
    skipped: set[Path]
    partial: bool
    incomplete_listing: bool

    def state(self, path: Path) -> FileState | None:
        """Return None for unknown paths. Only a complete listing proves absence."""
        if path in self.files:
            return self.files[path]
        if (
            self.incomplete_listing
            or path in self.skipped
            or any(parent in self.skipped for parent in path.parents)
        ):
            return None
        return ABSENT


def scan(workspace: Path) -> Sample:
    skipped: set[Path] = set()
    files: dict[Path, FileState] = {}
    remaining = _MAX_BYTES
    deadline = time.monotonic() + 1.5
    entries = 0
    partial = False
    incomplete_listing = False

    def visit(folder: ConfinedDirectory, base: Path) -> None:
        nonlocal remaining, entries, partial, incomplete_listing
        for name, directory, regular, _ in folder.iter_entries():
            entries += 1
            if entries > 20_000 or time.monotonic() > deadline:
                raise TimeoutError
            path = base / name
            if name in _SKIP or name.startswith((".env", ".lingcore-patch-")):
                skipped.add(path)
                continue
            try:
                if directory:
                    if len(path.parts) > 25:
                        incomplete_listing = True
                        continue
                    with folder.subdirectory(name) as child:
                        visit(child, path)
                elif regular and not name.endswith(
                    (
                        ".db",
                        "-wal",
                        "-shm",
                        "-journal",
                        ".sqlite3",
                        ".pyc",
                        ".pem",
                        ".key",
                    )
                ):
                    size = folder.regular_size(name)
                    if size is None or size > 512 * 1024:
                        skipped.add(path)
                        continue
                    if size > remaining:
                        partial = True
                        skipped.add(path)
                        continue
                    state = read_state(folder, name, 512 * 1024)
                    if state.size > remaining:
                        partial = True
                        skipped.add(path)
                        continue
                    remaining -= state.size
                    files[path] = state
                else:
                    skipped.add(path)
            except PathEscapeError:
                if directory:
                    incomplete_listing = True
                else:
                    skipped.add(path)
                    partial = True

    try:
        with confined_directory(workspace) as root:
            visit(root, Path())
    except (OSError, PathEscapeError, RuntimeError):
        incomplete_listing = True
    return Sample(files, skipped, partial or incomplete_listing, incomplete_listing)
