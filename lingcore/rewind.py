"""Build and apply a conflict-checked file restore from a sequence of turns."""

from __future__ import annotations

from pathlib import Path

from lingcore.changes import MAX_FILES, MAX_TURN, Checkpoint, RestoreFile, digest
from lingcore.errors import SessionError
from lingcore.tools.builtin.multi_patch import (
    Change,
    _read,
    _relative,
    commit_files,
    locked_workspace,
)


def restore_plan(
    workspace: Path, checkpoints: list[Checkpoint]
) -> dict[Path, RestoreFile]:
    files: dict[Path, RestoreFile] = {}
    for state in checkpoints:
        if state.workspace != str(workspace.resolve()) or state.incomplete:
            raise SessionError(
                "Incomplete or mismatched workspace checkpoint. Choose conversation only."
            )
        for name, item in state.files.items():
            path = _relative(name)
            if (
                str(path) != name
                or ".git" in path.parts
                or ".lingcore" in path.parts
                or (item.original is None) != (item.original_mode is None)
                or (item.expected is None) != (item.expected_mode is None)
            ):
                raise SessionError(f"Unsupported checkpoint file: {name!r}")
            previous = files.get(path)
            if previous is not None:
                if (previous.expected, previous.expected_mode) != (
                    digest(item.original),
                    item.original_mode,
                ):
                    raise SessionError(
                        f"Intervening edits to {name!r}. No files restored."
                    )
                item = item.model_copy(
                    update={
                        "original": previous.original,
                        "original_mode": previous.original_mode,
                    }
                )
            files[path] = item
    files = {
        p: f
        for p, f in files.items()
        if (digest(f.original), f.original_mode) != (f.expected, f.expected_mode)
    }
    if len(files) > MAX_FILES or any(
        parent in files for p in files for parent in p.parents
    ):
        raise SessionError("Restore a smaller range of changes.")
    return files


def restore_files(workspace: Path, files: dict[Path, RestoreFile]) -> None:
    if not files:
        return
    if workspace.resolve() != workspace:
        raise SessionError("Workspace path changed. No files restored.")
    changes: dict[Path, Change] = {}
    with locked_workspace(workspace):
        remaining = MAX_TURN * 2
        for path, item in files.items():
            current, mode = _read(workspace, path)
            if (digest(current), mode) != (item.expected, item.expected_mode):
                raise SessionError(
                    f"File changed since the agent wrote it: {str(path)!r}. No files restored."
                )
            remaining -= len(current or b"") + len(item.original or b"")
            if remaining < 0:
                raise SessionError("Restore a smaller range of changes.")
            changes[path] = Change(
                current, item.original, item.original_mode, before_mode=mode
            )
        commit_files(workspace, changes)
