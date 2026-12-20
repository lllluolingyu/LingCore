"""Enter the already-open snapshot directory on macOS, then exec Git."""

from __future__ import annotations

import os
import sys


def main() -> None:
    directory, worktree = map(int, sys.argv[1:3])
    os.fchdir(directory)
    os.close(directory)
    if worktree >= 0:
        # Only the host-owned repository supplies Git configuration. A
        # separate work tree contributes files, never its own .git directory.
        path = os.environ["GIT_WORK_TREE"]
        if not os.path.samestat(os.lstat(path), os.fstat(worktree)):
            raise SystemExit("snapshot Git work tree changed")
        os.close(worktree)
    os.execvp("git", sys.argv[3:])


if __name__ == "__main__":
    main()
