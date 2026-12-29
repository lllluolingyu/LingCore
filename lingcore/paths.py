"""Shared workspace-confinement helpers.

``resolve_confined`` is the common read/path validation guard.  Security-
sensitive file creation needs a stronger primitive: resolving a pathname and
opening it later leaves a window in which an intermediate directory can be
replaced by a symlink.  ``confined_directory`` walks from the workspace with
no-follow directory descriptors and keeps the final parent descriptor open;
``ConfinedDirectory`` then enumerates entries, opens child directories, reads,
creates, unlinks, stats, and renames entries relative to that stable descriptor.

The directory-descriptor API deliberately fails closed on platforms that do
not provide POSIX ``dir_fd`` + ``O_NOFOLLOW`` support.  Attachment ingest
degrades to a note, while Canvas and knowledge indexing report a tool error,
rather than falling back to unsafe pathname I/O.
"""

from __future__ import annotations

import errno
import os
import stat
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Iterator


class PathEscapeError(Exception):
    """Raised when a candidate path escapes or cannot be opened safely."""


class ReadLimitError(PathEscapeError):
    """A confined regular file exceeds the caller's byte limit."""


def resolve_confined(base: Path, rel: str | Path) -> Path:
    """Resolve ``rel`` under ``base``, rejecting anything that escapes it."""
    base_resolved = base.resolve()
    full = (base_resolved / rel).resolve()
    if full != base_resolved and not full.is_relative_to(base_resolved):
        raise PathEscapeError(f"path escapes workspace: {str(rel)!r}")
    return full


def _relative_parts(rel: str | Path) -> tuple[str, ...]:
    path = Path(rel)
    if path.is_absolute() or any(part == ".." for part in path.parts):
        raise PathEscapeError(f"path escapes workspace: {str(rel)!r}")
    return tuple(part for part in path.parts if part not in ("", "."))


def _leaf_name(name: str) -> str:
    if not name or name in (".", "..") or Path(name).name != name:
        raise PathEscapeError(f"invalid confined filename: {name!r}")
    return name


def _dir_flags() -> int:
    if not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
        raise PathEscapeError("secure confined writes are unsupported on this platform")
    required = (os.open, os.mkdir, os.stat, os.unlink, os.rename)
    if any(fn not in os.supports_dir_fd for fn in required):
        raise PathEscapeError("secure confined writes are unsupported on this platform")
    return os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)


class ConfinedDirectory:
    """An opened directory beneath a confinement base.

    All entry operations are relative to ``_fd``.  Replacing the pathname with
    a symlink therefore cannot redirect an operation to the link target.  The
    anchor check also refuses an operation once the opened directory is no
    longer reachable at its validated workspace path.
    """

    def __init__(
        self,
        fd: int,
        path: Path,
        base_fd: int,
        parts: tuple[str, ...],
        flags: int,
    ) -> None:
        self._fd = fd
        self.path = path
        self._base_fd = base_fd
        self._parts = parts
        self._flags = flags

    def ensure_anchored(self) -> None:
        """Refuse operations after any validated parent component was replaced."""
        check_fd = os.dup(self._base_fd)
        try:
            for part in self._parts:
                child = os.open(part, self._flags, dir_fd=check_fd)
                os.close(check_fd)
                check_fd = child
            expected = os.fstat(check_fd)
            opened = os.fstat(self._fd)
        except OSError as e:
            raise PathEscapeError(
                f"confined directory changed while writing: {self.path}"
            ) from e
        finally:
            os.close(check_fd)
        if (
            not stat.S_ISDIR(expected.st_mode)
            or expected.st_dev != opened.st_dev
            or expected.st_ino != opened.st_ino
        ):
            raise PathEscapeError(
                f"confined directory changed while writing: {self.path}"
            )

    def iter_entries(self) -> Iterator[tuple[str, bool, bool, bool]]:
        """Yield no-follow metadata for entries in this opened directory.

        Each tuple is ``(name, is_dir, is_file, is_symlink)``.  The scandir
        handle is descriptor-relative, so a pathname swap cannot redirect the
        enumeration and symlink targets are never inspected.
        """
        if os.scandir not in os.supports_fd:
            raise PathEscapeError(
                "secure confined directory iteration is unsupported on this platform"
            )
        self.ensure_anchored()
        try:
            with os.scandir(self._fd) as entries:
                for entry in entries:
                    try:
                        is_symlink = entry.is_symlink()
                        is_dir = entry.is_dir(follow_symlinks=False)
                        is_file = entry.is_file(follow_symlinks=False)
                    except OSError:
                        is_symlink = is_dir = is_file = False
                    yield entry.name, is_dir, is_file, is_symlink
        except OSError as exc:
            raise PathEscapeError(
                f"cannot safely enumerate confined directory: {self.path}"
            ) from exc

    @contextmanager
    def subdirectory(
        self, name: str, *, create: bool = False, permissions: int = 0o755
    ) -> Iterator[ConfinedDirectory]:
        """Open one no-follow child directory relative to this descriptor."""
        leaf = _leaf_name(name)
        self.ensure_anchored()
        if create:
            try:
                os.mkdir(leaf, permissions, dir_fd=self._fd)
            except FileExistsError:
                pass
        try:
            fd = os.open(leaf, self._flags, dir_fd=self._fd)
        except OSError as exc:
            raise PathEscapeError(
                f"cannot safely open confined directory: {leaf!r}"
            ) from exc
        child = ConfinedDirectory(
            fd,
            self.path / leaf,
            self._base_fd,
            self._parts + (leaf,),
            self._flags,
        )
        try:
            child.ensure_anchored()
            yield child
        finally:
            os.close(fd)

    def open_exclusive(self, name: str, mode: int = 0o644) -> IO[bytes]:
        """Create a new regular-file entry without following any symlink."""
        leaf = _leaf_name(name)
        self.ensure_anchored()
        flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | os.O_NOFOLLOW
            | getattr(os, "O_CLOEXEC", 0)
        )
        fd = os.open(leaf, flags, mode, dir_fd=self._fd)
        return os.fdopen(fd, "wb")

    @contextmanager
    def open_regular(
        self,
        name: str,
        mode: str = "rb",
        *,
        permissions: int = 0o644,
    ) -> Iterator[IO[bytes]]:
        """Open one regular-file entry relative to this anchored descriptor.

        Supported modes are ``rb``, ``r+b``, and ``wb``. The final component is
        opened with ``O_NOFOLLOW`` and must be a regular file. Replacing an
        ancestor after this directory was validated is refused by
        :meth:`ensure_anchored` before the open; the validated parent
        descriptor then stays open through the read/write, so a later path
        swap cannot redirect the operation.
        """
        flags = {
            "rb": os.O_RDONLY,
            "r+b": os.O_RDWR,
            "wb": os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
        }.get(mode)
        if flags is None:
            raise ValueError(f"unsupported confined file mode: {mode!r}")
        leaf = _leaf_name(name)
        self.ensure_anchored()
        fd = os.open(
            leaf,
            flags | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0),
            permissions,
            dir_fd=self._fd,
        )
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise PathEscapeError(f"confined entry is not a regular file: {leaf!r}")
            with os.fdopen(fd, mode) as handle:
                fd = -1
                yield handle
        finally:
            if fd >= 0:
                os.close(fd)

    @contextmanager
    def open_lock_file(self, name: str) -> Iterator[ConfinedLockFile]:
        """Open a persistent, no-follow advisory lock beside confined state.

        The entry is deliberately never removed: unlinking a released lock
        would let waiters and new arrivals lock different inodes. Closing the
        descriptor releases any acquired lock, including on cancellation.
        """
        leaf = _leaf_name(name)
        self.ensure_anchored()
        fd = os.open(
            leaf,
            os.O_RDWR
            | os.O_CREAT
            | os.O_NOFOLLOW
            | os.O_NONBLOCK
            | getattr(os, "O_CLOEXEC", 0),
            0o600,
            dir_fd=self._fd,
        )
        try:
            lock = ConfinedLockFile(self, leaf, fd)
            lock.ensure_anchored()
            yield lock
        finally:
            os.close(fd)

    def identity(self) -> os.stat_result:
        self.ensure_anchored()
        return os.fstat(self._fd)

    def entry_stat(self, name: str) -> os.stat_result | None:
        self.ensure_anchored()
        try:
            return os.stat(_leaf_name(name), dir_fd=self._fd, follow_symlinks=False)
        except FileNotFoundError:
            return None

    def unlink_if_unchanged(self, name: str, opened: os.stat_result) -> None:
        """Recheck the anchored entry against the fd whose bytes were verified."""
        current = self.entry_stat(name)
        if (
            current is not None
            and stat.S_ISREG(current.st_mode)
            and current.st_nlink == 1
            and os.path.samestat(current, opened)
            and current.st_ctime_ns == opened.st_ctime_ns
            and current.st_mtime_ns == opened.st_mtime_ns
            and current.st_size == opened.st_size
        ):
            self.unlink(name)

    def entry_exists(self, name: str) -> bool:
        """Whether an entry exists, including a dangling symlink."""
        return self.entry_stat(name) is not None

    def same_bytes(self, name: str, data: bytes) -> bool:
        """Compare an existing regular file without following a final link."""
        self.ensure_anchored()
        fd = -1
        try:
            fd = os.open(
                _leaf_name(name),
                os.O_RDONLY
                | os.O_NOFOLLOW
                | getattr(os, "O_NONBLOCK", 0)
                | getattr(os, "O_CLOEXEC", 0),
                dir_fd=self._fd,
            )
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_size != len(data):
                return False
            with os.fdopen(fd, "rb") as fh:
                fd = -1
                return fh.read(len(data) + 1) == data
        except OSError:
            return False
        finally:
            if fd >= 0:
                os.close(fd)

    def read_regular(self, name: str, *, max_bytes: int) -> bytes:
        """Read one bounded regular-file entry without following symlinks.

        The opened directory and file descriptors stay anchored for the whole
        read, giving internal state files the same parent/final-component race
        protection as confined writes.
        """
        payload, _ = self.read_regular_with_stat(name, max_bytes=max_bytes)
        return payload

    def read_regular_with_stat(
        self, name: str, *, max_bytes: int
    ) -> tuple[bytes, os.stat_result]:
        """Return bounded bytes and metadata from the same no-follow fd."""
        leaf = _leaf_name(name)
        self.ensure_anchored()
        fd = -1
        try:
            fd = os.open(
                leaf,
                os.O_RDONLY
                | os.O_NOFOLLOW
                | getattr(os, "O_NONBLOCK", 0)
                | getattr(os, "O_CLOEXEC", 0),
                dir_fd=self._fd,
            )
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise PathEscapeError(f"confined entry is not a regular file: {leaf!r}")
            if info.st_size > max_bytes:
                raise ReadLimitError(
                    f"confined entry exceeds the {max_bytes}-byte read limit: {leaf!r}"
                )
            with os.fdopen(fd, "rb") as fh:
                fd = -1
                payload = fh.read(max_bytes + 1)
            if len(payload) > max_bytes:
                raise ReadLimitError(
                    f"confined entry changed beyond the {max_bytes}-byte read "
                    f"limit: {leaf!r}"
                )
            return payload, info
        except OSError as exc:
            raise PathEscapeError(
                f"cannot safely read confined file: {leaf!r}"
            ) from exc
        finally:
            if fd >= 0:
                os.close(fd)

    def regular_size(self, name: str) -> int | None:
        """Return a no-follow regular file's size, else ``None``."""
        self.ensure_anchored()
        try:
            info = os.stat(_leaf_name(name), dir_fd=self._fd, follow_symlinks=False)
        except OSError:
            return None
        return info.st_size if stat.S_ISREG(info.st_mode) else None

    def unlink(self, name: str, *, missing_ok: bool = False) -> None:
        try:
            os.unlink(_leaf_name(name), dir_fd=self._fd)
        except FileNotFoundError:
            if not missing_ok:
                raise

    def link_new(self, source: str, destination: str) -> None:
        """Publish a staged file atomically, refusing an occupied destination."""
        self.ensure_anchored()
        os.link(
            _leaf_name(source),
            _leaf_name(destination),
            src_dir_fd=self._fd,
            dst_dir_fd=self._fd,
            follow_symlinks=False,
        )

    def replace(self, source: str, destination: str) -> None:
        """Atomically replace one entry with another in this same directory."""
        self.ensure_anchored()
        os.replace(
            _leaf_name(source),
            _leaf_name(destination),
            src_dir_fd=self._fd,
            dst_dir_fd=self._fd,
        )

    def sync(self) -> None:
        """Persist directory entries through the anchored descriptor."""
        self.ensure_anchored()
        os.fsync(self._fd)


class ConfinedLockFile:
    """A persistent regular-file lock anchored to its opened parent."""

    def __init__(self, directory: ConfinedDirectory, name: str, fd: int) -> None:
        self._directory = directory
        self._name = name
        self._fd = fd

    def ensure_anchored(self) -> None:
        self._directory.ensure_anchored()
        opened = os.fstat(self._fd)
        named = os.stat(self._name, dir_fd=self._directory._fd, follow_symlinks=False)
        if (
            not stat.S_ISREG(opened.st_mode)
            or not stat.S_ISREG(named.st_mode)
            or opened.st_nlink != 1
            or named.st_nlink != 1
            or (opened.st_dev, opened.st_ino) != (named.st_dev, named.st_ino)
        ):
            raise PathEscapeError(
                f"confined lock file changed or is unsafe: {self._name!r}"
            )

    def try_acquire(self) -> bool:
        """Try once without blocking; callers may wait asynchronously."""
        try:
            import fcntl
        except ImportError:
            raise PathEscapeError("secure confined locks are unsupported") from None
        self.ensure_anchored()
        try:
            fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        self.ensure_anchored()
        return True


@contextmanager
def profile_file_directory(
    path: Path, profile_dir: Path | None = None, *, create: bool = False
) -> Iterator[ConfinedDirectory]:
    """Open a file's parent below the profile or its approved absolute directory."""
    parent = path.absolute().parent
    if ".." in path.parts:
        raise PathEscapeError("state file path contains '..'")
    base = None
    if profile_dir is not None:
        root = profile_dir.resolve()
        if parent.is_relative_to(root):
            base = root
        elif parent.is_relative_to(profile_dir.absolute()):
            base = profile_dir.absolute()
        else:
            # An absolute setting may spell the profile through an OS alias
            # (e.g. /var vs /private/var). Pin the first ancestor naming that
            # root, keeping every component below it subject to O_NOFOLLOW.
            for prefix in reversed((parent, *parent.parents)):
                if prefix.resolve() == root:
                    base = prefix
                    break
    if base is None:
        # External absolute locations use the operator-selected parent.
        base = parent
        while not base.exists() and base != base.parent:
            base = base.parent
    with confined_directory(
        base, parent.relative_to(base), create=create, permissions=0o700
    ) as directory:
        yield directory


@contextmanager
def confined_directory(
    base: Path,
    rel: str | Path = ".",
    *,
    create: bool = False,
    permissions: int = 0o755,
    durable: bool = False,
) -> Iterator[ConfinedDirectory]:
    """Open a directory below ``base`` without following intermediate links.

    When ``create`` is true, missing components are created one at a time
    relative to the already-open parent.  A concurrent symlink insertion loses
    either the ``mkdir`` race or the subsequent ``O_NOFOLLOW`` open and is
    refused; it is never traversed. ``durable`` syncs each newly created
    directory's parent before continuing.
    """
    parts = _relative_parts(rel)
    flags = _dir_flags()
    base_resolved = base.resolve()
    base_fd = os.open(str(base_resolved), flags)
    fd = -1
    current = base_resolved
    try:
        fd = os.dup(base_fd)
        for part in parts:
            if create:
                try:
                    os.mkdir(part, permissions, dir_fd=fd)
                    if durable:
                        os.fsync(fd)
                except FileExistsError:
                    pass
            try:
                child = os.open(part, flags, dir_fd=fd)
            except OSError as e:
                if e.errno in (errno.ELOOP, errno.ENOTDIR):
                    raise PathEscapeError(
                        f"path escapes workspace or contains a symlink: {str(rel)!r}"
                    ) from None
                raise
            os.close(fd)
            fd = child
            current = current / part
        directory = ConfinedDirectory(fd, current, base_fd, parts, flags)
        directory.ensure_anchored()
        yield directory
    finally:
        if fd >= 0:
            os.close(fd)
        os.close(base_fd)


def private_directory(path: Path) -> None:
    """Create missing ancestors privately. Preserve operator-managed modes."""
    if path.is_dir():
        return
    if path.parent != path:
        private_directory(path.parent)
    path.mkdir(mode=0o700, exist_ok=True)


def prepare_private_database(path: Path) -> None:
    """Pre-create SQLite files before SQLite chooses sidecar permissions."""
    if str(path) == ":memory:":
        return
    private_directory(path.parent)
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        pass
    else:
        os.close(descriptor)
    for suffix in ("", "-wal", "-shm", "-journal"):
        try:
            mode = path.with_name(path.name + suffix).lstat().st_mode
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(mode):
            raise OSError("Database and sidecars must be regular files")
