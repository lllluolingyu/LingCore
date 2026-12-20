"""Portable Superagent database access and confinement."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

import pytest

from lingcore.superagent import store
from lingcore.superagent.store import SuperagentStore


def test_store_without_procfs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(store, "_PROC_FD", tmp_path / "missing")
    path = tmp_path / "my #1 ? 书.db"
    with closing(SuperagentStore(path)) as db:
        assert db.conn.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        db.transact(lambda state: state, lambda s: s.source_positions.update(test="42"))
    assert path.stat().st_mode & 0o077 == 0
    with closing(SuperagentStore(path)) as reopened:
        assert reopened.read().source_positions == {"test": "42"}


@pytest.mark.parametrize("suffix", ["", "-wal", "-shm", "-journal"])
def test_store_rejects_linked_files(tmp_path: Path, suffix: str) -> None:
    target = tmp_path / "other"
    target.write_bytes(b"unchanged")
    (tmp_path / ("store.db" + suffix)).symlink_to(target)
    with pytest.raises(ValueError, match="regular files"):
        SuperagentStore(tmp_path / "store.db")
    assert target.read_bytes() == b"unchanged"


def test_store_refuses_replaced_parent(tmp_path: Path) -> None:
    directory = tmp_path / "original"
    directory.mkdir()
    with closing(SuperagentStore(directory / "store.db")) as db:
        directory.rename(tmp_path / "moved")
        directory.mkdir()
        with pytest.raises(ValueError, match="directory changed"):
            db.read()
        with pytest.raises(ValueError, match="directory changed"):
            db.transact(lambda state: state, lambda _: None)
        assert not list(directory.iterdir())
