"""Only untouched app-created copies can be collected after the last reference."""

from __future__ import annotations

import base64
from pathlib import Path

import pytest

from lingcore.agent import Agent
from lingcore.config import AgentProfile
from lingcore.errors import SessionBusyError
from lingcore.events import Final
from lingcore.message import Attachment, UserInput
from lingcore.paths import ConfinedDirectory
from lingcore.sessions import SessionStore
from tests.fakes import FakeLLMClient, ScriptedTurn


async def upload(
    workspace: Path, store: SessionStore, sid: str | None = None, name: str = "note.txt"
) -> str:
    profile = AgentProfile.model_validate(
        {"llm": {"model": "fake"}, "workspace": str(workspace), "tools": []}
    )
    attachment = Attachment(
        kind="text",
        media_type="text/plain",
        name=name,
        data=base64.b64encode(b"notes").decode(),
    )
    async with Agent.from_profile(
        profile,
        llm=FakeLLMClient([ScriptedTurn(text="done")]),
        session_store=store,
        session_id=sid,
    ) as agent:
        events = [
            event
            async for event in agent.run(
                UserInput(text="read", attachments=[attachment])
            )
        ]
        assert events[-1] == Final("done")
        session = agent.tool_ctx.session_id
        assert session
        return session


async def test_dedup_fork_lease_and_reopen(tmp_path: Path) -> None:
    path = tmp_path / "sessions.db"
    saved = tmp_path / "attachments/note.txt"
    with SessionStore(path) as store:
        first = await upload(tmp_path, store)
        second = await upload(tmp_path, store)
        fork = store.fork_session(first).id
        assert not (saved.parent / "note-2.txt").exists()
        assert store.delete(first) and store.delete(second)
        assert saved.read_bytes() == b"notes"
        with SessionStore(path) as other:
            lease = other.acquire_session(fork)
            with pytest.raises(SessionBusyError):
                store.delete(fork, workspace=tmp_path)
            assert saved.exists()
            other.release_session(lease)
    with SessionStore(path) as reopened:
        assert reopened.delete(fork, workspace=tmp_path)
        assert not saved.exists()


@pytest.mark.parametrize(
    "change", ["modify", "replace", "hardlink", "symlink", "directory"]
)
async def test_preserve_unowned_or_changed_upload(tmp_path: Path, change: str) -> None:
    saved = tmp_path / "attachments/note.txt"
    outside = tmp_path / "original"
    outside.write_bytes(b"notes")
    with SessionStore(tmp_path / "db") as store:
        sid = await upload(tmp_path, store)
        if change == "modify":
            saved.write_bytes(b"edits")
        elif change == "replace":
            outside.replace(saved)
        elif change == "hardlink":
            (tmp_path / "shared").hardlink_to(saved)
        elif change == "symlink":
            saved.unlink()
            saved.symlink_to(outside)
        else:
            saved.parent.rename(tmp_path / "kept")
            saved.parent.symlink_to(tmp_path / "kept", target_is_directory=True)
        assert store.delete(sid, workspace=tmp_path)
        assert saved.read_bytes() == (b"edits" if change == "modify" else b"notes")


async def test_unowned_and_cross_store_copies_do_not_alias(tmp_path: Path) -> None:
    saved = tmp_path / "attachments/note.txt"
    saved.parent.mkdir()
    saved.write_bytes(b"notes")
    with (
        SessionStore(tmp_path / "one") as first,
        SessionStore(tmp_path / "two") as second,
    ):
        a = await upload(tmp_path, first)
        b = await upload(tmp_path, second)
        assert first.delete(a)
        assert saved.exists() and (saved.parent / "note-3.txt").exists()
        assert not (saved.parent / "note-2.txt").exists()
        assert second.delete(b)
        assert saved.exists() and not (saved.parent / "note-3.txt").exists()


async def test_edit_reuses_copy_and_failed_cleanup_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved = tmp_path / "attachments/note.txt"
    path = tmp_path / "sessions.db"
    with SessionStore(path) as store:
        sid = await upload(tmp_path, store)
        await upload(tmp_path, store, sid, "other.txt")
        store.rewind_to_user_message(sid, 0)
        await upload(tmp_path, store, sid)
        assert not (saved.parent / "note-2.txt").exists()
        with monkeypatch.context() as patch:

            def blocked(*args: object) -> None:
                raise PermissionError

            patch.setattr(ConfinedDirectory, "unlink_if_unchanged", blocked)
            assert store.delete(sid)
        assert saved.exists() and not store.get(sid)
    with SessionStore(path) as store:
        store.cleanup_uploads(tmp_path)
        assert not saved.exists() and not (saved.parent / "other.txt").exists()


@pytest.mark.parametrize("mode", ["new", "shared", "unsaved"])
async def test_stop_waits_for_writer_then_releases_only_reservations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    import asyncio
    import threading

    from lingcore import ingest
    from lingcore._sessions.uploads import UploadBatch
    from lingcore.events import TurnCancelled

    profile = AgentProfile.model_validate(
        {
            "llm": {"model": "fake"},
            "workspace": str(tmp_path),
            "tools": [],
            "sessions": {"enabled": mode != "unsaved"},
        }
    )
    path = tmp_path / "attachments/note.txt"
    loop = asyncio.get_running_loop()
    reached = asyncio.Event()
    release = threading.Event()
    original = ingest.ingest_attachments

    def stalled(
        attachments: list[Attachment], workspace: Path, *, batch: UploadBatch
    ) -> tuple[list[Attachment], list[str]]:
        result = original(attachments, workspace, batch=batch)
        loop.call_soon_threadsafe(reached.set)
        assert release.wait(4)
        return result

    with SessionStore(tmp_path / "db") as store:
        shared = await upload(tmp_path, store) if mode == "shared" else None
        monkeypatch.setattr(ingest, "ingest_attachments", stalled)
        model = FakeLLMClient([])
        async with Agent.from_profile(
            profile, llm=model, session_store=store if mode != "unsaved" else None
        ) as agent:

            async def drive() -> None:
                item = Attachment(
                    kind="text",
                    media_type="text/plain",
                    name="note.txt",
                    data=base64.b64encode(b"notes").decode(),
                )
                async for _ in agent.run(UserInput(text="stop", attachments=[item])):
                    pass

            task = asyncio.create_task(drive())
            try:
                await asyncio.wait_for(reached.wait(), 3)
                assert path.is_file() and agent.cancel_turn()
            finally:
                release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert isinstance(agent.finalize_cancelled_turn(), TurnCancelled)
            assert not model.calls and not agent.context.messages
            assert path.exists() == bool(shared)
            assert not store._conn.execute(
                "SELECT 1 FROM upload_refs WHERE seq=-1"
            ).fetchall()
        if shared:
            assert path.read_bytes() == b"notes"
            assert store.delete(shared) and not path.exists()


async def test_rolled_back_upload_batch_only_removes_its_new_files(
    tmp_path: Path,
) -> None:
    import sqlite3

    from lingcore._sessions.uploads import stage_uploads
    from lingcore.sessions import new_session_id

    root = tmp_path / "attachments"
    with SessionStore(tmp_path / "history.db") as store:
        owner = await upload(tmp_path, store)
        lease = store.acquire_session(new_session_id())
        with store._conn:
            store._conn.execute(
                """CREATE TEMP TRIGGER reject_upload BEFORE INSERT ON managed_uploads
                WHEN NEW.name='reject.txt' BEGIN SELECT RAISE(ABORT, 'full'); END"""
            )
        batch = [
            Attachment(
                kind="text",
                media_type="text/plain",
                name=name,
                data=base64.b64encode(b"notes").decode(),
            )
            for name in ("note.txt", "new.txt", "reject.txt")
        ]
        with pytest.raises(sqlite3.IntegrityError, match="full"):
            async with stage_uploads(store, lease, batch, tmp_path):
                pytest.fail("a failed batch cannot be admitted")
        assert (root / "note.txt").read_bytes() == b"notes"
        assert not (root / "new.txt").exists()
        assert not (root / "reject.txt").exists()
        store.release_session(lease)
        assert store.delete(owner)
        assert not (root / "note.txt").exists()


async def test_v5_upgrade_preserves_history_without_claiming_legacy_files(
    tmp_path: Path,
) -> None:
    import sqlite3
    from contextlib import closing

    path = tmp_path / "history.db"
    legacy = tmp_path / "attachments/note.txt"
    with SessionStore(path) as store:
        sid = await upload(tmp_path, store)
        messages = store.messages(sid)
        assert "attachments/note.txt" in messages[0].content
    # Recreate the on-disk layout before ownership receipts were introduced.
    # A v5 row can contain the same filename, note and bytes as an owned one.
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("""
            DROP TRIGGER release_uploads;
            DROP TRIGGER release_pending;
            DROP TABLE upload_refs;
            DROP TABLE managed_uploads;
            PRAGMA user_version=5;
        """)
    with SessionStore(path) as store:
        assert store._conn.execute("PRAGMA user_version").fetchone()[0] == 6
        assert store.messages(sid) == messages
        fork = store.fork_session(sid).id
        current = await upload(tmp_path, store)
        managed = legacy.with_name("note-2.txt")
        assert managed.read_bytes() == legacy.read_bytes() == b"notes"
        assert store.delete(sid, workspace=tmp_path)
        assert store.delete(fork, workspace=tmp_path)
        assert store.delete(current, workspace=tmp_path)
        assert legacy.read_bytes() == b"notes"
        assert not managed.exists()
