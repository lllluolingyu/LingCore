"""Edit handoff is atomic for the transcript, derived state and lease."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from lingcore._sessions.checkpoints import Checkpoints
from lingcore._sessions.runs import RunJournal
from lingcore.agent import Agent
from lingcore.changes import Checkpoint
from lingcore.delegation.models import RunRecord
from lingcore.errors import SessionBusyError, SessionError
from lingcore.events import Final
from lingcore.message import Attachment, Message
from lingcore.model_readiness import ModelStart
from lingcore.sessions import SessionStore, new_session_id
from lingcore.todos import TodoItem
from tests.fakes import FakeLLMClient, ScriptedTurn
from tests.support.sessions import _profile, _tool_block
from tests.support.sessions import store as store


async def test_failed_edit_does_not_publish_rewind_or_lose_owner(
    store: SessionStore, tmp_path: Path
) -> None:
    sid = new_session_id()
    profile = _profile(tmp_path, "llm: {model: offline}\ntools: [todo_write]")
    store.append(sid, Message.user("keep"))
    for message in _tool_block():
        store.append(sid, message)
    store.append(sid, Message.assistant("kept answer"))
    store.save_todo_state(sid, [TodoItem(content="keep this")])
    attachment = Attachment(kind="text", media_type="text/plain", data="aGk=")
    seq = store.append(sid, Message.user("edit", attachments=[attachment]))
    store.append(sid, Message.assistant("original answer"))
    store.save_todo_state(sid, [TodoItem(content="later item")])
    journal = RunJournal(store)
    journal.save(RunRecord(id="job", parent_session_id=sid, anchor_seq=seq))
    before = store.message_records(sid)
    events = store.events(sid)
    meta = store.get(sid)

    def build() -> Agent:
        return Agent.from_profile(
            profile,
            llm=FakeLLMClient([]),
            session_store=store,
            session_id=sid,
            model_start=ModelStart(confirm_history=True),
        )

    async with build() as original:
        lease = original._session_lease
        assert lease is not None
        checkpoints = Checkpoints(store, lease)
        checkpoint = Checkpoint(workspace=str(tmp_path))
        checkpoints.save(seq, checkpoint)
        with SessionStore(store.db_path) as reader:

            def fail_after_attach(target: Message) -> Agent:
                assert target == before[seq].message
                next_lease = store.acquire_session(sid)
                try:
                    store.heartbeat_session(next_lease)
                    assert store.message_records(sid) == before[:seq]
                    assert journal.get("job").status == "detached"
                    # A separate WAL reader still sees the complete old branch.
                    assert reader.message_records(sid) == before
                    assert reader.events(sid) == events
                    raise RuntimeError("rehydration failed")
                finally:
                    store.release_session(next_lease)

            with pytest.raises(RuntimeError, match="rehydration"):
                await original.rebuild_for_edit(seq, fail_after_attach)
            assert store.message_records(sid) == before
            assert store.events(sid) == events
            assert store.get(sid) == meta
            assert store._leases.owned[sid] == lease
            assert checkpoints.load(seq) == [checkpoint]
            assert journal.get("job").status == "pending"
            with pytest.raises(SessionBusyError):
                reader.acquire_session(sid)

            replacement, target = await original.rebuild_for_edit(
                seq, lambda _: build()
            )
            async with replacement:
                assert target.attachments == [attachment]
                assert reader.message_records(sid) == before[:seq]
                assert reader.events(sid) == events[:1]
                assert journal.get("job").status == "detached"
                assert replacement.context.messages == [r.message for r in before[:seq]]
                assert replacement.todo_state is not None
                assert replacement.todo_state.items == (TodoItem(content="keep this"),)
                assert replacement._session_lease is not None
                assert replacement._session_lease.epoch == lease.epoch + 1
                with pytest.raises(SessionError, match="lease was lost"):
                    original.context.add(Message.user("stale"))
                await original.aclose()
                replacement.context.add(Message.user("edited"))
                assert store.messages(sid)[seq].content == "edited"


async def test_commit_failure_rolls_back_and_retires_candidate(
    store: SessionStore, tmp_path: Path
) -> None:
    sid = new_session_id()
    profile = _profile(tmp_path, "llm: {model: offline}\ntools: [delegate]")
    fake = FakeLLMClient([ScriptedTurn(text="answer"), ScriptedTurn(text="still here")])

    def build() -> Agent:
        return Agent.from_profile(
            profile, llm=fake, session_store=store, session_id=sid
        )

    async with build() as original:
        assert isinstance([e async for e in original.run("original")][-1], Final)
        # A live supervisor can have work anchored before the edit. Normal
        # startup would mark it interrupted and commit that journal change.
        journal = RunJournal(store)
        journal.save(RunRecord(id="earlier", parent_session_id=sid, status="running"))
        before = store.messages(sid), store.events(sid), store.get(sid)
        created: list[Agent] = []

        def candidate(_: Message) -> Agent:
            created.append(build())
            return created[-1]

        # Fail the outer COMMIT after the new agent has been fully hydrated.
        denied = False

        def deny_commit(action: int, arg: str | None, *_: object) -> int:
            nonlocal denied
            if (
                action == sqlite3.SQLITE_TRANSACTION
                and arg == "COMMIT"
                and created
                and not denied
            ):
                denied = True
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        store._conn.set_authorizer(deny_commit)
        try:
            with pytest.raises(sqlite3.DatabaseError):
                await original.rebuild_for_edit(0, candidate)
        finally:
            store._conn.set_authorizer(None)
        assert len(created) == 1 and created[0]._closed
        assert (store.messages(sid), store.events(sid), store.get(sid)) == before
        assert journal.get("earlier").status == "running"
        assert isinstance([e async for e in original.run("follow up")][-1], Final)
        assert [m.content for m in store.messages(sid)] == [
            "original",
            "answer",
            "follow up",
            "still here",
        ]


async def test_edit_refuses_busy_invalid_and_stale_agents(
    store: SessionStore, tmp_path: Path
) -> None:
    sid = new_session_id()
    profile = _profile(tmp_path)

    def build() -> Agent:
        return Agent.from_profile(
            profile,
            llm=FakeLLMClient([ScriptedTurn(text="answer")]),
            session_store=store,
            session_id=sid,
        )

    async with build() as original:
        turn = original.run("hello")
        await anext(turn)
        try:
            with pytest.raises(SessionError, match="finish"):
                await original.rebuild_for_edit(0, lambda _: build())
            _ = [event async for event in turn]
        finally:
            await turn.aclose()
        before = store.message_records(sid)
        for seq in (False, -1, 1, 99):
            with pytest.raises(SessionError):
                await original.rebuild_for_edit(seq, lambda _: build())
        with pytest.raises(SessionError, match="replacement"):
            await original.rebuild_for_edit(0, lambda _: original)
        assert not original._closed
        assert original._session_lease is not None
        store.release_session(original._session_lease)
        async with build() as owner:
            with pytest.raises(SessionError, match="owner"):
                await original.rebuild_for_edit(0, lambda _: build())
            assert store.message_records(sid) == before
            owner.context.add(Message.user("kept"))
