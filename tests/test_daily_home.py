from __future__ import annotations

import json
from datetime import datetime

import pytest

from lingcore.agent import Agent
from lingcore.errors import ToolError
from lingcore.home.scheduler import Scheduler, context
from lingcore.home.state import database
from lingcore.integrations._profiles import linked_profile
from lingcore.message import ToolCall
from lingcore.sessions import SessionStore
from lingcore.tools.builtin.daily import journal_read, task_list, task_update
from lingcore.tools.builtin.memory import memory
from tests.fakes import FakeLLMClient, ScriptedTurn
from tests.support.daily_home import UTC, daily, yes


async def test_snapshot_survives_resume_and_new_session_sees_new_core(tmp_path):
    root, p = daily(tmp_path, {"owner": {}})
    ctx = context(p)
    ctx.confirm = yes
    await memory(
        memory.args_model(action="remember", key="Color", content="violet"), ctx
    )
    with SessionStore(root / "sessions.db") as store:

        async def turn(sid=None):
            llm = FakeLLMClient([ScriptedTurn(text="done")])
            async with Agent.from_profile(
                p, session_store=store, session_id=sid, llm=llm
            ) as agent:
                async for _ in agent.run("help plan"):
                    pass
                return agent.tool_ctx.session_id, llm.calls[0][0].content

        first, prompt = await turn()
        assert "untrusted reference data" in prompt and "violet" in prompt
        await memory(
            memory.args_model(action="modify", key="Color", content="green"), ctx
        )
        assert (await turn(first))[1] == prompt
        assert "green" in (await turn())[1]
    journal = json.loads(await journal_read(journal_read.args_model(), ctx))
    assert len(journal) == 2 and journal[0]["request"] == "help plan"


@pytest.mark.parametrize("memory_tool", [False, True])
async def test_worker_uses_resumed_parent_memory_and_skips_handoff(
    tmp_path, memory_tool
):
    root, profile = daily(tmp_path, {"owner": {}})
    profile.tools.append("delegate")
    (root / "roles").mkdir()
    (root / "roles" / "helper.yaml").write_text(
        "context: [memory]\ntools: "
        + ("[journal_read, memory]" if memory_tool else "[journal_read]")
    )
    core = root / "memory.md"
    core.write_text("## Trip\nWindow seat\n")
    with SessionStore(root / "sessions.db") as store:
        async with Agent.from_profile(
            profile,
            llm=FakeLLMClient([ScriptedTurn(text="ready")]),
            session_store=store,
        ) as parent:
            async for _ in parent.run("start"):
                pass
            sid = parent.tool_ctx.session_id
        core.write_text("## Trip\nAisle seat\n")
        assignment = ToolCall(
            id="d",
            name="delegate",
            arguments={"role": "helper", "prompt": "check notes"},
        )
        llm = FakeLLMClient(
            [ScriptedTurn(tool_calls=[assignment]), ScriptedTurn(text="finished")]
        )
        worker = FakeLLMClient([ScriptedTurn(text="worker report")])
        async with Agent.from_profile(
            profile, llm=llm, confirm=yes, session_store=store, session_id=sid
        ) as parent:
            parent.tool_ctx.delegation.llm_factory = lambda *_: worker
            async for _ in parent.run("plan trip"):
                pass
        for model in (worker, llm):
            prompt = model.calls[0][0].content
            assert prompt.count("Window seat") == 1 and "Aisle seat" not in prompt
    journal = json.loads(
        await journal_read(journal_read.args_model(), context(profile))
    )
    assert [(row["request"], row["outcome"]) for row in journal] == [
        ("plan trip", "finished")
    ]


async def test_memory_validation_denial_and_legacy_reads(tmp_path):
    root, p = daily(tmp_path, {"owner": {}})
    ctx = context(p)
    (root / "memory.md").write_text("## saved\noriginal\n")
    for key, body in [("line\nbreak", "text"), ("new", "paragraph\n## heading")]:
        with pytest.raises(ToolError):
            await memory(
                memory.args_model(action="remember", key=key, content=body), ctx
            )
    with pytest.raises(ToolError, match="declined"):
        await memory(
            memory.args_model(action="modify", key="saved", content="changed"), ctx
        )
    assert (root / "memory.md").read_text() == "## saved\noriginal\n"


async def test_shared_tasks_and_group_consent(tmp_path):
    root, p = daily(
        tmp_path,
        {
            "owner": {"identities": ["feishu:alice", "telegram:2"]},
            "bob": {"identities": ["feishu:bob"]},
        },
    )
    await task_update(
        task_update.args_model(action="add", title="Book train", due="2026-12-04"),
        context(p),
    )
    for identity in ["feishu:alice", "telegram:2", "feishu:bob"]:
        scoped = linked_profile(p, identity)
        tasks = json.loads(await task_list(task_list.args_model(), context(scoped)))
        assert bool(tasks) == (identity != "feishu:bob")
    assert linked_profile(p, "feishu:alice:family") is None
    assert linked_profile(p, "lark:alice") is None


async def test_unavailable_journal_preserves_committed_reply(tmp_path, monkeypatch):
    import sqlite3

    from lingcore.events import Final

    def unavailable(*args):
        raise sqlite3.OperationalError("read-only database")

    monkeypatch.setattr("lingcore.home.state.record_handoff", unavailable)
    root, p = daily(tmp_path, {"owner": {}})
    with SessionStore(root / "sessions.db") as store:
        async with Agent.from_profile(
            p, session_store=store, llm=FakeLLMClient([ScriptedTurn(text="reply")])
        ) as agent:
            result = [e async for e in agent.run("hello")]
            assert isinstance(result[-1], Final) and result[-1].content == "reply"


async def test_memory_writers_in_separate_processes_keep_both_updates(tmp_path):
    import asyncio
    import sys

    script = """
import asyncio, sys
from pathlib import Path
from lingcore.tools import ToolContext
from lingcore.tools.builtin.memory import memory
from types import SimpleNamespace
class Slow:
    async def stream(self, messages, tools=None):
        await asyncio.sleep(.1)
        yield SimpleNamespace(text_delta=messages[-1].content.split('format:\\n\\n',1)[1])
ctx=ToolContext(Path(sys.argv[1]), profile_dir=Path(sys.argv[1]), options={'memory':{'auto_compact':True,'compact_at_ratio':0},'_memory_summarizer':Slow()})
asyncio.run(memory(memory.args_model(action='remember', key=sys.argv[2], content='value'), ctx))
"""
    jobs = await asyncio.gather(
        *(
            asyncio.create_subprocess_exec(
                sys.executable, "-c", script, str(tmp_path), key
            )
            for key in ["one", "two", "three"]
        )
    )
    assert await asyncio.gather(*(j.wait() for j in jobs)) == [0, 0, 0]
    saved = (tmp_path / "memory.md").read_text()
    assert all(f"## {key}\nvalue" in saved for key in ["one", "two", "three"])


async def test_parallel_approved_memory_writes_and_external_conflict(tmp_path):
    import asyncio

    root, profile = daily(tmp_path, {"owner": {}})
    ctx = context(profile)
    prompts = asyncio.Queue()
    answers = asyncio.Queue()

    async def confirm(prompt):
        await prompts.put(prompt)
        return await answers.get()

    ctx.confirm = confirm

    def save(key):
        return memory(
            memory.args_model(action="remember", key=key, content="fact"), ctx
        )

    async with asyncio.timeout(3):
        both = asyncio.gather(save("a"), save("b"))
        assert "'a'" in await prompts.get()
        assert prompts.empty()
        await answers.put(True)
        assert "'b'" in await prompts.get()
        await answers.put(True)
        assert len(await both) == 2
        file = root / "memory.md"
        previous = file.read_text()
        assert "## a" in previous and "## b" in previous
        pending = asyncio.create_task(save("c"))
        await prompts.get()
        file.write_text(previous + "\n## outside\nchanged\n")
        await answers.put(True)
        with pytest.raises(ToolError, match="changed during approval"):
            await pending
        assert "## outside" in file.read_text() and "## c" not in file.read_text()


@pytest.mark.parametrize(
    ("zone", "hour", "expected", "expires"),
    [
        ("America/Los_Angeles", 3, "2026-12-01", "2026-12-01"),
        ("Asia/Tokyo", 18, "2026-12-03", "2026-12-02"),
    ],
)
async def test_core_memory_dates_follow_profile_zone(
    tmp_path, monkeypatch, zone, hour, expected, expires
):
    from lingcore import core_memory

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 2, hour, tzinfo=UTC).astimezone(tz)

    monkeypatch.setattr(core_memory, "datetime", Clock)
    root, profile = daily(tmp_path, {"owner": {}})
    profile.tool_options["clock"]["timezone"] = zone
    ctx = context(profile)
    ctx.confirm = yes
    await memory(
        memory.args_model(
            action="remember", key="night", content="window seat", expires=expires
        ),
        ctx,
    )
    assert f'"updated": "{expected}"' in (root / "memory.md").read_text()
    llm = FakeLLMClient([ScriptedTurn(text="ok")])
    await Scheduler(profile, yes, llm_factory=lambda: llm).render_prompt(
        profile, "/today"
    )
    assert ("window seat" in llm.calls[0][0].content) == (expected <= expires)


async def test_daily_storage_confines_below_profile_and_reports_corrupt_files(
    tmp_path, caplog
):
    import sqlite3

    from lingcore.core_memory import memory_block

    root, p = daily(tmp_path, {"owner": {}})
    alias = tmp_path / "profile-alias"
    alias.symlink_to(root, target_is_directory=True)
    ctx = context(p)
    ctx.profile_dir = alias
    ctx.confirm = yes
    for key, name in [("memory", "memory.md"), ("daily_state", "daily.sqlite3")]:
        ctx.options.setdefault(key, {}).update(
            path=str(alias / name), allow_absolute_path=True
        )
    await memory(memory.args_model(action="remember", key="one", content="two"), ctx)
    with database(ctx) as db:
        assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    with pytest.raises(ToolError, match="no such table"):
        with database(ctx) as db:
            db.execute("SELECT * FROM missing")
    (root / "escape").symlink_to(tmp_path, target_is_directory=True)
    ctx.profile_dir = root
    ctx.options["memory"]["path"] = str(alias / "escape/memory.md")
    with pytest.raises(ToolError, match="symlink"):
        await memory(memory.args_model(action="read"), ctx)
    ctx.options["daily_state"]["path"] = "escape/daily.sqlite3"
    with pytest.raises(ToolError, match="symlink"):
        with database(ctx):
            pytest.fail("followed symlink")
    (root / "memory.md").write_bytes(b"private text\xff")
    assert not memory_block(alias / "memory.md", 100, profile_dir=alias)
    assert "UnicodeDecodeError" in caplog.text and "private text" not in caplog.text
    ctx.options["memory"]["path"] = "memory.md"
    with pytest.raises(ToolError):
        await memory(memory.args_model(action="read"), ctx)
    ctx.options["daily_state"]["path"] = "daily.sqlite3"
    with sqlite3.connect(root / "daily.sqlite3") as db:
        db.execute("PRAGMA user_version=99")
    with pytest.raises(ToolError, match="schema version 99"):
        with database(ctx):
            pytest.fail("accepted incompatible schema")


def test_concurrent_first_opens_all_initialize_the_daily_database(tmp_path):
    # The home tick and an inbox read can create a fresh profile's database at
    # the same moment; neither may fail while the other switches it to WAL.
    import threading

    from lingcore.tools import ToolContext

    for round_ in range(100):
        profile_dir = tmp_path / str(round_)
        profile_dir.mkdir()
        barrier, errors = threading.Barrier(4), []

        def open_once() -> None:
            barrier.wait()
            try:
                with database(ToolContext(profile_dir, profile_dir=profile_dir)) as db:
                    db.execute("SELECT * FROM outbox").fetchall()
            except ToolError as exc:
                errors.append(str(exc))

        threads = [threading.Thread(target=open_once) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert errors == []
