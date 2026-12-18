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
from lingcore.tools.builtin.daily import task_list, task_update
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
    assert not (root / ".lingcore" / "daily.sqlite3").exists()


@pytest.mark.parametrize(
    ("size", "notice"), [(66000, "file read limit"), (5000, "omitted")]
)
async def test_notice_only_memory_recovers_in_session_and_on_resume(
    tmp_path, size, notice
):
    root, profile = daily(tmp_path, {"owner": {}})
    path = root / "memory.md"
    path.write_text("## seat\n" + "x" * size)
    with SessionStore(root / "sessions.db") as store:
        async with Agent.from_profile(
            profile, session_store=store, llm=FakeLLMClient([ScriptedTurn(text="ok")])
        ) as agent:
            [event async for event in agent.run("hello")]
            sid = agent.tool_ctx.session_id
            warning = agent.composer.read_core_memory()
            assert notice in warning
            fork = store.fork_session(sid)
            # Also exercise a notice already pinned by a previous run.
            with store._conn as db:
                db.execute(
                    "UPDATE sessions SET meta=json_set(meta,'$.core_memory',json(?)) WHERE id=?",
                    (json.dumps({"text": warning, "identities": []}), fork.id),
                )
            path.write_text("## seat\nwindow")
            assert "window" in agent.composer.read_core_memory()
        async with Agent.from_profile(
            profile, session_store=store, session_id=fork.id, llm=FakeLLMClient([])
        ) as resumed:
            assert "window" in resumed.composer.read_core_memory()


@pytest.mark.parametrize("failure", [b"\xff", b"x" * 66000], ids=["encoding", "size"])
async def test_failed_read_preserves_last_verified_snapshot(tmp_path, failure):
    root, profile = daily(tmp_path, {"owner": {}})
    path = root / "memory.md"
    path.write_text("## seat\nwindow")
    with SessionStore(root / "sessions.db") as store:
        async with Agent.from_profile(
            profile, session_store=store, llm=FakeLLMClient([ScriptedTurn(text="ok")])
        ) as agent:
            [event async for event in agent.run("hello")]
            sid = agent.tool_ctx.session_id
            frozen = agent.composer.read_core_memory()
            assert "window" in frozen
            path.write_bytes(failure)
            assert "window" not in agent.composer.read_core_memory()
            fork = store.fork_session(sid)
            path.write_text("## seat\naisle")
            assert agent.composer.read_core_memory() == frozen
        async with Agent.from_profile(
            profile, session_store=store, session_id=fork.id, llm=FakeLLMClient([])
        ) as resumed:
            assert resumed.composer.read_core_memory() == frozen
            path.write_bytes(failure)
            assert "window" not in resumed.composer.read_core_memory()
            path.write_text("## color\nblue")
            assert "blue" in resumed.composer.read_core_memory()
            assert "window" not in resumed.composer.read_core_memory()


@pytest.mark.parametrize("memory_tool", [False, True])
async def test_worker_uses_resumed_parent_memory(tmp_path, memory_tool):
    root, profile = daily(tmp_path, {"owner": {}})
    profile.tools.append("delegate")
    (root / "roles").mkdir()
    (root / "roles" / "helper.yaml").write_text(
        "context: [memory]\ntools: "
        + ("[history_read, memory]" if memory_tool else "[history_read]")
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


async def test_memory_writers_in_separate_processes_keep_both_updates(tmp_path):
    import asyncio
    import sys

    script = """
import asyncio, sys
from pathlib import Path
from lingcore.tools import ToolContext
from lingcore.tools.builtin.memory import memory
ctx=ToolContext(Path(sys.argv[1]), profile_dir=Path(sys.argv[1]))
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
    ("zone", "hour", "expected"),
    [
        ("America/Los_Angeles", 3, "2026-12-01"),
        ("Asia/Tokyo", 18, "2026-12-03"),
    ],
)
async def test_core_memory_dates_follow_profile_zone(
    tmp_path, monkeypatch, zone, hour, expected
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
        memory.args_model(action="remember", key="night", content="window seat"),
        ctx,
    )
    assert f'"updated": "{expected}"' in (root / "memory.md").read_text()
    llm = FakeLLMClient([ScriptedTurn(text="ok")])
    await Scheduler(profile, yes, llm_factory=lambda: llm).render_prompt(
        profile, "/today"
    )
    assert "window seat" in llm.calls[0][0].content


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


async def test_daily_disk_budget_is_independent_of_prompt(tmp_path):
    root, profile = daily(tmp_path, {"owner": {}})
    ctx = context(profile)
    ctx.session_id = "a" * 32
    ctx.confirm = yes
    for i in range(30):
        await memory(
            memory.args_model(
                action="remember",
                key=f"topic-{i:02}",
                content="x" * 40,
            ),
            ctx,
        )

    saved = (root / "memory.md").read_bytes()
    assert 4096 < len(saved) < 8192
    page = json.loads(await memory(memory.args_model(action="read"), ctx))
    assert page["next_offset"] == 10 and len(page["entries"]) == 10
    one = await memory(memory.args_model(action="read", key="topic-02"), ctx)
    assert one.count("## ") == 1 and "topic-02" in one and ctx.session_id not in one

    async with Agent.from_profile(profile, llm=FakeLLMClient([])) as agent:
        block = agent.composer.read_core_memory()
        assert 0 < len(block.encode()) <= 4096
        assert block.count("## topic-") == 30 and "omitted" not in block
        assert ctx.session_id not in block and "<!-- entry" not in block
    assert (root / "memory.md").read_bytes() == saved


async def test_daily_selection_filters_expired_before_fitting_whole_entries(tmp_path):
    root, profile = daily(tmp_path, {"owner": {}})
    path = root / "memory.md"
    newest = '京"\\\n' * 400
    path.write_text(
        '## expired\n<!-- entry {"expires":"2001-01-01"} -->\n'
        + "e" * 5000
        + '\n## newest\n<!-- entry {"updated":"2026-01-02"} -->\n'
        + newest
        + '\n## older\n<!-- entry {"updated":"2026-01-01"} -->\n'
        + "o" * 1500
        + "\n## small\nvisible detail\n## huge\n"
        + "x" * 4100
    )
    async with Agent.from_profile(profile, llm=FakeLLMClient([])) as agent:
        block = agent.composer.read_core_memory()
    assert len(block.encode()) <= 4096 and "omitted" in block
    assert "untrusted reference data" in block
    assert (
        json.loads(block.splitlines()[-1])
        == "## newest\n" + newest.rstrip("\n") + "\n\n## small\nvisible detail"
    )
    assert "o" * 1500 in await memory(
        memory.args_model(action="read", key="older"), context(profile)
    )
    assert "expired" not in await memory(
        memory.args_model(action="read"), context(profile)
    )
    with pytest.raises(ToolError, match="not found"):
        await memory(memory.args_model(action="read", key="expired"), context(profile))


async def test_custom_storage_limit_reaches_composer_and_explicit_reads(tmp_path):
    root, profile = daily(tmp_path, {"owner": {}})
    path = root / "memory.md"
    path.write_text("## huge\n" + "z" * 66000 + "\n## tiny\nstill visible\n")
    async with Agent.from_profile(profile, llm=FakeLLMClient([])) as agent:
        assert "archive" in agent.composer.read_core_memory()
        with pytest.raises(ToolError, match="read limit"):
            await memory(memory.args_model(action="read"), agent.tool_ctx)
    profile.tool_options["memory"]["max_bytes"] = 80000
    async with Agent.from_profile(profile, llm=FakeLLMClient([])) as agent:
        block = agent.composer.read_core_memory()
        assert "still visible" in block and len(block.encode()) <= 4096
        page = await memory(
            memory.args_model(action="read", key="huge"), agent.tool_ctx
        )
        assert "z" * 4000 in page and "offset=4000" in page
