from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone

import pytest

from lingcore.agent import Agent
from lingcore.config import AgentProfile
from lingcore.errors import ToolError
from lingcore.home.config import HomeConfig, PromptSchedule
from lingcore.home.scheduler import Scheduler, context
from lingcore.home.state import database
from lingcore.integrations._profiles import linked_profile
from lingcore.message import ToolCall
from lingcore.profiles import initialize_profile
from lingcore.sessions import SessionStore
from lingcore.tools.builtin.daily import journal_read, schedule, task_list, task_update
from lingcore.tools.builtin.memory import memory
from tests.fakes import FakeLLMClient, ScriptedTurn

UTC = timezone.utc


def daily(tmp_path, settings):
    dest = initialize_profile("daily", destination=tmp_path / "daily")
    profile = AgentProfile.load(dest)
    profile.home = HomeConfig.model_validate({"principals": settings})
    profile.tool_options["clock"]["timezone"] = "UTC"
    return dest, profile


async def yes(_):
    return True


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


async def test_alarm_quiet_restart_edit_and_retry(tmp_path):
    root, p = daily(
        tmp_path,
        {
            "owner": {
                "identities": ["telegram:2"],
                "notify": "telegram:2",
                "quiet_hours": ["22:00", "08:00"],
            }
        },
    )
    now = datetime(2026, 12, 2, 7, 55, tzinfo=UTC)
    ics = "BEGIN:VCALENDAR\nVERSION:2.0\nBEGIN:VEVENT\nUID:dentist\nSUMMARY:Dentist\nDTSTART:20261202T080000Z\nDTEND:20261202T083000Z\nBEGIN:VALARM\nACTION:DISPLAY\nTRIGGER:-PT5M\nEND:VALARM\nEND:VEVENT\nEND:VCALENDAR\n"
    (root / "calendar.ics").write_text(ics)
    sent = []

    async def send(route, body, key):
        sent.append((route, body, key))
        if len(sent) == 1:
            raise OSError("temporary")

    def model():
        pytest.fail("calendar alarm used the model")

    def restart():
        return Scheduler(p, send, llm_factory=model)

    await restart().tick(now)
    assert not sent
    (root / "calendar.ics").write_text(ics.replace("SUMMARY:Dentist", "SUMMARY:Clinic"))
    # The queued alarm outlives the 24h window for discovering missed alarms.
    for m in (5, 2 * 1440 + 6, 2 * 1440 + 7):
        await restart().tick(now + timedelta(minutes=m))
    assert len(sent) == 2 and sent[0] == sent[1] and "Clinic" in sent[0][1]


async def test_scheduled_prompt_and_polled_condition_survive_restart(tmp_path):
    root, p = daily(
        tmp_path,
        {
            "owner": {
                "prompts": {
                    "agenda": {"command": "/today", "at": "08:00", "weekdays": [2]}
                },
                "conditions": {"notes": {"file": "notes.txt"}},
            }
        },
    )
    (root / "memory.md").write_text("## Travel preference\nWindow seat\n")
    p.workspace_path().mkdir()
    llm = FakeLLMClient([ScriptedTurn(text="agenda")])

    async def send(*args):
        pytest.fail("local inbox attempted network delivery")

    first = Scheduler(p, send, llm_factory=lambda: llm)
    now = datetime(2026, 12, 2, 7, 59, tzinfo=UTC)
    await first.tick(now)
    p.workspace_path().joinpath("notes.txt").write_text("new")
    await Scheduler(p, send, llm_factory=lambda: llm).tick(now + timedelta(minutes=2))
    await first.tick(now + timedelta(minutes=3))
    with database(context(p)) as db:
        messages = [
            r[0]
            for r in db.execute("SELECT body FROM outbox WHERE delivered IS NOT NULL")
        ]
    assert len(messages) == 2 and "agenda" in messages
    assert any("notes.txt" in m for m in messages)
    assert len(llm.calls) == 1 and llm.calls[0][-1].name == "schedule"
    assert llm.calls[0][0].role == "system" and "Window seat" in llm.calls[0][0].content
    assert all("Window seat" not in m.content for m in llm.calls[0][1:])
    names = {t["function"]["name"] for t in llm.tool_schemas[0]}
    assert names == {
        "calendar_list",
        "task_list",
        "journal_read",
        "read_file",
        "list_dir",
        "search",
    }


async def test_scheduled_command_keeps_configured_read_policy(tmp_path):
    from tests.support.plugin_foundation import write_plugin

    root, profile = daily(tmp_path, {"owner": {}})
    plugin = write_plugin(
        root / "plugins" / "daily-policy",
        "daily-policy",
        module="policy.py",
        hooks="Policy",
    )
    (plugin / "policy.py").write_text(
        "from lingcore.plugins import PluginHooks, ToolDecision\n"
        "class Policy(PluginHooks):\n"
        "    async def before_tool(self, event):\n"
        "        if event.name == 'journal_read':\n"
        "            return ToolDecision.deny('journal restricted')\n"
    )
    profile.plugins.append("daily-policy")
    call = ToolCall(id="j", name="journal_read", arguments={})
    llm = FakeLLMClient(
        [ScriptedTurn(tool_calls=[call]), ScriptedTurn(text="no access")]
    )
    await Scheduler(profile, yes, llm_factory=lambda: llm).render_prompt(
        profile, "/today"
    )
    assert "journal restricted" in llm.calls[1][-1].content
    assert "task_update" not in {t["function"]["name"] for t in llm.tool_schemas[0]}


@pytest.mark.parametrize(
    ("at", "weekdays", "next_delivery"),
    [
        ("18:00", [2], datetime(2026, 12, 2, 18, tzinfo=UTC)),
        ("08:00", [3], datetime(2026, 12, 3, 9, tzinfo=UTC)),
    ],
)
async def test_deferred_prompt_honors_edited_schedule(
    tmp_path, at, weekdays, next_delivery
):
    _, profile = daily(
        tmp_path,
        {
            "owner": {
                "quiet_hours": ["07:00", "09:00"],
                "prompts": {"agenda": {"command": "/today", "at": "08:00"}},
            }
        },
    )
    morning = datetime(2026, 12, 2, 8, tzinfo=UTC)
    llm = FakeLLMClient([ScriptedTurn(text="agenda")])
    await Scheduler(profile, yes, llm_factory=lambda: llm).tick(morning)
    person = profile.home.principals["owner"]
    person.prompts["agenda"] = PromptSchedule.model_validate(
        {"command": "/today", "at": at, "weekdays": weekdays}
    )
    restarted = Scheduler(profile, yes, llm_factory=lambda: llm)
    await restarted.tick(morning + timedelta(hours=1))
    assert not llm.calls
    await restarted.tick(next_delivery)
    await restarted.tick(next_delivery + timedelta(seconds=30))
    assert len(llm.calls) == 1
    with database(context(profile)) as db:
        assert [
            row["body"]
            for row in db.execute("SELECT body FROM outbox WHERE delivered IS NOT NULL")
        ] == ["agenda"]


async def test_schedules_require_expiry_and_fresh_confirmation(tmp_path):
    _, p = daily(tmp_path, {"owner": {}})
    ctx = context(linked_profile(p, "not-linked") or p)
    ctx.options["_home_principal"] = "owner"
    args = schedule.args_model(action="create", condition={"file": "notes.txt"})
    with pytest.raises(ToolError, match="expiry"):
        await schedule(args, ctx)
    args.condition.expires = datetime.now(UTC).date() + timedelta(days=2)
    with pytest.raises(ToolError, match="declined"):
        await schedule(args, ctx)
    ctx.confirm = yes
    await schedule(args, ctx)
    assert len(json.loads(await schedule(schedule.args_model(action="list"), ctx))) == 1


async def test_condition_delivery_continues_when_calendar_needs_repair(tmp_path):
    root, p = daily(
        tmp_path, {"owner": {"conditions": {"watch": {"file": "watch.txt"}}}}
    )
    p.workspace_path().mkdir()
    now = datetime(2026, 12, 2, 8, tzinfo=UTC)

    async def local(*args):
        pytest.fail("unexpected network delivery")

    scheduler = Scheduler(p, local)
    (root / "calendar.ics").write_bytes(b"\xff")
    await scheduler.tick(now)
    (p.workspace_path() / "watch.txt").write_text("new")
    await scheduler.tick(now + timedelta(minutes=1))
    with database(context(p)) as db:
        assert (
            "watch.txt"
            in db.execute(
                "SELECT body FROM outbox WHERE delivered IS NOT NULL"
            ).fetchone()[0]
        )


def test_recurring_alarm_uses_moved_occurrence_across_dst(tmp_path):
    from lingcore.home.scheduler import due_alarms

    root, p = daily(tmp_path, {"owner": {}})
    (root / "calendar.ics").write_text(
        "BEGIN:VCALENDAR\nVERSION:2.0\nBEGIN:VEVENT\nUID:visit\nSUMMARY:Visit\n"
        "DTSTART;TZID=America/New_York:20260307T090000\n"
        "DTEND;TZID=America/New_York:20260307T100000\nRRULE:FREQ=DAILY;COUNT=3\n"
        "BEGIN:VALARM\nACTION:DISPLAY\nTRIGGER:-PT30M\nEND:VALARM\nEND:VEVENT\n"
        "BEGIN:VEVENT\nUID:visit\nSUMMARY:Moved visit\n"
        "RECURRENCE-ID;TZID=America/New_York:20260308T090000\n"
        "DTSTART;TZID=America/New_York:20260308T120000\n"
        "DTEND;TZID=America/New_York:20260308T130000\n"
        "BEGIN:VALARM\nACTION:DISPLAY\nTRIGGER:-PT15M\nEND:VALARM\n"
        "END:VEVENT\nEND:VCALENDAR\n"
    )
    alarms = due_alarms(
        context(p),
        datetime(2026, 3, 7, tzinfo=UTC),
        datetime(2026, 3, 10, tzinfo=UTC),
        pending={},
    )
    assert sorted(datetime.fromtimestamp(fire, UTC) for fire, _ in alarms.values()) == [
        datetime(2026, 3, 7, 13, 30, tzinfo=UTC),
        datetime(2026, 3, 8, 15, 45, tzinfo=UTC),
        datetime(2026, 3, 9, 12, 30, tzinfo=UTC),
    ]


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


async def test_lark_home_drains_queued_messages_in_order(tmp_path, monkeypatch):
    import asyncio

    from tests.support.lark_bridge import PROFILE, FakeSender, message, setup_bridge

    entered, gate, done = asyncio.Event(), asyncio.Event(), asyncio.Event()

    class Sender(FakeSender):
        async def send_text(self, msg, text):
            if msg.message_id == "first" and text == "reply":
                entered.set()
                await gate.wait()
            await super().send_text(msg, text)
            if msg.message_id == "third" and text == "reply":
                done.set()

    _, _, bridge, sender = setup_bridge(
        tmp_path, monkeypatch, sender=Sender(), profile_text=PROFILE + "home: {}\n"
    )
    try:
        await bridge.handle_message(message("first"))
        await asyncio.wait_for(entered.wait(), 2)
        await bridge.handle_message(message("second", "next"))
        await bridge.handle_message(message("third", "last"))
        gate.set()
        await asyncio.wait_for(done.wait(), 2)
        assert [m.message_id for m, text in sender.sent if text == "reply"] == [
            "first",
            "second",
            "third",
        ]
    finally:
        gate.set()
        await bridge.shutdown()


async def test_home_console_and_single_service_shutdown(tmp_path, monkeypatch):
    import asyncio

    from lingcore.errors import ConfigError
    from lingcore.home import service

    _, p = daily(tmp_path, {"owner": {}})
    real_connection = service.connection
    llm = FakeLLMClient([ScriptedTurn(text="hello from home")])

    async def connect(profile, reader, writer):
        await real_connection(profile, reader, writer, llm=llm)

    monkeypatch.setattr(service, "connection", connect)
    directory = tmp_path / ("long-profile-" * 8) / "home"
    directory.parent.mkdir()
    socket = service.home_socket_path(directory, create=True)
    assert socket.parent != directory
    daemon = asyncio.create_task(service.serve(p, directory))
    try:
        async with asyncio.timeout(5):
            while not socket.exists():
                await asyncio.sleep(0.01)
            with pytest.raises(ConfigError, match="already owns"):
                await service.serve(p, directory)
            reader, writer = await asyncio.open_unix_connection(socket)
            assert json.loads(await reader.readline())[0] == "input"
            writer.write(b'"hello"\n')
            await writer.drain()
            chunks = []
            while True:
                kind, body = json.loads(await reader.readline())
                if kind == "message":
                    assert not body
                    break
                assert kind == "delta"
                chunks.append(body)
            assert "".join(chunks) == "hello from home"
            assert json.loads(await reader.readline())[0] == "input"
    finally:
        daemon.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(daemon, 3)
    assert not socket.exists()
    writer.close()
    await writer.wait_closed()


async def test_lark_linked_dm_can_fork_while_other_end_owns_session(
    tmp_path, monkeypatch
):
    from lingcore.sessions import open_store
    from tests.support.lark_bridge import PROFILE, message, setup_bridge

    profile, _, bridge, _ = setup_bridge(
        tmp_path,
        monkeypatch,
        profile_text=PROFILE
        + "home: {principals: {owner: {identities: ['feishu:ou_alice']}}}\n",
    )
    store, _ = open_store(profile)
    try:
        async with Agent.from_profile(
            profile,
            session_store=store,
            llm=FakeLLMClient([ScriptedTurn(text="private")]),
        ) as cli:
            async for _ in cli.run("from CLI"):
                pass
            target = cli.tool_ctx.session_id
            runtime = await bridge.runtime_for(message())
            assert runtime.store.db_path == store.db_path
            group = await bridge.runtime_for(
                message(chat_type="group", chat_id="oc_group", mentioned_bot=True)
            )
            assert group.store.db_path != store.db_path
            await bridge.handle_message(message(text=f"/fork {target}"))
            assert runtime.agent.tool_ctx.session_id != target
            assert (
                runtime.store.get(
                    runtime.agent.tool_ctx.session_id
                ).fork.parent_session_id
                == target
            )
    finally:
        await bridge.shutdown()
        store.close()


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


@pytest.mark.parametrize("transport", ["lark", "telegram"])
async def test_reconnect_to_leased_channel_session_persists_fresh_selection(
    tmp_path, monkeypatch, transport
):
    from lingcore.sessions import open_store

    if transport == "lark":
        from tests.support.lark_bridge import PROFILE, message, setup_bridge

        profile, config, first, sender = setup_bridge(
            tmp_path,
            monkeypatch,
            profile_text=PROFILE
            + "home: {principals: {owner: {identities: ['feishu:ou_alice']}}}\n",
        )
        constructor = (profile, config, sender)
        endpoint = (message(),)
    else:
        from tests.support.telegram_bridge import PROFILE, FakeSender, _setup

        profile, config, first = _setup(
            tmp_path,
            monkeypatch,
            profile_text=PROFILE
            + "home: {principals: {owner: {identities: ['telegram:11']}}}\n",
        )
        constructor = (profile, config)
        endpoint = (11, 11, FakeSender())

    try:
        original = (await first.runtime_for(*endpoint)).agent.tool_ctx.session_id
    finally:
        await first.shutdown()

    async def reconnect():
        bridge = type(first)(*constructor, llm_factory=first.llm_factory)
        try:
            return (await bridge.runtime_for(*endpoint)).agent.tool_ctx.session_id
        finally:
            await bridge.shutdown()

    store, _ = open_store(profile)
    with store:
        async with Agent.from_profile(
            profile, session_store=store, session_id=original, llm=FakeLLMClient([])
        ):
            replacement = await reconnect()
            assert replacement != original
        assert await reconnect() == replacement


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


async def test_delivery_backs_off_per_destination_and_logs_render_failure(
    tmp_path, caplog
):
    root, profile = daily(
        tmp_path,
        {
            "owner": {"identities": ["telegram:11"], "notify": "telegram:11"},
            "other": {"identities": ["telegram:22"], "notify": "telegram:22"},
        },
    )
    routes = []

    async def send(route, body, key):
        routes.append(route)
        if route == "telegram:11":
            raise OSError("private transport detail")

    for identity, jobs in [
        ("telegram:11", [("text", "one"), ("text", "two")]),
        ("telegram:22", [("prompt", "/missing private argument")]),
    ]:
        with database(context(linked_profile(profile, identity))) as db:
            db.executemany(
                "INSERT INTO outbox VALUES(?,?,?,?,0,NULL)",
                [(str(i), identity, kind, body) for i, (kind, body) in enumerate(jobs)],
            )
    await Scheduler(profile, send).tick()
    assert sorted(routes) == ["telegram:11", "telegram:22"]
    assert (
        "Scheduled command /missing failed (unknown scheduled command)" in caplog.text
    )
    assert "private" not in caplog.text


@pytest.mark.parametrize("stop_during_render", [False, True])
async def test_service_delivers_new_alarms_while_prompt_is_rendering(
    tmp_path, monkeypatch, stop_during_render
):
    from lingcore.home import scheduler

    now = datetime(2026, 12, 2, 8, tzinfo=UTC)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz)

    monkeypatch.setattr(scheduler, "datetime", Clock)
    root, profile = daily(
        tmp_path,
        {
            "owner": {
                "identities": ["telegram:11"],
                "notify": "telegram:11",
                "prompts": {"agenda": {"command": "/today", "at": "08:00"}},
            },
            "other": {"identities": ["telegram:22"], "notify": "telegram:22"},
        },
    )
    profile.home.tick_seconds = 1
    alarm = (
        "BEGIN:VCALENDAR\nVERSION:2.0\nBEGIN:VEVENT\nUID:train\nSUMMARY:Train\n"
        "DTSTART:20261202T080100Z\nDURATION:PT1H\nBEGIN:VALARM\nACTION:DISPLAY\n"
        "TRIGGER:PT0S\nEND:VALARM\nEND:VEVENT\nEND:VCALENDAR\n"
    )
    (root / "calendar.ics").write_text(alarm)
    other = linked_profile(profile, "telegram:22")
    (root / other.tool_options["calendar"]["path"]).write_text(alarm)
    started, release = asyncio.Event(), asyncio.Event()
    sent = asyncio.Queue()
    attempts = []

    async def render(_, command):
        attempts.append(command)
        started.set()
        await release.wait()
        return "agenda ready"

    async def send(route, body, key):
        await sent.put((route, body))

    service = Scheduler(profile, send)
    monkeypatch.setattr(service, "render_prompt", render)
    task = asyncio.create_task(service.run())
    try:
        async with asyncio.timeout(8):
            await started.wait()
            now += timedelta(minutes=1)
            reminders = [await sent.get(), await sent.get()]
            assert sorted(route for route, _ in reminders) == [
                "telegram:11",
                "telegram:22",
            ]
            assert all("Train" in body for _, body in reminders)
            if not stop_during_render:
                release.set()
                assert await sent.get() == ("telegram:11", "agenda ready")
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    if stop_during_render:
        restarted = Scheduler(profile, send)
        monkeypatch.setattr(restarted, "render_prompt", render)
        release.set()
        await restarted.tick(now)
        assert sent.get_nowait() == (
            "telegram:11",
            "Scheduled command was interrupted: /today",
        )
    assert attempts == ["/today"] and sent.empty()


async def test_invalid_scheduled_command_fails_doctor_and_startup(tmp_path):
    from lingcore.doctor import diagnose_profile
    from lingcore.errors import ConfigError
    from lingcore.home.service import running_home

    root, profile = daily(
        tmp_path,
        {"owner": {"prompts": {"morning": {"command": "/typo", "at": "08:00"}}}},
    )
    report = diagnose_profile(profile)
    assert any("owner.prompts.morning: /typo" in f.message for f in report.findings)
    with pytest.raises(ConfigError, match="morning: /typo"):
        async with running_home(profile):
            pytest.fail("started invalid home")
    assert not (root / ".lingcore/home/service.lock").exists()


async def test_home_console_serializes_parallel_tool_confirmations(
    tmp_path, monkeypatch
):
    import asyncio

    from lingcore.home import console
    from lingcore.message import ToolCall

    root, profile = daily(tmp_path, {"owner": {}})
    approval_prompts = asyncio.Queue()
    user_prompts = asyncio.Queue()
    answers = asyncio.Queue(maxsize=1)

    async def capture(writer, kind, text):
        if kind == "confirm":
            await approval_prompts.put(text)
        elif kind == "input":
            await user_prompts.put(text)

    monkeypatch.setattr(console, "emit", capture)
    llm = FakeLLMClient(
        [
            ScriptedTurn(
                tool_calls=[
                    ToolCall(
                        id="m",
                        name="memory",
                        arguments={
                            "action": "remember",
                            "key": "seat",
                            "content": "window",
                        },
                    ),
                    ToolCall(
                        id="s",
                        name="schedule",
                        arguments={
                            "action": "create",
                            "condition": {"file": "trip.md", "expires": "2099-01-01"},
                        },
                    ),
                ]
            ),
            ScriptedTurn(text="done"),
        ]
    )
    task = asyncio.create_task(console.conversation(profile, answers, None, llm=llm))
    try:
        async with asyncio.timeout(5):
            await user_prompts.get()
            await answers.put("Remember my seat preference and watch the trip file")
            for _ in range(2):
                prompt = await approval_prompts.get()
                # Let the other tool reach its confirmation while the user reads.
                await asyncio.sleep(0)
                assert approval_prompts.empty()
                await answers.put("yes" if "persistent memory" in prompt else "no")
            await user_prompts.get()
            await answers.put("/exit")
            await task
        assert "window" in (root / "memory.md").read_text()
        with database(context(profile)) as db:
            assert not db.execute("SELECT 1 FROM schedules").fetchone()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_cli_workspace_override_displays_authored_home_location(
    tmp_path, monkeypatch
):
    from lingcore import __main__ as cli

    root, profile = daily(tmp_path, {"owner": {}})
    other = tmp_path / "other"
    factory = Agent.from_profile
    monkeypatch.setattr(
        Agent,
        "from_profile",
        lambda profile, **kw: factory(profile, llm=FakeLLMClient([]), **kw),
    )

    async def session(agent, frontend):
        assert agent.tool_ctx.workspace == other
        prompts = []

        async def decline(prompt):
            prompts.append(prompt)
            return False

        agent.tool_ctx.confirm = decline
        with pytest.raises(ToolError, match="declined"):
            await schedule(
                schedule.args_model(
                    action="create",
                    condition={"file": "note.txt", "expires": "2099-01-01"},
                ),
                agent.tool_ctx,
            )
        assert f"Home workspace: {profile.workspace_path()}\n" in prompts[0]

    monkeypatch.setattr(cli, "run_session", session)
    assert (
        await cli._main_async(
            cli._parse_args(["-p", str(root), "--workspace", str(other)])
        )
        == 0
    )
