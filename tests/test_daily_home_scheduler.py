from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from datetime import datetime, timedelta

import pytest

from lingcore.errors import ToolError
from lingcore.home.config import PromptSchedule
from lingcore.home.scheduler import Scheduler, context
from lingcore.home.state import database
from lingcore.integrations._profiles import linked_profile
from lingcore.message import ToolCall
from lingcore.tools.builtin.daily import schedule
from tests.fakes import FakeLLMClient, ScriptedTurn
from tests.support.daily_home import UTC, daily, yes


def test_scheduler_can_load_daily_plugins_before_first_agent(tmp_path):
    root, _ = daily(tmp_path, {"owner": {}})
    # The pytest process has already registered built-ins during collection.
    script = """
import sys
from pathlib import Path
from lingcore.config import AgentProfile
from lingcore.home.scheduler import Scheduler
from lingcore.tools import REGISTRY

async def send(*args):
    raise AssertionError("unexpected delivery during startup")

scheduler = Scheduler(AgentProfile.load(Path(sys.argv[1])), send)
assert scheduler.alarm_reader is not None
assert "daily_recall" in REGISTRY.names()
"""
    subprocess.run([sys.executable, "-c", script, str(root)], check=True, timeout=30)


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
        "agenda_read",
        "reminder_list",
        "home_status",
        "calendar_list",
        "task_list",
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
        "        if event.name == 'task_list':\n"
        "            return ToolDecision.deny('tasks restricted')\n"
    )
    profile.plugins.append("daily-policy")
    call = ToolCall(id="j", name="task_list", arguments={})
    llm = FakeLLMClient(
        [ScriptedTurn(tool_calls=[call]), ScriptedTurn(text="no access")]
    )
    await Scheduler(profile, yes, llm_factory=lambda: llm).render_prompt(
        profile, "/today"
    )
    assert "tasks restricted" in llm.calls[1][-1].content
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
            raise ConnectionError("private transport detail")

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
    profile.home.tick_seconds = 0.05  # only paces the run loop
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
