"""Exercise the Daily template with isolated stores and real command dispatch."""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from lingcore.__main__ import main
from lingcore.agent import Agent
from lingcore.doctor import diagnose_profile
from lingcore.errors import ConfigError, ToolError
from lingcore.events import ToolResultEvent
from lingcore.home.config import validate_scheduled_commands
from lingcore.home.scheduler import Scheduler, context
from lingcore.home.state import database, local_inbox
from lingcore.profile_upgrade import update_profile
from lingcore.profiles import initialize_profile
from tests.fakes import FakeLLMClient, ScriptedTurn
from tests.support.daily_home import daily, yes
from tests.support.episodes import LINK, call, invoke, save

UTC = timezone.utc


async def series(agent):
    added = await invoke(
        agent,
        "calendar_add",
        events=[
            dict(
                title="Standup",
                start="2027-01-05T10:00",
                repeat={"frequency": "weekly", "count": 4},
                reminders=[10],
            )
        ],
    )
    return re.search(r"\[id ([^\]]+)\]", added)[1]


@pytest.mark.parametrize("moved", [True, False])
async def test_cancel_one_occurrence_keeps_other_meetings_and_history(tmp_path, moved):
    root, p = daily(tmp_path, {"owner": {}})
    async with Agent.from_profile(p, llm=FakeLLMClient([]), confirm=yes) as a:
        uid = await series(a)
        ref = dict(
            type="calendar",
            scope="occurrence",
            id=uid,
            occurrence="instant:2027-01-12T10:00:00Z",
        )
        note = await save(a, "A reason for Tuesday", links=[ref])
        if moved:
            await invoke(
                a,
                "calendar_update",
                id=uid,
                scope="occurrence",
                occurrence="2027-01-12T10:00",
                changes={"start": "2027-01-13T15:00"},
            )
        path = root / "calendar.ics"
        before = path.read_bytes()
        await invoke(a, "calendar_remove", ids=[uid], error="scope")
        await invoke(
            a, "calendar_remove", ids=[uid], occurrence="2027-01-12", error="scope"
        )
        await invoke(
            a,
            "calendar_remove",
            ids=[uid],
            scope="series",
            occurence="typo",
            error="extra",
        )
        seen = []

        async def decline(prompt):
            seen.append(prompt)
            return False

        a.tool_ctx.confirm = decline
        await invoke(a, "calendar_remove", ids=[uid], scope="series", error="declined")
        assert seen and "entire series" in seen[0] and "A reason for Tuesday" in seen[0]
        assert path.read_bytes() == before
        a.tool_ctx.confirm = yes
        await invoke(
            a,
            "calendar_remove",
            ids=[uid],
            scope="occurrence",
            occurrence=ref["occurrence"],
        )
        result = await invoke(a, "calendar_list", start="2027-01-01", end="2027-01-31")
        assert (
            result.count("Standup") == 3
            and "2027-01-12" not in result
            and "2027-01-13" not in result
        )
        page = await invoke(a, "episode_read", id=note["id"])
        assert page["episode"]["links"][0]["state"] == "detached"
        cancelled = path.read_text()
        exception = next(
            c for c in cancelled.split("BEGIN:VEVENT") if "STATUS:CANCELLED" in c
        )
        assert "LAST-MODIFIED:" in exception and "BEGIN:VALARM" not in exception
        await invoke(
            a,
            "calendar_remove",
            ids=[uid],
            scope="occurrence",
            occurrence=ref["occurrence"],
            error="already cancelled",
        )
        assert path.read_text() == cancelled


async def test_removal_rechecks_calendar_after_confirmation(tmp_path):
    root, p = daily(tmp_path, {"owner": {}})

    async def changed(_):
        path = root / "calendar.ics"
        path.write_text(path.read_text().replace("Standup", "Changed"))
        return True

    async with Agent.from_profile(p, llm=FakeLLMClient([]), confirm=changed) as a:
        uid = await series(a)
        await invoke(
            a,
            "calendar_remove",
            ids=[uid],
            scope="series",
            error="changed during approval",
        )
        assert "Changed" in (root / "calendar.ics").read_text()


@pytest.mark.parametrize(
    "command,expected",
    [
        ("brief", {"search_web", "fetch_url", "read_file"}),
        ("compare", {"search_web", "fetch_url", "read_file", "memory"}),
        ("summarize", {"read_file", "list_dir", "search", "pdf2md", "fetch_url"}),
        ("event", {"calendar_list", "calendar_add", "home_status"}),
        (
            "plan",
            {
                "agenda_read",
                "calendar_list",
                "task_list",
                "memory",
                "episode_read",
                "fetch_url",
                "search_web",
                "read_file",
                "list_dir",
                "search",
                "home_status",
            },
        ),
    ],
)
async def test_command_grants_and_next_turn(tmp_path, command, expected):
    _, p = daily(tmp_path, {"owner": {}})
    llm = FakeLLMClient(
        [
            ScriptedTurn(
                tool_calls=[
                    call("task_update", action="add", title="unrequested"),
                    call("memory", action="remember", key="a", content="b"),
                ]
            ),
            ScriptedTurn(text="ok"),
            ScriptedTurn(text="next"),
        ]
    )
    async with Agent.from_profile(p, llm=llm, confirm=yes) as a:
        incoming = a.commands.resolve("/" + command + " test", reserved=())
        # Simulate an older attachment frontend that forwards display text only.
        incoming = incoming.model_copy(update={"command_tools": None})
        replies = [
            e.result async for e in a.run(incoming) if isinstance(e, ToolResultEvent)
        ]
        assert len(replies) == 2 and not any(r.ok for r in replies)
        assert {t["function"]["name"] for t in llm.tool_schemas[0]} == expected
        assert await invoke(a, "task_list") == []
        async for _ in a.run("normal next turn"):
            pass
        assert any(t["function"]["name"] == "task_update" for t in llm.tool_schemas[-1])


@pytest.mark.parametrize(
    "cmd",
    ["/brief news", "/compare a b", "/event meeting", "/summarize https://example.org"],
)
async def test_schedule_rejects_unavailable_commands_in_config_and_tool(tmp_path, cmd):
    _, p = daily(
        tmp_path, {"owner": {"prompts": {"bad": {"command": cmd, "at": "08:00"}}}}
    )
    with pytest.raises(ConfigError, match="scheduled"):
        validate_scheduled_commands(p)
    p.home.principals["owner"].prompts.clear()
    async with Agent.from_profile(p, llm=FakeLLMClient([]), confirm=yes) as a:
        await invoke(
            a,
            "schedule",
            action="create",
            prompt={"command": cmd, "at": "12:00", "expires": "2099-01-01"},
            error="unavailable",
        )
    with pytest.raises(ToolError, match="unavailable"):
        await Scheduler(p, yes).render_prompt(p, cmd)


async def test_local_day_in_other_zone_and_overlaps(tmp_path):
    _, p = daily(tmp_path, {"owner": {}})
    p.tool_options["clock"]["timezone"] = "Asia/Tokyo"
    p.tool_options["calendar"]["timezone"] = "America/Los_Angeles"
    async with Agent.from_profile(p, llm=FakeLLMClient([]), confirm=yes) as a:
        await invoke(
            a,
            "calendar_add",
            events=[
                dict(
                    title="Tokyo morning",
                    start="2026-07-07T09:00+09:00",
                    reminders=[15],
                ),
                dict(title="Overlap", start="2026-07-07T09:30+09:00"),
                dict(title="Tomorrow", start="2026-07-08T10:00+09:00"),
                dict(title="All day", start="2026-07-07"),
            ],
        )
        data = json.loads(await invoke(a, "calendar_list", agenda_day="2026-07-07"))
        day, first, second = data["events"]
        assert day["timing"] == "all_day"
        assert first["start"] == "2026-07-07T09:00:00+09:00"
        assert first["saved_alarm_minutes"] == [15]
        assert second["saved_alarm_minutes"] == []
        assert first["event_alarm_state"] == "saved"
        assert second["event_alarm_state"] == "no_supported_alarm"
        assert first["conflict"] and second["conflict"]
        assert first["attendance"] == "unknown" and data["coverage"] == "local_only"


async def test_agenda_uses_one_authorized_lookup_and_scheduled_view_excludes_it(
    tmp_path,
):
    _, p = daily(tmp_path, {"owner": {}})
    llm = FakeLLMClient(
        [
            ScriptedTurn(tool_calls=[call("agenda_read")]),
            ScriptedTurn(tool_calls=[call("episode_read", targets=LINK)]),
            ScriptedTurn(text="ok"),
        ]
    )
    async with Agent.from_profile(p, llm=llm, confirm=yes) as a:
        await invoke(a, "task_update", action="add", title="Print badges")
        await save(a, "Printer failed", links=LINK)
        with database(a.tool_ctx) as db:
            db.executemany(
                "INSERT INTO tasks(title,due) VALUES(?,?)",
                [(f"Future {i}", "2099-10-01") for i in range(101)],
            )
        listing = await invoke(a, "task_list")
        assert listing["total"] == 102 and listing["has_more"]
        turn = a.commands.resolve("/today", reserved=())
        first, second = [
            e.result async for e in a.run(turn) if isinstance(e, ToolResultEvent)
        ]
        assert first.ok and not second.ok
        data = json.loads(first.content)
        assert data["context"]["episodes"][0]["summary"] == "Printer failed"
        assert data["tasks"]["undated"]["total"] == 1
        assert data["tasks"]["upcoming"]["has_more"]
        assert data["home"]["service"] == "offline"
    model = FakeLLMClient(
        [ScriptedTurn(tool_calls=[call("agenda_read")]), ScriptedTurn(text="ok")]
    )
    await Scheduler(p, yes, llm_factory=lambda: model).render_prompt(p, "/today")
    scheduled = next(m.content for m in model.calls[-1] if m.role == "tool")
    assert "Print badges" in scheduled and "Printer failed" not in scheduled
    assert "context" not in json.loads(scheduled)


async def test_task_edit_history_cancellation_recurring_and_links(tmp_path):
    _, p = daily(tmp_path, {"owner": {}})
    async with Agent.from_profile(p, llm=FakeLLMClient([]), confirm=yes) as a:
        uid = await series(a)
        ref = dict(type="calendar", id=uid, scope="series")
        await invoke(
            a, "task_update", action="add", title="Work", due="2027-01-01", calendar=ref
        )
        await invoke(
            a,
            "task_update",
            action="edit",
            id=1,
            expected_revision=1,
            title="Weekly report",
            due="2027-01-05",
            priority="high",
            repeat_days=7,
        )
        await invoke(
            a,
            "task_update",
            action="cancel",
            id=1,
            expected_revision=1,
            error="revision",
        )
        row = (await invoke(a, "task_list", query="REPORT", priority="high"))[0]
        assert row["calendar"] == ref and row["revision"] == 2
        await invoke(a, "task_update", action="complete", id=1)
        assert (await invoke(a, "task_list"))[0]["due"] == "2027-01-12"
        await invoke(a, "task_update", action="cancel", id=1)
        assert await invoke(a, "task_list") == []
        assert (await invoke(a, "task_list", status="cancelled"))[0]["id"] == 1
        assert "Standup" in await invoke(
            a, "calendar_list", start="2027-01-05", end="2027-01-05"
        )
        await invoke(a, "task_update", action="reopen", id=1)
        await invoke(
            a, "task_update", action="edit", id=1, clear=["due", "repeat_days"]
        )
        row = (await invoke(a, "task_list", window="undated"))[0]
        assert "due" not in row
        history = await invoke(a, "task_list", history_id=1, paged=True, limit=2)
        assert history["total"] == 6 and history["has_more"]
    p.skill_gated_tools = ["calendar_list"]
    async with Agent.from_profile(p, llm=FakeLLMClient([])) as a:
        assert uid not in json.dumps(await invoke(a, "task_list", history_id=1))
        assert uid not in json.dumps(await invoke(a, "task_list"))


async def test_one_time_and_task_reminders_survive_restarts(tmp_path):
    _, p = daily(tmp_path, {"owner": {}})
    now = datetime.now(UTC)
    async with Agent.from_profile(p, llm=FakeLLMClient([]), confirm=yes) as a:
        await invoke(a, "schedule", action="once", after_minutes=5, message="Call")
        await invoke(
            a,
            "task_update",
            action="add",
            title="Pay",
            remind_at=(now + timedelta(minutes=5)).isoformat(),
        )
        await invoke(
            a,
            "task_update",
            action="add",
            title="Skip",
            remind_at=(now + timedelta(minutes=5)).isoformat(),
        )
        await invoke(a, "task_update", action="complete", id=2)
        await Scheduler(p, yes).tick(now + timedelta(minutes=6))
        await Scheduler(p, yes).tick(now + timedelta(minutes=7))
        assert sorted(x["body"] for x in local_inbox(context(p))) == [
            "Call",
            "Task reminder · Pay",
        ]
        assert await invoke(a, "schedule", action="list") == []
        [task] = await invoke(a, "task_list")
        assert "remind_at" not in task and task["revision"] == 1
        assert (
            "remind_at"
            not in (await invoke(a, "agenda_read"))["tasks"]["undated"]["tasks"][0]
        )
        history = await invoke(a, "task_list", history_id=1)
        assert "remind_at" in history["history"][0]["task"]
        status = await invoke(a, "home_status")
        assert status["last_scan"] and status["pending_notifications"] == 0


async def test_old_database_is_rejected_without_mutation(tmp_path):
    root, p = daily(tmp_path, {"owner": {}})
    path = root / ".lingcore" / "daily.sqlite3"
    with sqlite3.connect(path) as db:
        db.executescript(
            "CREATE TABLE tasks(id INTEGER PRIMARY KEY,title TEXT,due TEXT,done INTEGER); CREATE TABLE outbox(key TEXT PRIMARY KEY,delivered REAL); INSERT INTO tasks VALUES(42,'Keep',NULL,0); PRAGMA user_version=1;"
        )
    with pytest.raises(ToolError, match="fresh database"):
        with database(context(p)):
            pass
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT title FROM tasks").fetchone()[0] == "Keep"


def test_diagnostics_and_safe_upgrade(tmp_path, monkeypatch, capsys):
    import lingcore.profiles as profiles

    monkeypatch.delenv("SEARXNG_URL", raising=False)
    monkeypatch.delenv("LINGCORE_SEARCH_PROVIDER", raising=False)
    root, p = daily(tmp_path, {"owner": {}})
    report = diagnose_profile(p)
    assert any("SEARXNG_URL" in f.message for f in report.warnings)
    (root / ".env").write_text("PRIVATE=never-show")
    (root / "memory.md").write_text("keep")
    (root / "workflow.md").write_text("custom")
    new = initialize_profile("daily", destination=tmp_path / "new" / "daily")
    (new / "config.yaml").write_text("new config")
    (new / "workflow.md").write_text("new workflow")
    monkeypatch.setattr(profiles, "_PACKAGED_TEMPLATE_ROOT", new.parent)
    import lingcore.profile_upgrade as upgrade

    monkeypatch.setattr(upgrade, "_template_root", lambda: new.parent)
    old = (root / "config.yaml").read_bytes()
    assert main(["profile", "upgrade", "daily", "-d", str(root), "--dry-run"]) == 0
    assert "never-show" not in capsys.readouterr().out
    assert (root / "config.yaml").read_bytes() == old
    assert main(["profile", "upgrade", "daily", "-d", str(root)]) == 0
    assert (root / "config.yaml").read_text() == "new config"
    assert (root / "workflow.md").read_text() == "custom"
    assert (root / "memory.md").read_text() == "keep"
    assert (root / ".env").read_text() == "PRIVATE=never-show"
    assert update_profile(root, "daily")["config.yaml"] == "current"
    (root / "workflow.md").unlink()
    (root / "workflow.md").symlink_to(root / ".env")
    with pytest.raises(ConfigError):
        update_profile(root, "daily", apply=True)


async def test_home_status_tracks_and_clears_failed_delivery(tmp_path):
    _, p = daily(
        tmp_path, {"owner": {"identities": ["telegram:2"], "notify": "telegram:2"}}
    )
    attempts = []

    async def send(route, body, key):
        attempts.append((route, body, key))
        if len(attempts) == 1:
            raise OSError("offline")

    async with Agent.from_profile(p, llm=FakeLLMClient([]), confirm=yes) as a:
        await invoke(a, "schedule", action="once", after_minutes=1, message="Call")
        due = datetime.now(UTC) + timedelta(minutes=2)
        await Scheduler(p, send).tick(due)
        status = await invoke(a, "home_status")
        assert status["pending_notifications"] == status["pending_after_failure"] == 1
        assert "telegram:2" not in json.dumps(status)
        await Scheduler(p, send).tick(due + timedelta(minutes=2))
        status = await invoke(a, "home_status")
        assert status["pending_notifications"] == status["pending_after_failure"] == 0
        assert len(attempts) == 2 and attempts[0] == attempts[1]
        assert await invoke(a, "schedule", action="list") == []


async def test_agenda_respects_nested_plugin_denials(tmp_path):
    from tests.support.plugin_foundation import write_plugin

    root, p = daily(tmp_path, {"owner": {}})
    plugin = write_plugin(
        root / "plugins" / "restrict", "restrict", module="policy.py", hooks="Policy"
    )
    (plugin / "policy.py").write_text(
        "from lingcore.plugins import PluginHooks, ToolDecision\n"
        "class Policy(PluginHooks):\n"
        "    async def before_tool(self, event):\n"
        "        if event.name == 'episode_read':\n"
        "            return ToolDecision.deny('restricted')\n"
    )
    p.plugins.append("restrict")
    async with Agent.from_profile(p, llm=FakeLLMClient([]), confirm=yes) as a:
        await invoke(a, "task_update", action="add", title="Plan")
        await save(a, "Private reason", links=LINK)
        result = await invoke(a, "agenda_read")
        assert result["tasks"]["undated"]["tasks"][0]["title"] == "Plan"
        assert "linked context" in result["incomplete"]
        assert "Private reason" not in json.dumps(result)


async def test_daily_clock_errors_are_actionable(tmp_path):
    _, p = daily(tmp_path, {"owner": {}})
    async with Agent.from_profile(p, llm=FakeLLMClient([])) as a:
        a.tool_ctx.options["clock"] = {"timezone": "Not/AZone"}
        for tool in ("agenda_read", "task_list", "home_status"):
            error = await invoke(a, tool, error="clock.timezone")
            assert "internal error" not in error


@pytest.mark.parametrize("bad_key", [False, True])
async def test_calendar_provider_failure_does_not_block_other_reminders(
    tmp_path, bad_key
):
    _, p = daily(tmp_path, {"owner": {}})
    async with Agent.from_profile(p, llm=FakeLLMClient([]), confirm=yes) as a:
        await invoke(
            a, "schedule", action="once", message="Collect mail", after_minutes=1
        )
        scheduler = Scheduler(p, yes)

        def unavailable(ctx, since, now, *, pending):
            if bad_key:
                return {"once:other": (now.timestamp(), "Invalid key")}
            raise OSError("calendar unavailable")

        scheduler.alarm_reader = unavailable
        await scheduler.tick(datetime.now(UTC) + timedelta(minutes=2))
        assert [n["body"] for n in local_inbox(context(p))] == ["Collect mail"]
        status = await invoke(a, "home_status")
        assert status["last_alarm_scan"] == "no"


async def test_linked_principals_see_own_status_and_shared_service(tmp_path):
    from lingcore.home.service import reserve_home
    from lingcore.integrations._profiles import principal_profile, scoped_profile

    root, p = daily(
        tmp_path,
        {
            "owner": {},
            "guest": {
                "identities": ["telegram:42"],
                "notify": "telegram:42",
                "quiet_hours": ["23:00", "06:00"],
                "prompts": {"plan": {"command": "/plan", "at": "08:00"}},
            },
        },
    )
    guest = principal_profile(p, "guest")
    assert guest.home is None
    with reserve_home(p):
        async with Agent.from_profile(guest, llm=FakeLLMClient([])) as a:
            result = await invoke(a, "home_status")
            assert result["service"] == "running"
            assert result["notification_route"] == "telegram"
            assert result["quiet_hours"] == ["23:00:00", "06:00:00"]
            assert result["active_schedules"] == 1
            assert "telegram:42" not in json.dumps(result)
        async with Agent.from_profile(p, llm=FakeLLMClient([])) as a:
            result = await invoke(a, "home_status")
            assert result["active_schedules"] == 0
            assert result["notification_route"] == "local"
    isolated = scoped_profile(
        guest, state_dir=".lingcore/chat", user_dir=root / ".lingcore/chat/other"
    )
    assert "_home_status" not in isolated.tool_options


@pytest.mark.parametrize(
    ("action", "status"), [("cancel", "cancelled"), ("complete", "completed")]
)
async def test_cannot_cancel_closed_tasks_or_rewrite_history(tmp_path, action, status):
    _, p = daily(tmp_path, {"owner": {}})
    async with Agent.from_profile(p, llm=FakeLLMClient([]), confirm=yes) as a:
        await invoke(a, "task_update", action="add", title="Volunteer")
        await invoke(a, "task_update", action=action, id=1)

        async def unexpected(_):
            pytest.fail("a rejected state transition requested approval")

        a.tool_ctx.confirm = unexpected
        await invoke(a, "task_update", action="cancel", id=1, error=f"already {status}")
        [row] = await invoke(a, "task_list", status=status)
        assert row["revision"] == 2 and row["status"] == status
        history = await invoke(a, "task_list", history_id=1, offset=0)
        assert history["total"] == 2 and history["offset"] == 0
        assert history["history"][0]["task"] == row
        if action == "cancel":
            assert "done" not in row
            with database(a.tool_ctx) as db:
                assert (
                    db.execute("SELECT done FROM tasks WHERE id=1").fetchone()[0] == 1
                )
        else:
            assert row["done"] == 1


@pytest.mark.parametrize("identity", ["", "UID:duplicate\n"])
async def test_imported_agenda_missing_ids_and_uncertain_timezone(tmp_path, identity):
    from lingcore.bundled_plugins.calendar.alarms import due_alarms

    root, p = daily(tmp_path, {"owner": {}})
    (root / "calendar.ics").write_text(f"""BEGIN:VCALENDAR
VERSION:2.0
BEGIN:VEVENT
{identity}SUMMARY:No alarm
DTSTART:20270105T090000Z
END:VEVENT
BEGIN:VEVENT
{identity}SUMMARY:With alarm
DTSTART:20270105T100000Z
BEGIN:VALARM
ACTION:DISPLAY
TRIGGER:-PT15M
END:VALARM
END:VEVENT
BEGIN:VEVENT
UID:custom
SUMMARY:Custom timezone
DTSTART;TZID=Custom/Here:20270105T120000
END:VEVENT
END:VCALENDAR
""")
    async with Agent.from_profile(p, llm=FakeLLMClient([])) as a:
        data = json.loads(await invoke(a, "calendar_list", agenda_day="2027-01-05"))
        assert data["coverage"] == "incomplete" and data["omitted"] is None
        assert [item["saved_alarm_minutes"] for item in data["events"]] == [[], [], []]
        assert all("unsupported" in item["alarm_scan"] for item in data["events"][:2])
        start = datetime(2027, 1, 5, tzinfo=UTC)
        assert (
            due_alarms(a.tool_ctx, start, start + timedelta(days=1), pending={}) == {}
        )
        entry = data["events"][-1]
        assert (
            entry["title"] == "Custom timezone" and entry["memory_link"] == "unresolved"
        )
        assert entry["timing"] == "unknown" and entry["conflict"] is None
        await invoke(a, "calendar_remove", ids=["  "], error="blank")


async def test_agenda_skips_link_validation_without_episode_permission(
    tmp_path, monkeypatch
):
    _, p = daily(tmp_path, {"owner": {}})
    p.tools = ["agenda_read", "calendar_list", "task_list", "home_status"]

    async def invalid_target(args, ctx):
        return json.dumps(
            {"events": [{"id": "x" * 193, "scope": "event"}], "coverage": "local_only"}
        )

    async with Agent.from_profile(p, llm=FakeLLMClient([])) as a:
        monkeypatch.setattr(a.tools.get("calendar_list"), "fn", invalid_target)
        result = await invoke(a, "agenda_read")
        assert not result["incomplete"] and "context" not in result


async def test_schedule_inherits_implicit_read_only_policy(tmp_path):
    root, p = daily(tmp_path, {"owner": {}})
    (root / "commands/legacy.md").write_text(
        "---\nread_only: true\n---\nCheck local commitments."
    )
    model = FakeLLMClient([ScriptedTurn(text="ok"), ScriptedTurn(text="ok")])
    async with Agent.from_profile(p, llm=model) as a:
        async for _ in a.run(a.commands.resolve("/legacy", reserved=())):
            pass
    await Scheduler(p, yes, llm_factory=lambda: model).render_prompt(p, "/legacy")
    interactive, scheduled = (
        {t["function"]["name"] for t in schemas} for schemas in model.tool_schemas
    )
    assert "task_list" in scheduled and scheduled <= interactive
    assert not {"agenda_read", "home_status"} & scheduled


@pytest.mark.parametrize(
    "metadata",
    ["tools: [calendar_add]", "read_only: true\nrequired_tools: [home_status]"],
)
async def test_schedule_rejects_unusable_grants(tmp_path, metadata):
    root, p = daily(
        tmp_path, {"owner": {"prompts": {"bad": {"command": "/custom", "at": "12:00"}}}}
    )
    (root / "commands/custom.md").write_text(f"---\n{metadata}\n---\nRun it.")
    with pytest.raises(ConfigError, match="unavailable"):
        validate_scheduled_commands(p)
    p.home.principals["owner"].prompts.clear()
    async with Agent.from_profile(p, llm=FakeLLMClient([]), confirm=yes) as a:
        await invoke(
            a,
            "schedule",
            action="create",
            prompt={"command": "/custom", "at": "12:00", "expires": "2099-01-01"},
            error="unavailable",
        )
    with pytest.raises(ToolError, match="unavailable"):
        await Scheduler(p, yes).render_prompt(p, "/custom")


@pytest.mark.parametrize(
    "zone,instant",
    [("Asia/Tokyo", "9999-12-31T23:00:00Z"), ("UTC", "9999-12-31T23:00:00-05:00")],
)
async def test_unrepresentable_reminders_are_rejected_without_writing(
    tmp_path, zone, instant
):
    _, p = daily(tmp_path, {"owner": {}})
    p.tool_options["clock"]["timezone"] = zone
    async with Agent.from_profile(p, llm=FakeLLMClient([]), confirm=yes) as a:
        for tool, values in [
            ("schedule", dict(action="once", message="test", at=instant)),
            ("task_update", dict(action="add", title="test", remind_at=instant)),
        ]:
            error = await invoke(a, tool, **values, error="out of range")
            assert "internal error" not in error
        assert (
            await invoke(a, "task_list") == []
            and await invoke(a, "schedule", action="list") == []
        )


async def test_alarm_scan_disabled_is_distinct_from_failure(tmp_path):
    _, p = daily(tmp_path, {"owner": {"alarms": False}})
    await Scheduler(p, yes).tick()
    async with Agent.from_profile(p, llm=FakeLLMClient([])) as a:
        status = await invoke(a, "home_status")
        assert (
            status["calendar_alarm_scanning"] == status["last_alarm_scan"] == "disabled"
        )


@pytest.mark.parametrize(
    ("start", "selector", "rid"),
    [
        ("20270105T100000Z", "instant:2027-01-12T10:00:00Z", "20270112T100000Z"),
        ("20270105T100000", "floating:2027-01-12T10:00:00", "20270112T100000"),
        ("20270105", "date:2027-01-12", "20270112"),
    ],
)
async def test_calendar_update_with_original_typed_selector(
    tmp_path, start, selector, rid
):
    root, p = daily(tmp_path, {"owner": {}})
    path = root / "calendar.ics"
    path.write_text(f"""BEGIN:VCALENDAR
VERSION:2.0
BEGIN:VEVENT
UID:meeting
SUMMARY:Standup
DTSTART:{start}
RRULE:FREQ=WEEKLY;COUNT=3
END:VEVENT
END:VCALENDAR
""")
    async with Agent.from_profile(p, llm=FakeLLMClient([]), confirm=yes) as a:
        await invoke(
            a,
            "calendar_update",
            id="meeting",
            scope="occurrence",
            occurrence=selector,
            changes={"title": "Follow-up"},
        )
        listing = await invoke(a, "calendar_list", start="2027-01-01", end="2027-01-31")
        assert listing.count("Standup") == 2 and listing.count("Follow-up") == 1
        assert f"[occurrence {selector}]" in listing
        assert re.search(r"^RECURRENCE-ID[^:]*:" + rid + "$", path.read_text(), re.M)


async def test_removing_single_event_shows_linked_note_before_committing(tmp_path):
    root, p = daily(tmp_path, {"owner": {}})
    async with Agent.from_profile(p, llm=FakeLLMClient([]), confirm=yes) as a:
        event = await invoke(
            a, "calendar_add", events=[dict(title="Lunch", start="2027-01-05T11:00")]
        )
        uid = re.search(r"\[id ([^\]]+)\]", event)[1]
        saved = await save(
            a,
            "The client prefers noon",
            links=[dict(type="calendar", scope="event", id=uid)],
        )
        path = root / "calendar.ics"
        before = path.read_bytes()

        async def decline(prompt):
            assert "The client prefers noon" in prompt and "Lunch" in prompt
            return False

        a.tool_ctx.confirm = decline
        await invoke(a, "calendar_remove", ids=[uid], error="declined")
        assert path.read_bytes() == before
        a.tool_ctx.confirm = yes
        await invoke(a, "calendar_remove", ids=[uid])
        assert (await invoke(a, "episode_read", id=saved["id"]))["episode"]["links"][0][
            "state"
        ] == "detached"


@pytest.mark.parametrize("edit", ["title", "remind_at"])
async def test_task_edit_invalidates_queued_reminder(tmp_path, edit):
    _, p = daily(tmp_path, {"owner": {}})
    async with Agent.from_profile(p, llm=FakeLLMClient([]), confirm=yes) as a:
        now = datetime.now(UTC)
        await invoke(
            a,
            "task_update",
            action="add",
            title="Original",
            remind_at=(now + timedelta(minutes=10)).isoformat(),
        )
        scheduler = Scheduler(p, yes)
        scheduler.scan(p, p.home.principals["owner"], now + timedelta(minutes=12))
        assert (await invoke(a, "home_status"))["pending_notifications"] == 1
        [pending] = await invoke(a, "task_list")
        assert "remind_at" in pending
        value = "Revised" if edit == "title" else (now + timedelta(hours=2)).isoformat()
        await invoke(a, "task_update", action="edit", id=1, **{edit: value})
        assert (await invoke(a, "home_status"))["pending_notifications"] == 0
        await scheduler.tick(now + timedelta(minutes=15))
        if edit == "remind_at":
            assert local_inbox(context(p)) == []
            await scheduler.tick(now + timedelta(hours=3))
        assert [item["body"] for item in local_inbox(context(p))] == [
            "Task reminder · Revised" if edit == "title" else "Task reminder · Original"
        ]


async def test_task_rejects_detached_or_changed_calendar_target(tmp_path):
    root, p = daily(tmp_path, {"owner": {}})
    async with Agent.from_profile(p, llm=FakeLLMClient([]), confirm=yes) as a:
        uid = await series(a)
        link = dict(type="calendar", scope="series", id=uid)

        async def modify_calendar(_):
            path = root / "calendar.ics"
            path.write_text(path.read_text().replace("Standup", "Edited"))
            return True

        a.tool_ctx.confirm = modify_calendar
        await invoke(
            a,
            "task_update",
            action="add",
            title="Plan",
            calendar=link,
            error="calendar changed during approval",
        )
        a.tool_ctx.confirm = yes
        await invoke(a, "calendar_remove", scope="series", ids=[uid])
        await invoke(
            a,
            "task_update",
            action="add",
            title="Plan",
            calendar=link,
            error="detached",
        )
        assert await invoke(a, "task_list") == []


@pytest.mark.parametrize("range_supported", [True, False])
async def test_custom_calendar_without_agenda_day_keeps_task_context(
    tmp_path, monkeypatch, range_supported
):
    from lingcore.tools import REGISTRY
    from tests.support.plugin_foundation import write_plugin

    root, p = daily(tmp_path, {"owner": {}})
    monkeypatch.setattr(
        REGISTRY,
        "_tools",
        {k: v for k, v in REGISTRY._tools.items() if k != "calendar_list"},
    )
    plugin = write_plugin(
        root / "plugins" / "calendar",
        "calendar",
        module="custom.py",
        provides=["calendar_list"],
    )
    fields = "    start: str\n    end: str\n" if range_supported else ""
    result = (
        "    return 'Custom listing '+args.start+' '+args.end\n"
        if range_supported
        else "    raise AssertionError('no bounded query')\n"
    )
    (plugin / "custom.py").write_text(
        "from pydantic import BaseModel,ConfigDict\n"
        "from lingcore.tools import tool, ToolContext\n"
        "class Args(BaseModel):\n"
        "    model_config=ConfigDict(extra='forbid')\n" + fields + "@tool()\n"
        "async def calendar_list(args: Args,ctx: ToolContext)->str:\n" + result
    )
    p.plugins.append("calendar")
    p.tools = [
        "agenda_read",
        "calendar_list",
        "task_list",
        "task_update",
        "episode_read",
        "episode_update",
    ]
    async with Agent.from_profile(p, llm=FakeLLMClient([]), confirm=yes) as a:
        await invoke(a, "task_update", action="add", title="Pack")
        await save(a, "Need charger", links=LINK)
        data = await invoke(a, "agenda_read")
        assert data["context"]["episodes"][0]["summary"] == "Need charger"
        assert any("calendar" in msg for msg in data["incomplete"])
        if range_supported:
            assert (
                data["calendar"]["listing"]
                == f"Custom listing {data['date']} {data['date']}"
            )
        else:
            assert "calendar" not in data


def test_repair_partial_task_extension(tmp_path):
    _, p = daily(tmp_path, {"owner": {}})
    with database(context(p)) as db:
        db.execute("DROP TABLE task_history")
        db.execute("DROP TABLE delivery_failures")
    with database(context(p)) as db:
        assert db.execute("SELECT count(*) FROM task_history").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM delivery_failures").fetchone()[0] == 0
