"""Delivery, private reads and calendar regression cases."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

from lingcore.agent import Agent
from lingcore.bundled_plugins.calendar import feeds
from lingcore.home.scheduler import Scheduler, context, notification_parts, put
from lingcore.home.state import database, inbox_page, mark_inbox
from lingcore.home.tasks import TaskChange, proposal, publish
from lingcore.integrations._profiles import principal_profile
from tests.fakes import FakeLLMClient, ScriptedTurn
from tests.support.daily_home import daily, yes
from tests.support.episodes import call, invoke, save

UTC = timezone.utc
ROUTE = "telegram:11"


def remote(tmp_path):
    _, profile = daily(tmp_path, {"owner": {"identities": [ROUTE], "notify": ROUTE}})
    return profile


async def test_failed_part_does_not_starve_later_notifications_or_repeat_prefix(
    tmp_path,
):
    profile = remote(tmp_path)
    now = datetime.now(UTC)
    body = "😀" * 1600 + "\n" + "next" * 900
    parts = list(notification_parts(body))
    assert "".join(parts) == body and len(parts) == 2
    assert all(len(part.encode("utf-16-le")) <= 8000 for part in parts)
    with database(context(profile)) as db:
        db.executemany(
            "INSERT INTO outbox VALUES(?,?,'text',?,0,NULL)",
            [("a", ROUTE, body), ("b", ROUTE, "other")],
        )
    deliveries = []

    async def send(route, text, key):
        deliveries.append((key, text))
        if len(deliveries) == 2:
            raise ValueError("rejected")

    for delta in [0, 5, 31]:
        await Scheduler(profile, send).tick(now + timedelta(seconds=delta))
        if delta < 30:
            assert [d[1] for d in deliveries] == [*parts, "other"]
    assert deliveries[3] == deliveries[1] and deliveries[0][0] != deliveries[1][0]
    with database(context(profile)) as db:
        assert not db.execute("SELECT 1 FROM delivery_parts").fetchone()


async def test_dead_letter_and_owner_retry(tmp_path):
    profile = remote(tmp_path)
    profile.home.delivery_attempts = 2
    now = datetime.now(UTC)
    ctx = context(profile)
    with database(ctx) as db:
        db.execute(
            "INSERT INTO outbox VALUES('a',?,'text','original',0,NULL)", (ROUTE,)
        )
    attempts = []

    async def fail(*args):
        attempts.append(args)
        raise OSError("failure")

    for seconds in [0, 31, 200, 3600]:
        await Scheduler(profile, fail).tick(now + timedelta(seconds=seconds))
    assert len(attempts) == 2
    rows, unread = inbox_page(ctx)
    assert unread == 1 and "retry" in rows[0]["body"]
    assert mark_inbox(ctx, rows[0]["id"]) == 1 and inbox_page(ctx)[1] == 0
    assert mark_inbox(ctx, None, clear=True) == 1 and inbox_page(ctx) == ([], 0)
    from lingcore.__main__ import main

    assert main(["home", "retry", "-p", str(profile._source_dir)]) == 0
    await Scheduler(profile, fail).tick(now + timedelta(hours=2))
    assert len(attempts) == 3


async def test_gc_does_not_rearm_task_and_retains_pending(tmp_path):
    _, profile = daily(tmp_path, {"owner": {}})
    now = datetime.now(UTC)
    ctx = context(profile)
    earlier = now - timedelta(days=1)
    with database(ctx) as db:
        data = proposal(
            TaskChange(action="add", title="Call", remind_at=now), None, earlier
        )
        publish(db, None, data, "add", earlier)
        db.execute(
            """INSERT INTO schedules VALUES('old','prompt','{"command":"/today","at":"08:00","expires":"2000-01-01"}')"""
        )
    await Scheduler(profile, yes).tick(now)
    assert inbox_page(ctx)[1] == 1
    await Scheduler(profile, yes).tick(now + timedelta(days=100))
    assert inbox_page(ctx) == ([], 0)
    with database(ctx) as db:
        assert not db.execute("SELECT 1 FROM schedules").fetchone()
    async with Agent.from_profile(profile, llm=FakeLLMClient([])) as a:
        assert "remind_at" not in (await invoke(a, "task_list"))[0]


async def test_brief_agenda_skips_empty_groups_without_changing_full_view(
    tmp_path, monkeypatch
):
    _, profile = daily(tmp_path, {"owner": {}})
    monkeypatch.setattr("lingcore.home.status.service_state", lambda _: "running")
    async with Agent.from_profile(profile, llm=FakeLLMClient([])) as agent:
        with database(agent.tool_ctx) as db:
            put(db, "calendar_available", "yes")
            put(db, "cursor", str(datetime.now(UTC).timestamp()))
        brief = await invoke(agent, "agenda_read", brief=True)
        assert not {"tasks", "calendar", "reminders", "home"} & brief.keys()
        assert not brief["incomplete"] and brief["timezone"] == "UTC"
        assert brief["external_availability"] == "unknown"
        full = await invoke(agent, "agenda_read")
        assert full["calendar"]["events"] == full["reminders"]["items"] == []
        assert full["tasks"]["today"]["total"] == 0
        assert full["home"]["service"] == "running"
        with database(agent.tool_ctx) as db:
            db.execute("INSERT INTO tasks(title) VALUES('Pack')")
            db.execute("INSERT INTO outbox VALUES('a','local','text','notice',0,NULL)")
        brief = await invoke(agent, "agenda_read", brief=True)
        assert set(brief["tasks"]) == {"undated"}
        assert brief["tasks"]["undated"]["tasks"][0]["title"] == "Pack"
        assert brief["home"]["pending_notifications"] == 1
        assert "calendar" not in brief and "reminders" not in brief


async def test_brief_agenda_keeps_incomplete_and_unchecked_sources(
    tmp_path, monkeypatch
):
    _, profile = daily(tmp_path, {"owner": {}})
    profile.tools = ["agenda_read", "calendar_list", "home_status"]

    async def partial_calendar(args, ctx):
        return json.dumps({"events": [], "coverage": "incomplete", "omitted": None})

    async with Agent.from_profile(profile, llm=FakeLLMClient([])) as agent:
        monkeypatch.setattr(agent.tools.get("calendar_list"), "fn", partial_calendar)
        brief = await invoke(agent, "agenda_read", brief=True)
        assert brief["calendar"]["coverage"] == "incomplete"
        assert {"calendar coverage", "tasks"} <= set(brief["incomplete"])
        assert brief["reminders"]["coverage"] == "unchecked"
        assert brief["home"]["service"] == "offline"


async def test_agenda_reads_independent_and_off_page_task_reminders(tmp_path):
    _, profile = daily(tmp_path, {"owner": {}})
    today = datetime.now(UTC).replace(hour=12, minute=0, second=0, microsecond=0)
    async with Agent.from_profile(profile, llm=FakeLLMClient([])) as a:
        with database(a.tool_ctx) as db:
            db.executemany(
                "INSERT INTO tasks(title) VALUES(?)", [(str(i),) for i in range(11)]
            )
            record = proposal(
                TaskChange(action="add", title="Off page", remind_at=today),
                None,
                today - timedelta(days=1),
            )
            db.execute(
                "INSERT INTO schedules VALUES('x','once',?)",
                (json.dumps({"at": today.isoformat(), "message": "Mail"}),),
            )
            publish(db, None, record, "add", today)
        result = await invoke(a, "agenda_read")
        assert result["task_outcomes"] == "unknown"
        assert {r["label"] for r in result["reminders"]["items"]} == {
            "Mail",
            "Off page",
        }
        assert result["reminders"]["delivery_status"] == "unknown"
        assert result["tasks"]["undated"]["has_more"]
        brief = await invoke(a, "agenda_read", brief=True)
        assert {r["label"] for r in brief["reminders"]["items"]} == {"Mail", "Off page"}
        assert "more undated tasks" in brief["incomplete"]


async def test_compound_approval_alias_search_and_private_scheduled_scope(tmp_path):
    _, profile = daily(tmp_path, {"owner": {"scheduled_agenda_episodes": True}})
    prompts = []

    async def confirm(text):
        prompts.append(text)
        return True

    async with Agent.from_profile(profile, llm=FakeLLMClient([]), confirm=confirm) as a:
        await invoke(
            a, "task_update", action="add", title="Shinjuku", decision="Direct train"
        )
        assert (
            len(prompts) == 1
            and "Direct train" in prompts[0]
            and "Shinjuku" in prompts[0]
        )
        assert (await invoke(a, "task_list", query="ＳＨＩＮＪＵＫＵ"))[0]["notes"] == 1
        note = await save(a, "Shinjuku", aliases=["新宿"])
        assert (await invoke(a, "episode_read", query="新宿"))["episodes"][0][
            "id"
        ] == note["id"]
        await invoke(
            a,
            "episode_update",
            action="correct",
            id=note["id"],
            expected_revision=1,
            aliases=[],
        )
        assert not (await invoke(a, "episode_read", query="新宿"))["episodes"]
    llm = FakeLLMClient(
        [
            ScriptedTurn(
                tool_calls=[call("episode_read", targets=[{"type": "task", "id": "1"}])]
            ),
            ScriptedTurn(tool_calls=[call("agenda_read")]),
            ScriptedTurn(text="ok"),
        ]
    )
    await Scheduler(profile, yes, llm_factory=lambda: llm).render_prompt(
        profile, "/today"
    )
    assert "episode_read" not in [t["function"]["name"] for t in llm.tool_schemas[0]]
    records = [m.content for m in llm.calls[-1] if m.role == "tool"]
    assert "only agenda_read" in records[0] and "Direct train" in records[1]
    assert "Shinjuku has" not in records[1]


async def test_compound_approval_rolls_back_on_failure(tmp_path, monkeypatch):
    from lingcore.errors import ToolError
    from lingcore.home import episodes

    _, profile = daily(tmp_path, {"owner": {}})

    def fail(*args):
        raise ToolError("write failed")

    monkeypatch.setattr(episodes, "publish", fail)
    async with Agent.from_profile(profile, llm=FakeLLMClient([]), confirm=yes) as a:
        await invoke(
            a,
            "task_update",
            action="add",
            title="Task",
            decision="Reason",
            error="write failed",
        )
        assert not await invoke(a, "task_list")


async def test_future_repetition_relative_reminder_archive(tmp_path):
    _, profile = daily(tmp_path, {"owner": {}})
    today = datetime.now(UTC).date()
    async with Agent.from_profile(profile, llm=FakeLLMClient([]), confirm=yes) as a:
        await invoke(
            a,
            "task_update",
            action="add",
            title="Cycle",
            due=(today - timedelta(days=15)).isoformat(),
            repeat_days=7,
            repeat_mode="next_future",
        )
        await invoke(a, "task_update", action="complete", id=1)
        next_day = today + timedelta(days=6)
        assert (await invoke(a, "task_list"))[0]["due"] == next_day.isoformat()
        await invoke(
            a,
            "task_update",
            action="edit",
            id=1,
            reminder_time="09:30",
            reminder_days_before=1,
        )
        await invoke(a, "task_update", action="complete", id=1)
        assert (await invoke(a, "task_list"))[0]["remind_at"] == (
            next_day + timedelta(days=6)
        ).isoformat() + "T09:30:00+00:00"
        await invoke(a, "task_update", action="cancel", id=1)
        await invoke(a, "task_update", action="archive", id=1)
        assert not await invoke(a, "task_list", status="all")
        assert (await invoke(a, "task_list", archived=True, status="all"))[0]["id"] == 1
        await invoke(a, "task_update", action="unarchive", id=1)
        assert (await invoke(a, "task_list", status="cancelled"))[0]["id"] == 1


async def test_subscription_is_scoped_and_never_written_to_calendar(
    tmp_path, monkeypatch
):
    root, p = daily(
        tmp_path,
        {
            "owner": {"calendar_feeds": {"public": "webcal://example.org/a.ics"}},
            "other": {},
        },
    )

    async def download(url):
        return "BEGIN:VCALENDAR\nBEGIN:VEVENT\nUID:remote\nSUMMARY:Public meeting\nDTSTART:20260130T090000Z\nDURATION:PT1H\nRRULE:FREQ=MONTHLY;BYDAY=-1FR;COUNT=3\nEND:VEVENT\nEND:VCALENDAR"

    monkeypatch.setattr(feeds, "_download", download)
    await feeds.refresh_feeds(context(p), p.home.principals["owner"])
    async with Agent.from_profile(p, llm=FakeLLMClient([]), confirm=yes) as a:
        data = json.loads(await invoke(a, "calendar_list", agenda_day="2026-02-27"))
        item = data["events"][0]
        assert item["read_only"] and item["id"].startswith("feed-")
        await invoke(
            a, "calendar_remove", ids=[item["id"]], scope="series", error="read-only"
        )
        result = await invoke(
            a, "calendar_add", events=[dict(title="Local", start="2026-02-27T09:10")]
        )
        assert "overlaps" in result and "Public meeting" in result
        assert "Public meeting" not in (root / "calendar.ics").read_text()

        async def malformed(url):
            return "BEGIN:VCALENDAR\nBEGIN:VEVENT\nUID:bad\nEND:VEVENT\nEND:VCALENDAR"

        monkeypatch.setattr(feeds, "_download", malformed)
        await feeds.refresh_feeds(context(p), p.home.principals["owner"])
        cached = json.loads(await invoke(a, "calendar_list", agenda_day="2026-02-27"))
        assert any(e["id"] == item["id"] for e in cached["events"])
        with database(context(p)) as db:
            db.execute("UPDATE calendar_feeds SET fetched=0")
        stale = json.loads(await invoke(a, "calendar_list", agenda_day="2026-02-27"))
        assert stale["coverage"] == "incomplete"
        assert [e["title"] for e in stale["events"]] == ["Local"]
    async with Agent.from_profile(
        principal_profile(p, "other"), llm=FakeLLMClient([])
    ) as other:
        assert not json.loads(
            await invoke(other, "calendar_list", agenda_day="2026-02-27")
        )["events"]


async def test_agenda_and_combined_save_respect_plugin_denials(tmp_path):
    from tests.support.plugin_foundation import write_plugin

    root, profile = daily(tmp_path, {"owner": {}})
    plugin = write_plugin(
        root / "plugins" / "restrict", "restrict", module="policy.py", hooks="Policy"
    )
    (plugin / "policy.py").write_text(
        "from lingcore.plugins import PluginHooks, ToolDecision\n"
        "class Policy(PluginHooks):\n"
        "    async def before_tool(self, event):\n"
        "        if event.name in {'task_list','episode_update'}:\n"
        "            return ToolDecision.deny('restricted')\n"
    )
    profile.plugins.append("restrict")
    async with Agent.from_profile(profile, llm=FakeLLMClient([]), confirm=yes) as a:
        with database(a.tool_ctx) as db:
            today = datetime.now(UTC)
            record = proposal(
                TaskChange(action="add", title="Private alert", remind_at=today),
                None,
                today - timedelta(days=1),
            )
            publish(db, None, record, "add", today)
        result = await invoke(a, "agenda_read")
        assert "Private alert" not in json.dumps(result)
        assert "partial reminders" in result["incomplete"]
        await invoke(
            a,
            "task_update",
            action="add",
            title="Blocked",
            decision="Reason",
            error="restricted",
        )
        with database(a.tool_ctx) as db:
            assert db.execute("SELECT count(*) FROM tasks").fetchone()[0] == 1


async def test_network_failure_allows_another_item_to_lead_next_tick(tmp_path):
    profile = remote(tmp_path)
    now = datetime.now(UTC)
    with database(context(profile)) as db:
        db.executemany(
            "INSERT INTO outbox VALUES(?,?,'text',?,0,NULL)",
            [("a", ROUTE, "broken"), ("b", ROUTE, "other")],
        )
    attempts = []

    async def send(route, body, key):
        attempts.append(body)
        if body == "broken":
            raise ConnectionError

    service = Scheduler(profile, send)
    await service.tick(now)
    await service.tick(now + timedelta(seconds=31))
    assert attempts == ["broken", "other", "broken"]


async def test_reminders_include_pending_commands_without_arguments(tmp_path):
    _, profile = daily(
        tmp_path,
        {
            "owner": {
                "prompts": {"greeting": {"at": "00:00", "command": "/today secret"}}
            }
        },
    )
    day = datetime.now(UTC).date()
    async with Agent.from_profile(profile, llm=FakeLLMClient([])) as a:
        with database(a.tool_ctx) as db:
            db.execute(
                "INSERT INTO schedules VALUES('user','prompt',?)",
                (json.dumps(dict(at="00:00", command="/plan secret")),),
            )
            db.executemany(
                "INSERT INTO outbox VALUES(?,'local','prompt',?,0,NULL)",
                [
                    (f"prompt:config-greeting:{day}", "/today secret"),
                    (f"prompt:user:{day}", "/plan secret"),
                ],
            )
        result = await invoke(a, "agenda_read")
        assert {item["label"] for item in result["reminders"]["items"]} == {
            "/today",
            "/plan",
        }
        assert "secret" not in json.dumps(result)
