"""Daily episode contracts through the real dispatch, SQLite and session paths."""

from __future__ import annotations

import json
from datetime import datetime

import pytest
from pydantic import ValidationError

from lingcore.agent import Agent
from lingcore.config import AgentProfile
from lingcore.delegation.roles import load_roles
from lingcore.home import episodes
from lingcore.home.scheduler import Scheduler
from lingcore.home.state import database
from lingcore.integrations._profiles import linked_profile
from lingcore.sessions import SessionStore
from tests.fakes import FakeLLMClient, ScriptedTurn
from tests.support.daily_home import UTC, daily, yes
from tests.support.episodes import LINK, call, invoke, save


async def test_decision_survives_task_completion_reopen_and_new_session(tmp_path):
    root, p = daily(tmp_path, {"owner": {}})
    prompts = []

    async def approve(prompt):
        prompts.append(prompt)
        return True

    seed = FakeLLMClient(
        [
            ScriptedTurn(text="initial handoff"),
            ScriptedTurn(
                tool_calls=[call("task_update", action="add", title="Book hotel")]
            ),
            ScriptedTurn(
                tool_calls=[
                    call(
                        "episode_update",
                        action="save",
                        kind="decision",
                        summary="Direct train from Shinjuku",
                        links=LINK,
                    )
                ]
            ),
            ScriptedTurn(text="saved hotel note"),
            ScriptedTurn(text="welcome"),
        ]
    )
    with SessionStore(root / "sessions.db") as sessions:
        async with Agent.from_profile(
            p, llm=seed, confirm=approve, session_store=sessions
        ) as agent:

            async def turn(text):
                return [event async for event in agent.run(text)]

            await turn("start")
            await turn("Book hotel, remember why")
            sid = agent.tool_ctx.session_id
            assert len(prompts) == 1
            assert all(
                s in prompts[0]
                for s in [
                    "Book hotel",
                    "Direct train",
                    "owner",
                    "groups",
                    "until forgotten",
                ]
            )
            assert (await invoke(agent, "journal_read"))[0]["request"] == "start"
            await turn("thanks")
            assert (await invoke(agent, "journal_read"))[0]["request"] == "thanks"

        recall = FakeLLMClient(
            [
                ScriptedTurn(tool_calls=[call("task_list")]),
                ScriptedTurn(tool_calls=[call("episode_read", targets=LINK)]),
                ScriptedTurn(text="Book the hotel in Shinjuku for the direct train."),
            ]
        )
        async with Agent.from_profile(p, llm=recall, session_store=sessions) as other:
            [
                event
                async for event in other.run("What do I need to arrange for the trip?")
            ]
            assert other.tool_ctx.session_id != sid
            assert "Shinjuku" not in recall.calls[0][0].content
            assert json.loads(recall.calls[1][-1].content)[0]["notes"] == 1
            assert "Direct train from Shinjuku" in recall.calls[2][-1].content
            assert (await invoke(other, "journal_read"))[0]["request"] == "thanks"
            assert (await invoke(other, "task_list"))[0]["notes"] == 1
            (row,) = (await invoke(other, "episode_read", targets=LINK))["episodes"]
            assert row["summary"] == "Direct train from Shinjuku"
            detail = (await invoke(other, "episode_read", id=row["id"]))["episode"]
            assert (detail["source_session"], detail["source_seq"]) == (sid, 2)
            await invoke(other, "task_update", action="complete", id=1)
            assert await invoke(other, "task_list") == []
            assert (await invoke(other, "task_list", include_done=True))[0][
                "notes"
            ] == 1
            await invoke(other, "task_update", action="reopen", id=1)
            assert (await invoke(other, "task_list"))[0]["notes"] == 1
            assert (await invoke(other, "episode_read", query="shinjuku"))[
                "episodes"
            ] == [row]


async def test_approval_retention_conflict_correction_forget_and_resave(tmp_path):
    _, p = daily(tmp_path, {"owner": {}})
    prompts = []

    async def approve(prompt):
        prompts.append(prompt)
        return True

    async with Agent.from_profile(p, llm=FakeLLMClient([]), confirm=approve) as a:
        await invoke(a, "task_update", action="add", title="trip")
        item = await save(a, links=LINK, expires="2099-02-10")
        key = item["id"]
        await save(a, links=LINK, error="Different retention")
        assert len(prompts) == 1
        result = await invoke(
            a,
            "episode_update",
            action="correct",
            id=key,
            expected_revision=1,
            summary="New reason",
        )
        assert result["revision"] == 2 and "Current record" in prompts[-1]
        detail = (await invoke(a, "episode_read", id=key))["episode"]
        assert detail["expires"] == "2099-02-10" and detail["links"] == LINK
        assert not (await invoke(a, "episode_read", query="shinjuku"))["episodes"]
        await invoke(
            a,
            "episode_update",
            action="correct",
            id=key,
            expected_revision=1,
            expires=None,
            error="revision changed",
        )
        await invoke(
            a,
            "episode_update",
            action="correct",
            id=key,
            expected_revision=2,
            expires=None,
            links=[],
        )
        detail = (await invoke(a, "episode_read", id=key))["episode"]
        assert detail["expires"] is None and detail["links"] == []
        await save(a, "Other reason")
        await invoke(
            a,
            "episode_update",
            action="correct",
            id=key,
            expected_revision=3,
            summary="Other reason",
            error="duplicate",
        )
        await invoke(
            a,
            "episode_update",
            action="correct",
            id=key,
            expected_revision=3,
            links=LINK,
        )
        await invoke(a, "episode_update", action="forget", id=key, expected_revision=4)
        await invoke(a, "episode_read", id=key, error="no active episode")
        assert "notes" not in (await invoke(a, "task_list"))[0]
        with database(a.tool_ctx) as db:
            assert not db.execute("SELECT * FROM episode_links").fetchall()
        assert (await save(a, "New reason", links=LINK))["id"] != key


async def test_same_content_across_sessions_link_order_and_unicode(tmp_path):
    _, p = daily(tmp_path, {"owner": {}})
    both = LINK + [{"type": "task", "id": "2"}]
    async with Agent.from_profile(
        p, llm=FakeLLMClient([]), confirm=yes, session_id="one"
    ) as a:
        for title in ("one", "two"):
            await invoke(a, "task_update", action="add", title=title)
        item = await save(a, " Café ", links=both)
    async with Agent.from_profile(p, llm=FakeLLMClient([]), session_id="two") as a:
        duplicate = await save(a, "Cafe\u0301", links=both[::-1])
        assert duplicate["id"] == item["id"] and duplicate["status"] == "already saved"
        assert len((await invoke(a, "episode_read", targets=both))["episodes"]) == 1
        await save(a, "café", links=both, error="declined")
        await save(
            a, "Café", links=both, expires="2099-01-01", error="Different retention"
        )


async def test_denied_invalid_or_failed_first_write_leaves_daily_state_intact(
    tmp_path, monkeypatch
):
    _, p = daily(tmp_path, {"owner": {}})
    async with Agent.from_profile(p, llm=FakeLLMClient([])) as a:
        await invoke(a, "task_update", action="add", title="prior")
        await save(a, error="declined")
        await save(a, links=[{"type": "task", "id": "4"}], error="unknown task")
        assert (await invoke(a, "episode_read"))["episodes"] == []

        async def deny(_):
            return False

        a.tool_ctx.confirm = deny
        await save(a, error="declined")
        a.tool_ctx.confirm = yes
        with monkeypatch.context() as patch:
            patch.setattr(episodes, "_SCHEMA", episodes._SCHEMA + ("invalid sql",))
            await save(a, error="daily state")
        with database(a.tool_ctx) as db:
            assert db.execute("PRAGMA user_version").fetchone()[0] == 1
            assert not db.execute(
                "SELECT name FROM sqlite_master WHERE name LIKE 'episode%'"
            ).fetchall()
        await save(a, links=LINK)
        with database(a.tool_ctx) as db:
            assert db.execute("PRAGMA user_version").fetchone()[0] == 1
            db.execute("UPDATE episode_schema SET revision=99")
        await invoke(a, "episode_read", error="unsupported episode schema")
        assert (await invoke(a, "task_list"))[0]["title"] == "prior"


async def test_concurrent_save_and_stale_approval(tmp_path):
    _, p = daily(tmp_path, {"owner": {}})
    async with Agent.from_profile(p, llm=FakeLLMClient([]), confirm=yes) as a:
        await invoke(a, "task_update", action="add", title="Task A")

        async def pause(_):
            a.tool_ctx.confirm = yes
            nonlocal other
            other = await save(a)
            return True

        other = None
        a.tool_ctx.confirm = pause
        same = await save(a)
        assert same["id"] == other["id"]
        key = same["id"]

        async def change(_):
            a.tool_ctx.confirm = yes
            await invoke(
                a,
                "episode_update",
                action="correct",
                id=key,
                expected_revision=1,
                summary="Concurrent edit",
            )
            return True

        a.tool_ctx.confirm = change
        await invoke(
            a,
            "episode_update",
            action="forget",
            id=key,
            expected_revision=1,
            error="changed during approval",
        )
        assert (await invoke(a, "episode_read", id=key))["episode"][
            "summary"
        ] == "Concurrent edit"

        async def finish(_):
            await invoke(a, "task_update", action="complete", id=1)
            return True

        a.tool_ctx.confirm = finish
        await save(a, links=LINK, error="task changed during approval")


async def test_expiry_uses_stored_zone_and_cleanup_is_transactional(
    tmp_path, monkeypatch
):
    _, p = daily(tmp_path, {"owner": {}})
    p.tool_options["clock"]["timezone"] = "Asia/Tokyo"
    now = datetime(2026, 1, 3, 14, 59, tzinfo=UTC)
    monkeypatch.setattr(episodes, "now_utc", lambda: now)
    async with Agent.from_profile(p, llm=FakeLLMClient([]), confirm=yes) as a:
        await invoke(a, "task_update", action="add", title="trip")
        item = await save(a, expires="2026-01-03", links=LINK)
        a.tool_ctx.options["clock"]["timezone"] = "America/Los_Angeles"
        assert (await invoke(a, "task_list"))[0]["notes"] == 1
        now = datetime(2026, 1, 3, 15, 0, tzinfo=UTC)
        assert "notes" not in (await invoke(a, "task_list"))[0]
        assert not (await invoke(a, "episode_read"))["episodes"]
        await invoke(a, "episode_read", id=item["id"], error="no active episode")
        with database(a.tool_ctx) as db:
            assert db.execute("SELECT count(*) FROM episodes").fetchone()[0] == 1
        await save(a, "replacement")
        with database(a.tool_ctx) as db:
            assert db.execute("SELECT count(*) FROM episodes").fetchone()[0] == 1
            assert not db.execute("SELECT * FROM episode_links").fetchall()


async def test_search_terms_date_target_filters_and_byte_bounded_cursor(tmp_path):
    _, p = daily(tmp_path, {"owner": {}})
    async with Agent.from_profile(p, llm=FakeLLMClient([]), confirm=yes) as a:
        await invoke(a, "task_update", action="add", title="hotel")
        await save(a, "新宿 ＨＯＴＥＬ 80%_done", day="2026-01-01", links=LINK)
        await save(a, "Hotel", day="2026-01-02")

        async def results(**kwargs):
            return (await invoke(a, "episode_read", **kwargs))["episodes"]

        assert [r["day"] for r in await results(query="hotel hotel 新宿")] == [
            "2026-01-01",
            "2026-01-02",
        ]
        assert len(await results(query="%_")) == 1
        assert await results(targets=[]) == []
        assert await results(targets=LINK, from_day="2026-01-02") == []
        assert (
            len(await results(through_day="2026-01-01", targets=LINK, query="new 新宿"))
            == 1
        )
        assert len(await results(query="Shinjuku")) == 0
        await invoke(
            a,
            "episode_read",
            query="one two three four five six seven eight nine",
            error="eight",
        )
        ids = set()
        for i in range(11):
            ids.add((await save(a, str(i) + "京" * 510, day="2026-01-03"))["id"])
        seen = []
        cursor = None
        while True:
            page = await invoke(a, "episode_read", query="京", cursor=cursor)
            assert 0 < len(page["episodes"]) <= 5
            seen.extend(r["id"] for r in page["episodes"])
            cursor = page["cursor"]
            if not cursor:
                break
            assert len(seen) < len(ids)
            await invoke(
                a,
                "episode_read",
                cursor=cursor,
                query="changed",
                error="invalid cursor",
            )
        assert len(seen) == len(ids) and set(seen) == ids


async def test_profile_isolation_permissions_and_worker_defaults(tmp_path):
    with pytest.raises(ValidationError, match="episode_read"):
        AgentProfile.model_validate(
            {"llm": {"model": "test"}, "tools": ["episode_update"]}
        )
    _, p = daily(
        tmp_path,
        {
            "owner": {"identities": ["telegram:1"]},
            "other": {"identities": ["telegram:2"]},
        },
    )
    other = linked_profile(p, "telegram:2")
    assert not {"episode_read", "episode_update"} & set(load_roles(p)["general"].tools)
    async with Agent.from_profile(p, llm=FakeLLMClient([]), confirm=yes) as a:
        await invoke(a, "task_update", action="add", title="hotel")
        item = await save(a, links=LINK)
    async with Agent.from_profile(other, llm=FakeLLMClient([])) as a:
        await invoke(a, "episode_read", id=item["id"], error="no active")
        assert not (await invoke(a, "episode_read"))["episodes"]
    p.skill_gated_tools = ["episode_read"]
    async with Agent.from_profile(p, llm=FakeLLMClient([])) as a:
        assert not {"episode_update", "episode_read"} & {
            t["function"]["name"] for t in a._effective_tool_schemas()
        }
        await save(a, links=LINK, error="unknown tool")
        assert "notes" not in (await invoke(a, "task_list"))[0]
    p.skill_gated_tools = ["task_list"]
    async with Agent.from_profile(p, llm=FakeLLMClient([])) as a:
        assert (
            "links" not in (await invoke(a, "episode_read", id=item["id"]))["episode"]
        )
        await invoke(a, "episode_read", targets=LINK, error="require task_list")
        await save(a, links=LINK, error="require task_list")


@pytest.mark.parametrize("allowed", [None, False, True])
async def test_scheduled_journal_policy_after_later_restatement(tmp_path, allowed):
    root, p = daily(tmp_path, {"owner": {}})
    if allowed is not None:
        p.tool_options["journal_read"] = {"allow_scheduled": allowed}
    async with Agent.from_profile(p, llm=FakeLLMClient([]), confirm=yes) as seed:
        await save(seed, "Private reason 737")
    fake = FakeLLMClient(
        [
            ScriptedTurn(tool_calls=[call("episode_read", id="missing")]),
            ScriptedTurn(text="No result"),
            ScriptedTurn(tool_calls=[call("episode_read", query="737")]),
            ScriptedTurn(text="Private reason 737"),
            ScriptedTurn(text="later restatement of Private reason 737"),
        ]
    )
    with SessionStore(root / "sessions.db") as sessions:
        async with Agent.from_profile(p, session_store=sessions, llm=fake) as a:
            [event async for event in a.run("bad id")]
            assert not await invoke(a, "journal_read")
            [event async for event in a.run("recall")]
            assert "Private reason 737" in fake.calls[3][-1].content
            assert not await invoke(a, "journal_read")
            [event async for event in a.run("repeat")]
            journal = await invoke(a, "journal_read")
            assert "later restatement" in journal[0]["outcome"]
    model = FakeLLMClient(
        [ScriptedTurn(tool_calls=[call("journal_read")]), ScriptedTurn(text="ok")]
    )
    await Scheduler(p, yes, llm_factory=lambda: model).render_prompt(p, "/today")
    names = {s["function"]["name"] for s in model.tool_schemas[0]}
    assert not {"episode_read", "episode_update"} & names
    assert ("journal_read" in names) == bool(allowed)
    assert ("Private reason 737" in model.calls[1][-1].content) == bool(allowed)


async def test_no_episodes_retains_scheduled_journal_and_validates_config(tmp_path):
    _, p = daily(tmp_path, {"owner": {}})
    p.tools.remove("episode_read")
    p.tools.remove("episode_update")
    model = FakeLLMClient([ScriptedTurn(text="ok")])
    await Scheduler(p, yes, llm_factory=lambda: model).render_prompt(p, "/today")
    assert "journal_read" in {s["function"]["name"] for s in model.tool_schemas[0]}
    with pytest.raises(ValidationError, match="allow_scheduled"):
        AgentProfile.model_validate(
            {
                "llm": {"model": "test"},
                "tool_options": {"journal_read": {"allow_scheduled": "false"}},
            }
        )


async def test_episode_retention_zone_is_part_of_duplicate_check(tmp_path):
    _, p = daily(tmp_path, {"owner": {}})
    async with Agent.from_profile(p, llm=FakeLLMClient([]), confirm=yes) as a:
        await save(a, day="2026-01-01", expires="2099-01-01")
        a.tool_ctx.options["clock"]["timezone"] = "Asia/Tokyo"
        await save(
            a, day="2026-01-01", expires="2099-01-01", error="Different retention"
        )
        await save(
            a, day="2026-01-01", expires="2099-02-02", error="Different retention"
        )
        await save(a, day="2026-01-01", expires="2026-01-02", error="already passed")
        assert len((await invoke(a, "episode_read"))["episodes"]) == 1


async def test_read_only_grants_no_mutations_or_task_details(tmp_path):
    _, profile = daily(tmp_path, {"owner": {}})
    async with Agent.from_profile(profile, llm=FakeLLMClient([]), confirm=yes) as owner:
        await invoke(owner, "task_update", action="add", title="personal")
        item = await save(owner, links=LINK)
    profile.tools = ["episode_read"]
    async with Agent.from_profile(
        profile, llm=FakeLLMClient([]), confirm=yes
    ) as reader:
        await save(reader, error="unknown tool")
        page = await invoke(reader, "episode_read")
        assert (
            page["episodes"][0]["id"] == item["id"]
            and "links" not in page["episodes"][0]
        )


async def test_save_forget_allow_unused_nulls_and_correct_keeps_explicit_null_semantics(
    tmp_path,
):
    _, p = daily(tmp_path, {"owner": {}})
    async with Agent.from_profile(p, llm=FakeLLMClient([]), confirm=yes) as a:
        item = await save(
            a, day=None, links=None, expires=None, id=None, expected_revision=None
        )
        identity = dict(id=item["id"], expected_revision=1)
        await invoke(
            a,
            "episode_update",
            action="correct",
            **identity,
            summary=None,
            error="omit unchanged",
        )
        await invoke(
            a,
            "episode_update",
            action="forget",
            **identity,
            links=[],
            error="forget takes only",
        )
        await invoke(
            a,
            "episode_update",
            action="forget",
            **identity,
            summary=None,
            day=None,
            kind=None,
            links=None,
            expires=None,
        )
        assert not (await invoke(a, "episode_read"))["episodes"]


def test_journal_rejects_misspelled_options():
    with pytest.raises(ValidationError, match="allow_schedule"):
        AgentProfile.model_validate(
            {
                "llm": {"model": "test"},
                "tool_options": {"journal_read": {"allow_schedule": True}},
            }
        )


async def test_invalid_episode_clock_is_a_tool_error(tmp_path):
    _, p = daily(tmp_path, {"owner": {}})
    async with Agent.from_profile(p, llm=FakeLLMClient([]), confirm=yes) as a:
        a.tool_ctx.options["clock"] = {"timezone": "Not/AZone"}
        error = await save(a, error="unknown timezone")
        assert "internal error" not in error and "clock.timezone" in error


async def test_task_list_episode_cue_requires_authorization(tmp_path):
    _, p = daily(tmp_path, {"owner": {}})
    for enabled in (False, True, False):
        p.skill_gated_tools = [] if enabled else ["episode_read"]
        async with Agent.from_profile(p, llm=FakeLLMClient([])) as a:
            schemas = {
                s["function"]["name"]: s["function"]["description"]
                for s in a._effective_tool_schemas()
            }
            assert ("episode_read" in schemas["task_list"]) == enabled
