"""The calendar owns occurrence identity. Episodes own the historical reason."""

import json
import re

import pytest

from lingcore.agent import Agent
from lingcore.events import ToolResultEvent
from lingcore.home.scheduler import Scheduler
from lingcore.sessions import SessionStore
from tests.fakes import FakeLLMClient, ScriptedTurn
from tests.support.daily_home import daily, yes
from tests.support.episodes import LINK, call, invoke, save


def calendar(uid, scope="event", occurrence=None):
    link = dict(type="calendar", id=uid, scope=scope)
    if occurrence:
        link.update(occurrence=occurrence)
    return link


async def add(agent, start, repeat=False):
    event = dict(title="Team call", start=start)
    if repeat:
        event["repeat"] = {"frequency": "weekly", "count": 4}
    result = await invoke(agent, "calendar_add", events=[event])
    return re.search(r"\[id ([^\]]+)\]", result)[1]


async def linked(agent, *links, **filters):
    page = await invoke(agent, "episode_read", targets=list(links), **filters)
    return [entry["summary"] for entry in page["episodes"]]


async def listing(agent, day):
    return await invoke(agent, "calendar_list", start=day, end=day)


def imported(path, start, rule="FREQ=WEEKLY;COUNT=4"):
    path.write_text(f"""BEGIN:VCALENDAR
BEGIN:VEVENT
UID:foreign
SUMMARY:Team call
DTSTART{start}
RRULE:{rule}
END:VEVENT
END:VCALENDAR
""")


async def test_moved_meeting_keeps_original_selector_and_series_context(tmp_path):
    _, profile = daily(tmp_path, {"owner": {}})
    profile.tool_options["calendar"]["timezone"] = "Europe/Berlin"
    async with Agent.from_profile(profile, llm=FakeLLMClient([]), confirm=yes) as agent:
        uid = await add(agent, "2026-03-24T09:00", True)
        series = calendar(uid, "series")
        original = calendar(uid, "occurrence", "instant:2026-03-24T09:00:00+01:00")
        sibling = calendar(uid, "occurrence", "instant:2026-03-31T07:00:00Z")
        await save(agent, "Alice is away", links=[original], day="2025-01-01")
        await save(agent, "Weekly coordination", links=[series])
        await invoke(
            agent,
            "calendar_update",
            id=uid,
            scope="occurrence",
            occurrence="2026-03-24T09:00",
            changes={"start": "2026-03-30T16:00"},
        )
        moved = await listing(agent, "2026-03-30")
        assert "16:00" in moved and "[occurrence instant:2026-03-24T08:00:00Z]" in moved
        assert "Team call" not in await listing(agent, "2026-03-24")
        canonical = calendar(uid, "occurrence", "instant:2026-03-24T08:00:00Z")
        assert (
            await save(agent, "Alice is away", links=[canonical], day="2025-01-01")
        )["status"] == "already saved"
        assert await linked(agent, canonical) == [
            "Alice is away",
            "Weekly coordination",
        ]
        assert (
            await linked(agent, series)
            == await linked(agent, sibling)
            == ["Weekly coordination"]
        )
        assert (
            await linked(
                agent, calendar(uid, "occurrence", "instant:2026-03-30T14:00:00Z")
            )
            == []
        )
        assert await linked(agent, original, query="Weekly Alice coordination") == [
            "Weekly coordination",
            "Alice is away",
        ]
        await save(agent, links=[calendar(uid)], error="detached")


async def test_all_day_series_edit_detachment_and_confirmed_relink(tmp_path):
    root, p = daily(tmp_path, {"owner": {}})
    async with Agent.from_profile(p, llm=FakeLLMClient([]), confirm=yes) as a:
        uid = await add(a, "2027-02-01", True)
        series = calendar(uid, "series")
        first = calendar(uid, "occurrence", "date:2027-02-01")
        second = calendar(uid, "occurrence", "date:2027-02-02")
        assert "[occurrence date:2027-02-01]" in await listing(a, "2027-02-01")
        item = await save(a, "One day only", links=[first])
        await invoke(
            a, "calendar_update", scope="series", id=uid, changes={"title": "Renamed"}
        )
        assert await linked(a, first) == ["One day only"]
        await invoke(
            a,
            "calendar_update",
            scope="series",
            id=uid,
            changes={"start": "2027-02-02"},
        )
        assert not await linked(a, second)
        assert not await linked(a, series)
        page = await invoke(a, "episode_read", targets=[series], include_detached=True)
        assert page["episodes"][0]["links"] == [dict(first, state="detached")]
        await invoke(
            a,
            "episode_read",
            targets=[second],
            include_detached=True,
            error="single series",
        )
        await invoke(
            a,
            "episode_update",
            action="correct",
            id=item["id"],
            expected_revision=1,
            links=[second],
        )
        assert await linked(a, second) == ["One day only"]
        assert not await linked(a, series, include_detached=True)
        (root / "calendar.ics").write_text("BEGIN:VCALENDAR\nEND:VCALENDAR\n")
        assert not await linked(a, second)
        assert (await invoke(a, "episode_read", id=item["id"]))["episode"]["links"][0][
            "state"
        ] == "detached"


async def test_floating_selector_survives_zone_change_and_override(tmp_path):
    root, p = daily(tmp_path, {"owner": {}})
    imported(root / "calendar.ics", ":20260707T090000")
    link = calendar("foreign", "occurrence", "floating:2026-07-07T09:00:00")
    async with Agent.from_profile(p, llm=FakeLLMClient([]), confirm=yes) as a:
        assert link["occurrence"] in await listing(a, "2026-07-07")
        await save(a, "Local wall time", links=[link])
        await invoke(
            a,
            "calendar_update",
            id="foreign",
            scope="occurrence",
            occurrence="2026-07-07T09:00",
            changes={"start": "2026-07-07T10:00"},
        )
    p.tool_options["calendar"]["timezone"] = "Asia/Tokyo"
    async with Agent.from_profile(p, llm=FakeLLMClient([]), confirm=yes) as a:
        assert link["occurrence"] in await listing(a, "2026-07-07")
        assert await linked(a, link) == ["Local wall time"]
        assert "floating:2026-07-14T09:00:00" in await listing(a, "2026-07-14")
        assert "09:00" in await listing(a, "2026-07-14")
        await save(
            a,
            links=[calendar("foreign", "occurrence", "instant:2026-07-07T00:00:00Z")],
            error="detached",
        )


async def test_dst_fold_requires_an_offset_and_cannot_jump_to_first_instant(tmp_path):
    _, p = daily(tmp_path, {"owner": {}})
    p.tool_options["calendar"]["timezone"] = "Europe/Berlin"
    async with Agent.from_profile(p, llm=FakeLLMClient([]), confirm=yes) as a:
        uid = await add(a, "2026-10-25T02:30:00+01:00", True)
        assert "instant:2026-10-25T01:30:00Z" in await listing(a, "2026-10-25")
        second = calendar(uid, "occurrence", "instant:2026-10-25T02:30:00+01:00")
        first = calendar(uid, "occurrence", "instant:2026-10-25T02:30:00+02:00")
        await save(a, "Late fold", links=[second])
        assert await linked(a, second) == ["Late fold"]
        assert not await linked(a, first)
        await save(
            a,
            links=[calendar(uid, "occurrence", "instant:2026-10-25T02:30")],
            error="typed selector",
        )


@pytest.mark.parametrize(
    "start,rule",
    [
        (";TZID=Unknown/Place:20260707T090000", "FREQ=WEEKLY"),
        (":20260707T090000Z", "FREQ=WEEKLY;BYDAY=TU"),
        (":18000101T090000Z", "FREQ=DAILY"),
    ],
)
async def test_unknown_zone_unsupported_rule_and_cut_expansion_are_not_absence(
    tmp_path, start, rule
):
    root, p = daily(tmp_path, {"owner": {}})
    path = root / "calendar.ics"
    imported(path, ":20260707T090000Z")
    link = calendar("foreign", "occurrence", "instant:2026-07-07T09:00:00Z")
    async with Agent.from_profile(p, llm=FakeLLMClient([]), confirm=yes) as a:
        item = await save(a, links=[link])
        imported(path, start, rule)
        assert (await invoke(a, "episode_read", id=item["id"]))["episode"]["links"][0][
            "state"
        ] == "unresolved"
        result = await invoke(
            a,
            "episode_read",
            targets=[calendar("foreign", "series")],
            include_detached=True,
        )
        assert not result["episodes"] and "incomplete" in result["notice"]
        await save(a, links=[link], error="unresolved")


async def test_calendar_approval_partial_saves_and_revalidation(tmp_path):
    root, p = daily(tmp_path, {"owner": {}})
    prompts = []
    path = root / "calendar.ics"

    async def approve(prompt):
        prompts.append(prompt)
        if len(prompts) == 2:
            path.write_text(
                path.read_text().replace("SUMMARY:Team call", "SUMMARY:Changed")
            )
        return len(prompts) > 1

    async with Agent.from_profile(p, llm=FakeLLMClient([]), confirm=approve) as a:
        uid = await add(a, "2026-07-07")
        link = calendar(uid)
        await save(a, links=[link], error="declined")
        assert (
            "Team call" in prompts[0]
            and uid in prompts[0]
            and uid in await listing(a, "2026-07-07")
        )
        await save(a, links=[link], error="changed during approval")
        assert not await linked(a, link)
        await save(a, links=[link])
        await invoke(a, "calendar_update", id=uid, changes={"start": "2026-07-08"})
        assert len(await linked(a, link)) == 1 and uid in await listing(a, "2026-07-08")
        await save(a, links=[calendar("invented")], error="detached")
        assert len(prompts) == 3


async def test_authorization_for_replacement_and_redacted_forget(tmp_path):
    _, p = daily(tmp_path, {"owner": {}})
    async with Agent.from_profile(p, llm=FakeLLMClient([]), confirm=yes) as a:
        uid = await add(a, "2026-07-07")
        link = calendar(uid)
        await invoke(a, "task_update", action="add", title="Book")
        item = await save(a, links=[link, *LINK])
    prompts = []

    async def approve(prompt):
        prompts.append(prompt)
        return True

    p.skill_gated_tools = ["calendar_list"]
    async with Agent.from_profile(p, llm=FakeLLMClient([]), confirm=approve) as a:
        assert (await invoke(a, "episode_read", id=item["id"]))["episode"][
            "links"
        ] == LINK
        await invoke(a, "episode_read", targets=[link], error="require calendar_list")
        await save(a, links=[link], error="require calendar_list")
        await invoke(
            a,
            "episode_update",
            action="correct",
            links=[],
            id=item["id"],
            expected_revision=1,
            error="requires calendar_list",
        )
        await invoke(
            a, "episode_update", action="forget", id=item["id"], expected_revision=1
        )
        assert (
            len(prompts) == 1
            and uid not in prompts[0]
            and "Team call" not in prompts[0]
        )


async def test_agenda_one_batched_read_blocks_writes_and_scheduled_recall(tmp_path):
    root, p = daily(tmp_path, {"owner": {}})
    p.output_rewrite.enabled = False
    async with Agent.from_profile(p, llm=FakeLLMClient([]), confirm=yes) as a:
        uid = await add(a, "2026-07-07")
        await invoke(a, "task_update", action="add", title="Prepare slides")
        await save(a, "Private project", links=[calendar(uid), *LINK])
    both = [calendar(uid), *LINK]
    llm = FakeLLMClient(
        [
            ScriptedTurn(
                tool_calls=[
                    call("task_list"),
                    call("calendar_list", start="2026-07-07", end="2026-07-07"),
                ]
            ),
            ScriptedTurn(
                tool_calls=[
                    call("episode_read", targets=both),
                    call("episode_read", targets=LINK),
                    call("memory", action="remember", key="bad", content="bad"),
                    call("task_update", action="complete", id=1),
                ]
            ),
            ScriptedTurn(tool_calls=[call("episode_read", targets=both)]),
            ScriptedTurn(text="Agenda"),
        ]
    )
    with SessionStore(root / "sessions.db") as sessions:
        async with Agent.from_profile(
            p, llm=llm, session_store=sessions, confirm=yes
        ) as a:
            incoming = a.commands.resolve("/today meeting", reserved=())
            assert incoming.read_only
            results = [
                e.result
                async for e in a.run(incoming)
                if isinstance(e, ToolResultEvent)
            ]
            assert [r.ok for r in results] == [
                True,
                True,
                True,
                False,
                False,
                False,
                False,
            ], results
            assert len(json.loads(results[2].content)["episodes"]) == 1
            assert "Private project" in results[2].content
            assert "only read memory" in results[4].content
            assert (
                "notes counted by task_list" in json.loads(results[2].content)["notice"]
            )
            assert "episode_read" not in {
                t["function"]["name"] for t in llm.tool_schemas[-1]
            }
            assert not await invoke(a, "journal_read")
            assert (await invoke(a, "task_list"))[0]["done"] == 0
            await invoke(a, "task_update", action="complete", id=1)
    scheduled = FakeLLMClient(
        [
            ScriptedTurn(
                tool_calls=[
                    call("episode_read", targets=both),
                    call("task_list", include_done=True),
                ]
            ),
            ScriptedTurn(text="Agenda"),
        ]
    )
    await Scheduler(p, yes, llm_factory=lambda: scheduled).render_prompt(p, "/today")
    tool_data = " ".join(m.content for m in scheduled.calls[-1] if m.role == "tool")
    assert (
        "unknown tool" in tool_data
        and "Private project" not in tool_data
        and "notes" not in tool_data
    )


async def test_detached_history_does_not_leak_into_agenda_via_live_task(tmp_path):
    root, p = daily(tmp_path, {"owner": {}})
    p.output_rewrite.enabled = False
    llm = FakeLLMClient(
        [
            ScriptedTurn(tool_calls=[call("task_list")]),
            ScriptedTurn(tool_calls=[call("episode_read", targets=LINK)]),
            ScriptedTurn(text="Agenda"),
        ]
    )
    async with Agent.from_profile(p, llm=llm, confirm=yes) as a:
        uid = await add(a, "2027-06-01")
        await invoke(a, "task_update", action="add", title="Book")
        await save(a, "Cancelled meeting", links=[calendar(uid), *LINK])
        await save(a, "Current reason", links=LINK)
        (root / "calendar.ics").write_text("BEGIN:VCALENDAR\nEND:VCALENDAR\n")
        assert "Cancelled meeting" in await linked(a, *LINK)
        incoming = a.commands.resolve("/today", reserved=())
        results = [
            e.result async for e in a.run(incoming) if isinstance(e, ToolResultEvent)
        ]
        assert results[-1].ok
        content = results[-1].content
        assert (
            "Cancelled meeting" not in content
            and "Current reason" in content
            and "omitted" in content
        )
        (root / "calendar.ics").write_text("broken")
        page = await invoke(a, "episode_read", targets=[calendar(uid), *LINK])
        assert "incomplete" in page["notice"]
        assert any(t["summary"] == "Current reason" for t in page["episodes"])
        assert any(
            link.get("state") == "unresolved"
            for t in page["episodes"]
            for link in t["links"]
        )


async def test_bounded_pages_rank_exact_occurrences_and_bind_calendar_filters(
    tmp_path, monkeypatch
):
    from lingcore.bundled_plugins.calendar import links

    root, p = daily(tmp_path, {"owner": {}})
    uid = "京" * 64
    path = root / "calendar.ics"
    imported(path, ":20260707T090000Z", "FREQ=DAILY;COUNT=8")
    path.write_text(path.read_text().replace("UID:foreign", "UID:" + uid))
    refs = [
        calendar(uid, "occurrence", f"instant:2026-07-{day:02}T09:00:00Z")
        for day in range(7, 15)
    ]
    series = calendar(uid, "series")
    async with Agent.from_profile(p, llm=FakeLLMClient([]), confirm=yes) as a:
        exact = [
            (await save(a, str(i) + "\x01" * 510 + "京", links=refs, day="2025-01-01"))[
                "id"
            ]
            for i in range(6)
        ]
        context = await save(a, "series context", links=[series], day="2025-12-31")
        original = links.expand_occurrences
        expansions = []

        def count(*args):
            expansions.append(args)
            return original(*args)

        monkeypatch.setattr(links, "expand_occurrences", count)
        page = await invoke(a, "episode_read", targets=refs)
        assert len(expansions) == 1 and len(page["episodes"]) == 1
        assert len(page["episodes"][0]["links"]) == 8
        await invoke(
            a,
            "episode_read",
            targets=[series],
            cursor=page["cursor"],
            error="invalid cursor",
        )
        seen = []
        while True:
            seen.extend(record["id"] for record in page["episodes"])
            if not page["cursor"]:
                break
            assert len(seen) < 7
            page = await invoke(a, "episode_read", targets=refs, cursor=page["cursor"])
        assert (
            seen[-1] == context["id"]
            and set(seen[:-1]) == set(exact)
            and len(seen) == 7
        )
        await save(a, links=[calendar(uid + "x")], error="192 encoded bytes")


@pytest.mark.parametrize("state", ["detached", "unresolved"])
async def test_correct_preserves_historical_links_and_rechecks_approval(
    tmp_path, state
):
    root, profile = daily(tmp_path, {"owner": {}})
    path = root / "calendar.ics"
    imported(path, ":20260707T090000Z")
    original = path.read_text()
    ref = calendar("foreign", "occurrence", "instant:2026-07-07T09:00:00Z")
    prompts = []

    async def approve(prompt):
        prompts.append(prompt)
        if len(prompts) == 3:
            path.write_text(original)
        return True

    async with Agent.from_profile(
        profile, llm=FakeLLMClient([]), confirm=approve
    ) as agent:
        item = await save(agent, "Typo", links=[ref], expires="2099-12-31")
        path.write_text(
            "BEGIN:VCALENDAR\nEND:VCALENDAR\n" if state == "detached" else "invalid"
        )
        correction = dict(action="correct", id=item["id"], expected_revision=1)
        await invoke(
            agent, "episode_update", **correction, summary="Fixed", expires=None
        )
        detail = (await invoke(agent, "episode_read", id=item["id"]))["episode"]
        assert detail["links"] == [dict(ref, state=state)]
        assert detail["summary"] == "Fixed" and detail["expires"] is None
        assert state in prompts[-1]
        correction["expected_revision"] = 2
        await invoke(
            agent,
            "episode_update",
            **correction,
            links=[ref, calendar("unknown")],
            error=state,
        )
        await invoke(
            agent,
            "episode_update",
            **correction,
            links=[ref],
            kind="outcome",
            error="changed during approval",
        )
        assert (await invoke(agent, "episode_read", id=item["id"]))["episode"][
            "revision"
        ] == 2


async def test_cut_series_preserves_matches_exclusions_and_far_rdates(
    tmp_path, monkeypatch
):
    from lingcore.bundled_plugins.calendar import recurrence

    monkeypatch.setattr(recurrence, "_MAX_STEPS", 5)
    root, profile = daily(tmp_path, {"owner": {}})
    path = root / "calendar.ics"
    imported(path, ":20260707T090000Z", "FREQ=DAILY")
    original = path.read_text()

    def link(day):
        return calendar("foreign", "occurrence", f"instant:{day}T09:00:00Z")

    near, removed, far, extra = map(
        link, ("2026-07-07", "2026-07-08", "2200-01-01", "2200-01-02")
    )
    async with Agent.from_profile(profile, llm=FakeLLMClient([]), confirm=yes) as agent:
        await save(agent, "near", links=[near])
        await save(agent, "removed", links=[removed])
        imported(path, ":22000101T090000Z", "FREQ=DAILY")
        distant = await save(agent, "uncertain", links=[far])
        path.write_text(
            original.replace(
                "END:VEVENT",
                "EXDATE:20260708T090000Z\nRDATE:22000102T090000Z\nEND:VEVENT",
            )
        )
        page = await invoke(agent, "episode_read", targets=[far, near])
        assert [r["summary"] for r in page["episodes"]] == ["near"]
        assert "incomplete" in page["notice"]
        await save(agent, "explicit", links=[extra])
        assert await linked(agent, extra) == ["explicit"]
        assert extra["occurrence"] in await listing(agent, "2200-01-02")
        assert (await invoke(agent, "episode_read", id=distant["id"]))["episode"][
            "links"
        ][0]["state"] == "unresolved"
        series = calendar("foreign", "series")
        assert await linked(agent, series, include_detached=True) == ["removed"]
        mixed = await invoke(agent, "episode_read", targets=[near, far, extra, removed])
        assert {r["summary"] for r in mixed["episodes"]} == {"near", "explicit"}


@pytest.mark.parametrize(
    "problem",
    [
        "unknown zone",
        "cancelled master",
        "exrule",
        "unreadable",
        "duplicate",
        "mismatched form",
        "long uid",
    ],
)
async def test_listing_only_advertises_resolvable_selectors(tmp_path, problem):
    root, p = daily(tmp_path, {"owner": {}})
    path = root / "calendar.ics"
    imported(path, ":20260707T090000Z")
    uid = "京" * 65 if problem == "long uid" else "foreign"
    override = """BEGIN:VEVENT
UID:foreign
RECURRENCE-ID:20260714T090000Z
DTSTART:20260714T120000Z
SUMMARY:Moved
END:VEVENT
"""
    base = path.read_text()
    if problem == "cancelled master":
        base = base.replace("END:VEVENT", "STATUS:CANCELLED\nEND:VEVENT")
    if problem == "exrule":
        base = base.replace("END:VEVENT", "EXRULE:FREQ=MONTHLY\nEND:VEVENT")
    if problem == "unknown zone":
        override = override.replace(
            "DTSTART:20260714T120000Z", "DTSTART;TZID=Unknown/Place:20260714T120000"
        )
    if problem == "mismatched form":
        override = override.replace("20260714T090000Z", "20260714T090000")
    if problem == "duplicate":
        override += override
    if problem == "unreadable":
        override += "BEGIN:VEVENT\nUID:foreign\nDTSTART:broken\nEND:VEVENT\n"
    path.write_text(
        base.replace("END:VCALENDAR", override + "END:VCALENDAR").replace(
            "UID:foreign", f"UID:{uid}"
        )
    )
    async with Agent.from_profile(p, llm=FakeLLMClient([]), confirm=yes) as a:
        listing_text = await listing(a, "2026-07-14")
        assert "Moved" in listing_text and "[occurrence unresolved]" in listing_text
        assert "episode link cannot be verified" in listing_text
        assert "[occurrence instant:" not in listing_text
        if problem != "cancelled master":
            assert "[occurrence unresolved]" in await listing(a, "2026-07-07")


@pytest.mark.parametrize("parallel", [True, False])
async def test_rejected_calls_do_not_consume_agenda_lookup(tmp_path, parallel):
    _, p = daily(tmp_path, {"owner": {}})
    p.output_rewrite.enabled = False
    llm = FakeLLMClient(
        [
            ScriptedTurn(
                tool_calls=[
                    call(
                        "episode_update",
                        action="save",
                        kind="decision",
                        summary="Denied",
                    )
                ]
            ),
            ScriptedTurn(tool_calls=[call("episode_read", targets="bad")]),
            ScriptedTurn(
                tool_calls=[
                    call("episode_read"),
                    call("episode_read", targets=LINK, include_detached=True),
                    call("episode_read", targets=LINK, id="conflicting"),
                    call("episode_read", targets=LINK * 2),
                    call("episode_read", targets=LINK),
                    call("episode_read", targets=LINK),
                ]
            ),
            ScriptedTurn(tool_calls=[call("episode_read", targets=LINK)]),
            ScriptedTurn(text="Done"),
        ]
    )
    async with Agent.from_profile(p, llm=llm, confirm=yes) as agent:
        agent.parallel_tools = parallel
        await invoke(agent, "task_update", action="add", title="Travel")
        await save(agent, "Only once", links=LINK)
        turn = agent.commands.resolve("/today", reserved=())
        results = [
            event.result
            async for event in agent.run(turn)
            if isinstance(event, ToolResultEvent)
        ]
        assert [r.ok for r in results] == [False] * 6 + [True, False, False]
        assert "give id alone" in results[4].content
        assert "distinct" in results[5].content
        assert "Only once" in results[6].content
        assert not agent._turn_used_episodes
        assert not agent._turn_agenda_episode_read_used
        assert not agent._turn_read_only
        for i, schemas in enumerate(llm.tool_schemas):
            desc = {
                s["function"]["name"]: s["function"]["description"] for s in schemas
            }
            assert ("episode_read" in desc) == (i < 3)
            assert ("episode_read" in desc["task_list"]) == (i < 3)


async def agenda_page(profile):
    llm = FakeLLMClient(
        [
            ScriptedTurn(tool_calls=[call("task_list")]),
            ScriptedTurn(tool_calls=[call("episode_read", targets=LINK)]),
            ScriptedTurn(text="Agenda"),
        ]
    )
    profile.output_rewrite.enabled = False
    async with Agent.from_profile(profile, llm=llm) as agent:
        incoming = agent.commands.resolve("/today", reserved=())
        results = [
            e.result
            async for e in agent.run(incoming)
            if isinstance(e, ToolResultEvent)
        ]
    assert results[-1].ok, results[-1].content
    return json.loads(results[-1].content)


@pytest.mark.parametrize("deleted", [True, False])
async def test_agenda_requires_calendar_grant_to_verify_mixed_notes(
    tmp_path, monkeypatch, deleted
):
    from lingcore.bundled_plugins.calendar import links
    from lingcore.home.episodes import PAGE_SIZE

    root, profile = daily(tmp_path, {"owner": {}})
    async with Agent.from_profile(profile, llm=FakeLLMClient([]), confirm=yes) as agent:
        uid = await add(agent, "2027-06-01")
        await invoke(agent, "task_update", action="add", title="Book")
        await save(agent, "Task only", links=LINK)
        for i in range(PAGE_SIZE):
            await save(agent, f"Meeting context {i}", links=[calendar(uid), *LINK])
    if deleted:
        (root / "calendar.ics").unlink()
    profile.skill_gated_tools = ["calendar_list"]

    def forbidden(*args):
        pytest.fail("agenda tried to read an unauthorized calendar")

    monkeypatch.setattr(links, "_load", forbidden)
    page = await agenda_page(profile)
    assert [row["summary"] for row in page["episodes"]] == ["Task only"]
    assert "omitted" in page["notice"] and uid not in json.dumps(page)
    async with Agent.from_profile(profile, llm=FakeLLMClient([])) as agent:
        history = await invoke(agent, "episode_read", targets=LINK)
        assert len(history["episodes"]) == PAGE_SIZE and uid not in json.dumps(history)
        assert all(row["summary"].startswith("Meeting") for row in history["episodes"])


async def test_local_calendar_without_link_support_never_reads_old_ics(
    tmp_path, monkeypatch
):
    from lingcore.bundled_plugins.calendar import links
    from lingcore.tools import REGISTRY
    from tests.support.plugin_foundation import write_plugin

    root, profile = daily(tmp_path, {"owner": {}})
    async with Agent.from_profile(profile, llm=FakeLLMClient([]), confirm=yes) as agent:
        uid = await add(agent, "2027-06-01")
        await invoke(agent, "task_update", action="add", title="Book")
        note = await save(agent, "Old calendar", links=[calendar(uid), *LINK])
        await save(agent, "Task only", links=LINK)
    # Simulate starting a fresh process with a profile-local replacement.
    monkeypatch.setattr(
        REGISTRY,
        "_tools",
        {k: v for k, v in REGISTRY._tools.items() if k != "calendar_list"},
    )
    plugin = write_plugin(
        root / "plugins" / "calendar",
        "calendar",
        module="local.py",
        provides=["calendar_list"],
    )
    (plugin / "local.py").write_text(
        "from pydantic import BaseModel\n"
        "from lingcore.tools import tool,ToolContext\n"
        "class Args(BaseModel): pass\n"
        "@tool()\n"
        "async def calendar_list(args: Args, ctx:ToolContext)->str:\n"
        '    return "Replacement calendar is empty."\n'
    )
    profile.plugins.append("calendar")
    profile.tools = ["calendar_list", "episode_read", "episode_update", "task_list"]

    def forbidden(*args):
        pytest.fail("replacement calendar read the bundled .ics file")

    monkeypatch.setattr(links, "_load", forbidden)
    from datetime import datetime, timezone

    from lingcore.bundled_plugins.calendar import alarms

    monkeypatch.setattr(alarms, "_load", forbidden)
    scheduler = Scheduler(profile, yes)
    assert scheduler.alarm_reader is None
    assert scheduler.scan(
        profile, profile.home.principals["owner"], datetime.now(timezone.utc)
    )
    prompts = []

    async def confirm(prompt):
        prompts.append(prompt)
        return True

    async with Agent.from_profile(
        profile, llm=FakeLLMClient([]), confirm=confirm
    ) as agent:
        assert await invoke(agent, "calendar_list") == "Replacement calendar is empty."
        await save(agent, "Unverified", links=[calendar(uid)], error="unresolved")
        assert not prompts
        detail = (await invoke(agent, "episode_read", id=note["id"]))["episode"]
        assert detail["links"][-1]["state"] == "unresolved"
        page = await invoke(agent, "episode_read", targets=[calendar(uid)])
        assert page["episodes"] == [] and "incomplete" in page["notice"]
        await invoke(
            agent,
            "episode_update",
            action="correct",
            id=note["id"],
            expected_revision=1,
            summary="Edited",
        )
        assert "Team call" not in prompts[0] and "unresolved" in prompts[0]
    page = await agenda_page(profile)
    assert [row["summary"] for row in page["episodes"]] == ["Task only"]
    assert "omitted" in page["notice"]


async def test_calendar_resolver_uses_agent_registry_and_rechecks_approval(tmp_path):
    from pydantic import BaseModel

    from lingcore.bundled_plugins.calendar.links import Resolution
    from lingcore.tools import ToolContext, tool

    _, profile = daily(tmp_path, {"owner": {}})
    revision = 1

    class Args(BaseModel):
        pass

    class Provider:
        def __init__(self, ctx):
            self.version = str(revision)

        def prepare(self, links):
            pass

        def resolve(self, link):
            return Resolution("linked", "Local plugin meeting", self.version)

    async def confirm(prompt):
        nonlocal revision
        assert "Local plugin meeting" in prompt
        revision = 2
        return True

    async with Agent.from_profile(
        profile, llm=FakeLLMClient([]), confirm=confirm
    ) as agent:

        @tool(registry=agent.tools, calendar_resolver=Provider)
        async def calendar_list(args: Args, ctx: ToolContext) -> str:
            return "Local plugin meeting [id local]"

        assert "Local plugin meeting" in await invoke(agent, "calendar_list")
        ref = calendar("local")
        await save(agent, links=[ref], error="calendar changed during approval")
        assert await linked(agent, ref) == []
        await save(agent, "Agreed", links=[ref])
        assert await linked(agent, ref) == ["Agreed"]


@pytest.mark.parametrize(
    "change", [{"duration_minutes": 90}, {"end": "2026-07-07T10:30"}]
)
async def test_floating_series_length_edit_preserves_links_across_zones(
    tmp_path, change
):
    root, profile = daily(tmp_path, {"owner": {}})
    path = root / "calendar.ics"
    imported(path, ";VALUE=DATE-TIME:20260707T090000")
    link = calendar("foreign", "occurrence", "floating:2026-07-14T09:00:00")
    async with Agent.from_profile(profile, llm=FakeLLMClient([]), confirm=yes) as agent:
        await save(agent, "Weekly reason", links=[link])
        await invoke(
            agent, "calendar_update", id="foreign", scope="series", changes=change
        )
        lines = path.read_text().splitlines()
        assert "DTSTART;VALUE=DATE-TIME:20260707T090000" in lines
        assert "DTEND:20260707T103000" in lines
    profile.tool_options["calendar"]["timezone"] = "Asia/Tokyo"
    async with Agent.from_profile(profile, llm=FakeLLMClient([])) as agent:
        events = await listing(agent, "2026-07-14")
        assert "09:00–10:30" in events and link["occurrence"] in events
        assert await linked(agent, link) == ["Weekly reason"]


@pytest.mark.parametrize("problem", ["duplicate", "zone", "long", "bytes", "missing"])
async def test_unlinkable_single_event_is_marked_only_for_episode_readers(
    tmp_path, problem
):
    root, p = daily(tmp_path, {"owner": {}})
    uid = {"long": "x" * 193, "bytes": "京" * 65}.get(problem, "foreign")
    tz = ";TZID=Unknown/Place" if problem == "zone" else ""
    component = f"BEGIN:VEVENT\nUID:{uid}\nSUMMARY:Old\nDTSTART{tz}:20260707T090000\nEND:VEVENT\n"
    if problem == "duplicate":
        component *= 2
    elif problem == "missing":
        component = component.replace("UID:foreign\n", "")
    normal = "BEGIN:VEVENT\nUID:ok\nSUMMARY:New\nDTSTART:20260707T110000Z\nEND:VEVENT\n"
    (root / "calendar.ics").write_text(
        f"BEGIN:VCALENDAR\n{component}{normal}END:VCALENDAR\n"
    )
    async with Agent.from_profile(p, llm=FakeLLMClient([]), confirm=yes) as a:
        events = await listing(a, "2026-07-07")
        affected = [line for line in events.splitlines() if "Old" in line]
        assert affected and all("[event unresolved]" in line for line in affected)
        assert "episode link cannot be verified" in events
        assert "New  [id ok]" in events and "[id ok] [event unresolved]" not in events
        await invoke(a, "task_update", action="add", title="Prepare")
        await save(a, "Task only", links=LINK)
        assert await linked(a, calendar("ok"), *LINK) == ["Task only"]
    p.skill_gated_tools = ["episode_read"]
    async with Agent.from_profile(p, llm=FakeLLMClient([])) as a:
        events = await listing(a, "2026-07-07")
        assert "Old" in events and "unresolved" not in events
