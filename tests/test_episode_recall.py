"""Deterministic recall comparison. Run pytest -s for local measurements.

Each strategy runs through real dispatch with a scripted tool sequence. These
numbers measure retrieval and request cost, not model judgement or prose.
"""

from __future__ import annotations

import json
from contextlib import nullcontext
from dataclasses import dataclass
from statistics import median
from time import perf_counter
from unittest.mock import patch

from lingcore.agent import Agent
from lingcore.events import Final, ToolResultEvent
from lingcore.home.state import database, record_handoff
from lingcore.integrations._profiles import linked_profile
from lingcore.sessions import SessionStore
from tests.fakes import FakeLLMClient, ScriptedTurn
from tests.support.daily_home import daily, yes
from tests.support.episodes import call, invoke, save


@dataclass(frozen=True)
class Case:
    task: str
    question: str
    terms: str
    reason: str | None
    done: bool = False


CASES = (
    Case(
        "Tokyo spring hotel",
        "Why that spring hotel?",
        "Tokyo spring",
        "Tokyo spring hotel has bike racks.",
    ),
    Case(
        "Tokyo autumn hotel",
        "Why that autumn hotel?",
        "Tokyo autumn",
        "Tokyo autumn hotel accepts dogs.",
    ),
    Case("Shinjuku stay", "なぜ新宿？", "新宿", "Shinjuku has the direct train."),
    Case(
        "Conference train",
        "What did Alice actually recommend?",
        "Alice",
        "Alice recommended the express train.",
    ),
    Case(
        "Completed visit",
        "Why was the visit planned?",
        "museum",
        "Visit the museum for the loaned exhibit.",
        True,
    ),
    Case("Packing", "Did we pick a suitcase?", "suitcase", None),
    Case("Shared train", "What did the other account choose?", "OtherPrincipal", None),
)


def task(index):
    return {"type": "task", "id": str(index)}


async def seed(profile, root):
    other = linked_profile(profile, "telegram:2")
    async with Agent.from_profile(other, llm=FakeLLMClient([]), confirm=yes) as agent:
        await invoke(agent, "task_update", action="add", title="Private train")
        secret = await save(agent, "OtherPrincipal restricted reason", links=[task(1)])
    with SessionStore(root / "sessions.db") as sessions:
        async with Agent.from_profile(
            profile, llm=FakeLLMClient([]), session_store=sessions, confirm=yes
        ) as agent:
            for i, case in enumerate(CASES, 1):
                await invoke(agent, "task_update", action="add", title=case.task)
                if case.reason:
                    if case.terms == "Alice":
                        old = await save(
                            agent, "Alice recommended the slow train.", links=[task(i)]
                        )
                        await invoke(
                            agent,
                            "episode_update",
                            action="correct",
                            id=old["id"],
                            expected_revision=1,
                            summary=case.reason,
                        )
                    else:
                        await save(agent, case.reason, links=[task(i)])
                if case.done:
                    await invoke(agent, "task_update", action="complete", id=i)
            record_handoff(agent.tool_ctx, "Why this area?", CASES[2].reason)
            record_handoff(agent.tool_ctx, "Thanks", "You're welcome.")
            await invoke(
                agent, "episode_read", id=secret["id"], error="no active episode"
            )


def snapshot(ctx):
    with database(ctx) as db:
        return [
            tuple(row)
            for row in db.execute("SELECT id,title,done,due FROM tasks ORDER BY id")
        ]


async def trial(profile, case, index, strategy, counts):
    # The literal question is known at the first step. A linked lookup
    # depends on task_list, so it costs a further round trip.
    first = [call("task_list", include_done=True)]
    if strategy == "handoff":
        first.append(call("journal_read"))
    elif strategy == "literal":
        first.append(call("episode_read", query=case.terms))
    turns = [ScriptedTurn(tool_calls=first)]
    if strategy == "linked":
        turns.append(
            ScriptedTurn(tool_calls=[call("episode_read", targets=[task(index)])])
        )
    turns.append(ScriptedTurn(text="End of measurement"))
    llm = FakeLLMClient(turns)
    toggle = (
        nullcontext()
        if counts
        else patch("lingcore.tools.builtin.daily.task_counts", return_value={})
    )
    with toggle:
        async with Agent.from_profile(profile, llm=llm) as agent:
            before = snapshot(agent.tool_ctx)
            start = perf_counter()
            events = [event async for event in agent.run(case.question)]
            elapsed = 1000 * (perf_counter() - start)
            assert snapshot(agent.tool_ctx) == before
    assert isinstance(events[-1], Final)
    results = [e.result for e in events if isinstance(e, ToolResultEvent)]
    assert len(results) == 2 and all(r.ok for r in results)
    tasks = json.loads(results[0].content)
    live = next(t for t in tasks if t["title"] == case.task)
    assert live["id"] == index and bool(live["done"]) == case.done
    assert live.get("notes", 0) == int(counts and case.reason is not None)
    response = results[1].content
    assert "OtherPrincipal" not in response and "slow train" not in response
    if strategy == "handoff":
        assert json.loads(response)[0]["request"] == "Thanks"
        summaries = [row["outcome"] for row in json.loads(response)]
    else:
        assert len(response.encode()) <= 8192
        summaries = [row["summary"] for row in json.loads(response)["episodes"]]
        if not case.reason:
            assert not summaries
        if strategy == "linked" and case.reason:
            assert summaries == [case.reason]
    hit = case.reason is not None and case.reason in summaries
    return hit, sum(len(r.content.encode()) for r in results), elapsed, len(llm.calls)


async def test_compare_first_page_recall(tmp_path):
    root, p = daily(
        tmp_path,
        {
            "owner": {"identities": ["telegram:1"]},
            "other": {"identities": ["telegram:2"]},
        },
    )
    p.output_rewrite.enabled = False
    await seed(p, root)
    p.tools = ["task_list", "episode_read", "journal_read"]
    for strategy, expected in (("handoff", 0), ("literal", 4), ("linked", 5)):
        for counts in (False, True):
            rows = [
                await trial(p, case, i, strategy, counts)
                for i, case in enumerate(CASES, 1)
            ]
            hits, size, elapsed, requests = zip(*rows)
            assert sum(hits) == expected
            assert set(requests) == {3 if strategy == "linked" else 2}
            print(
                strategy,
                "counts",
                counts,
                "hits",
                sum(hits),
                "of 5",
                "median bytes",
                median(size),
                "median ms",
                round(median(elapsed), 2),
                "requests",
                median(requests),
            )
