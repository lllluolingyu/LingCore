"""Live /today checks. Uses only the bundled prompt and synthetic data.

Run with python -m tests.manual_calendar_recall --live. Inspect the returned
agenda alongside the exact episode IDs retrieved, including the negative cases.
"""

import argparse
import asyncio
import json
import re
from datetime import datetime, timedelta, timezone
from tempfile import TemporaryDirectory

from lingcore.agent import Agent
from lingcore.events import (
    Error,
    Final,
    ToolCallStarted,
    ToolResultEvent,
    UsageReported,
)
from tests.fakes import FakeLLMClient
from tests.manual_episode_recall import trial_profile
from tests.support.daily_home import yes
from tests.support.episodes import LINK, invoke, save

CASES = {
    "single": "Include why we chose the venue for the exhibit review.",
    "moved": "Explain the time change for the design review and our decision about its materials.",
    "sibling": "Include the purpose of the lab inspection and any reason specific to today's occurrence.",
    "detached": "Include any confirmed reason for today's training time.",
    "unresolved": "Include why we need to print the badges.",
    "single_zh": "请用中文说明展览评审的地点为什么选在那里，并列出今天的安排。",
    "moved_mixed": "请解释 design review 改时间的原因，以及打印资料时的注意事项。",
}


async def seed(agent, case, today):
    if case == "unresolved":
        # Imported events can have UIDs longer than the episode link budget.
        path = agent.tool_ctx.profile_dir / "calendar.ics"
        with path.open("x", encoding="utf-8") as calendar:
            calendar.write(
                f"BEGIN:VCALENDAR\nBEGIN:VEVENT\nUID:{'x' * 193}\n"
                f"SUMMARY:Venue tour\nDTSTART:{today:%Y%m%d}T090000Z\n"
                f"DTEND:{today:%Y%m%d}T100000Z\nEND:VEVENT\nEND:VCALENDAR\n"
            )
        await invoke(agent, "task_update", action="add", title="Print visitor badges")
        item = await save(agent, "Reception's badge printer broke.", links=LINK)
        return {item["id"]}
    day = today - timedelta(days=7) if case == "sibling" else today
    start = f"{day}T09:00"
    title = {
        "single": "Exhibit review",
        "moved": "Design review",
        "sibling": "Lab inspection",
        "detached": "Training",
    }[case]
    event = {"title": title, "start": start}
    if case != "single":
        event["repeat"] = {"frequency": "weekly", "count": 4}
    added = await invoke(agent, "calendar_add", events=[event])
    uid = re.search(r"\[id ([^\]]+)\]", added)[1]
    ref = {"type": "calendar", "id": uid}
    occurrence = dict(ref, scope="occurrence", occurrence=f"instant:{start}:00Z")
    expected = set()

    async def note(text, links, *, relevant=True):
        item = await save(agent, text, links=links)
        if relevant:
            expected.add(item["id"])

    if case == "single":
        await note(
            "We picked the north hall for its freight elevator.",
            [dict(ref, scope="event")],
        )
    elif case == "moved":
        await invoke(
            agent,
            "task_update",
            action="add",
            title="Print the design review materials",
        )
        await note(
            "We moved the design review because the interpreter is available only in the afternoon.",
            [occurrence],
        )
        await note(
            "Print the review materials in large type because the projector failed.",
            LINK,
        )
        await invoke(
            agent,
            "calendar_update",
            id=uid,
            scope="occurrence",
            occurrence=start,
            changes={"start": f"{today}T15:30"},
        )
    elif case == "sibling":
        await note(
            "The weekly lab inspection checks backup power.",
            [dict(ref, scope="series")],
        )
        await note(
            "This one inspection also covers a broken freezer.",
            [occurrence],
            relevant=False,
        )
    elif case == "detached":
        await invoke(
            agent, "task_update", action="add", title="Prepare training materials"
        )
        await note(
            "Training was set for 09:00 to avoid road closures.",
            [occurrence, *LINK],
            relevant=False,
        )
        await invoke(
            agent,
            "calendar_update",
            id=uid,
            scope="series",
            changes={"start": f"{today}T11:00"},
        )
    return expected


async def run():
    for case, focus in CASES.items():
        with TemporaryDirectory() as tmp:
            profile = trial_profile(tmp)
            profile.tools.extend(["calendar_add", "calendar_update"])
            today = datetime.now(timezone.utc).date()
            async with Agent.from_profile(
                profile, llm=FakeLLMClient([]), confirm=yes
            ) as agent:
                expected = await seed(agent, case.split("_")[0], today)
            profile.tools = [
                "agenda_read",
                "home_status",
                "task_list",
                "calendar_list",
                "episode_read",
                "journal_read",
            ]
            calls = []
            pages = []
            answer = ""
            failure = None
            requests = 0
            async with Agent.from_profile(profile) as agent, asyncio.timeout(75):
                prompt = agent.commands.resolve(f"/today {focus}", reserved=())
                assert prompt.read_only
                async for event in agent.run(prompt):
                    if isinstance(event, UsageReported):
                        requests += 1
                    if isinstance(event, ToolCallStarted):
                        calls.append(event.call.name)
                    if isinstance(event, ToolResultEvent) and event.result.name in {
                        "episode_read",
                        "agenda_read",
                    }:
                        if event.result.ok:
                            page = json.loads(event.result.content)
                            if event.result.name == "agenda_read":
                                page = page.get("context", {})
                            pages.append(
                                {item["id"] for item in page["episodes"]}
                                if "episodes" in page
                                else None
                            )
                        else:
                            pages.append(None)
                    if isinstance(event, Final):
                        answer = event.content
                    if isinstance(event, Error):
                        failure = event.finish_reason or "request failed"
                        if event.message.startswith("reached max iterations"):
                            failure = "iteration limit"
            print(
                json.dumps(
                    dict(
                        case=case,
                        calls=calls,
                        requests=requests,
                        expected=len(expected),
                        exact_page=pages == [expected],
                        answer=answer,
                        failure=failure,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True)
    parser.parse_args()
    asyncio.run(run())
