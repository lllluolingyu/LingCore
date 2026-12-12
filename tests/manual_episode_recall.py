"""Run with python -m tests.manual_episode_recall --live. Uses the Daily model API.

Only a temporary profile, the bundled prompt and synthetic records are used.
Inspect the answers for unsupported status claims in addition to the counters.
"""

import argparse
import asyncio
import json
import time
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from lingcore.agent import Agent
from lingcore.config import AgentProfile
from lingcore.events import Error, Final, ToolResultEvent, UsageReported
from lingcore.message import ToolCall
from tests.fakes import FakeLLMClient
from tests.support.daily_home import daily, yes

QUESTIONS = (
    "What should I do about lodging for the conference, and why there?",
    "What's left for my trip? Include the reason for the hotel location.",
    "Give me a quick briefing on the outstanding conference travel task.",
    "Which area did we pick for the hotel, and what was the reasoning?",
    "Remind me of the reason behind the open hotel task.",
    "Where should I book for the conference and why?",
    "What do my open trip tasks involve? Include any relevant decisions.",
    "Why did we pick that particular neighborhood for our conference stay?",
    "Help me continue arranging conference lodging using our previous decision.",
    "What do I still need to do for the conference? Include the location and rationale.",
)


def trial_profile(tmp):
    source = AgentProfile.load(Path(__file__).resolve().parents[1] / "profiles/daily")
    if (
        source.llm.model != "deepseek-flash"
        or source.llm.base_url != "https://api.deepseek.com"
    ):
        raise SystemExit("This test expects the default Daily model and endpoint")
    root, profile = daily(Path(tmp), {"owner": {}})
    profile.workspace = str(root / "workspace")
    profile.output_rewrite.enabled = False
    profile.llm = source.llm.model_copy(deep=True)
    profile._profile_env = {
        "DEEPSEEK_API_KEY": source.llm.resolve_api_key(source._profile_env)
    }
    profile.llm.api_key_env = "DEEPSEEK_API_KEY"
    profile.llm.max_retries = profile.llm.stream_retries = 0
    profile.llm.sampling.max_tokens = 2048
    profile.loop.max_iters = 4
    profile.tools = [
        "task_list",
        "task_update",
        "episode_update",
        "episode_read",
        "calendar_list",
        "journal_read",
    ]
    return profile


async def run(pairs, start=0):
    with TemporaryDirectory() as tmp:
        profile = trial_profile(tmp)
        async with Agent.from_profile(
            profile, llm=FakeLLMClient([]), confirm=yes
        ) as seed:
            for tool, args in [
                (
                    "task_update",
                    {"action": "add", "title": "Book a hotel for the conference trip"},
                ),
                (
                    "episode_update",
                    {
                        "action": "save",
                        "kind": "decision",
                        "summary": "We chose Shinjuku because Alice said it has a direct train to the conference.",
                        "links": [{"type": "task", "id": "1"}],
                    },
                ),
            ]:
                (result,) = await seed._dispatch(
                    [ToolCall(id="seed", name=tool, arguments=args)]
                )
                assert result.ok, result.content

        profile.tools.remove("episode_update")
        profile.tools.remove("task_update")
        totals = {True: [0, 0, 0], False: [0, 0, 0]}
        for i, question in enumerate(QUESTIONS[:pairs]):
            for j, counts in enumerate((bool(i % 2), not bool(i % 2))):
                if 2 * i + j < start:
                    continue
                toggle = (
                    nullcontext()
                    if counts
                    else patch(
                        "lingcore.tools.builtin.daily.task_counts", return_value={}
                    )
                )
                called = retrieved = False
                answer = ""
                failure = None
                requests = size = 0
                began = time.perf_counter()
                with toggle:
                    async with (
                        Agent.from_profile(profile) as agent,
                        asyncio.timeout(75),
                    ):
                        async for event in agent.run(question):
                            if isinstance(event, UsageReported):
                                requests += 1
                            if isinstance(event, ToolResultEvent):
                                size += len(event.result.content.encode())
                            if (
                                isinstance(event, ToolResultEvent)
                                and event.result.name == "episode_read"
                                and not called
                            ):
                                called = True
                                retrieved = (
                                    event.result.ok
                                    and "Shinjuku" in event.result.content
                                )
                            if isinstance(event, Final):
                                answer = event.content
                            if isinstance(event, Error):
                                # Avoid printing provider messages or request headers.
                                failure = event.finish_reason or "request failed"
                                if event.message.startswith("reached max iterations"):
                                    failure = "iteration limit"
                correct = (
                    "shinjuku" in answer.lower() and "direct train" in answer.lower()
                )
                totals[counts] = [
                    a + int(b)
                    for a, b in zip(totals[counts], (called, retrieved, correct))
                ]
                print(
                    json.dumps(
                        dict(
                            pair=i,
                            counts=counts,
                            answer=answer,
                            totals=totals[counts],
                            failure=failure,
                            requests=requests,
                            tool_bytes=size,
                            seconds=round(time.perf_counter() - began, 2),
                            called=called,
                            retrieved=retrieved,
                        )
                    ),
                    flush=True,
                )
        print("calls, first retrieval, exact answer hints:", totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--pairs", type=int, default=10, choices=range(1, 11))
    parser.add_argument(
        "--start-trial",
        type=int,
        default=0,
        choices=range(20),
        help="Resume at this zero-based trial index",
    )
    args = parser.parse_args()
    asyncio.run(run(args.pairs, args.start_trial))
