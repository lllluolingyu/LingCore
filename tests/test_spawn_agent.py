from __future__ import annotations

import asyncio
import json
from contextlib import aclosing

import pytest

from lingcore.agent import Agent
from lingcore.config import AgentProfile
from lingcore.errors import ToolError
from lingcore.events import Final, ToolCallStarted, ToolResultEvent, TurnStatsReported
from lingcore.message import ToolCall
from lingcore.sessions import SessionStore
from lingcore.usage import TokenUsage
from tests.fakes import FakeLLMClient, ScriptedTurn


class GatedWorker(FakeLLMClient):
    def __init__(self, label):
        super().__init__([ScriptedTurn(text=label, usage=TokenUsage("child", 12, 3))])
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.reaped = asyncio.Event()

    async def stream(self, messages, tools=None):
        self.started.set()
        try:
            await self.release.wait()
            async for chunk in super().stream(messages, tools):
                yield chunk
        finally:
            self.reaped.set()


def call(name, call_id, **arguments):
    return ToolCall(id=call_id, name=name, arguments=arguments)


def build(tmp_path, labels):
    profile = AgentProfile.model_validate(
        {
            "workspace": str(tmp_path),
            "llm": {"model": "fake"},
            "tools": ["spawn_agent", "wait_agent", "interrupt_agent", "read_file"],
        }
    )
    parent = FakeLLMClient(
        [
            ScriptedTurn(
                tool_calls=[
                    call("spawn_agent", label, task_name=label, message=label)
                    for label in labels
                ]
            )
        ]
    )
    agent = Agent.from_profile(profile, llm=parent)
    workers = {label: GatedWorker(label) for label in labels}
    agent.tool_ctx.delegation.llm_factory = lambda role, label: workers[label]
    return agent, parent, workers


async def test_parallel_spawn_wait_any_timeout_and_interrupt_in_model_loop(tmp_path):
    agent, parent, workers = build(tmp_path, ["first", "second"])
    ids = {}
    assert not agent.background.enabled
    async with agent, asyncio.timeout(8):
        async for event in agent.run("inspect both"):
            if isinstance(event, Final):
                assert event.content == "integrated"
            if isinstance(event, TurnStatsReported):
                assert [r.usage.input_tokens for r in event.stats.delegated] == [12]
            if not isinstance(event, ToolResultEvent):
                continue
            result = event.result
            assert result.ok, result.content
            value = json.loads(result.content)
            if result.name == "spawn_agent":
                ids[result.call_id] = value["agent_id"]
                if len(ids) == 2:
                    await asyncio.gather(*(w.started.wait() for w in workers.values()))
                    parent._turns.append(
                        ScriptedTurn(
                            tool_calls=[
                                call(
                                    "wait_agent",
                                    "timeout",
                                    agent_ids=list(ids.values()),
                                    timeout_ms=1,
                                )
                            ]
                        )
                    )
            elif result.call_id == "timeout":
                assert value == {"timed_out": True, "agents": {}}
                workers["first"].release.set()
                parent._turns.append(
                    ScriptedTurn(
                        tool_calls=[
                            call("wait_agent", "any", agent_ids=list(ids.values()))
                        ]
                    )
                )
            elif result.call_id == "any":
                assert list(value["agents"]) == [ids["first"]]
                assert value["agents"][ids["first"]]["report"]["result"] == "first"
                assert not workers["second"].reaped.is_set()
                parent._turns.append(
                    ScriptedTurn(
                        tool_calls=[
                            call("interrupt_agent", "finished", agent_id=ids["first"]),
                            call(
                                "interrupt_agent", "unfinished", agent_id=ids["second"]
                            ),
                        ]
                    )
                )
            elif result.call_id == "finished":
                assert value["status"] == "completed"
            elif result.call_id == "unfinished":
                assert (
                    value["status"] == "cancelled" and workers["second"].reaped.is_set()
                )
                parent._turns.append(ScriptedTurn(text="integrated"))
        assert len(parent.calls) == 5
        child_tools = workers["first"].tool_schemas[0]
        assert {t["function"]["name"] for t in child_tools} == {
            "read_file",
            "submit_result",
        }


@pytest.mark.parametrize("exit_mode", ["final", "stop", "abandon"])
async def test_parent_exit_reaps_unjoined_worker_before_accounting(tmp_path, exit_mode):
    agent, parent, workers = build(tmp_path, ["busy"])
    worker = workers["busy"]
    supervisor = agent.tool_ctx.delegation
    async with agent, asyncio.timeout(8):
        async with aclosing(agent.run("start")) as stream:
            async for event in stream:
                if isinstance(event, ToolResultEvent):
                    aid = json.loads(event.result.content)["agent_id"]
                    await worker.started.wait()
                    if exit_mode == "abandon":
                        break
                    if exit_mode == "stop":
                        parent._turns.append(
                            ScriptedTurn(
                                tool_calls=[call("wait_agent", "wait", agent_ids=[aid])]
                            )
                        )
                    else:
                        parent._turns.append(ScriptedTurn(text="done"))
                elif isinstance(event, Final):
                    assert worker.reaped.is_set()
                if (
                    exit_mode == "stop"
                    and isinstance(event, ToolCallStarted)
                    and event.call.name == "wait_agent"
                ):
                    driver = asyncio.create_task(anext(stream))
                    await asyncio.sleep(0)
                    assert agent.cancel_turn()
                    with pytest.raises(asyncio.CancelledError):
                        await driver
                    agent.finalize_cancelled_turn()
                    break
        assert worker.reaped.is_set() and supervisor.runs[aid].task.done()
        status = supervisor.journal.get(aid).status
        assert status == ("cancelled" if exit_mode == "final" else "detached")


async def test_wait_reads_retained_agent_and_rejects_foreign_or_workflow_ids(tmp_path):
    profile = AgentProfile.model_validate(
        {
            "workspace": str(tmp_path),
            "llm": {"model": "fake"},
            "tools": ["spawn_agent", "wait_agent", "interrupt_agent"],
        }
    )
    with SessionStore(tmp_path / "sessions.db") as store:

        def open_agent(sid=None):
            return Agent.from_profile(
                profile, llm=FakeLLMClient([]), session_store=store, session_id=sid
            )

        async with open_agent() as parent:
            supervisor = parent.tool_ctx.delegation
            supervisor.llm_factory = lambda *args: FakeLLMClient(
                [ScriptedTurn(text="answer")]
            )
            (response,) = await parent._dispatch(
                [call("spawn_agent", "new", message="read")]
            )
            aid = json.loads(response.content)["agent_id"]
            assert (await supervisor.wait_agents([aid], 5000))["agents"][aid][
                "status"
            ] == "completed"
            workflow = supervisor.new_run(kind="workflow")
            with pytest.raises(ToolError, match="spawn_agent"):
                await supervisor.wait_agents([workflow.record.id], 100)
        async with open_agent(parent._session_id) as resumed:
            value = await resumed.tool_ctx.delegation.wait_agents([aid], 100)
            assert value["agents"][aid]["report"]["result"] == "answer"
        async with open_agent() as foreign:
            results = await foreign._dispatch(
                [
                    call("wait_agent", "read", agent_ids=[aid]),
                    call("interrupt_agent", "stop", agent_id=aid),
                ]
            )
            assert all(not r.ok and "another session" in r.content for r in results)
