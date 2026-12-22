"""Request-local consumption reports calibrate the retained working set."""

from __future__ import annotations

import pytest

from lingcore.agent import Agent
from lingcore.config import AgentProfile, LLMCfg
from lingcore.context import SummarizingContext, WindowContext
from lingcore.errors import LLMStreamError
from lingcore.events import Compacted, Final, StreamRetry, UsageReported
from lingcore.message import Message, ToolCall
from lingcore.sessions import SessionStore, attach_session
from lingcore.tools import ToolContext, ToolRegistry
from lingcore.usage import TokenUsage, UsageMeter
from tests.fakes import FakeLLMClient, ScriptedTurn


def measured(window, report, *, rewritten=False):
    window.add(Message.user("task"))
    sent = window.render("system")
    window.add(Message.assistant("answer"))
    window.record_usage(sent, "[]", "model", report, rewritten=rewritten)


async def test_agent_uses_report_through_tool_batch_and_persisted_context(tmp_path):
    first = TokenUsage("served", 300, 50, cached_input_tokens=280, reasoning_tokens=35)
    client = FakeLLMClient(
        [
            ScriptedTurn(
                reasoning="x" * 16000,
                tool_calls=[ToolCall(id="call", name="list_dir")],
                finish_reason="tool_calls",
                usage=first,
            ),
            ScriptedTurn(text="done"),  # No report. Keep estimating the suffix.
            ScriptedTurn(text="again", usage=TokenUsage("served", 500, 10)),
        ]
    )
    profile = AgentProfile(
        workspace=str(tmp_path),
        llm=LLMCfg(model="model"),
        tools=["list_dir"],
        context={"max_tokens": 2000, "compaction": {"enabled": True}},
    )
    with SessionStore(tmp_path / "sessions.db") as store:
        async with Agent.from_profile(
            profile, llm=client, session_store=store
        ) as agent:
            w = agent.context.usage_window
            events = [e async for e in agent.run("look")]
            assert isinstance(events[-1], Final)
            assert [e.usage for e in events if isinstance(e, UsageReported)] == [first]
            assert not any(isinstance(e, Compacted) for e in events)
            assert len(client.calls) == 2
            system, user, call, result = client.calls[-1]
            assert call.tool_calls and result.role == "tool"
            assert w._tokens(call) > w.max_tokens
            expected = 350 + w._tokens(result) + w._tokens(w.messages[-1])
            assert w._projected_tokens(system.content) == expected
            sid = agent.context.session_id
            events = [e async for e in agent.run("and now?")]
            assert isinstance(events[-1], Final)
            assert client.calls[-1][1:4] == [user, call, result]
            assert w._projected_tokens(system.content) == 510

        for branch in (sid, store.fork_session(sid).id):
            resumed, _, _ = attach_session(WindowContext(), store, branch)
            assert resumed.messages[-1].content == "again"
            assert resumed.usage_window._projected_tokens(system.content) is None
            resumed.close()


@pytest.mark.parametrize(
    ("prompt", "tools", "model"),
    [
        ("changed", "[]", "model"),
        ("system", '[{"name":"new"}]', "model"),
        ("system", "[]", "other"),
    ],
)
def test_changed_prefix_discards_measurement(prompt, tools, model):
    w = WindowContext()
    measured(w, TokenUsage("served", 200, 10))
    w.prepare_usage("system", "[]", "model")
    assert w._projected_tokens("system") == 210
    w.prepare_usage(prompt, tools, model)
    assert w._projected_tokens("system") is None


def test_rewrite_estimates_committed_text_and_rollback_invalidates_prefix():
    w = WindowContext()
    measured(w, TokenUsage("model", 200, 1000), rewritten=True)
    assert w._projected_tokens("system") == 200 + w._tokens(w.messages[-1])
    w.replace(w.messages[:-1] + [Message.assistant("replacement")])
    assert w._projected_tokens("system") is None


@pytest.mark.parametrize(
    "report",
    [
        None,
        TokenUsage("m", 0, 5),
        TokenUsage("m", 10, 0),
        TokenUsage("m", 10, 5, purpose="output_rewrite"),
    ],
)
def test_no_calibration_for_missing_partial_or_secondary_reports(report):
    w = WindowContext()
    measured(w, report)
    assert w._projected_tokens("system") is None


def test_meter_marks_survive_draining_and_exclude_ambiguous_requests():
    meter = UsageMeter()
    meter.open_tally()
    meter.record(TokenUsage("summary", 100, 5))
    mark = meter.mark()
    report = TokenUsage("main", 120, 7)
    meter.record(report)
    meter.drain()
    assert meter.single_request_since(mark) == report
    meter.record(report)
    assert meter.single_request_since(mark) is None


async def test_failed_attempt_still_billed_but_cannot_calibrate_retry(
    tmp_path, monkeypatch
):
    billed = TokenUsage("model", 1000, 100)

    class RetryClient(FakeLLMClient):
        failed = False

        async def stream(self, messages, tools=None):
            if not self.failed:
                self.failed = True
                self.usage_sink(billed)
                raise LLMStreamError("dropped", retryable=True)
            async for item in super().stream(messages, tools):
                yield item

    monkeypatch.setattr("lingcore.agent._backoff_seconds", lambda n: 0)
    client = RetryClient([ScriptedTurn(text="done")])
    w = WindowContext()
    async with Agent(
        llm=client,
        context=w,
        composer="system",
        tools=ToolRegistry(),
        tool_ctx=ToolContext(workspace=tmp_path),
    ) as agent:
        client.usage_sink = agent.usage_meter.record
        events = [e async for e in agent.run("task")]
        assert any(isinstance(e, StreamRetry) for e in events)
        assert [e.usage for e in events if isinstance(e, UsageReported)] == [billed]
        assert w._projected_tokens("system") is None


async def test_high_report_triggers_summary_even_when_local_estimate_is_small():
    w = WindowContext(max_tokens=2000)
    summary = FakeLLMClient([ScriptedTurn(text="old task")])
    sm = SummarizingContext(w, summary)
    for _ in range(6):
        sm.add(Message.user("previous task " * 10))
        sm.add(Message.assistant("earlier answer"))
    measured(w, TokenUsage("model", 1700, 20))
    sm.add(Message.user("active"))
    projected = w._projected_tokens("system")
    event = await sm.compact_for_request("system", [])
    assert event and event.before_tokens == projected
    assert sm.messages[-1].content == "active"
    assert w._projected_tokens("system") is None


@pytest.mark.parametrize("by_message", [False, True])
def test_window_evicts_at_measured_limit_or_message_cap(by_message):
    w = WindowContext(max_tokens=1000, max_messages=4 if by_message else 40)
    w.add(Message.user("old"))
    w.add(Message.assistant("earlier"))
    measured(w, TokenUsage("model", 100 if by_message else 990, 10))
    assert len(w.render("system")) == 5
    w.add(Message.user("latest"))
    assert w.render("system")[-1].content == "latest"
    assert w._floor >= 1
    assert w._projected_tokens("system") is None
