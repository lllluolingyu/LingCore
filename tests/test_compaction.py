"""Conversation compaction, raw tool delivery and bounded summary requests."""

from __future__ import annotations

import pytest

from lingcore.context import SummarizingContext, WindowContext
from lingcore.errors import CompactionError
from lingcore.events import Compacted
from lingcore.message import Message, ToolCall
from tests.fakes import FakeLLMClient, ScriptedTurn, StreamFailure


def _fill(window: WindowContext, n: int) -> None:
    for i in range(n):
        window.add(Message.user(("lorem ipsum " * 10) + f"#{i}"))


async def test_no_compaction_below_threshold():
    w = WindowContext(max_tokens=10_000, model="gpt-4o")
    sm = SummarizingContext(w, FakeLLMClient([ScriptedTurn(text="S")]))
    _fill(w, 3)  # tiny next to a 10k budget
    assert await sm.maybe_compact() is None
    assert all(m.name != "summary" for m in w.messages)


async def test_compaction_summarizes_old_head():
    w = WindowContext(max_tokens=1200, model="gpt-4o")
    summ = FakeLLMClient([ScriptedTurn(text="COMPACT SUMMARY")])
    sm = SummarizingContext(
        w, summ, compact_at_ratio=0.5, keep_recent_ratio=0.25, max_summary_chars=1000
    )
    _fill(w, 25)
    ev = await sm.maybe_compact()
    assert isinstance(ev, Compacted)
    assert ev.after_tokens < ev.before_tokens
    assert ev.summarized_messages > 0
    msgs = w.messages
    assert msgs[0].name == "summary" and "COMPACT SUMMARY" in msgs[0].content
    assert summ.calls, "the summarizer was invoked"
    # recent tail is kept verbatim after the summary
    assert msgs[-1].content.endswith("#24")


async def test_compaction_failure_falls_back_without_crashing():
    w = WindowContext(max_tokens=1200, model="gpt-4o")
    summ = FakeLLMClient([StreamFailure(text="", reason="boom", retryable=True)])
    sm = SummarizingContext(w, summ, compact_at_ratio=0.5, keep_recent_ratio=0.25)
    _fill(w, 25)
    before = list(w.messages)
    assert await sm.maybe_compact() is None  # summarizer failed → no-op
    assert w.messages == before
    assert await sm.maybe_compact() is None
    assert len(summ.calls) == 1  # defer another proactive attempt until a hard limit


@pytest.mark.parametrize(
    "answer",
    [
        ScriptedTurn(text="partial", finish_reason="length"),
        ScriptedTurn(text="x" * 1500),
        ScriptedTurn(text="", tool_calls=[ToolCall(id="x", name="bad", arguments={})]),
        StreamFailure(text="partial", reason="interrupted"),
    ],
)
async def test_unusable_summary_preserves_history_at_hard_limit(answer):
    w = WindowContext(max_messages=10, max_tokens=2000)
    summ = FakeLLMClient([answer])
    sm = SummarizingContext(w, summ, max_summary_chars=400, max_summary_calls=1)
    _fill(w, 18)
    before = sm.messages
    with pytest.raises(CompactionError):
        await sm.maybe_compact()
    assert sm.messages == before
    assert len(summ.calls) == 1


async def test_compaction_trigger_counts_system_prompt():
    # Messages alone stay under the trigger; a big system prompt pushes the true
    # footprint over it, so compaction must still fire (the eviction floor counts
    # the system prompt, so the compaction trigger must too — else a large
    # system prompt would let eviction win before compaction ever ran).
    w = WindowContext(max_tokens=1200, model="gpt-4o")
    summ = FakeLLMClient([ScriptedTurn(text="SUMMARY")])
    sm = SummarizingContext(w, summ, compact_at_ratio=0.5, keep_recent_ratio=0.1)
    for i in range(8):
        w.add(Message.user(f"short message {i}"))
    assert await sm.maybe_compact() is None  # messages alone: under the trigger
    assert await sm.maybe_compact("pad " * 600) is not None  # + big system → fires


async def test_small_memory_window_compacts_with_large_fixed_schema():
    window = WindowContext(max_tokens=120)
    llm = FakeLLMClient([ScriptedTurn(text="Found the bug.")])
    memory = SummarizingContext(window, llm, keep_recent_ratio=0.05)
    memory.add(Message.user("first " + "padding " * 40))
    memory.add(Message.assistant("first answer"))
    task = Message.user("second question")
    memory.add(task)
    assert await memory.compact_for_request("system", [{"description": "x" * 1200}])
    assert len(llm.calls) == 1
    assert "first answer" in llm.calls[0][-1].content
    assert (
        sum(map(window._tokens, llm.calls[0])) + window._text_tokens("Found the bug.")
        <= 120
    )
    assert sum(map(window._tokens, memory.messages)) <= 120
    assert memory.render("system")[-1] == task


async def test_small_memory_window_rolls_over_with_recall():
    window = WindowContext(max_tokens=120)
    llm = FakeLLMClient([ScriptedTurn(text="Done.") for _ in range(20)])
    memory = SummarizingContext(window, llm, keep_recent_ratio=0.1)
    transcript = []
    for i in range(6):
        task = Message.user(f"request {i} " + "line " * 12)
        transcript.append(task)
        memory.add(task)
        await memory.compact_for_request(
            "system",
            [{"description": "x" * 1200}],
            sequences={id(msg): seq for seq, msg in enumerate(transcript)},
        )
        assert memory.render("system")[-1] == task
        assert sum(map(window._tokens, memory.messages)) <= 120
        answer = Message.assistant("short response")
        transcript.append(answer)
        memory.add(answer)
    assert memory.messages[0].name == "summary"
    assert "history_read" in memory.messages[0].content
    assert any("seq 0:" in msg.content for req in llm.calls for msg in req)
    assert all(
        sum(map(window._tokens, req)) + window._text_tokens("Done.") <= 120
        for req in llm.calls
    )


async def test_agent_run_emits_compacted_event(tmp_path):
    from lingcore.agent import Agent
    from lingcore.composer import StaticComposer
    from lingcore.tools import ToolContext, ToolRegistry

    w = WindowContext(max_tokens=1200, evict_to_ratio=0.5, model="gpt-4o")
    _fill(w, 25)  # pre-load the window past the compaction threshold
    summarizer = FakeLLMClient([ScriptedTurn(text="SUMMARY OF OLD STUFF")])
    sm = SummarizingContext(w, summarizer, compact_at_ratio=0.5, keep_recent_ratio=0.25)
    main_llm = FakeLLMClient([ScriptedTurn(text="done")])
    agent = Agent(
        llm=main_llm,
        tools=ToolRegistry(),
        tool_ctx=ToolContext(workspace=tmp_path),
        composer=StaticComposer("SYS"),
        context=sm,
    )
    events = [e async for e in agent.run("the next question")]
    assert any(isinstance(e, Compacted) for e in events)
    # the turn still completed normally after compacting
    from lingcore.events import Final

    assert isinstance(events[-1], Final) and events[-1].content == "done"


async def test_same_turn_large_results_are_read_before_compaction_and_survive_resume(
    tmp_path,
):
    from pydantic import BaseModel

    from lingcore.agent import Agent
    from lingcore.composer import StaticComposer
    from lingcore.events import Final
    from lingcore.sessions import SessionStore, attach_session
    from lingcore.tools import Tool, ToolContext, ToolRegistry

    class Args(BaseModel):
        n: int

    async def report(args, ctx):
        return f"raw report {args.n}\n" + "x" * 26000

    registry = ToolRegistry()
    registry.register(Tool("report", "Read report", Args, report))
    gen = FakeLLMClient(
        [
            *(
                ScriptedTurn(
                    tool_calls=[ToolCall(id=str(i), name="report", arguments={"n": i})],
                    finish_reason="tool_calls",
                )
                for i in range(3)
            ),
            ScriptedTurn(text="done"),
        ]
    )
    summary = FakeLLMClient([ScriptedTurn(text="Report checked.") for _ in range(12)])

    def memory():
        return SummarizingContext(
            WindowContext(max_tokens=7500, max_messages=400),
            summary,
            max_summary_chars=1000,
        )

    task = "Inspect the reports. Keep the user's window seat."
    with SessionStore(tmp_path / "sessions.db") as store:
        mem, sid, _ = attach_session(memory(), store, None)
        async with Agent(
            llm=gen,
            tools=registry,
            tool_ctx=ToolContext(workspace=tmp_path),
            composer=StaticComposer("Follow the task."),
            context=mem,
            session_store=store,
            session_id=sid,
        ) as agent:
            events = [e async for e in agent.run(task)]
            assert isinstance(events[-1], Final), events[-1]
            working = mem.messages

        assert all(any(m.content == task for m in req) for req in gen.calls)
        assert [
            next(m.content.splitlines()[0] for m in reversed(req) if m.role == "tool")
            for req in gen.calls[1:]
        ] == ["raw report 0", "raw report 1", "raw report 2"]
        assert len([e for e in events if isinstance(e, Compacted)]) == 2
        assert all(
            sum(mem._inner._w._tokens(m) for m in req) <= 7500 for req in summary.calls
        )
        snap = store.latest_compaction(sid)
        assert snap is not None and snap.retained_seqs == [0, 5, 6]
        assert snap.turn_index == 3
        for branch in (sid, store.fork_session(sid).id):
            resumed, _, turn = attach_session(memory(), store, branch)
            assert resumed.messages == working and turn == 4
            resumed.close()


async def test_schema_and_message_limits_trigger_compaction():
    w = WindowContext(max_tokens=2000, max_messages=70)
    llm = FakeLLMClient([ScriptedTurn(text="summary")])
    sm = SummarizingContext(w, llm)
    _fill(w, 16)
    assert await sm.maybe_compact() is None
    assert await sm.compact_for_request("system", [{"description": "w" * 4800}])
    assert len(llm.calls) == 1
    assert "wwww" not in "".join(m.content for m in llm.calls[0])

    w = WindowContext(max_tokens=8000, max_messages=10)
    sm = SummarizingContext(w, FakeLLMClient([ScriptedTurn(text="S")]))
    _fill(w, 10)
    assert await sm.maybe_compact()
    assert len(sm.messages) < 10


async def test_large_record_batches_are_bounded_and_complete():
    w = WindowContext(max_tokens=2000, max_messages=10)
    llm = FakeLLMClient([ScriptedTurn(text="retained result") for _ in range(5)])
    sm = SummarizingContext(w, llm, max_summary_calls=5, max_summary_chars=200)
    payload = "abcd" * 3500
    sm.add(Message.user(payload))
    sm.add(Message.user("current"))
    assert await sm.maybe_compact()
    assert 1 < len(llm.calls) <= 5
    pieces = [
        m.content.partition("\n")[2]
        for call in llm.calls
        for m in call
        if m.content.startswith("Record 0 ")
    ]
    assert "".join(pieces) == "User: " + payload
    assert all(sum(w._tokens(m) for m in req) <= 2000 for req in llm.calls)
    assert sm.messages[-1].content == "current"
    assert "Prior note:" in "".join(m.content for m in llm.calls[-1])


async def test_budget_exhaustion_is_detected_before_spending():
    w = WindowContext(max_tokens=1200)
    llm = FakeLLMClient([])
    sm = SummarizingContext(w, llm, max_summary_calls=1)
    sm.add(Message.user("a" * 20000))
    sm.add(Message.user("continue"))
    original = sm.messages
    with pytest.raises(CompactionError, match="budget"):
        await sm.maybe_compact()
    assert sm.messages == original and not llm.calls


async def test_tool_group_at_message_limit_gets_one_raw_read():
    w = WindowContext(max_tokens=1500, max_messages=3)
    llm = FakeLLMClient([ScriptedTurn(text="old and unread reports saved")])
    sm = SummarizingContext(w, llm)
    old = Message.user("prior conversation")
    task = Message.user("active request")
    call = Message.assistant(tool_calls=[ToolCall(id="r", name="report", arguments={})])
    result = Message(
        role="tool", tool_call_id="r", name="report", content="unread report"
    )
    for m in (old, task, call, result):
        sm.add(m)
    assert await sm.maybe_compact("system")
    assert sm.render("system")[1:] == [task, call, result]
    assert sm.messages[-1] == task and sm.messages[0].name == "summary"
    assert len(sm.messages) <= w.max_messages and len(llm.calls) == 1


async def test_incomplete_or_cancelled_summary_does_not_replace_a_working_set():
    import asyncio

    from lingcore.llm import LLMChunk

    started, closed = asyncio.Event(), asyncio.Event()

    class Blocking:
        async def stream(self, messages, tools=None):
            try:
                yield LLMChunk(text_delta="unfinished")
                started.set()
                await asyncio.Event().wait()
            finally:
                closed.set()

    w = WindowContext(max_tokens=4000, max_messages=12)
    sm = SummarizingContext(w, Blocking())
    _fill(w, 14)
    before = sm.messages
    pending = asyncio.create_task(sm.maybe_compact())
    async with asyncio.timeout(3):
        await started.wait()
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
    assert closed.is_set() and sm.messages == before


async def test_shortening_uses_the_same_call_budget():
    w = WindowContext(max_tokens=2000, max_messages=10)
    llm = FakeLLMClient(
        [ScriptedTurn(text="too long " * 50), ScriptedTurn(text="complete note")]
    )
    sm = SummarizingContext(w, llm, max_summary_chars=200, max_summary_calls=2)
    _fill(w, 12)
    assert await sm.maybe_compact()
    assert len(llm.calls) == 2
    assert sm.messages[0].content.endswith("complete note")
    assert "too long" not in sm.messages[0].content
    assert llm.calls[0][0].content != llm.calls[1][0].content


async def test_monitor_keeps_human_request_and_unread_media_batch():
    import base64

    from lingcore.message import Attachment

    w = WindowContext(max_tokens=4000, max_messages=12)
    llm = FakeLLMClient([ScriptedTurn(text="older activity")])
    sm = SummarizingContext(w, llm)
    user = Message.user("keep this constraint")
    update = Message(role="user", name="monitor", content="job completed")
    sm.add(user)
    for i in range(12):
        sm.add(Message.assistant(f"earlier update {i}"))
    sm.add(update)
    call = Message.assistant(
        tool_calls=[ToolCall(id="img", name="capture", arguments={})]
    )
    result = Message(
        role="tool", tool_call_id="img", name="capture", content="see image"
    )
    media = Message(
        role="user",
        name="media",
        attachments=[
            Attachment(
                kind="image",
                media_type="image/png",
                data=base64.b64encode(b"\x89PNG\r\n\x1a\nrest").decode(),
            )
        ],
    )
    for m in (call, result, media):
        sm.add(m)
    assert await sm.maybe_compact()
    assert user in sm.messages and update in sm.messages
    assert sm.messages[-3:] == [call, result, media]
    assert all(not m.attachments for req in llm.calls for m in req)
