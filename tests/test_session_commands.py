"""Built-in controls preserve the current conversation and provider accounting."""

from __future__ import annotations

import asyncio
import json
from io import StringIO
from unittest.mock import AsyncMock, Mock

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.data_structures import Size
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output.vt100 import Vt100_Output
from rich.console import Console

from lingcore.agent import Agent
from lingcore.background import BackgroundInput, ScheduledInput
from lingcore.config import AgentProfile, LLMCfg
from lingcore.events import Compacted, Error, Final, TurnCancelled, UsageReported
from lingcore.home.console import _respond
from lingcore.io.base import run_session
from lingcore.io.cli import CLIFrontend
from lingcore.message import Message, ToolCall, ToolResult, UserInput
from lingcore.plugins.commands import Command, CommandCatalog
from lingcore.session_commands import SessionStatus, session_command
from lingcore.sessions import SessionStore
from lingcore.usage import TokenUsage
from tests.fakes import FakeLLMClient, ScriptedTurn, StreamFailure


def profile(tmp_path, automatic=False):
    return AgentProfile(
        name="test-profile",
        workspace=str(tmp_path),
        llm=LLMCfg(model="test-model"),
        context={
            "max_tokens": 128000,
            "max_messages": 200,
            "compaction": {"enabled": automatic},
        },
    )


async def run(agent, text):
    return [event async for event in agent.run(text)]


def test_controls_are_not_prompt_templates_or_background_actions():
    catalog = CommandCatalog([Command("status", "plugin", "work")])
    assert {m["name"] for m in catalog.metadata()} == {
        "/status",
        "/compact",
        "/work:status",
    }
    assert catalog.resolve("/status", reserved=()) is None
    assert catalog.resolve("/work:status", reserved=()).text == "plugin"
    assert session_command("/Status@MyBot") == "/status"
    assert session_command(" /compact") is None
    assert session_command("/compact/file") is None
    assert session_command(UserInput(text="/compact", display_text="/other")) is None
    assert session_command(BackgroundInput(text="/compact")) is None
    assert session_command(ScheduledInput(text="/status")) is None


def test_command_metadata_distinguishes_omitted_hints_from_no_arguments():
    catalog = CommandCatalog(
        [
            Command("plan", "Plan $ARGUMENTS"),
            Command("brief", "Daily briefing", argument_hint="[focus]"),
            Command("hello", "Hello", namespace="work"),
        ]
    )
    assert {m["name"]: m["completion"] for m in catalog.metadata()} == {
        "/status": "submit",
        "/compact": "submit",
        "/work:hello": "submit",
        "/brief": "insert",
        "/plan": "insert",
    }


async def test_cli_controls_need_no_profile_setup_or_model(
    tmp_path, monkeypatch, capsys
):
    cli = CLIFrontend()
    commands = iter(["/help", "/status", "/compact", "/exit"])

    async def read():
        return next(commands)

    monkeypatch.setattr(cli, "_read_message", read)
    client = FakeLLMClient([])
    async with Agent.from_profile(profile(tmp_path), llm=client) as agent:
        await run_session(agent, cli)
        assert not client.calls and not agent.context.messages
        output = capsys.readouterr().out
        assert "/status" in output and "/compact" in output
        assert "test-profile" in output and "128,000" in output
        assert "unchanged" in output


async def test_status_esc_restores_terminal_and_reads_next_input(tmp_path, monkeypatch):
    cli = CLIFrontend()
    transcript = StringIO()
    cli.console = Console(
        file=transcript, force_terminal=True, _environ={"TERM": "xterm"}
    )
    cli._tty = True
    monkeypatch.setattr(cli, "_read_message", AsyncMock(return_value="/exit"))
    async with Agent.from_profile(profile(tmp_path), llm=FakeLLMClient([])) as agent:
        (result,) = await run(agent, "/status")
    cli.render(result)
    assert cli._pending_status is not None
    output = StringIO()
    terminal = Vt100_Output(output, lambda: Size(rows=24, columns=80), enable_cpr=False)
    with create_pipe_input() as keys, create_app_session(input=keys, output=terminal):
        keys.send_bytes(b"\x1b")
        assert await asyncio.wait_for(cli.read_input(), 3) is None
    screen = output.getvalue()
    assert "Session status" in screen and "Back to chat" in screen
    assert "128,000" in screen and "Esc" in screen
    assert screen.index("\x1b[?1049h") < screen.index("\x1b[?1049l")
    assert cli._pending_status is None and "128,000" not in transcript.getvalue()


async def test_home_status_only_sends_snapshot_to_interactive_clients(tmp_path):
    async with Agent.from_profile(profile(tmp_path), llm=FakeLLMClient([])) as agent:

        async def request(**options):
            writer = Mock(drain=AsyncMock())
            await _respond(
                agent, "/status", writer, asyncio.Event(), streaming=True, **options
            )
            writer.write.assert_called_once()
            return json.loads(writer.write.call_args.args[0])

        kind, body = await request(report_status=True)
        assert kind == "status"
        snapshot = SessionStatus(**json.loads(body))
        assert snapshot.profile == "test-profile" and snapshot.max_tokens == 128000
        assert await request() == ["message", snapshot.text()]
        assert not agent.context.messages


@pytest.mark.parametrize("automatic", [False, True])
async def test_manual_compaction_under_threshold_persists_only_snapshot(
    tmp_path, automatic
):
    client = FakeLLMClient(
        [
            ScriptedTurn(text="earlier fact " * 160),
            ScriptedTurn(text="answer", usage=TokenUsage("test-model", 650, 50, 520)),
            ScriptedTurn(text="earlier fact", usage=TokenUsage("test-model", 590, 3)),
            ScriptedTurn(text="continued"),
        ]
    )
    p = profile(tmp_path, automatic)
    with SessionStore(tmp_path / "sessions.db") as store:
        async with Agent.from_profile(p, llm=client, session_store=store) as agent:
            sid = agent.context.session_id
            (status,) = await run(agent, "/status")
            assert isinstance(status, Final) and status.command == "/status"
            assert "local estimate" in status.content
            assert ("108,800 tokens or 170 messages" in status.content) == automatic
            for cmd in ["/compact", "/compact invalid", "/status invalid"]:
                assert isinstance((await run(agent, cmd))[-1], Final)
            assert store.get(sid) is None and client.calls == []
            await run(agent, "first")
            await run(agent, "latest")
            original = store.messages(sid)
            events = store.events(sid)
            (status,) = await run(agent, UserInput(text="/status"))
            assert "700 / 128,000" in status.content and "80.0%" in status.content
            assert status.status.tokens == 700
            assert (
                status.status.input_tokens == 650 and status.status.cached_tokens == 520
            )
            assert status.status.text() == status.content
            assert len(client.calls) == 2
            assert store.events(sid) == events and agent._turn_index == 2
            usage, compacted, result = await run(agent, "/compact")
            assert isinstance(usage, UsageReported) and usage.purpose == "summary"
            assert isinstance(compacted, Compacted) and compacted.before_tokens == 700
            assert compacted.after_tokens < 700
            assert isinstance(result, Final) and result.command == "/compact"
            assert client.tool_schemas[-1] is None
            assert len(client.calls) == 3 and agent._turn_index == 2
            assert store.messages(sid) == original
            assert [e.kind for e in store.events(sid)[len(events) :]] == ["compaction"]
            working = agent.context.messages
            assert working[0].name == "summary"
            assert working[1:] == original[-2:]
            assert agent.tool_ctx.compaction_count == 1
            assert "unchanged" in (await run(agent, "/compact"))[-1].content
            assert len(client.calls) == 3
        async with Agent.from_profile(
            p, llm=client, session_store=store, session_id=sid
        ) as resumed:
            assert resumed.context.messages == working
            assert resumed._turn_index == 2
            await run(resumed, "continue")
            assert client.calls[-1][1:-1] == working
            assert not any(
                "/compact" in msg.content or "/status" in msg.content
                for msg in store.messages(sid)
            )


async def test_status_does_not_render_or_evict(tmp_path):
    client = FakeLLMClient([])
    async with Agent.from_profile(profile(tmp_path), llm=client) as agent:
        for _ in range(250):
            agent.context.add(Message.user("history"))
        (status,) = await run(agent, "/status")
        assert "250 / 200 messages" in status.content
        assert len(agent.context.messages) == 250 and agent.context._floor == 0


async def test_manual_compaction_keeps_last_tool_batch_atomic(tmp_path):
    client = FakeLLMClient([ScriptedTurn(text="short note")])
    async with Agent.from_profile(profile(tmp_path), llm=client) as agent:
        user = Message.user("active")
        call = Message.assistant(tool_calls=[ToolCall(id="1", name="read_file")])
        result = Message.from_tool_result(
            ToolResult(call_id="1", name="read_file", content="data")
        )
        for msg in [
            Message.user("earlier " * 100),
            Message.assistant("reply"),
            user,
            call,
            result,
        ]:
            agent.context.add(msg)
        event, final = await run(agent, "/compact")
        assert isinstance(event, Compacted) and event.manual
        assert isinstance(final, Final)
        assert agent.context.messages[1:] == [user, call, result]


async def test_summary_failure_leaves_full_history_and_allows_retry(tmp_path):
    client = FakeLLMClient([StreamFailure(), ScriptedTurn(text="summary")])
    async with Agent.from_profile(profile(tmp_path, True), llm=client) as agent:
        for msg in [
            Message.user("earlier " * 300),
            Message.assistant("a"),
            Message.user("latest"),
        ]:
            agent.context.add(msg)
        before = agent.context.messages
        (failure,) = await run(agent, "/compact")
        assert isinstance(failure, Error) and "unchanged" in failure.message
        assert agent.context.messages == before
        assert isinstance((await run(agent, "/compact"))[0], Compacted)


async def test_cancel_summary_releases_lease_without_truncating_history(tmp_path):
    started = asyncio.Event()

    class Blocking(FakeLLMClient):
        async def stream(self, messages, tools=None):
            started.set()
            await asyncio.Event().wait()
            yield

    with SessionStore(tmp_path / "sessions.db") as store:
        async with Agent.from_profile(
            profile(tmp_path), llm=Blocking([]), session_store=store
        ) as agent:
            for msg in [
                Message.user("old " * 300),
                Message.assistant("old"),
                Message.user("latest"),
            ]:
                agent.context.add(msg)
            sid = agent.context.session_id
            before = store.messages(sid)
            task = asyncio.create_task(run(agent, "/compact"))
            await asyncio.wait_for(started.wait(), 2)
            assert agent.cancel_turn()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert isinstance(agent.finalize_cancelled_turn(), TurnCancelled)
            assert store.messages(sid) == before == agent.context.messages
            assert not store.events(sid)
            assert isinstance((await run(agent, "/status"))[-1], Final)


async def test_status_cache_is_weighted_and_survives_summary_fork_and_edit(tmp_path):
    from lingcore.io._cli.status import _lines

    p = profile(tmp_path, True)
    client = FakeLLMClient(
        [
            ScriptedTurn(text="older " * 240, usage=TokenUsage("m", 3000, 80, 2400)),
            ScriptedTurn(text="latest", usage=TokenUsage("m", 1000, 10, 0)),
            ScriptedTurn(text="note", usage=TokenUsage("m", 800, 4, 0)),
        ]
    )
    with SessionStore(tmp_path / "sessions.db") as store:
        async with Agent.from_profile(p, llm=client, session_store=store) as agent:
            sid = agent.context.session_id
            await run(agent, "first")
            await run(agent, "second")
            (result,) = await run(agent, "/status")
            snapshot = result.status
            assert snapshot.context_measured
            assert snapshot.session_input_tokens == 4000
            assert "Last input 0.0%" in result.content
            assert "Session average 60.0%" in result.content
            assert (
                snapshot.headroom == "107,790 tokens or 166 messages until auto-compact"
            )
            screen = "".join(t for _, t in _lines(snapshot, 80))
            assert "Auto-compact at 85.0%" in screen
            assert "Last input" in screen and "Session average" in screen
            assert (
                next(line for line in screen.splitlines() if "━" in line).index("┃")
                == 56
            )
            _, compact, _ = await run(agent, "/compact")
            (result,) = await run(agent, "/status")
            assert result.status.compaction_count == 1
            assert result.status.last_compact_before_tokens == compact.before_tokens
            assert result.status.last_compact_after_tokens == compact.after_tokens
            assert result.status.last_compact_seconds_ago >= 0
            assert result.status.input_tokens == 1000
            assert result.status.source == "local estimate"
            assert result.status.session_input_tokens == 4800
            assert "Session average 50.0%" in result.content

        for branch in (sid, store.fork_session(sid).id):
            async with Agent.from_profile(
                p, llm=client, session_store=store, session_id=branch
            ) as resumed:
                (result,) = await run(resumed, "/status")
                assert result.status.compaction_count == 1
                assert result.status.last_compact_before_tokens == compact.before_tokens
                assert result.status.last_compact_after_tokens == compact.after_tokens
                assert result.status.session_input_tokens == 4800
                assert result.status.session_cached_tokens == 2400
                assert result.status.input_tokens == 1000
                assert result.status.cached_tokens == 0
                assert result.status.source == "local estimate"
        store.rewind_to_user_message(sid, 2)
        async with Agent.from_profile(
            p, llm=client, session_store=store, session_id=sid
        ) as edited:
            (result,) = await run(edited, "/status")
            assert result.status.compaction_count == 0
            assert result.status.last_compact_before_tokens is None
            assert (
                result.status.session_input_tokens == result.status.input_tokens == 3000
            )
            assert result.status.session_cached_tokens == 2400
            assert len(client.calls) == 3


@pytest.mark.parametrize("abort", [False, True])
async def test_status_only_counts_committed_automatic_compactions(tmp_path, abort):
    client = FakeLLMClient(
        [
            ScriptedTurn(text="first", usage=TokenUsage("m", 110000, 50, 88000)),
            ScriptedTurn(text="short note", usage=TokenUsage("m", 10000, 4)),
            ScriptedTurn(text="done"),  # No provider report for the new chat input.
        ]
    )
    async with Agent.from_profile(profile(tmp_path, True), llm=client) as agent:
        await run(agent, "old " * 300)
        (result,) = await run(agent, "/status")
        assert result.status.headroom == "Auto-compact threshold reached"
        stream = agent.run("next")
        usage = await anext(stream)
        assert isinstance(usage, UsageReported) and usage.purpose == "summary"
        compact = await anext(stream)
        assert isinstance(compact, Compacted) and not compact.manual
        if abort:
            await stream.aclose()
        else:
            assert isinstance([event async for event in stream][-1], Final)
        (result,) = await run(agent, "/status")
        assert result.status.compaction_count == (0 if abort else 1)
        assert result.status.input_tokens == 110000
        assert result.status.session_input_tokens == 120000
        assert result.status.session_cached_tokens == 88000
        assert result.status.last_compact_before_tokens == (
            None if abort else compact.before_tokens
        )
