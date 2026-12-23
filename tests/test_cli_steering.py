"""TTY steering, complete tool batches, and the ordinary Stop contract."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console

from lingcore.agent import Agent
from lingcore.background import BackgroundInput, EventSource
from lingcore.errors import ToolError
from lingcore.events import TurnCancelled
from lingcore.io.base import _read_next, run_session
from lingcore.io.cli import CLIFrontend
from lingcore.llm import LLMChunk
from lingcore.message import Message, ToolCall
from lingcore.permissions import AccessMode
from lingcore.sessions import SessionStore
from lingcore.usage import TokenUsage
from tests.fakes import FakeLLMClient, ScriptedTurn
from tests.support.cli import ScriptedFrontend, _profile


def _command() -> ScriptedTurn:
    return ScriptedTurn(
        tool_calls=[
            ToolCall(id="1", name="run_shell", arguments={"command": "echo test"})
        ],
        finish_reason="tool_calls",
        usage=TokenUsage(model="test", input_tokens=12),
    )


@pytest.fixture(autouse=True)
def _ansi_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TERM", "xterm")


@pytest.mark.parametrize("during_tool", [True, False])
async def test_steering_preserves_completed_blocks_and_usage(
    tmp_path: Path, during_tool: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    ready, release = asyncio.Event(), asyncio.Event()

    class Model(FakeLLMClient):
        stopped = False

        async def stream(
            self, messages: list[Message], tools: Any = None
        ) -> AsyncIterator[LLMChunk]:
            if not during_tool and messages[-1].role == "tool":
                try:
                    yield LLMChunk(text_delta="unfinished")
                    ready.set()
                    await asyncio.Event().wait()
                finally:
                    self.stopped = True
            async for chunk in super().stream(messages, tools):
                yield chunk

    class Frontend(ScriptedFrontend):
        @asynccontextmanager
        async def during_turn(self, steer):
            self.steer = steer
            yield

    from lingcore.tools.builtin import shell

    original = shell._read_capped

    async def read(process: asyncio.subprocess.Process, cap: int) -> tuple[bytes, bool]:
        if during_tool:
            ready.set()
            await release.wait()
        return await original(process, cap)

    monkeypatch.setattr(shell, "_read_capped", read)
    cli = Frontend(["start", "use a different approach"])
    model = Model([_command(), ScriptedTurn(text="adjusted")])
    with SessionStore(tmp_path / "sessions.db") as store:
        async with Agent.from_profile(
            _profile(tmp_path),
            base_dir=tmp_path,
            llm=model,
            confirm=cli.confirm,
            session_store=store,
        ) as agent:
            task = asyncio.create_task(run_session(agent, cli))
            await asyncio.wait_for(ready.wait(), 3)
            assert cli.steer() is (not during_tool)
            if during_tool:
                await asyncio.sleep(0)
                assert not task.done()
                release.set()
            await asyncio.wait_for(task, 3)
            assert model.stopped is (not during_tool)
            assert len(model.calls) == 2
            history = agent.context.messages
            assert [m.role for m in history] == [
                "user",
                "assistant",
                "tool",
                "user",
                "assistant",
            ]
            assert "exit code: 0" in history[2].content
            assert history[3].input_text == "use a different approach"
            assert history[-1].content == "adjusted"
            assert agent._turn_index == 2
            assert store.messages(agent._session_id) == history
            assert any(
                isinstance(e, TurnCancelled) and "steered" in e.reason
                for e in cli.events
            )
            assert any(
                getattr(e, "usage", None) == TokenUsage(model="test", input_tokens=12)
                for e in cli.events
            )


async def _wait_for(predicate) -> None:
    async with asyncio.timeout(3):
        while not predicate():
            await asyncio.sleep(0.005)


async def test_live_terminal_lends_input_to_approval_and_restores_draft() -> None:
    with (
        create_pipe_input() as pipe,
        create_app_session(input=pipe, output=DummyOutput()),
    ):
        cli = CLIFrontend()
        cli.console = Console(force_terminal=True, width=100)
        cli._tty = True
        main, confirm = cli._sessions()
        steered = asyncio.Event()

        def steer() -> bool:
            steered.set()
            return True

        async with cli.during_turn(steer):
            await _wait_for(lambda: main.app.is_running)
            pipe.send_text("keep")
            await _wait_for(lambda: main.default_buffer.text == "keep")
            request = asyncio.create_task(cli.confirm("approval"))
            await _wait_for(lambda: confirm.app.is_running)
            assert not main.app.is_running
            pipe.send_text("n\r")
            assert not await request
            await _wait_for(lambda: main.app.is_running)
            pipe.send_text(" going\r")
            await asyncio.wait_for(steered.wait(), 3)
        assert not main.app.is_running
        assert await cli._read_message() == "keep going"


async def test_terminal_preserves_unsubmitted_text_after_completion() -> None:
    with (
        create_pipe_input() as pipe,
        create_app_session(input=pipe, output=DummyOutput()),
    ):
        cli = CLIFrontend()
        cli.console = Console(force_terminal=True)
        cli._tty = True
        main, _ = cli._sessions()
        async with cli.during_turn(lambda: False):
            await _wait_for(lambda: main.app.is_running)
            pipe.send_text("draft")
            await _wait_for(lambda: main.default_buffer.text == "draft")
        assert cli._input_draft.text == "draft"
        assert cli._pending_submit is None


@pytest.mark.parametrize("cancel", [False, True])
async def test_mode_picker_defers_monitor_input_until_it_closes(
    tmp_path: Path, cancel: bool
) -> None:
    with (
        create_pipe_input() as pipe,
        create_app_session(input=pipe, output=DummyOutput()),
    ):
        cli = CLIFrontend()
        cli.console = Console(force_terminal=True, width=100)
        cli._tty = True
        main, _ = cli._sessions()
        async with Agent.from_profile(
            _profile(tmp_path), base_dir=tmp_path, llm=FakeLLMClient([])
        ) as agent:
            agent.background.enabled = True
            source = EventSource(agent.background, "build")
            reader = asyncio.create_task(_read_next(agent, cli))
            try:
                await _wait_for(lambda: main.app.is_running)
                pipe.send_text("/mode\r")
                await _wait_for(lambda: not cli.input_interruptible.is_set())
                source.publish("done")
                await asyncio.sleep(0.03)
                assert not reader.done()
                pipe.send_text("\x1b" if cancel else "\x1b[B\r")
                message = await asyncio.wait_for(reader, 3)
                assert isinstance(message, BackgroundInput) and "done" in message.text
                assert cli.mode == (AccessMode.EDIT if cancel else AccessMode.AUTO)
            finally:
                reader.cancel()
                await asyncio.gather(reader, return_exceptions=True)
                cli._stop_live()


async def test_enter_accepted_just_before_approval_cannot_answer_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lingcore.tools import ToolContext

    with (
        create_pipe_input() as pipe,
        create_app_session(input=pipe, output=DummyOutput()),
    ):
        cli = CLIFrontend()
        cli.console = Console(force_terminal=True, width=100)
        cli._tty = True
        ctx = ToolContext(workspace=tmp_path)
        cli.bind_workspace(ctx, None)
        main, confirm = cli._sessions()
        accepted = asyncio.Event()

        async def prompt(**kwargs: Any) -> str:
            # pause() lands after the accept handler and before prompt_async
            # can return. The next line is a message, never an approval.
            cli._accepted = "yes"
            accepted.set()
            await asyncio.Event().wait()
            return "yes"

        def steer() -> bool:
            ctx.steering.set()
            return False

        monkeypatch.setattr(main, "prompt_async", prompt)
        async with cli.during_turn(steer):
            await asyncio.wait_for(accepted.wait(), 3)
            with pytest.raises(ToolError, match="superseded"):
                await asyncio.wait_for(cli.confirm("write?"), 3)
            assert not confirm.app.is_running
        assert ctx.steering.is_set()
        assert await cli._read_message() == "yes"


async def test_tty_steer_then_rewind_offers_an_unsent_editable_prompt(
    tmp_path: Path,
) -> None:
    streaming = asyncio.Event()
    closed = asyncio.Event()

    class Model(FakeLLMClient):
        async def stream(
            self, messages: list[Message], tools: Any = None
        ) -> AsyncIterator[LLMChunk]:
            if messages[-1].input_text == "original":
                try:
                    yield LLMChunk(text_delta="unfinished")
                    streaming.set()
                    await asyncio.Event().wait()
                finally:
                    closed.set()
            async for chunk in super().stream(messages, tools):
                yield chunk

    with (
        create_pipe_input() as pipe,
        create_app_session(input=pipe, output=DummyOutput()),
        SessionStore(tmp_path / "saved") as store,
    ):
        cli = CLIFrontend(store=store)
        cli.console = Console(force_terminal=True, width=120)
        cli._tty = True
        main, confirm = cli._sessions()
        model = Model([ScriptedTurn(text="done")])
        async with Agent.from_profile(
            _profile(tmp_path), base_dir=tmp_path, llm=model, session_store=store
        ) as agent:
            task = asyncio.create_task(run_session(agent, cli))
            try:
                await _wait_for(lambda: main.app.is_running)
                pipe.send_text("original\r")
                await asyncio.wait_for(streaming.wait(), 3)
                await _wait_for(lambda: cli._steering and main.app.is_running)
                pipe.send_text("now do this\r")
                await asyncio.wait_for(closed.wait(), 3)
                await _wait_for(
                    lambda: model.calls and not cli._steering and main.app.is_running
                )
                assert [m.content for m in store.messages(agent._session_id)] == [
                    "original",
                    "now do this",
                    "done",
                ]
                pipe.send_text("/rewind 1 chat\r")
                await _wait_for(lambda: confirm.app.is_running)
                pipe.send_text("y\r")
                await asyncio.wait_for(task, 3)
                switch = cli.take_session_switch()
                assert switch and switch.draft == "now do this"
                cli.attach({}, draft=switch.draft)
                resumed, _ = cli._sessions()
                edit = asyncio.create_task(cli._read_message())
                await _wait_for(lambda: resumed.app.is_running)
                assert resumed.default_buffer.text == "now do this"
                pipe.send_text(" differently\r")
                assert await asyncio.wait_for(edit, 3) == "now do this differently"
                assert len(model.calls) == 1
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("queued", ["follow up after step", "/exit", "/quit", "/q"])
async def test_stop_redrafts_queued_steer_without_submitting_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, queued: str
) -> None:
    from lingcore.tools.builtin import shell

    started = asyncio.Event()
    original = shell._read_capped

    async def blocked(
        process: asyncio.subprocess.Process, cap: int
    ) -> tuple[bytes, bool]:
        started.set()
        await asyncio.Event().wait()
        return await original(process, cap)

    monkeypatch.setattr(shell, "_read_capped", blocked)
    profile = _profile(tmp_path)
    profile.tool_options["run_shell"] = {"require_confirmation": False}

    with (
        create_pipe_input() as pipe,
        create_app_session(input=pipe, output=DummyOutput()),
        SessionStore(tmp_path / "saved") as store,
    ):
        cli = CLIFrontend(store=store)
        cli.console = Console(force_terminal=True, width=120)
        cli._tty = True
        main, _ = cli._sessions()
        model = FakeLLMClient([_command(), ScriptedTurn(text="should not run")])
        async with Agent.from_profile(
            profile, base_dir=tmp_path, llm=model, session_store=store
        ) as agent:
            task = asyncio.create_task(run_session(agent, cli))
            try:
                await _wait_for(lambda: main.app.is_running)
                pipe.send_text("run slow step\r")
                await asyncio.wait_for(started.wait(), 3)
                await _wait_for(lambda: cli._steering and main.app.is_running)
                pipe.send_text(queued + "\r")
                await _wait_for(
                    lambda: cli._pending_submit == queued and not main.app.is_running
                )
                assert cli._request_stop is not None
                cli._request_stop()
                await _wait_for(
                    lambda: task.done() or (not cli._steering and main.app.is_running)
                )
                assert not task.done()
                assert main.default_buffer.text == queued
                assert len(model.calls) == 1
                assert [m.content for m in store.messages(agent._session_id)] == [
                    "run slow step"
                ]
                pipe.send_text("\r" if queued.startswith("/") else "\x03/exit\r")
                await asyncio.wait_for(task, 3)
                assert len(model.calls) == 1
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)


async def test_ctrl_d_during_turn_exits_afterwards_without_queueing_a_command() -> None:
    with (
        create_pipe_input() as pipe,
        create_app_session(input=pipe, output=DummyOutput()),
    ):
        cli = CLIFrontend()
        cli.console = Console(force_terminal=True)
        cli._tty = True
        main, _ = cli._sessions()
        steers = []

        def steer() -> bool:
            steers.append(True)
            return True

        async with cli.during_turn(steer):
            await _wait_for(lambda: main.app.is_running)
            pipe.send_text("\x04")
            await _wait_for(lambda: cli._steering and cli._steering.submitted)
        assert not steers and cli._pending_submit is None
        assert await asyncio.wait_for(cli.read_input(), 1) is None
