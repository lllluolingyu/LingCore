"""Interactive access modes and tool-free automatic command reviews."""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from lingcore.__main__ import _parse_args
from lingcore.agent import Agent
from lingcore.io.base import run_session
from lingcore.io.cli import CLIFrontend
from lingcore.llm import LLMChunk
from lingcore.message import Message, ToolCall
from lingcore.permissions import AccessMode
from lingcore.sessions import SessionStore
from lingcore.usage import TokenUsage
from tests.fakes import FakeLLMClient, ScriptedTurn, StreamFailure
from tests.support.cli import _profile


def _shell(command: str) -> ScriptedTurn:
    return ScriptedTurn(
        tool_calls=[ToolCall(id="t", name="run_shell", arguments={"command": command})],
        finish_reason="tool_calls",
    )


def _cli(
    lines: list[str],
    mode: AccessMode = AccessMode.EDIT,
    store: SessionStore | None = None,
) -> CLIFrontend:
    cli = CLIFrontend(mode=mode, store=store)
    cli.console = Console(record=True, width=140)
    iterator = iter(lines)

    async def read(prompt: str) -> str:
        cli.console.print(prompt)
        return next(iterator)

    cli._input = read
    return cli


async def test_plan_narrows_schemas_and_dispatch_then_edit_restores_ceiling(
    tmp_path: Path,
) -> None:
    profile = _profile(tmp_path)
    profile.tools = [
        "read_file",
        "git",
        "run_shell",
        "edit_file",
        "write_file",
        "apply_patch",
    ]
    profile.tool_options["run_shell"] = {
        "allow_patterns": ["echo hello"],
        "require_confirmation": False,
    }
    first = _shell("echo hello")
    first.tool_calls.append(
        ToolCall(
            id="write", name="write_file", arguments={"path": "x", "content": "blocked"}
        )
    )
    cli = _cli(["/plan", "inspect", "n", "/mode edit", "again", "/exit"])
    model = FakeLLMClient(
        [
            first,
            ScriptedTurn(text="done"),
            _shell("echo hello"),
            ScriptedTurn(text="ok"),
        ]
    )
    async with Agent.from_profile(
        profile, base_dir=tmp_path, confirm=cli.confirm, llm=model
    ) as agent:
        await run_session(agent, cli)
        assert not (tmp_path / "x").exists()
        assert {f["function"]["name"] for f in model.tool_schemas[0]} == {
            "git",
            "run_shell",
            "read_file",
        }
        assert "write_file" in {f["function"]["name"] for f in model.tool_schemas[-1]}
        assert "unknown tool" in model.calls[1][-1].content
        assert "user declined" in model.calls[1][-2].content
        assert "exit code: 0" in model.calls[3][-1].content
        assert "Ask mode" in model.calls[0][0].content
        assert "Ask mode" not in model.calls[-1][0].content
        assert "always allow" not in cli.console.export_text()


async def test_auto_reuses_review_prefix_accounts_usage_and_excludes_review_history(
    tmp_path: Path,
) -> None:
    profile = _profile(tmp_path)
    review = TokenUsage(model="m", input_tokens=500, output_tokens=3)
    model = FakeLLMClient(
        [
            _shell("echo first"),
            ScriptedTurn(text="ALLOW", usage=review),
            _shell("echo second"),
            ScriptedTurn(text="DENY", usage=review),
            ScriptedTurn(
                text="done",
                usage=TokenUsage(model="m", input_tokens=20, output_tokens=2),
            ),
        ]
    )
    with SessionStore(tmp_path / "db") as store:
        cli = _cli(["/mode auto", "test commands", "/exit"], store=store)
        async with Agent.from_profile(
            profile,
            base_dir=tmp_path,
            confirm=cli.confirm,
            llm=model,
            session_store=store,
        ) as agent:
            await run_session(agent, cli)
            assert len(model.calls) == 5
            first, second = model.calls[1], model.calls[3]
            assert second[: len(first)] == first
            assert first[0].role == "system" and "test commands" in first[-1].content
            assert (
                "echo first" in first[-1].content
                and "echo second" in second[-1].content
            )
            assert model.tool_schemas[1] is model.tool_schemas[3] is None
            assert "exit code: 0" in model.calls[2][-1].content
            assert "declined" in model.calls[-1][-1].content
            assert all(
                m.content not in {"ALLOW", "DENY"}
                for m in store.messages(agent._session_id)
            )
            assert cli._context_tokens == 22
            assert cli._session_usage.requests == 3
            assert cli._review_usage.requests == 2
            cli._command("/usage")
            assert "includes Auto reviews" in cli.console.export_text()
            payload = next(
                e.payload
                for e in store.events(agent._session_id)
                if e.kind == "turn_stats"
            )
            assert [u.get("purpose", "main") for u in payload["usage"]] == [
                "approval_review",
                "approval_review",
                "main",
            ]


@pytest.mark.parametrize(
    "response",
    [
        ScriptedTurn(text="ALLOW", finish_reason="length"),
        ScriptedTurn(text="Allowed."),
        ScriptedTurn(text="ASK"),
        StreamFailure(text="ALLOW"),
        _shell("echo fake"),
    ],
)
async def test_auto_falls_back_to_person_only_for_real_command(
    tmp_path: Path, response
) -> None:
    cli = _cli(["test", "n", "/exit", "n"], AccessMode.AUTO)
    model = FakeLLMClient([_shell("echo hi"), response, ScriptedTurn(text="done")])
    async with Agent.from_profile(
        _profile(tmp_path), base_dir=tmp_path, confirm=cli.confirm, llm=model
    ) as agent:
        await run_session(agent, cli)
        assert "declined" in model.calls[-1][-1].content
        assert "needs your decision" in cli.console.export_text()
        assert not await cli.confirm("approve memory update?")
        assert len(model.calls) == 3


async def test_full_access_explicit_and_reversible(tmp_path: Path) -> None:
    profile = _profile(tmp_path)
    profile.tool_options["run_shell"] = {
        "sandbox": {"backend": "bubblewrap", "executable": "/nonexistent"}
    }
    cli = _cli(
        [
            "/mode full_access",
            "n",
            "/mode full_access",
            "full_access",
            "check",
            "/mode edit",
            "check again",
            "n",
            "/exit",
        ]
    )
    model = FakeLLMClient(
        [
            _shell("echo ok"),
            ScriptedTurn(text="ok"),
            _shell("echo ok"),
            ScriptedTurn(text="done"),
        ]
    )
    async with Agent.from_profile(
        profile, base_dir=tmp_path, confirm=cli.confirm, llm=model
    ) as agent:
        await run_session(agent, cli)
        assert "Mode unchanged" in cli.console.export_text()
        assert "runner: host" in model.calls[1][-1].content
        assert "declined" in model.calls[-1][-1].content
        assert agent.tool_ctx.options["run_shell"]["sandbox"]["backend"] == "bubblewrap"
        assert cli.mode == AccessMode.EDIT
        assert _parse_args(["--mode", "Full_access"]).mode is AccessMode.FULL_ACCESS


@pytest.mark.parametrize("override", [None, "lightweight"])
async def test_auto_has_its_own_lazy_client_and_cache_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, override: str | None
) -> None:
    profile = _profile(tmp_path)
    profile.llm.send_session_id = True
    profile.llm.send_prompt_cache_key = True
    clients: list[Client] = []

    class Client(FakeLLMClient):
        closed = 0

        def __init__(self, **kwargs: Any):
            super().__init__(
                [ScriptedTurn(text="ALLOW"), ScriptedTurn(text="ALLOW")]
                if clients
                else [_shell("echo one"), _shell("echo two"), ScriptedTurn(text="ok")]
            )
            self.model = kwargs["model"]
            self.usage_sink = kwargs["usage_sink"]
            clients.append(self)

        async def aclose(self) -> None:
            self.closed += 1

    monkeypatch.setattr("lingcore.llm.LLMClient", Client)
    with SessionStore(tmp_path / "history") as store:
        cli = _cli(["do work", "/exit"], AccessMode.AUTO, store)
        cli.review_model = override
        async with Agent.from_profile(
            profile, base_dir=tmp_path, confirm=cli.confirm, session_store=store
        ) as agent:
            assert len(clients) == 1
            await run_session(agent, cli)
            main, review = clients
            assert main.model == profile.llm.model
            assert review.model == (override or profile.llm.model)
            assert main._prompt_cache_key == main.session_id == agent._session_id
            assert (
                review._prompt_cache_key
                == review.session_id
                == f"review-{main.session_id}"
            )
            assert review.calls[1][:2] == review.calls[0]
            assert len(main.calls) == 3
        assert all(client.closed == 1 for client in clients)


async def test_steering_cancels_review_before_command_launch(tmp_path: Path) -> None:
    started, closed = asyncio.Event(), asyncio.Event()

    class PausedReviewer(FakeLLMClient):
        async def stream(
            self, messages: list[Message], tools: Any = None
        ) -> AsyncIterator[LLMChunk]:
            if tools is None:
                try:
                    started.set()
                    await asyncio.Event().wait()
                finally:
                    closed.set()
            async for chunk in super().stream(messages, tools):
                yield chunk

    cli = _cli(["make file", "actually skip that", "/exit"], AccessMode.AUTO)
    model = PausedReviewer([_shell("echo old > outdated"), ScriptedTurn(text="ok")])
    async with Agent.from_profile(
        _profile(tmp_path), base_dir=tmp_path, confirm=cli.confirm, llm=model
    ) as agent:
        task = asyncio.create_task(run_session(agent, cli))
        await asyncio.wait_for(started.wait(), 3)
        agent.request_steer()
        await asyncio.wait_for(task, 3)
        assert closed.is_set()
        assert not (tmp_path / "outdated").exists()
        assert len(model.calls) == 2
        assert "superseded" in model.calls[1][-2].content
        assert model.calls[1][-1].input_text == "actually skip that"


async def test_invalid_review_still_accounts_for_trailing_usage(tmp_path: Path) -> None:
    cli = _cli(["test", "n", "/exit"], AccessMode.AUTO)
    model = FakeLLMClient(
        [
            _shell("echo x"),
            ScriptedTurn(
                text="ALLOW",
                finish_reason="length",
                usage=TokenUsage(model="m", input_tokens=101, output_tokens=1),
            ),
            ScriptedTurn(text="done"),
        ]
    )
    async with Agent.from_profile(
        _profile(tmp_path), base_dir=tmp_path, confirm=cli.confirm, llm=model
    ) as agent:
        await run_session(agent, cli)
        assert cli._review_usage.input_tokens == 101 and cli._context_tokens == 0
        assert "declined" in model.calls[-1][-1].content


async def test_host_access_ends_when_cli_releases_agent(tmp_path: Path) -> None:
    from tests.support.cli import ScriptedFrontend

    profile = _profile(tmp_path)
    profile.tool_options["run_shell"] = {
        "sandbox": {"backend": "bubblewrap", "executable": "/nonexistent"}
    }
    cli = _cli(["run", "/exit", "n"], AccessMode.FULL_ACCESS)
    model = FakeLLMClient(
        [
            _shell("echo hi"),
            ScriptedTurn(text="ok"),
            _shell("echo hi"),
            ScriptedTurn(text="done"),
        ]
    )
    async with Agent.from_profile(
        profile, base_dir=tmp_path, confirm=cli.confirm, llm=model
    ) as agent:
        await run_session(agent, cli)
        assert "runner: host" in model.calls[1][-1].content
        assert agent.tool_ctx.access_mode is None
        await run_session(agent, ScriptedFrontend(["test"]))
        assert "declined" in model.calls[-1][-1].content


@pytest.mark.parametrize("siwc", [False, True])
async def test_auto_review_wire_prefix_isolated_on_responses_websockets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, siwc: bool
) -> None:
    from lingcore.config import AgentProfile
    from tests.test_llm_responses import call, message, reasoning, terminal
    from tests.test_llm_responses_websocket import server

    async def test_token(self: object) -> str:
        return "local-test"

    def command(command_id: str) -> dict:
        return {
            **call('{"command":"echo ' + command_id + '"}', command_id),
            "name": "lingcore.run_shell" if siwc else "run_shell",
        }

    async with server(
        [terminal([command("first")])],
        [terminal([reasoning(), message("ALLOW")])],
        [terminal([command("second")])],
        [terminal([message("ALLOW", refusal=True)])],
        [terminal([message("done")])],
    ) as (url, upgrades, frames, sockets):
        if siwc:
            monkeypatch.setattr("lingcore.siwc.SIWC_RESPONSES_URL", url)
            monkeypatch.setattr("lingcore.siwc.SIWCAuth.async_access_token", test_token)
        profile = AgentProfile(
            llm={
                "model": "main",
                "backend": "openai-siwc" if siwc else "openai-responses",
                "transport": "websocket",
                "base_url": "https://api.openai.com/v1" if siwc else url,
                "send_session_id": True,
                "send_prompt_cache_key": not siwc,
            },
            tools=["run_shell"],
            workspace=str(tmp_path),
        )
        with SessionStore(tmp_path / "history") as store:
            cli = _cli(["check", "n", "/exit"], AccessMode.AUTO, store)
            async with Agent.from_profile(
                profile, confirm=cli.confirm, session_store=store
            ) as agent:
                await run_session(agent, cli)
                sid = agent._session_id
                assert len(frames) == 5 and len(sockets) == 2
                assert [r.headers["x-session-id"] for r in upgrades] == [
                    sid,
                    "review-" + sid,
                ]
                assert (
                    frames[3]["input"][: len(frames[1]["input"])] == frames[1]["input"]
                )
                assert all("tools" not in frames[i] for i in (1, 3))
                assert all(packet["model"] == "main" for packet in frames)
                if siwc:
                    assert all("prompt_cache_key" not in packet for packet in frames)
                else:
                    assert (
                        frames[1]["prompt_cache_key"]
                        == frames[3]["prompt_cache_key"]
                        == "review-" + sid
                    )
                assert "exit code: 0" in frames[2]["input"][-1]["output"]
                assert "user declined" in frames[4]["input"][-1]["output"]
                assert cli._review_usage.cached_input_tokens == 24
                assert cli._session_usage.requests == 5
                assert all(m.content != "ALLOW" for m in store.messages(sid))
            for socket in sockets:
                await socket.wait_closed()


@pytest.mark.skipif(
    os.environ.get("LINGCORE_SANDBOX_E2E") != "bubblewrap",
    reason="real Bubblewrap E2E is opt-in",
)
async def test_switch_modes_with_real_bubblewrap(tmp_path: Path) -> None:
    profile = _profile(tmp_path)
    profile.tool_options["run_shell"] = {
        "require_confirmation": True,
        "sandbox": {
            "backend": "bubblewrap",
            "executable": os.environ.get(
                "LINGCORE_SANDBOX_EXECUTABLE", "/usr/bin/bwrap"
            ),
            "network": False,
        },
    }
    cli = _cli(
        [
            "/mode ask",
            "inspect",
            "y",
            "/mode auto",
            "check",
            "/mode full_access",
            "full_access",
            "host",
            "/mode edit",
            "back",
            "y",
            "/exit",
        ]
    )
    model = FakeLLMClient(
        [
            _shell("pwd"),
            ScriptedTurn(text="a"),
            _shell("pwd"),
            ScriptedTurn(text="ALLOW"),
            ScriptedTurn(text="b"),
            _shell("pwd"),
            ScriptedTurn(text="c"),
            _shell("pwd"),
            ScriptedTurn(text="d"),
        ]
    )
    async with Agent.from_profile(
        profile, base_dir=tmp_path, confirm=cli.confirm, llm=model
    ) as agent:
        await run_session(agent, cli)
        for index in (1, 4, 8):
            result = model.calls[index][-1].content
            assert "runner: bubblewrap" in result and "/workspace" in result
        host = model.calls[6][-1].content
        assert "runner: host" in host and str(tmp_path) in host


async def test_session_grants_are_exact_and_revocable(tmp_path: Path) -> None:
    cli = _cli(["start", "A", "/mode clear", "after reset", "n", "/exit"])
    model = FakeLLMClient(
        [
            _shell("echo safe"),
            _shell("echo safe"),
            ScriptedTurn(text="done"),
            _shell("echo safe"),
            ScriptedTurn(text="done"),
        ]
    )
    async with Agent.from_profile(
        _profile(tmp_path), base_dir=tmp_path, confirm=cli.confirm, llm=model
    ) as agent:
        await run_session(agent, cli)
        assert "exit code: 0" in model.calls[1][-1].content
        assert "exit code: 0" in model.calls[2][-1].content
        assert "declined" in model.calls[4][-1].content
        assert not agent.tool_ctx.command_grants
        assert "Cleared session command approvals" in cli.console.export_text()


async def test_review_keeps_known_credentials_local(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = "review-private-credential"
    monkeypatch.setenv("EXAMPLE_TOKEN", marker)
    cli = _cli(["run tests", "n", "/exit"], AccessMode.AUTO)
    model = FakeLLMClient([_shell("echo " + marker), ScriptedTurn(text="done")])
    async with Agent.from_profile(
        _profile(tmp_path), base_dir=tmp_path, confirm=cli.confirm, llm=model
    ) as agent:
        await run_session(agent, cli)
        assert len(model.calls) == 2 and not cli._review_usage.requests
        assert "kept out of model review" in cli.console.export_text()
        assert "declined" in model.calls[1][-1].content
        assert marker not in model.calls[1][-1].content


async def test_grant_key_checks_arguments_runner_network_workspace_and_tool(
    tmp_path: Path,
) -> None:
    from lingcore.permissions import CommandRequest, confirm_command
    from lingcore.tools import ToolContext

    asked = []

    async def deny(command: str) -> bool:
        asked.append(command)
        return False

    ctx = ToolContext(tmp_path, confirm=deny)
    command = "echo hello"
    assert CommandRequest("run_shell", command, "bubblewrap", False, ctx).remember()
    assert await confirm_command(ctx, "run_shell", command, "bubblewrap", False)
    assert not asked
    for tool, cmd, runner, network in [
        ("process_start", command, "bubblewrap", False),
        ("run_shell", command + " world", "bubblewrap", False),
        ("run_shell", command, "host", False),
        ("run_shell", command, "bubblewrap", True),
    ]:
        assert not await confirm_command(ctx, tool, cmd, runner, network)
    ctx.background_turn = True
    assert not await confirm_command(ctx, "run_shell", command, "bubblewrap", False)
    ctx.background_turn = False
    ctx.allow_command_grants = False
    assert not await confirm_command(ctx, "run_shell", command, "bubblewrap", False)
    ctx.allow_command_grants = True
    ctx.workspace = tmp_path / "elsewhere"
    assert not await confirm_command(ctx, "run_shell", command, "bubblewrap", False)
    assert len(asked) == 7


async def test_automatic_review_retains_no_previous_turn(tmp_path: Path) -> None:
    cli = _cli(["first instruction", "second instruction", "/exit"], AccessMode.AUTO)
    model = FakeLLMClient(
        [
            _shell("echo first"),
            ScriptedTurn(
                text="ALLOW",
                usage=TokenUsage(model="m", input_tokens=40, output_tokens=1),
            ),
            ScriptedTurn(text="done"),
            _shell("echo second"),
            ScriptedTurn(
                text="ALLOW",
                usage=TokenUsage(model="m", input_tokens=40, output_tokens=1),
            ),
            ScriptedTurn(text="done"),
        ]
    )
    async with Agent.from_profile(
        _profile(tmp_path), base_dir=tmp_path, confirm=cli.confirm, llm=model
    ) as agent:
        await run_session(agent, cli)
        assert len(model.calls) == 6 and cli._review_usage.requests == 2
        assert "first instruction" in model.calls[1][-1].content
        assert "second instruction" in model.calls[4][-1].content
        assert all(
            "first instruction" not in m.content and "echo first" not in m.content
            for m in model.calls[4]
        )
