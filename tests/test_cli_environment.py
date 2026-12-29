from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from lingcore.cli_environment import cli_environment
from lingcore.errors import ToolError
from lingcore.outer_agents import CODEX, run_outer_agent
from tests.test_outer_agent_skills import _ctx, _executable, _FakeProcess


def test_only_the_selected_cli_receives_its_login(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        os,
        "environ",
        {
            "HOME": "local",
            "PATH": "bin",
            "https_proxy": "proxy",
            "SSL_CERT_FILE": "trust",
            "LC_CTYPE": "locale",
            "PYTHONPATH": "unrelated",
            "NODE_OPTIONS": "unrelated",
            "OPENAI_API_KEY": "codex",
            "CODEX_HOME": "codex",
            "ANTHROPIC_API_KEY": "claude",
            "CLAUDE_CODE_OAUTH_TOKEN": "claude",
            "GEMINI_API_KEY": "agy",
            "GOOGLE_APPLICATION_CREDENTIALS": "agy",
            "AWS_SECRET_ACCESS_KEY": "bedrock",
            "TELEGRAM_BOT_TOKEN": "unrelated",
            "LINGCORE_API_KEY": "unrelated",
            "SSH_AUTH_SOCK": "unrelated",
        },
    )
    platform = {"HOME", "PATH", "https_proxy", "SSL_CERT_FILE", "LC_CTYPE"}
    for program, expected in {
        "codex": {"OPENAI_API_KEY", "CODEX_HOME"},
        "claude": {"ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN"},
        "agy": {"GEMINI_API_KEY", "GOOGLE_APPLICATION_CREDENTIALS"},
        "other": set(),
    }.items():
        assert set(cli_environment(program)) == platform | expected
    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
    assert cli_environment("claude")["AWS_SECRET_ACCESS_KEY"] == "bedrock"
    assert "AWS_SECRET_ACCESS_KEY" not in cli_environment("codex")
    assert "GOOGLE_APPLICATION_CREDENTIALS" not in cli_environment("claude")
    monkeypatch.setenv("CLAUDE_CODE_USE_VERTEX", "true")
    assert cli_environment("claude")["GOOGLE_APPLICATION_CREDENTIALS"] == "agy"
    assert os.environ["TELEGRAM_BOT_TOKEN"] == "unrelated"


async def test_outer_failure_does_not_publish_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    exe = _executable(tmp_path, "codex")
    ctx = _ctx(tmp_path, "codex_agent", exe)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "PRIVATE")
    monkeypatch.setenv("CODEX_HOME", "test")

    async def spawn(*args: object, **kwargs: Any) -> _FakeProcess:
        assert "TELEGRAM_BOT_TOKEN" not in kwargs["env"]
        assert kwargs["env"]["CODEX_HOME"] == "test"
        assert kwargs["stderr"] == asyncio.subprocess.DEVNULL
        return _FakeProcess(b"PRIVATE" * 5000, 7)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    with pytest.raises(ToolError, match="code 7") as error:
        await run_outer_agent(CODEX, arguments=[], prompt="hello", ctx=ctx)
    assert "PRIVATE" not in str(error.value)
    assert not any(p.is_file() for p in ctx.workspace.rglob("*"))
