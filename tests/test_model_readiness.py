"""Offline setup and explicit recovery of primary model selections."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from lingcore.__main__ import main
from lingcore.agent import Agent
from lingcore.config import AgentProfile
from lingcore.doctor import diagnose_profile
from lingcore.errors import ConfigError
from lingcore.io.cli import CLIFrontend
from lingcore.model_readiness import ModelStart, ModelUnavailable, model_readiness
from lingcore.sessions import SessionStore
from tests.fakes import FakeLLMClient, ScriptedTurn


@pytest.fixture
def profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AgentProfile:
    monkeypatch.setenv("DEMO_KEY", "exported-private")
    (tmp_path / ".env").write_text("DEMO_KEY=\nOK_KEY=local-private\n")
    (tmp_path / "config.yaml").write_text("""
name: test
llm:
  select: primary
  options:
    primary: {model: first, api_key_env: OK_KEY}
    other: {model: second, api_key_env: DEMO_KEY}
    missing: {ref: local/absent}
    account: {ref: builtin/chatgpt}
    local: {model: third}
tools: []
""")
    monkeypatch.setattr(
        "lingcore._siwc_readiness.account_problem",
        lambda *_, **__: "Run `lingcore siwc login`.",
    )
    return AgentProfile.load(tmp_path)


def test_all_choices_are_local_and_independent(
    profile: AgentProfile,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert diagnose_profile(profile).exit_code == 0
    choices = model_readiness(profile)
    assert [(item.name, item.status) for item in choices] == [
        ("primary", "ready"),
        ("other", "missing_key"),
        ("missing", "invalid"),
        ("account", "sign_in"),
        ("local", "ready"),
    ]
    assert main(["doctor", "-p", str(tmp_path), "--all-models"]) == 1
    output = capsys.readouterr().out
    assert "Model local (third · openai): Ready locally" in output
    assert "DEMO_KEY" in output and "lingcore siwc login" in output
    assert "local-private" not in output + repr(choices)
    assert "exported-private" not in output + repr(choices)
    assert not (tmp_path / "sessions.db").exists()
    assert not (tmp_path / "workspace").exists()
    assert profile.llm.model == "first"


@pytest.fixture
def clients(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    called = []

    class Local(FakeLLMClient):
        def __init__(self, **kwargs: Any) -> None:
            called.append(kwargs["model"])
            super().__init__([ScriptedTurn(text="response")])

    monkeypatch.setattr("lingcore.llm.LLMClient", Local)
    return called


async def test_recovery_requires_consent_and_commits_after_construction(
    profile: AgentProfile,
    tmp_path: Path,
    clients: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with SessionStore(tmp_path / "db") as store:
        async with Agent.from_profile(profile, session_store=store) as agent:
            sid = agent._session_id
            assert sid is not None
            assert [event async for event in agent.run("first")]
        original = store.model_selection(sid)
        history = store.messages(sid)
        (tmp_path / ".env").write_text("OK_KEY=\n")
        loaded = AgentProfile.load(tmp_path)

        def open_with(start: ModelStart) -> Agent:
            return Agent.from_profile(
                loaded,
                session_store=store,
                session_id=sid,
                model_start=start,
            )

        with pytest.raises(ModelUnavailable) as failure:
            open_with(ModelStart())
        assert failure.value.name == "primary" and failure.value.history
        with pytest.raises(ConfigError, match="Confirm"):
            open_with(ModelStart("local"))
        with pytest.raises(ConfigError, match="Confirm"):
            open_with(ModelStart("local", confirm_history=1))  # type: ignore[arg-type]
        with pytest.raises(ConfigError, match="not enabled"):
            open_with(ModelStart("unknown", True))
        with monkeypatch.context() as patch:

            def fail(*args: Any, **kw: Any) -> None:
                raise RuntimeError("late startup error")

            patch.setattr("lingcore.agent.build_guardrail", fail)
            with pytest.raises(RuntimeError, match="late startup"):
                open_with(ModelStart("local", True))
        assert original == store.model_selection(sid)
        async with open_with(ModelStart("local", True)) as replacement:
            assert replacement.current_model.name == "local"
            assert replacement.context.messages == history
        async with open_with(ModelStart()) as resumed:
            assert resumed.current_model.name == "local"
        assert store.messages(sid) == history
        assert loaded.llm.model == "first"
        assert clients == ["first", "third", "third", "third"]


async def test_no_empty_sessions_and_changed_destination_stays_blocked(
    profile: AgentProfile,
    tmp_path: Path,
    clients: list[str],
) -> None:
    with SessionStore(tmp_path / "db") as store:
        with pytest.raises(ModelUnavailable) as error:
            Agent.from_profile(
                profile, session_store=store, model_start=ModelStart("other")
            )
        assert not error.value.history and not clients
        async with Agent.from_profile(
            profile, session_store=store, model_start=ModelStart("local")
        ) as agent:
            assert not store.list()
            assert agent.current_model.name == "local"
            assert [event async for event in agent.run("hello")]
            sid = agent._session_id
        path = tmp_path / "config.yaml"
        path.write_text(path.read_text().replace("model: third", "model: changed"))
        updated = AgentProfile.load(tmp_path)
        with pytest.raises(ModelUnavailable):
            Agent.from_profile(
                updated,
                session_store=store,
                session_id=sid,
                model_start=ModelStart("local", True),
            )
        assert clients == ["third"]


def test_cli_start_override_and_piped_failure(
    profile: AgentProfile,
    tmp_path: Path,
    clients: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / ".env").write_text("OK_KEY=\n")
    args = ["-p", str(tmp_path), "--no-session"]
    read = []

    async def exit_input(self: CLIFrontend) -> str:
        read.append(True)
        return "/exit"

    monkeypatch.setattr(CLIFrontend, "_read_message", exit_input)
    assert main(args) == 2
    assert "--all-models" in capsys.readouterr().err
    assert not read
    assert main([*args, "--model", "local"]) == 0
    assert read and clients == ["third"]


async def test_recovery_prompt_lists_only_ready_options_and_requires_explicit_yes(
    profile: AgentProfile, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rich.console import Console

    from lingcore.io._cli.models import recover

    cli = CLIFrontend()
    cli.console = Console(record=True, width=120)
    monkeypatch.setattr(cli, "_tty", True)
    monkeypatch.setattr(CLIFrontend, "_rich_prompt", property(lambda _: False))
    prompts: list[str] = []
    answers = iter(["local", "n", "local", "y"])

    async def reply(prompt: str) -> str:
        prompts.append(prompt)
        return next(answers)

    monkeypatch.setattr(cli, "_input", reply)
    failure = ModelUnavailable("primary", "Check the current model.", history=True)
    assert await recover(cli, profile, failure) is None
    assert (
        await recover(cli, profile, failure)
        == model_readiness(profile)[-1].confirmed_start()
    )
    assert len(prompts) == 4
    output = " ".join(cli.console.export_text().split())
    assert "local · third · openai" in output and "another provider" in output
    assert (
        "primary" not in output and "other ·" not in output and "DEMO_KEY" not in output
    )


def test_unavailable_auxiliary_roles_and_local_model_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("VISION_TEST_KEY", raising=False)
    (tmp_path / "config.yaml").write_text("""
name: vision
llm:
  select: native
  options:
    native: {model: image-model, modalities: [image]}
    text: {model: /private/local-model, modalities: []}
media_fallback:
  image: {model: vision, api_key_env: VISION_TEST_KEY}
tools: []
""")
    profile = AgentProfile.load(tmp_path)
    native, text = model_readiness(profile)
    assert native.ready and native.model == "image-model"
    assert text.status == "missing_key" and "VISION_TEST_KEY" in text.hint
    assert text.model is None and "private" not in repr(text)
    monkeypatch.setenv("VISION_TEST_KEY", "private-test-value")
    assert all(item.ready for item in model_readiness(profile))
    assert "private-test-value" not in repr(model_readiness(profile))


@pytest.mark.parametrize("backend", ["openai", "openai-siwc"])
def test_all_models_reports_a_missing_default_only_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "empty"))
    monkeypatch.setenv("LOCAL_DEMO_KEY", "masked-value")
    (tmp_path / ".env").write_text("LOCAL_DEMO_KEY=\n")
    option = (
        "{ref: builtin/chatgpt}"
        if backend == "openai-siwc"
        else "{model: primary, api_key_env: LOCAL_DEMO_KEY}"
    )
    (tmp_path / "config.yaml").write_text(
        f"name: demo\nllm:\n  select: primary\n  options:\n    primary: {option}\n"
        "    local: {model: local}\ntools: []\n"
    )
    report = diagnose_profile(AgentProfile.load(tmp_path), all_models=True)
    assert len(report.errors) == 1
    assert "Model primary" in report.errors[0].message
    assert "masked-value" not in repr(report)
    if backend == "openai":
        assert "masks shell exports" in report.errors[0].message
    else:
        assert "siwc login" in report.errors[0].message
