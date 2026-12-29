"""Exercise the real profile/client/session boundary without making network calls."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from lingcore.agent import Agent
from lingcore.config import AgentProfile
from lingcore.errors import ConfigError
from lingcore.events import Final, TextDelta
from lingcore.io.base import run_session
from lingcore.io.cli import CLIFrontend
from lingcore.message import Message, ToolCall
from lingcore.model_readiness import ModelStart, ModelUnavailable
from lingcore.sessions import SessionStore
from lingcore.usage import TokenUsage
from tests.fakes import FakeLLMClient, ScriptedTurn


@pytest.fixture
def profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AgentProfile:
    monkeypatch.delenv("MISSING_KEY", raising=False)
    (tmp_path / "config.yaml").write_text("""
name: shared
llm:
  select: local
  options:
    local:
      model: first
      send_session_id: true
      send_prompt_cache_key: true
      effort: {select: low, options: [low, high]}
    second:
      model: second
      base_url: https://elsewhere.example/v1
      modalities: []
      stream_retries: 7
    missing: {model: missing, api_key_env: MISSING_KEY}
tools: [list_dir]
""")
    return AgentProfile.load(tmp_path)


class OfflineClient(FakeLLMClient):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(
            [
                ScriptedTurn(
                    text="answer",
                    reasoning="private thought",
                    usage=TokenUsage(kwargs["model"], 12, 2),
                )
                for _ in range(4)
            ]
        )
        self.model = kwargs["model"]
        self.usage_sink = kwargs["usage_sink"]
        self.sampling = kwargs["sampling"]
        self.closed = 0

    async def aclose(self) -> None:
        self.closed += 1


@pytest.fixture
def clients(monkeypatch: pytest.MonkeyPatch) -> list[OfflineClient]:
    result: list[OfflineClient] = []

    class Recorded(OfflineClient):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            result.append(self)

    monkeypatch.setattr("lingcore.llm.LLMClient", Recorded)
    return result


async def _turn(agent: Agent, text: str) -> Final:
    events = [event async for event in agent.run(text)]
    assert isinstance(events[-1], Final)
    return events[-1]


async def test_switch_resume_fork_and_restore_effort(
    profile: AgentProfile, clients: list[OfflineClient], tmp_path: Path
) -> None:
    with SessionStore(tmp_path / "history") as store:
        async with Agent.from_profile(profile, session_store=store) as agent:
            assert agent.available_models() == ("local", "second", "missing")
            sid = agent._session_id
            assert sid is not None
            assert agent.current_model.effort == "low"
            connection = agent.llm
            await agent.switch_model("local", "high")
            assert connection is agent.llm
            assert agent.llm.sampling == {"reasoning_effort": "high"}
            assert store.list() == []
            assert agent.llm.session_id == agent.llm._prompt_cache_key == sid
            await _turn(agent, "hello")
            assert store.model_selection(sid)["efforts"] == {"local": "high"}
            assert "high effort" in (await _turn(agent, "/status")).status.runtime
            before = agent.tool_ctx, agent.tools, agent.context, agent._session_lease
            previous = agent.llm
            await agent.switch_model("second", confirm_history=True)
            assert previous.closed == 1
            assert (
                agent.tool_ctx,
                agent.tools,
                agent.context,
                agent._session_lease,
            ) == before
            assert agent.media_adapter is not None
            assert agent.stream_retries == 7
            assert agent.context.usage_window._model == "second"
            assert agent.context.usage_window._anchor is None
            assert agent._manual_compactor._summarizer is agent.llm
            await _turn(agent, "next")
            assert agent.llm.calls[0][2].content == "answer"
            assert agent.llm.calls[0][2].reasoning_content is None
            assert store.messages(sid)[1].reasoning_content == "private thought"
            assert agent._metrics.input_tokens == 24
            assert profile.llm.model == "first"
        branch = store.fork_session(sid).id
        async with Agent.from_profile(
            profile, session_store=store, session_id=sid
        ) as resumed:
            assert resumed.current_model.name == "second"
            assert resumed._metrics.input_tokens == 24
            assert (
                await resumed.switch_model("local", confirm_history=True)
            ).effort == "high"
            await _turn(resumed, "third")
            assert resumed.llm.calls[0][2].reasoning_content == "private thought"
            assert resumed.llm.calls[0][4].reasoning_content is None
        async with Agent.from_profile(
            profile, session_store=store, session_id=branch
        ) as fork:
            assert fork.current_model.name == "second"
    assert all(c.closed == 1 for c in clients)


async def test_portable_replay_keeps_complete_tool_groups(
    profile: AgentProfile, clients: list[OfflineClient]
) -> None:
    async with Agent.from_profile(profile) as agent:
        agent.context.add(Message.user("test"))
        assistant = Message.assistant(
            "text",
            [ToolCall(id="id", name="list_dir", arguments={})],
            responses_content=[{"encrypted_content": "sensitive"}],
            anthropic_content=[{"signature": "private"}],
            reasoning_content="thought",
        )
        agent.context.add(assistant)
        agent.context.add(
            Message(role="tool", tool_call_id="id", name="list_dir", content="result")
        )
        await agent.switch_model("second", confirm_history=True)
        await _turn(agent, "continue")
        sent = agent.llm.calls[0]
        assert sent[2].tool_calls[0].id == sent[3].tool_call_id == "id"
        assert (
            sent[2].responses_content
            is sent[2].anthropic_content
            is sent[2].reasoning_content
            is None
        )
        assert assistant.reasoning_content == "thought"
        assert assistant.responses_content and assistant.anthropic_content


async def test_refuse_busy_invalid_and_unconfirmed_changes(
    profile: AgentProfile,
    clients: list[OfflineClient],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with SessionStore(tmp_path / "db") as store:
        async with Agent.from_profile(profile, session_store=store) as agent:
            original = agent.llm
            running = agent.run("start")
            assert isinstance(await anext(running), TextDelta)
            with pytest.raises(ConfigError, match="Wait"):
                await agent.switch_model("local", "high")
            await running.aclose()
            with pytest.raises(ConfigError, match="Confirm"):
                await agent.switch_model("second")
            for name, effort in [
                ("missing", None),
                ("local", "extreme"),
                ("unknown", None),
                ("second", "high"),
            ]:
                with pytest.raises(ConfigError):
                    await agent.switch_model(name, effort, confirm_history=True)

            def fail(*args: object) -> None:
                raise RuntimeError("sensitive failure")

            monkeypatch.setattr(store, "set_model_selection", fail)
            with pytest.raises(ConfigError, match="save the selection"):
                await agent.switch_model("second", confirm_history=True)
            assert clients[-1].closed == 1
            assert agent.llm is original and original.closed == 0
            await _turn(agent, "still works")
    assert all(c.closed == 1 for c in clients)


async def test_cli_local_controls(
    profile: AgentProfile, clients: list[OfflineClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    cli = CLIFrontend()
    cli.console = Console(record=True, width=140)
    replies = iter(
        [
            "/effort",
            "high",
            "/model",
            "second",
            "n",
            "/model second",
            "y",
            "/model local low",
            "yes",
            "user text",
            "/exit",
        ]
    )

    async def reply(prompt: str) -> str:
        return next(replies)

    monkeypatch.setattr(cli, "_input", reply)
    monkeypatch.setattr(cli, "_tty", False)
    async with Agent.from_profile(profile) as agent:
        await run_session(agent, cli)
        assert agent.current_model.effort == "low"
        assert [m.content for m in agent.context.messages] == ["user text", "answer"]
        output = cli.console.export_text()
        assert "Model unchanged" in output and "another provider" in output
        assert "first · high" in output


async def test_changed_or_removed_saved_model_never_falls_back(
    tmp_path: Path, profile: AgentProfile, clients: list[OfflineClient]
) -> None:
    config = tmp_path / "config.yaml"
    original = config.read_text()
    with SessionStore(tmp_path / "history") as store:
        async with Agent.from_profile(profile, session_store=store) as agent:
            sid = agent._session_id
            await agent.switch_model("second", confirm_history=True)
            await _turn(agent, "sensitive user text")
        built = len(clients)
        for old, new, message in (
            ("elsewhere.example", "changed.example", "destination changed"),
            ("    second:", "    renamed:", "not enabled"),
        ):
            config.write_text(original.replace(old, new))
            with pytest.raises(ConfigError, match=message):
                Agent.from_profile(
                    AgentProfile.load(tmp_path), session_store=store, session_id=sid
                )
        assert len(clients) == built
        # Rejected resumes release the lease without touching the selection.
        async with Agent.from_profile(
            profile, session_store=store, session_id=sid
        ) as restored:
            assert restored.current_model.name == "second"
            assert restored.context.messages[0].content == "sensitive user text"


async def test_siwc_switch_checks_login_before_replacing_current_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clients: list[OfflineClient]
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "empty"))
    (tmp_path / "config.yaml").write_text("""
llm:
  select: local
  options:
    local: {model: local}
    remote: {ref: builtin/chatgpt}
""")
    async with Agent.from_profile(AgentProfile.load(tmp_path)) as agent:
        with pytest.raises(ConfigError, match="siwc login"):
            await agent.switch_model("remote", confirm_history=True)
        assert agent.current_model.name == "local"
        assert not (tmp_path / "empty").exists()
        assert len(clients) == 1 and clients[0].closed == 0


async def test_effort_rollback_and_post_commit_close_failure(
    profile: AgentProfile,
    clients: list[OfflineClient],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    original_close = OfflineClient.aclose

    async def close(client: OfflineClient) -> None:
        await original_close(client)
        if client.model == "first":
            raise RuntimeError("private transport details")

    monkeypatch.setattr(OfflineClient, "aclose", close)
    with SessionStore(tmp_path / "db") as store:
        async with Agent.from_profile(profile, session_store=store) as agent:
            await _turn(agent, "one")
            sid = agent._session_id
            assert sid
            with monkeypatch.context() as patch:

                def fail(*args: object) -> None:
                    raise RuntimeError("private database details")

                patch.setattr(store, "set_model_selection", fail)
                with pytest.raises(ConfigError, match="save the selection"):
                    await agent.switch_model("local", "high")
            assert agent.current_model.effort == "low"
            assert agent.llm.sampling == {"reasoning_effort": "low"}
            assert store.model_selection(sid)["efforts"] == {"local": "low"}
            assert len(clients) == 1
            await agent.switch_model("second", confirm_history=True)
            assert (
                agent.current_model.name
                == store.model_selection(sid)["name"]
                == "second"
            )
            assert "private transport details" not in caplog.text
            await _turn(agent, "two")
    assert all(client.closed == 1 for client in clients)


async def test_legacy_session_requires_approval_before_pinning_default(
    tmp_path: Path, profile: AgentProfile, clients: list[OfflineClient]
) -> None:
    from lingcore.sessions import new_session_id

    sid = new_session_id()
    with SessionStore(tmp_path / "history") as store:
        store.append(sid, Message.user("old message"))
        store.append(
            sid, Message.assistant("old answer", reasoning_content="unverified")
        )
        original = store.messages(sid)
        assert store.model_selection(sid) is None
        for start in (
            None,
            ModelStart(),
            ModelStart("local"),
            ModelStart(confirm_history=1),
        ):  # type: ignore[arg-type]
            with pytest.raises(ModelUnavailable) as error:
                Agent.from_profile(
                    profile, session_store=store, session_id=sid, model_start=start
                )
            assert error.value.history and error.value.requires_consent
            assert error.value.destination_reason == "unknown"
            assert not clients and store.model_selection(sid) is None
        async with Agent.from_profile(
            profile,
            session_store=store,
            session_id=sid,
            model_start=ModelStart(confirm_history=True),
        ) as agent:
            assert agent.supports_model_selection
            assert store.model_selection(sid)["name"] == "local"
            await _turn(agent, "new turn")
            assert agent.llm.calls[0][2].reasoning_content is None
            assert store.messages(sid)[:2] == original
        config = tmp_path / "config.yaml"
        config.write_text(config.read_text().replace("select: local", "select: second"))
        async with Agent.from_profile(
            AgentProfile.load(tmp_path), session_store=store, session_id=sid
        ) as resumed:
            assert resumed.current_model.name == "local"


async def test_host_client_cannot_be_replaced(profile: AgentProfile) -> None:
    injected = FakeLLMClient([ScriptedTurn(text="done")])
    async with Agent.from_profile(profile, llm=injected) as agent:
        assert not agent.supports_model_selection
        with pytest.raises(ConfigError, match="fixed"):
            await agent.switch_model("second", confirm_history=True)
        assert agent.llm is injected
        await _turn(agent, "test")


async def test_incompatible_reasoning_does_not_evict_visible_context(
    profile: AgentProfile, clients: list[OfflineClient]
) -> None:
    profile.context.max_tokens = 4000
    async with Agent.from_profile(profile) as agent:
        agent.context.add(Message.user("remember this"))
        agent.context.add(
            Message.assistant("visible", reasoning_content="hidden text " * 10000)
        )
        await agent.switch_model("second", confirm_history=True)
        status = (await _turn(agent, "/status")).status
        assert status.tokens < status.max_tokens
        await _turn(agent, "new turn")
        sent = agent.llm.calls[-1]
        assert [m.content for m in sent[1:]] == ["remember this", "visible", "new turn"]
        assert sent[2].reasoning_content is None
        assert agent.context.messages[1].reasoning_content


async def test_lazy_key_is_redacted_in_opt_in_traces(
    tmp_path: Path, clients: list[OfflineClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "settings"))
    shared = tmp_path / "settings/lingcore/models"
    shared.mkdir(parents=True)
    (shared / "alt.yaml").write_text("model: remote\napi_key_env: ALT_CREDENTIAL")
    (tmp_path / "config.yaml").write_text("""
llm:
  select: local
  options:
    local: {model: first}
    other: {ref: shared/alt}
tracing: {enabled: true, content: redacted}
""")
    (tmp_path / ".env").write_text("ALT_CREDENTIAL=sensitive-value-for-test")
    async with Agent.from_profile(AgentProfile.load(tmp_path)) as agent:
        await agent.switch_model("other", confirm_history=True)
        await _turn(agent, "redaction check sensitive-value-for-test")
    traces = b"".join(
        p.read_bytes() for p in (tmp_path / "traces").rglob("*") if p.is_file()
    )
    assert b"redaction check" in traces
    assert b"sensitive-value-for-test" not in traces
    assert b"private thought" not in traces


async def test_lost_lease_fences_model_selection(
    tmp_path: Path, profile: AgentProfile, clients: list[OfflineClient]
) -> None:
    with SessionStore(tmp_path / "history") as store:
        async with Agent.from_profile(profile, session_store=store) as agent:
            await _turn(agent, "hello")
            store.release_session(agent._session_lease)
            with pytest.raises(ConfigError, match="save the selection"):
                await agent.switch_model("second", confirm_history=True)
            assert agent.current_model.name == "local"
            assert store.model_selection(agent._session_id)["name"] == "local"
            assert clients[-1].closed == 1


async def test_picker_rechecks_the_displayed_destination(
    profile: AgentProfile, clients: list[OfflineClient]
) -> None:
    async with Agent.from_profile(profile) as agent:
        choices = agent.model_readiness()
        assert choices[0].provider == "OpenAI"
        assert choices[1].provider == "Custom endpoint"
        assert "elsewhere.example" not in repr(choices)
        assert profile._model_catalog is not None
        profile._model_catalog.options["second"]["base_url"] = (
            "https://changed.example/v1"
        )
        with pytest.raises(ConfigError, match="destination changed"):
            await agent.switch_model("second", confirm_history=True)
        assert agent.current_model.name == "local" and len(clients) == 1
        agent.model_readiness()
        await agent.switch_model("second", confirm_history=True)
        assert agent.current_model.name == "second"


async def test_fixed_model_changed_is_not_an_unrecorded_destination(
    tmp_path: Path,
) -> None:
    (tmp_path / "config.yaml").write_text(
        "name: fixed\nllm: {model: test}\ntools: []\n"
    )
    profile = AgentProfile.load(tmp_path)
    with SessionStore(tmp_path / "history") as store:
        async with Agent.from_profile(
            profile, llm=FakeLLMClient([ScriptedTurn(text="ok")]), session_store=store
        ) as agent:
            await _turn(agent, "secret question")
            sid = agent._session_id
        profile.llm.base_url = "https://different.example"
        with pytest.raises(ModelUnavailable) as error:
            Agent.from_profile(
                profile,
                llm=FakeLLMClient([]),
                session_store=store,
                session_id=sid,
                model_start=ModelStart(),
            )
        assert (
            error.value.requires_consent and error.value.destination_reason == "changed"
        )
        assert "different.example" not in str(
            error.value
        ) and "secret question" not in str(error.value)


async def test_newly_selected_provider_secrets_are_masked_without_tracing(
    profile: AgentProfile, clients: list[OfflineClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    private = "runtime-only-credential"
    async with Agent.from_profile(profile) as agent:
        assert not agent.recorder.enabled
        monkeypatch.setenv("MISSING_KEY", private)
        await agent.switch_model("missing", confirm_history=True)
        assert clients[-1].model == "missing"
        for name in ("missing", "local"):
            await agent.switch_model(name, confirm_history=True)
            assert (
                agent.tool_ctx.redact(f"start {private} end") == "start [REDACTED] end"
            )
            assert private not in repr(agent.tool_ctx)
