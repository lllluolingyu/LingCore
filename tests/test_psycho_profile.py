"""The support profile shares approved notes and asks before sending web data."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest

from lingcore.agent import Agent
from lingcore.config import AgentProfile
from lingcore.events import Final
from lingcore.message import ToolCall
from lingcore.profiles import initialize_profile
from lingcore.sessions import SessionStore
from lingcore.tools.builtin import web
from tests.fakes import FakeLLMClient, ScriptedTurn


def _profile(path: Path) -> AgentProfile:
    root = initialize_profile("psycho", destination=path)
    (root / ".env").write_text(
        "LINGCORE_PSYCHO_BACKEND=gpt\nLINGCORE_SEARCH_PROVIDER=deepseek\n"
        "PSYCHO_SEARCH_API_KEY=test-search-only\n"
    )
    return AgentProfile.load(root)


def _call(name: str, **kwargs: str) -> ScriptedTurn:
    return ScriptedTurn(
        tool_calls=[ToolCall(id=name, name=name, arguments=kwargs)],
        finish_reason="tool_calls",
    )


async def _run(agent: Agent, text: str) -> None:
    events = [event async for event in agent.run(text)]
    assert isinstance(events[-1], Final)


async def test_live_approved_memory_is_shared_only_within_one_profile(
    tmp_path: Path,
) -> None:
    root = tmp_path / "personal"
    profile = _profile(root)
    unrelated = _profile(tmp_path / "other")
    approvals: list[str] = []

    async def confirm(prompt: str) -> bool:
        approvals.append(prompt)
        return "unapproved" not in prompt

    writer = FakeLLMClient(
        [
            _call("memory", action="remember", key="support", content="unapproved"),
            ScriptedTurn(text="No change."),
            _call(
                "memory", action="remember", key="support", content="walk by the river"
            ),
            ScriptedTurn(text="Saved."),
            _call("memory", action="modify", key="support", content="quiet music"),
            ScriptedTurn(text="Updated."),
            _call("memory", action="forget", key="support"),
            ScriptedTurn(text="Forgotten."),
        ]
    )
    reader = FakeLLMClient([ScriptedTurn(text="ok") for _ in range(3)])
    with SessionStore(root / "sessions.db") as store:
        async with (
            Agent.from_profile(
                profile, llm=writer, confirm=confirm, session_store=store
            ) as a,
            Agent.from_profile(profile, llm=reader, session_store=store) as b,
            Agent.from_profile(unrelated, llm=FakeLLMClient([])) as other,
        ):
            assert a.available_models() == ("gpt", "deepseek")
            assert set(a.tools.names()) == {"memory", "search_web", "fetch_url"}
            assert {c.name for c in a.commands.commands} == {
                "checkin",
                "listen",
                "memories",
            }
            assert a._session_id != b._session_id
            await _run(b, "start")
            await _run(a, "decline")
            assert not (root / "memory.md").exists()
            await _run(a, "save")
            await _run(b, "another chat")
            assert "walk by the river" in reader.calls[-1][0].content
            assert "walk by the river" not in await other.initial_system_prompt()
            await _run(a, "change")
            await _run(b, "read again")
            assert "quiet music" in reader.calls[-1][0].content
            assert "walk by the river" not in reader.calls[-1][0].content
            sid = b._session_id
        async with Agent.from_profile(
            profile, llm=writer, confirm=confirm, session_store=store, session_id=sid
        ) as resumed:
            assert "quiet music" in await resumed.initial_system_prompt()
            await _run(resumed, "forget")
            assert "quiet music" not in await resumed.initial_system_prompt()
    assert len(approvals) == 4
    assert "quiet music" in approvals[-1]


async def test_web_disclosure_before_dns_and_each_redirect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = _profile(tmp_path / "notes")
    approvals: list[str] = []
    requests: list[httpx.Request] = []
    resolutions: list[str] = []

    async def confirm(prompt: str) -> bool:
        approvals.append(prompt)
        return len(approvals) in (2, 3)

    async def resolve(host: str, port: int) -> list[str]:
        resolutions.append(host)
        return ["93.184.216.34"]

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.method == "POST":
            return httpx.Response(
                200,
                json={
                    "results": [{"title": "A story", "url": "https://news.example/"}]
                },
            )
        return httpx.Response(
            302, headers={"location": "https://redirect.example/next"}
        )

    real_client = httpx.AsyncClient

    def mock_client(**kwargs: Any) -> httpx.AsyncClient:
        return real_client(transport=httpx.MockTransport(respond), **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", mock_client)
    monkeypatch.setattr(web, "_resolve_ips", resolve)
    client = FakeLLMClient(
        [
            _call("search_web", query="declined query"),
            _call("search_web", query="public news"),
            _call("fetch_url", url="https://news.example/"),
            ScriptedTurn(text="done"),
        ]
    )
    async with Agent.from_profile(profile, llm=client, confirm=confirm) as agent:
        await _run(agent, "private user text")
    assert len(approvals) == 4
    assert "declined query" in approvals[0] and "public news" in approvals[1]
    assert "redirect.example" in approvals[-1]
    assert "test-search-only" not in repr(approvals)
    assert resolutions == ["api.deepseek.com", "news.example"]
    assert len(requests) == 2
    assert requests[0].headers["authorization"] == "Bearer test-search-only"
    assert b"private user text" not in requests[0].content
    assert "authorization" not in requests[1].headers
    assert "not approved" in client.calls[-1][-1].content


def test_doctor_reports_web_readiness_without_accessing_the_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lingcore.doctor import diagnose_profile

    monkeypatch.delenv("LINGCORE_SEARCH_PROVIDER", raising=False)
    monkeypatch.delenv("SEARXNG_URL", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "settings"))
    configured = diagnose_profile(_profile(tmp_path / "configured"))
    assert any(
        "Web search configured for deepseek" in f.message for f in configured.findings
    )
    assert all("test-search-only" not in f.message for f in configured.findings)
    root = initialize_profile("psycho", destination=tmp_path / "fresh")
    missing = diagnose_profile(AgentProfile.load(root))
    assert any("Configure SEARXNG_URL" in f.message for f in missing.warnings)


async def test_unattended_session_cannot_save_or_send(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = _profile(tmp_path / "personal")

    async def no_dns(host: str, port: int) -> list[str]:
        pytest.fail("no approved action should reach the network")

    monkeypatch.setattr(web, "_resolve_ips", no_dns)
    client = FakeLLMClient(
        [
            _call("memory", action="remember", key="support", content="keep this"),
            _call("search_web", query="public news"),
            _call("fetch_url", url="https://news.example/"),
            ScriptedTurn(text="Nothing saved or sent."),
        ]
    )
    async with Agent.from_profile(profile, llm=client) as agent:
        await _run(agent, "no confirmation channel")
    results = [m.content for m in client.calls[-1] if m.role == "tool"]
    assert len(results) == 3
    assert "declined" in results[0]
    assert all("not approved" in r for r in results[1:])
    assert not (tmp_path / "personal/memory.md").exists()
