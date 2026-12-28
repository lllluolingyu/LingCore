"""History must stay with its approved destination, including across CLI profiles."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from lingcore.__main__ import main
from lingcore._sessions.catalog import SessionCatalog
from lingcore.agent import Agent
from lingcore.config import AgentProfile
from lingcore.errors import ConfigError
from lingcore.events import Final
from lingcore.home import console
from lingcore.io.cli import CLIFrontend
from lingcore.message import Attachment, Message
from lingcore.model_readiness import ModelStart, ModelUnavailable, model_readiness
from lingcore.sessions import SessionStore, new_session_id
from tests.fakes import FakeLLMClient, ScriptedTurn
from tests.support.cli import scripted_approvals
from tests.support.sessions import _tool_block


class Provider(FakeLLMClient):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__([ScriptedTurn(text="answer", reasoning="native")])
        self.model = kwargs["model"]
        self.url = kwargs["base_url"]
        self.closed = False

    async def aclose(self) -> None:
        self.closed = True


@pytest.fixture
def clients(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[Provider]:
    monkeypatch.setenv("LINGCORE_STATE_HOME", str(tmp_path / "state"))
    built: list[Provider] = []

    class Recorded(Provider):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            built.append(self)

    monkeypatch.setattr("lingcore.llm.LLMClient", Recorded)
    return built


def profile(root: Path, host: str, *, picker: bool = False) -> AgentProfile:
    root.mkdir(exist_ok=True)
    llm = {"model": "same-id", "base_url": f"https://{host}.example/v1"}
    cfg = {"select": "main", "options": {"main": llm}} if picker else llm
    (root / "config.yaml").write_text(
        json.dumps({"name": root.name, "llm": cfg, "tools": []})
    )
    return AgentProfile.load(root)


async def test_fixed_endpoint_change_and_one_time_consent(
    tmp_path: Path, clients: list[Provider], monkeypatch: pytest.MonkeyPatch
) -> None:
    first = profile(tmp_path, "first")
    with SessionStore(tmp_path / "sessions.db") as store:
        async with Agent.from_profile(first, session_store=store) as agent:
            sid = agent.tool_ctx.session_id
            assert sid and not store.list()
            assert isinstance([e async for e in agent.run("private")][-1], Final)
            saved = store.model_selection(sid)
            assert saved and saved["scope"] and "first.example" not in json.dumps(saved)
        copied = store.fork_session(sid).id
        async with Agent.from_profile(first, session_store=store, session_id=copied):
            assert store.model_selection(copied) == saved
        history = store.messages(sid)
        new = profile(tmp_path, "second")

        def reopen(start: ModelStart | None) -> Agent:
            return Agent.from_profile(
                new, session_store=store, session_id=sid, model_start=start
            )

        for start in (None, ModelStart(), model_readiness(first)[0].confirmed_start()):
            with pytest.raises(ModelUnavailable) as failure:
                reopen(start)
            assert failure.value.requires_consent and failure.value.history
            assert store.model_selection(sid) == saved
            assert len(clients) == 2
        approval = model_readiness(new)[0].confirmed_start()
        with monkeypatch.context() as patch:

            def fail(*args: Any) -> None:
                raise ConfigError("late startup failure")

            patch.setattr("lingcore.agent.build_guardrail", fail)
            with pytest.raises(ConfigError, match="late startup"):
                reopen(approval)
        assert store.model_selection(sid) == saved
        assert store.messages(sid) == history
        async with reopen(approval) as changed:
            assert not changed.supports_model_selection
            assert store.model_selection(sid)["scope"] == approval.expected_scope
            assert store.model_selection(copied) == saved
        async with reopen(None) as resumed:
            assert isinstance([e async for e in resumed.run("next")][-1], Final)
            sent = clients[-1].calls[0]
            assert sent[1].content == "private" and sent[2].reasoning_content is None
            assert clients[-1].url == "https://second.example/v1"
            assert store.messages(sid)[1].reasoning_content == "native"


def source_session(tmp_path: Path) -> tuple[str, list[str]]:
    source, dest, workspace = (
        tmp_path / "source",
        tmp_path / "target",
        tmp_path / "work",
    )
    workspace.mkdir()
    first = profile(source, "first", picker=True)
    profile(dest, "second", picker=True)
    sid = new_session_id()
    with SessionStore(source / "sessions.db", profile_name="source") as store:
        catalog = SessionCatalog(store, source, workspace)
        note = Attachment(
            kind="text", data="aGk=", media_type="text/plain", name="note.txt"
        )
        store.append(
            sid,
            Message.user("earlier", [note]),
            model_selection={
                "name": "main",
                "efforts": {},
                "scope": model_readiness(first)[0].confirmed_start().expected_scope,
            },
        )
        for message in _tool_block():
            store.append(sid, message)
        store.append(
            sid, Message.assistant("done", reasoning_content="private reasoning")
        )
        catalog.register()
    return sid, ["-p", str(dest), "-w", str(workspace)]


@pytest.mark.parametrize("route", ["-c", "--resume", "/resume"])
@pytest.mark.parametrize("approve", [False, True])
def test_cli_confirms_before_copy_and_request(
    tmp_path: Path,
    clients: list[Provider],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    route: str,
    approve: bool,
) -> None:
    sid, args = source_session(tmp_path)
    lines = []
    if route == "/resume":
        lines.append("/resume " + sid)
    else:
        args.extend(["-c"] if route == "-c" else ["--resume", sid])
    if approve:
        lines.append("follow up")
    lines.append("/exit")

    async def read(self: CLIFrontend) -> str:
        return lines.pop(0)

    monkeypatch.setattr(CLIFrontend, "_read_message", read)
    prompts = scripted_approvals(monkeypatch, "yes" if approve else "no")
    assert main(args) == (0 if approve or route == "/resume" else 2)
    assert len(prompts) == 1
    output = " ".join(capsys.readouterr().out.split())
    assert f"Copy conversation {sid[:8]} from source to target?" in output
    if not approve:
        assert "earlier" not in output and "note.txt" not in output
    with SessionStore(tmp_path / "source/sessions.db") as source:
        assert len(source.messages(sid)) == 4
        assert source.messages(sid)[-1].reasoning_content == "private reasoning"
    with SessionStore(tmp_path / "target/sessions.db") as dest:
        if not approve:
            assert not dest.list()
            assert all(not client.calls for client in clients)
            return
        [copy] = dest.list()
        assert copy.fork and copy.fork.parent_session_id == sid
        assert dest.model_selection(copy.id)["name"] == "main"
        [request] = clients[-1].calls
        assert clients[-1].url == "https://second.example/v1"
        assert [m.content for m in request[1:]] == [
            "earlier",
            "",
            "hello",
            "done",
            "follow up",
        ]
        assert request[1].attachments[0].data == "aGk="
        assert not any(m.reasoning_content for m in request)


def test_continue_never_consumes_piped_consent(
    tmp_path: Path, clients: list[Provider], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, args = source_session(tmp_path)

    def unexpected(*args: Any) -> None:
        pytest.fail("read from piped chat input")

    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(CLIFrontend, "_input", unexpected)
    assert main([*args, "-c"]) == 2
    assert not clients
    with SessionStore(tmp_path / "target/sessions.db") as store:
        assert store.list() == []


async def test_home_console_keeps_current_chat_on_unconfirmed_resume(
    tmp_path: Path,
) -> None:
    config = profile(tmp_path, "first")
    sid = new_session_id()
    with SessionStore(tmp_path / "sessions.db") as store:
        store.append(sid, Message.user("private history"))

    llm = FakeLLMClient([ScriptedTurn(text="answer")])
    writer = Mock(spec=asyncio.StreamWriter)
    answers: asyncio.Queue[Any] = asyncio.Queue()
    for line in (f"/resume {sid}", "unrelated", "/exit"):
        answers.put_nowait(line)
    await console.conversation(config, answers, writer, llm=llm)
    frames = [json.loads(call.args[0]) for call in writer.write.call_args_list]
    assert any("needs model confirmation" in text for kind, text in frames)
    [request] = llm.calls
    assert [m.content for m in request[1:]] == ["unrelated"]
    with SessionStore(tmp_path / "sessions.db") as store:
        assert store.model_selection(sid) is None
        assert store.messages(sid) == [Message.user("private history")]


@pytest.mark.parametrize("failure", ["unavailable", "setup", "commit"])
def test_branch_and_owner_roll_back_on_failed_start(
    tmp_path: Path,
    clients: list[Provider],
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    _, args = source_session(tmp_path)
    target = tmp_path / "target"
    scripted_approvals(monkeypatch, "yes")
    if failure == "unavailable":
        (target / "config.yaml").write_text(
            "llm: {model: demo, api_key_env: DEMO_KEY}\ntools: []"
        )
        (target / ".env").write_text("DEMO_KEY=\n")
    else:
        real = Agent.from_profile

        def build(profile: AgentProfile, **kwargs: Any) -> Agent:
            store = kwargs["session_store"]
            assert store.get(kwargs["session_id"]).message_count == 4
            with closing(sqlite3.connect(target / "sessions.db")) as reader:
                assert reader.execute("SELECT count(*) FROM sessions").fetchone() == (
                    0,
                )
            if failure == "setup":
                raise ConfigError("Failed setup")
            candidate = real(profile, **kwargs)
            assert store.model_selection(kwargs["session_id"])["name"] == "main"
            denied = False

            def deny_commit(action: int, op: str | None, *_: object) -> int:
                nonlocal denied
                if (
                    action == sqlite3.SQLITE_TRANSACTION
                    and op == "COMMIT"
                    and not denied
                ):
                    denied = True
                    return sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_OK

            store._conn.set_authorizer(deny_commit)
            return candidate

        monkeypatch.setattr(Agent, "from_profile", build)
    assert main([*args, "-c"]) == 2
    assert len(clients) == int(failure == "commit")
    assert all(c.closed and not c.calls for c in clients)
    with SessionStore(target / "sessions.db") as store:
        assert not store.list()
        for table in ("messages", "session_leases"):
            assert store._conn.execute(f"SELECT count(*) FROM {table}").fetchone() == (
                0,
            )
