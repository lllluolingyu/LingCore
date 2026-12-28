"""Cross-profile CLI history, explicit branching, and workspace scope."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from lingcore.__main__ import main
from lingcore._sessions.catalog import SessionCatalog
from lingcore.agent import Agent
from lingcore.config import AgentProfile
from lingcore.errors import SessionError
from lingcore.io.cli import CLIFrontend
from lingcore.message import Message, ToolCall
from lingcore.model_readiness import ModelStart
from lingcore.sessions import SessionStore
from tests.fakes import FakeLLMClient, ScriptedTurn
from tests.support.cli import scripted_approvals


def _profile(root: Path, name: str, *, tools: str = "read_file") -> Path:
    d = root / name
    d.mkdir()
    (d / "config.yaml").write_text(f"""name: {name}
llm:
  model: fake
  base_url: http://localhost:8080/v1
tools: [{tools}]
""")
    return d


@pytest.fixture(autouse=True)
def isolate(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("LINGCORE_STATE_HOME", str(tmp_path / "state"))


def test_cli_resumes_across_profiles_without_changing_source(
    tmp_path: Path, monkeypatch, capsys
):
    a = _profile(tmp_path, "writer", tools="write_file")
    b = _profile(tmp_path, "reader")
    project = tmp_path / "project"
    other = tmp_path / "other"
    seen = []
    original = Agent.from_profile

    def build(profile, **kwargs):
        client = FakeLLMClient([ScriptedTurn(text="answer")])
        agent = original(profile, **kwargs, llm=client)
        seen.append(agent)
        return agent

    monkeypatch.setattr(Agent, "from_profile", build)
    prompts = iter(
        [
            "write a parser",
            "/exit",
            "other project",
            "/exit",
            "explain it",
            "/exit",
            "/exit",
        ]
    )

    async def scripted(self):
        return next(prompts)

    monkeypatch.setattr(CLIFrontend, "_read_message", scripted)
    approvals = scripted_approvals(monkeypatch, "yes")

    def args(profile, workspace):
        return ["-p", str(profile), "-w", str(workspace)]

    assert main([*args(a, project), "--mode", "full_access"]) == 0
    assert (a / "sessions.db").stat().st_mode & 0o077 == 0
    original_id = seen[0]._session_id
    assert main(args(a, other)) == 0
    capsys.readouterr()
    assert main([*args(b, project), "--list-sessions"]) == 0
    out = capsys.readouterr().out
    assert (
        "writer" in out
        and original_id[:8] in out
        and seen[1]._session_id[:8] not in out
    )
    assert main([*args(b, project), "-c"]) == 0
    assert len(approvals) == 1
    copied = seen[-1]
    assert copied._session_id != original_id
    assert copied.tool_ctx.access_mode is None
    assert "Edit" in capsys.readouterr().out
    assert copied._authorized_tool_names() == {"read_file"}
    assert [m.content for m in copied.context.messages] == [
        "write a parser",
        "answer",
        "explain it",
        "answer",
    ]
    with SessionStore(b / "sessions.db") as store:
        meta = store.get(copied._session_id)
        assert meta.fork.parent_session_id == original_id
        assert meta.profile_name == "reader" and meta.workspace == str(project)
        assert "profile_path" not in meta.model_dump()
        assert "workspace" not in meta.model_dump()
    with SessionStore(a / "sessions.db") as store:
        assert len(store.messages(original_id)) == 2
    assert main([*args(b, other), "--resume", original_id]) == 2
    assert "different workspace" in capsys.readouterr().err
    assert main(["-p", str(b), "--resume", copied._session_id[:12]]) == 0
    assert seen[-1]._session_id == copied._session_id
    assert seen[-1].tool_ctx.workspace == project


async def test_branch_excludes_provider_data_and_runtime_grants(tmp_path: Path) -> None:
    source = _profile(tmp_path, "source")
    dest = _profile(tmp_path, "destination")
    sid = "a" * 32
    with SessionStore(source / "sessions.db", profile_name="source") as store:
        catalog = SessionCatalog(store, source, tmp_path)
        store.append(sid, Message.user("hi"))
        store.append(
            sid,
            Message.assistant(
                "there",
                reasoning_content="private-reasoning-marker",
                responses_content=[{"encrypted_content": "opaque"}],
                anthropic_content=[{"type": "thinking"}],
            ),
        )
        store.save_skill_state(
            sid,
            active=["a"],
            activated=["a"],
            deactivated=[],
            approved_high_risk={"a": ["run_shell"]},
        )
        catalog.register()
    with SessionStore(dest / "sessions.db", profile_name="destination") as store:
        catalog = SessionCatalog(store, dest, tmp_path)
        selected = catalog.select("aaaa")
        with pytest.raises(SessionError, match="Confirm"):
            catalog.prepare_branch(selected, confirm_history=False)
        branch = catalog.prepare_branch(selected, confirm_history=True)
        with catalog.stage_branch(branch) as copied:
            agent = Agent.from_profile(
                AgentProfile.load(dest),
                session_store=store,
                session_id=copied,
                llm=FakeLLMClient([]),
                model_start=ModelStart(confirm_history=True),
            )
        await agent.aclose()
        assert store.messages(copied)[1] == Message.assistant("there")
        assert store.events(copied) == []
        assert not catalog.needs_branch(catalog.select(copied))
        assert len(store.list()) == 1
        for path in (tmp_path / "state" / "cli-stores").iterdir():
            assert path.stat().st_mode & 0o077 == 0
            assert b"private-reasoning-marker" not in path.read_bytes()


def test_incomplete_copy_never_leaves_half_a_session(tmp_path: Path) -> None:
    sid = "a" * 32
    with SessionStore(tmp_path / "s.db", profile_name="old") as store:
        catalog = SessionCatalog(store, tmp_path / "a", tmp_path)
        store.append(sid, Message.user("hello"))
        store.append(sid, Message.assistant(tool_calls=[ToolCall(id="1", name="git")]))
        catalog2 = SessionCatalog(store, tmp_path / "b", tmp_path)
        with pytest.raises(SessionError, match="incomplete"):
            catalog2.prepare_branch(catalog2.select(sid), confirm_history=True)
        assert store.list() == catalog.list()


def test_unbound_chats_never_cross_profiles_or_win_continue(tmp_path: Path) -> None:
    sid = "a" * 32
    with SessionStore(tmp_path / "s.db") as store:
        store.append(sid, Message.user("legacy"))
        catalog = SessionCatalog(store, tmp_path / "a", tmp_path)
        catalog.register()
        assert catalog.select("aaaa").meta.title == "legacy"
        with pytest.raises(SessionError, match="no sessions"):
            catalog.select(None)
    with SessionStore(tmp_path / "other.db") as store:
        catalog = SessionCatalog(store, tmp_path / "b", tmp_path)
        assert not catalog.list()
        with pytest.raises(SessionError, match="no session matching"):
            catalog.select(sid)


@pytest.mark.parametrize("startup", [False, True])
def test_resume_picker_handles_cancel_then_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, startup: bool, capsys
) -> None:
    profile = _profile(tmp_path, "reader")
    workspace = tmp_path / "project"
    workspace.mkdir()
    with SessionStore(profile / "sessions.db", profile_name="reader") as store:
        SessionCatalog(store, profile, workspace)
        store.append("a" * 32, Message.user("session to find"))
    lines = iter(
        ["", "1", "/exit"] if startup else ["/resume", "", "/resume", "1", "/exit"]
    )

    async def scripted(self: CLIFrontend, prompt: str) -> str:
        return next(lines)

    original = Agent.from_profile
    monkeypatch.setattr(
        Agent,
        "from_profile",
        lambda profile, **kwargs: original(profile, llm=FakeLLMClient([]), **kwargs),
    )
    monkeypatch.setattr(CLIFrontend, "_input", scripted)
    scripted_approvals(monkeypatch, "yes")
    args = ["-p", str(profile), "-w", str(workspace)]
    if startup:
        args.append("--resume")
        assert main(args) == 0
        assert "session to find" in capsys.readouterr().out
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "Resume conversation" in out and "session to find" in out
    assert "lingcore --resume aaaaaaaa" in out
    assert list(lines) == []


def test_upgrade_v4_and_cascade(tmp_path: Path) -> None:
    db = tmp_path / "db"
    sid = "a" * 32
    with SessionStore(db) as store:
        store.append(sid, Message.user("keep me"))
    with sqlite3.connect(db) as conn:
        conn.execute("DROP TABLE file_checkpoints")
        conn.execute("PRAGMA user_version=4")
    with SessionStore(db) as store:
        assert store.get(sid).title == "keep me"
        with store._write(sid):
            store._conn.execute(
                "INSERT INTO file_checkpoints VALUES(?,?,?)", (sid, 0, b"{}")
            )
        store.delete(sid)
        assert store._conn.execute(
            "SELECT count(*) FROM file_checkpoints"
        ).fetchone() == (0,)
