"""End-to-end local change summaries, persistent checkpoints and rewind."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from lingcore._sessions.checkpoints import Checkpoints
from lingcore.agent import Agent
from lingcore.changes import FileChanges, summarize
from lingcore.errors import SessionError
from lingcore.io.base import run_session
from lingcore.io.cli import CLIFrontend
from lingcore.llm import LLMChunk
from lingcore.message import Message, ToolCall
from lingcore.paths import PathEscapeError
from lingcore.rewind import restore_files, restore_plan
from lingcore.sessions import SessionStore
from tests.fakes import FakeLLMClient, ScriptedTurn
from tests.support.cli import _profile


def _call(tool: str, **args: str) -> ScriptedTurn:
    return ScriptedTurn(
        tool_calls=[ToolCall(id="t", name=tool, arguments=args)],
        finish_reason="tool_calls",
    )


async def _run(
    root: Path, lines: list[str], turns: list[ScriptedTurn], sid: str | None = None
):
    profile = _profile(root)
    profile.tools = [
        "write_file",
        "edit_file",
        "patch_file",
        "apply_patch",
        "run_shell",
    ]
    profile.workspace = str(root / "project")
    with SessionStore(root / "store.db") as store:
        cli = CLIFrontend(store=store)
        cli.console = Console(record=True, width=120)
        iterator = iter(lines)

        async def read(prompt: str) -> str:
            return next(iterator)

        cli._input = read
        llm = FakeLLMClient(turns)
        async with Agent.from_profile(
            profile, llm=llm, confirm=cli.confirm, session_store=store, session_id=sid
        ) as agent:
            await run_session(agent, cli)
            assert len(llm.calls) == len(turns)
            return (
                cli.console.export_text(),
                cli.take_session_switch(),
                agent._session_id,
            )


async def test_summary_and_both_rewind_after_reopen(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "a").write_bytes(b"uncommitted\r\n")
    (project / "a").chmod(0o751)
    (project / "other").write_text("unrelated")
    out, _, sid = await _run(
        tmp_path,
        ["first", "second", "/exit"],
        [
            ScriptedTurn(text="ready"),
            _call("edit_file", path="a", old="uncommitted", new="edited"),
            _call(
                "apply_patch",
                patch="*** Begin Patch\n*** Add File: b\n+added line\n*** Update File: a\n*** Move to: c\n*** End Patch",
            ),
            ScriptedTurn(text="done"),
        ],
    )
    assert "+added line" in out and "Changes · 3 files" in out and "+2 −1" in out
    assert (project / "c").read_bytes() == b"edited\r\n"
    assert not (project / "a").exists()
    out, switch, _ = await _run(tmp_path, ["/rewind", "1", "both", "y"], [], sid)
    assert switch is not None and switch.session_id != sid
    assert switch.draft == "second"
    assert "Restored 3 file(s)" in out
    with SessionStore(tmp_path / "store.db") as store:
        assert [m.content for m in store.messages(switch.session_id)] == [
            "first",
            "ready",
        ]
        assert store.messages(sid)[-1].content == "done"
    assert (project / "a").read_bytes() == b"uncommitted\r\n"
    assert (project / "a").stat().st_mode & 0o777 == 0o751
    assert (project / "other").read_text() == "unrelated"
    assert not (project / "b").exists() and not (project / "c").exists()


async def test_code_only_including_overwrite_and_noop(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "f").write_bytes(b"\xff\x00\n")
    out, switch, sid = await _run(
        tmp_path,
        ["replace", "again", "/rewind 2 code", "yes", "/exit"],
        [
            _call("write_file", path="f", content="line\n"),
            _call("write_file", path="f", content="line\n"),
            ScriptedTurn(text="one"),
            _call("patch_file", path="f", diff="@@ -1 +1 @@\n-line\n+another\n"),
            ScriptedTurn(text="two"),
        ],
    )
    assert out.count("Changes · 1 file") == 2
    assert switch is None and "Restored 1 file(s)" in out
    assert (project / "f").read_bytes() == b"\xff\x00\n"
    with SessionStore(tmp_path / "store.db") as store:
        assert store.messages(sid)[-1].content == "two"
        history = Checkpoints(store, store.acquire_session(sid))
        assert all(not state.files for state in history.load(0))


@pytest.mark.parametrize("conflict", ["write", "link", "mode"])
async def test_conflict_refuses_whole_restore(tmp_path: Path, conflict: str) -> None:
    _, _, sid = await _run(
        tmp_path,
        ["write", "/exit"],
        [
            _call("write_file", path="a", content="agent"),
            _call("write_file", path="b", content="agent"),
            ScriptedTurn(text="done"),
        ],
    )
    b = tmp_path / "project" / "b"
    if conflict == "link":
        b.unlink()
        b.symlink_to(tmp_path / "p.yaml")
    elif conflict == "write":
        b.write_text("my work")
    else:
        b.chmod(0o700)
    out, switch, _ = await _run(tmp_path, ["/rewind 1 both", "y", "/exit"], [], sid)
    assert "Restored" not in out and switch is None
    assert (b.parent / "a").read_text() == "agent"
    assert b.exists()


async def test_chat_rewind_and_declining_file_changes(tmp_path: Path) -> None:
    _, switch, sid = await _run(
        tmp_path,
        ["create", "/rewind 1 code", "", "/rewind last chat", "y"],
        [
            _call("write_file", path="a", content="agent"),
            ScriptedTurn(text="done"),
        ],
    )
    assert switch is not None and switch.session_id is None
    assert switch.draft == "create"
    assert (tmp_path / "project" / "a").read_text() == "agent"
    with SessionStore(tmp_path / "store.db") as store:
        assert store.messages(sid)[-1].content == "done"


async def test_shell_changes_are_visible_but_never_restored(tmp_path: Path) -> None:
    out, _, _ = await _run(
        tmp_path,
        ["run", "y", "/rewind 1 code", "/exit"],
        [
            _call("run_shell", command="echo hello > output"),
            ScriptedTurn(text="done"),
        ],
    )
    assert "observed only" in out and "output" in out and "+1 −0" in out
    assert "No restorable file changes" in out
    assert (tmp_path / "project" / "output").read_text() == "hello\n"


def test_intervening_changes_and_wrong_workspace_are_refused(tmp_path: Path) -> None:
    first = FileChanges(tmp_path)
    first.record(Path("f"), b"x", b"y", 0o644, 0o644)
    second = FileChanges(tmp_path)
    second.record(Path("f"), b"mine", b"z", 0o644, 0o644)
    states = [first.finish()[0], second.finish()[0]]
    with pytest.raises(SessionError, match="Intervening"):
        restore_plan(tmp_path, states)
    with pytest.raises(SessionError, match="workspace"):
        restore_plan(tmp_path / "other", states)
    with pytest.raises(SessionError, match="changed"):
        restore_files(tmp_path, restore_plan(tmp_path, states[:1]))


def test_line_counts_ignore_unchanged_repetitions_and_bound_generated_files() -> None:
    same = b" repeated\r\n" * 5000
    assert summarize("a", same + b"x\n" + same, same + b"y\n" + same).counts == (1, 1)
    assert summarize("b", b"line", b"line\n").counts == (1, 1)
    assert summarize("c", b"\r" * 60000, b"new").counts is None
    assert summarize("d", b"a\x00", b"b").counts is None


async def test_mixed_writes_report_the_net_delta_once(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    path = project / "a"
    path.write_bytes(b"before\n")
    out, _, _ = await _run(
        tmp_path,
        ["change", "y", "/rewind 1 code", "y", "/exit"],
        [
            _call("write_file", path="a", content="intermediate\n"),
            _call("run_shell", command="printf 'after\\nextra\\n' > a"),
            ScriptedTurn(text="done"),
        ],
    )
    assert "Changes · 1 file   +2 −1" in out
    assert "observed only" in out
    assert "File changed since" in out
    assert path.read_bytes() == b"after\nextra\n"


async def test_partial_scan_distinguishes_missing_content_from_missing_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("lingcore._workspace_scan._MAX_BYTES", 10)
    (tmp_path / "too-large").write_bytes(b"x" * 20)
    (tmp_path / "deleted").write_text("old")
    changes = FileChanges(tmp_path)
    await changes.observe_external()
    (tmp_path / "deleted").unlink()
    (tmp_path / "new").write_text("new")
    saved, rows = changes.finish()
    assert changes.partial_scan and saved.external and not saved.files
    assert [(row.kind, row.path) for row in rows] == [("D", "deleted"), ("A", "new")]


async def test_stop_retains_file_checkpoint_even_when_transcript_rolls_back(
    tmp_path: Path,
) -> None:
    ready = asyncio.Event()

    class Slow(FakeLLMClient):
        async def stream(
            self, messages: list[Message], tools: Any = None
        ) -> AsyncIterator[LLMChunk]:
            if messages[-1].role == "tool":
                ready.set()
                await asyncio.Event().wait()
            async for chunk in super().stream(messages, tools):
                yield chunk

    profile = _profile(tmp_path)
    profile.tools = ["write_file"]
    profile.workspace = str(tmp_path / "project")
    lines = iter(["please write", "/rewind 1 code", "y", "/exit"])

    async def read(prompt: str) -> str:
        return next(lines)

    with SessionStore(tmp_path / "history") as store:
        cli = CLIFrontend(store=store)
        cli.console = Console(record=True)
        cli._input = read
        async with Agent.from_profile(
            profile,
            session_store=store,
            llm=Slow([_call("write_file", path="a", content="agent")]),
        ) as agent:
            task = asyncio.create_task(run_session(agent, cli))
            await asyncio.wait_for(ready.wait(), 3)
            assert agent.cancel_turn()
            await asyncio.wait_for(task, 3)
            assert [m.role for m in store.messages(agent._session_id)] == ["user"]
            assert "Restored 1 file" in cli.console.export_text()
            assert not (tmp_path / "project" / "a").exists()


async def test_no_session_still_summarizes_without_saving(tmp_path: Path) -> None:
    profile = _profile(tmp_path)
    profile.tools = ["write_file"]
    cli = CLIFrontend()
    cli.console = Console(record=True)
    lines = iter(["write", "/rewind", "/exit"])

    async def read(prompt: str) -> str:
        return next(lines)

    cli._input = read
    model = FakeLLMClient(
        [
            _call("write_file", path="a", content="hello"),
            ScriptedTurn(text="done"),
        ]
    )
    async with Agent.from_profile(profile, base_dir=tmp_path, llm=model) as agent:
        await run_session(agent, cli)
        out = cli.console.export_text()
        assert "Changes · 1 file" in out and "requires a saved session" in out
        assert len(model.calls) == 2
        assert agent.tool_ctx.changes is None
    assert not list(tmp_path.glob("*.db"))


async def test_corrupt_or_expired_history_disables_only_file_restore(
    tmp_path: Path,
) -> None:
    _, _, sid = await _run(
        tmp_path,
        ["first", "second", "/exit"],
        [
            ScriptedTurn(text="ok"),
            _call("write_file", path="a", content="hello"),
            ScriptedTurn(text="done"),
        ],
    )
    with SessionStore(tmp_path / "store.db") as store:
        with store._write(sid):
            store._conn.execute(
                "UPDATE file_checkpoints SET payload=? WHERE message_seq=2",
                (b"broken",),
            )
        history = Checkpoints(store, store.acquire_session(sid))
        with pytest.raises(SessionError, match="Unreadable"):
            history.load(0)
        with store._write(sid, history.lease):
            store._conn.execute("DELETE FROM file_checkpoints WHERE message_seq=2")
        with pytest.raises(SessionError, match="incomplete"):
            history.load(0)
        store.release_session(history.lease)
    out, switch, _ = await _run(tmp_path, ["/rewind 1 chat", "yes"], [], sid)
    assert switch and switch.session_id
    assert "current chat stays saved" in out
    assert (tmp_path / "project" / "a").read_text() == "hello"


@pytest.mark.parametrize("early_command", [False, True])
async def test_net_zero_shell_cleanup_omits_phantom_summary_and_keeps_mode_edits(
    tmp_path: Path,
    early_command: bool,
) -> None:
    (tmp_path / "existing.py").write_bytes(b"v0\n")
    (tmp_path / "mode_only.sh").write_bytes(b"echo hi\n")
    (tmp_path / "existing.py").chmod(0o644)
    (tmp_path / "mode_only.sh").chmod(0o644)
    changes = FileChanges(tmp_path)
    if early_command:
        await changes.observe_external()

    # Tracked create later removed by shell: net absent -> no summary row.
    (tmp_path / "temp.py").write_bytes(b"temp\n")
    changes.record(Path("temp.py"), None, b"temp\n", None, 0o644)

    # Tracked modification later reverted by shell: net unchanged -> no summary row.
    (tmp_path / "existing.py").write_bytes(b"v1\n")
    changes.record(Path("existing.py"), b"v0\n", b"v1\n", 0o644, 0o644)

    # Tracked mode-only change untouched by shell: preserved as tracked edit.
    (tmp_path / "mode_only.sh").chmod(0o755)
    changes.record(Path("mode_only.sh"), b"echo hi\n", b"echo hi\n", 0o644, 0o755)

    await changes.observe_external()
    (tmp_path / "temp.py").unlink()
    (tmp_path / "existing.py").write_bytes(b"v0\n")

    checkpoint, rows = changes.finish()
    assert [(row.kind, row.path, row.counts, row.external) for row in rows] == [
        ("M", "mode_only.sh", (0, 0), False)
    ]
    assert list(checkpoint.files) == ["mode_only.sh"]
    restore_files(tmp_path, restore_plan(tmp_path, [checkpoint]))
    assert (tmp_path / "mode_only.sh").stat().st_mode & 0o777 == 0o644


@pytest.mark.parametrize("early_command", [False, True])
async def test_shell_rename_does_not_block_other_files_on_reopen(
    tmp_path: Path,
    early_command: bool,
) -> None:
    first = [_call("run_shell", command="pwd")] if early_command else []
    out, _, sid = await _run(
        tmp_path,
        ["change", *(["y"] if first else []), "y", "/exit"],
        [
            *first,
            _call("write_file", path="scratch", content="work"),
            _call("write_file", path="kept.py", content="new"),
            _call("run_shell", command="mv scratch output"),
            ScriptedTurn(text="done"),
        ],
    )
    summary = out.split("Changes · ", 1)[1]
    assert summary.startswith("2 files   +2 −0")
    assert "scratch" not in summary and "kept.py" in summary
    assert "output" in summary and "observed only" in summary
    out, _, _ = await _run(tmp_path, ["/rewind 1 code", "y", "/exit"], [], sid)
    assert "Restored 1 file(s)" in out and "scratch" not in out
    project = tmp_path / "project"
    assert not (project / "kept.py").exists()
    assert not (project / "scratch").exists()
    assert (project / "output").read_text() == "work"


@pytest.mark.parametrize("delete_first", [False, True])
async def test_shell_mode_change_survives_matching_bytes(
    tmp_path: Path,
    delete_first: bool,
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    script = project / "run.sh"
    script.write_bytes(b"echo hi\n")
    script.chmod(0o755)
    turns = []
    command = "chmod 644 run.sh"
    if delete_first:
        turns.append(
            _call(
                "apply_patch",
                patch="*** Begin Patch\n*** Delete File: run.sh\n*** End Patch\n",
            )
        )
        command = "printf 'echo hi\\n' > run.sh && " + command
    out, _, _ = await _run(
        tmp_path,
        ["change", "y", "/exit"],
        [*turns, _call("run_shell", command=command), ScriptedTurn(text="done")],
    )
    assert "Changes · 1 file   +0 −0" in out
    summary = out.split("Changes · ", 1)[1]
    assert "run.sh" in summary and "0755 → 0644" in summary
    assert "observed only" in summary
    assert script.read_bytes() == b"echo hi\n"
    assert script.stat().st_mode & 0o777 == 0o644


async def test_reused_scratch_name_and_ignored_files_are_checked_individually(
    tmp_path: Path,
) -> None:
    build = tmp_path / "build"
    build.mkdir()
    kept = build / "kept"
    kept.write_bytes(b"old")
    kept.chmod(0o600)
    changes = FileChanges(tmp_path)
    await changes.observe_external()
    kept.write_bytes(b"new")
    changes.record(Path("build/kept"), b"old", b"new", 0o600, 0o600)
    for data in (b"one", b"two"):
        scratch = build / "scratch"
        scratch.write_bytes(data)
        changes.record(Path("build/scratch"), None, data, None, 0o644)
        scratch.unlink()

    checkpoint, rows = changes.finish()
    assert not checkpoint.incomplete
    assert [(row.kind, row.path, row.external) for row in rows] == [
        ("M", "build/kept", False)
    ]
    assert list(checkpoint.files) == ["build/kept"]
    restore_files(tmp_path, restore_plan(tmp_path, [checkpoint]))
    assert kept.read_bytes() == b"old"


async def test_replaced_path_is_not_proof_of_shell_cleanup(tmp_path: Path) -> None:
    changes = FileChanges(tmp_path)
    await changes.observe_external()
    scratch = tmp_path / "scratch"
    scratch.write_bytes(b"work")
    changes.record(Path("scratch"), None, b"work", None, 0o644)
    scratch.unlink()
    scratch.symlink_to("missing")
    checkpoint, _ = changes.finish()
    assert changes.partial_scan and "scratch" in checkpoint.files
    with pytest.raises(PathEscapeError):
        restore_files(tmp_path, restore_plan(tmp_path, [checkpoint]))
    assert scratch.is_symlink()


async def test_delete_then_recreate_before_shell_removal_reports_net_deletion(
    tmp_path: Path,
) -> None:
    changes = FileChanges(tmp_path)
    path = Path("original")
    # Delete before the first command scan, then undo that tracked delete.
    changes.record(path, b"original", None, 0o644, None)
    await changes.observe_external()
    (tmp_path / path).write_bytes(b"original")
    changes.record(path, None, b"original", None, 0o644)
    (tmp_path / path).unlink()
    checkpoint, rows = changes.finish()
    assert not checkpoint.files
    assert [(row.kind, row.path, row.external) for row in rows] == [
        ("D", "original", True)
    ]
