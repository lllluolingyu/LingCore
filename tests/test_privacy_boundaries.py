"""Data minimization at ingress, tool, replay, and storage boundaries."""

from __future__ import annotations

import base64
import os
import stat
from pathlib import Path

import pytest

from lingcore.agent import Agent
from lingcore.bundled_plugins.calendar.storage import _publish
from lingcore.config import AgentProfile
from lingcore.events import Error, Final, StreamRetry, TextDelta
from lingcore.guardrails import NoopGuardrail
from lingcore.ingest import ingest_attachments
from lingcore.integrations.lark.state import LarkStateStore
from lingcore.integrations.telegram.state import TelegramStateStore
from lingcore.message import Attachment, ToolCall, UserInput
from lingcore.modality import MediaAdapter
from lingcore.paths import confined_directory
from lingcore.plugins import (
    HookFactory,
    HookRunner,
    PluginHooks,
    UserMessageDecision,
    UserMessageEvent,
)
from lingcore.sessions import SessionStore
from lingcore.tools import ToolContext
from lingcore.tools.builtin._knowledge.sources import _iter_source_files, _load_snapshot
from lingcore.tools.builtin._offload import offload_text
from tests.fakes import FakeLLMClient, ScriptedTurn, StreamFailure


def _profile(path: Path) -> AgentProfile:
    return AgentProfile.model_validate(
        {
            "llm": {"model": "offline"},
            "workspace": str(path),
            "tools": ["read_file", "search", "list_dir"],
        }
    )


def _picture() -> Attachment:
    return Attachment(
        kind="image",
        media_type="image/png",
        name="private.png",
        data=base64.b64encode(b"\x89PNG\r\n\x1a\nsample").decode(),
    )


async def test_policy_rejection_precedes_ingest_and_vision(tmp_path: Path) -> None:
    seen: list[str] = []

    class Reject(PluginHooks):
        async def user_message(self, event: UserMessageEvent) -> UserMessageDecision:
            assert event.attachments[0].data == _picture().data
            assert event.attachments[0].fallback_text is None
            seen.append(event.text)
            return UserMessageDecision.block("unsupported")

    main, vision = FakeLLMClient([]), FakeLLMClient([])
    with SessionStore(tmp_path / "turns.db") as store:
        async with Agent.from_profile(
            _profile(tmp_path), llm=main, session_store=store
        ) as agent:
            agent._hooks = HookRunner(
                [HookFactory("policy", tmp_path, Reject, "policy")], agent.tool_ctx
            )
            agent.media_adapter = MediaAdapter(native=frozenset(), vision=vision)
            events = [
                e
                async for e in agent.run(
                    UserInput(text="pending", attachments=[_picture()])
                )
            ]
            assert isinstance(events[-1], Error) and "unsupported" in events[-1].message
            assert seen == ["pending"] and not main.calls and not vision.calls
            assert not (tmp_path / "attachments").exists()
            assert not store.list()


async def test_custom_policy_filters_retries_tool_prose_and_history(
    tmp_path: Path,
) -> None:
    class Filter(NoopGuardrail):
        async def post_output(self, text: str) -> str:
            return text.replace("withhold", "filtered")

    model = FakeLLMClient(
        [
            StreamFailure(text="withhold", reason="provider body"),
            ScriptedTurn(
                text="withhold one",
                tool_calls=[ToolCall(id="a", name="list_dir", arguments={})],
            ),
            ScriptedTurn(text="withhold two"),
            ScriptedTurn(text="withhold partial", finish_reason="length"),
        ]
    )
    with SessionStore(tmp_path / "turns.db") as store:
        async with Agent.from_profile(
            _profile(tmp_path), llm=model, session_store=store
        ) as agent:
            agent.guardrail = Filter()
            events = [e async for e in agent.run("start")]
            assert events[-1] == Final("filtered two")
            retry = next(e for e in events if isinstance(e, StreamRetry))
            assert retry.discarded_chars == 0 and "provider body" not in retry.reason
            assert [e.text for e in events if isinstance(e, TextDelta)] == [
                "filtered one",
                "filtered two",
            ]
            events.extend([e async for e in agent.run("continue")])
            assert (
                isinstance(events[-1], Error)
                and events[-1].partial_content == "filtered partial"
            )
            sid = agent.tool_ctx.session_id
            assert sid
            assert "withhold" not in repr((events, store.messages(sid), model.calls))


@pytest.mark.parametrize("git", [False, True])
async def test_scoped_search_read_index_and_offload(tmp_path: Path, git: bool) -> None:
    area = tmp_path / "src"
    area.mkdir()
    if git:
        (tmp_path / ".git").mkdir()
        (tmp_path / ".gitignore").write_text(".env\n")
    marker = "profile-credential-not-for-output"
    env = "export COLOR=hidden-color\n# sensitive-note\nVALUE='line\nremaining-value'\n"
    (area / ".env").write_text(env)
    (area / ".env.example").write_text("COLOR=blue\n")
    (area / "source.txt").write_text(f"COLOR=visible\n{marker}")
    for name in (
        ".env.local",
        "id_ed25519",
        "credentials.json",
        "sessions.db-wal",
        "prod.pem",
    ):
        (area / name).write_text("COLOR=hidden-color")
    profile = _profile(tmp_path)
    object.__setattr__(profile, "_profile_env", {"SERVICE_TOKEN": marker})
    tools = [
        ToolCall(id="broad", name="search", arguments={"query": "COLOR", "context": 2}),
        ToolCall(
            id="target",
            name="search",
            arguments={"query": "COLOR", "glob": ".env", "context": 4},
        ),
        ToolCall(id="read", name="read_file", arguments={"path": "src/.env"}),
        ToolCall(id="key", name="read_file", arguments={"path": "src/prod.pem"}),
    ]
    model = FakeLLMClient([ScriptedTurn(tool_calls=tools), ScriptedTurn(text="done")])
    with SessionStore(tmp_path / "turns.db") as store:
        async with Agent.from_profile(profile, llm=model, session_store=store) as agent:
            events = [e async for e in agent.run("inspect colors")]
            assert events[-1] == Final("done")
            sid = agent.tool_ctx.session_id
            assert sid
            saved = store.messages(sid)
            results = {m.tool_call_id: m.content for m in saved if m.role == "tool"}
            assert set(results) == {"broad", "target", "read", "key"}
            assert (
                "COLOR=blue" in results["broad"] and "COLOR=visible" in results["broad"]
            )
            assert "COLOR=[REDACTED]" in results["target"]
            assert "VALUE=[REDACTED]" in results["read"]
            assert "withheld" in results["key"]
            for bad in ("hidden-color", "remaining-value", "sensitive-note", marker):
                assert bad not in repr((saved, model.calls, events))
            redactor = agent.tool_ctx.redact
            assert marker not in repr(agent.tool_ctx)
            head = offload_text(
                agent.tool_ctx, source="sample", text=marker + "!" * 100, threshold=5
            )
            assert marker not in head
            assert (
                marker
                not in next(
                    (tmp_path / ".lingcore" / "tool-output").glob("*.txt")
                ).read_text()
            )
    assert (area / ".env").read_text() == env
    indexed = set(_iter_source_files(tmp_path, ["src/*"]))
    assert indexed == {area / ".env.example", area / "source.txt"}
    snapshot, _ = _load_snapshot(
        area / "source.txt",
        tmp_path,
        max_source_bytes=4096,
        chunk_chars=128,
        overlap_lines=0,
        redact=redactor,
    )
    assert snapshot and marker not in repr(snapshot.chunks)


@pytest.mark.skipif(os.name != "posix", reason="POSIX modes")
@pytest.mark.parametrize("mask", [0o022, 0o077])
def test_private_modes_for_all_entry_points(tmp_path: Path, mask: int) -> None:
    previous = os.umask(mask)
    try:
        for kind in (SessionStore, LarkStateStore, TelegramStateStore):
            db = tmp_path / kind.__name__ / "private" / "data.db"
            store = kind(db)
            try:
                assert stat.S_IMODE(db.parent.stat().st_mode) == 0o700
                for suffix in ("", "-wal", "-shm"):
                    assert stat.S_IMODE(Path(str(db) + suffix).stat().st_mode) == 0o600
            finally:
                store.close()
            db.chmod(0o640)
            kind(db).close()
            assert stat.S_IMODE(db.stat().st_mode) == 0o640
        ingest_attachments([_picture()], tmp_path)
        offload_text(ToolContext(tmp_path), source="test", text="private", threshold=2)
        with confined_directory(tmp_path) as directory:
            for payload in (b"draft", b"update"):
                _publish(directory, "calendar.ics", payload)
                assert stat.S_IMODE((tmp_path / "calendar.ics").stat().st_mode) == 0o600
        for folder in ("attachments", ".lingcore/tool-output"):
            directory_path = tmp_path / folder
            assert stat.S_IMODE(directory_path.stat().st_mode) == 0o700
            assert all(
                stat.S_IMODE(p.stat().st_mode) == 0o600
                for p in directory_path.iterdir()
            )
    finally:
        os.umask(previous)


@pytest.mark.parametrize("block", [True, False])
async def test_prepared_policy_sees_fallback_once_before_save(
    tmp_path: Path, block: bool
) -> None:
    calls: list[str] = []

    class Inspect(PluginHooks):
        async def user_message(self, event: UserMessageEvent) -> UserMessageDecision:
            calls.append("admit")
            assert all(item.fallback_text is None for item in event.attachments)
            return UserMessageDecision.add_context("original decision")

        async def prepared_message(
            self, event: UserMessageEvent
        ) -> UserMessageDecision:
            calls.append("prepared")
            image, text = event.attachments
            assert "vision result" in (image.fallback_text or "")
            assert text.fallback_text == "local contents"
            assert not (tmp_path / "attachments").exists()
            if block:
                return UserMessageDecision.block("extracted data withheld")
            return UserMessageDecision.add_context("second decision")

    document = Attachment(
        kind="text",
        name="example.txt",
        media_type="text/plain",
        data=base64.b64encode(b"local contents").decode(),
    )
    main = FakeLLMClient([ScriptedTurn(text="answer")])
    vision = FakeLLMClient([ScriptedTurn(text="vision result")])
    with SessionStore(tmp_path / "turns.db") as store:
        async with Agent.from_profile(
            _profile(tmp_path), llm=main, session_store=store
        ) as agent:
            agent._hooks = HookRunner(
                [HookFactory("policy", tmp_path, Inspect, "policy")], agent.tool_ctx
            )
            agent.media_adapter = MediaAdapter(native=frozenset(), vision=vision)
            events = [
                e
                async for e in agent.run(
                    UserInput(text="inspect", attachments=[_picture(), document])
                )
            ]
            assert calls == ["admit", "prepared"] and len(vision.calls) == 1
            if block:
                assert (
                    isinstance(events[-1], Error)
                    and "extracted data withheld" in events[-1].message
                )
                assert not main.calls and not store.list()
                assert not (tmp_path / "attachments").exists()
            else:
                assert events[-1] == Final("answer")
                assert (
                    "original decision\n\nsecond decision" in main.calls[0][-1].content
                )
                assert (
                    tmp_path / "attachments/example.txt"
                ).read_bytes() == b"local contents"


@pytest.mark.parametrize("shared", [False, True])
async def test_cancel_vision_releases_pending_copy(
    tmp_path: Path, shared: bool
) -> None:
    import asyncio

    from lingcore.events import TurnCancelled

    file = tmp_path / "attachments/private.png"
    incoming = UserInput(text="read", attachments=[_picture()])
    waiting = asyncio.Event()

    class Stalled(MediaAdapter):
        async def prepare(self, attachments: list[Attachment]) -> list[Attachment]:
            assert file.is_file()
            waiting.set()
            await asyncio.Event().wait()
            return attachments

    with SessionStore(tmp_path / "chat.db") as store:
        if shared:
            async with Agent.from_profile(
                _profile(tmp_path),
                llm=FakeLLMClient([ScriptedTurn(text="ok")]),
                session_store=store,
            ) as previous:
                assert [e async for e in previous.run(incoming)][-1] == Final("ok")
        async with Agent.from_profile(
            _profile(tmp_path), llm=FakeLLMClient([]), session_store=store
        ) as agent:
            agent.media_adapter = Stalled(native=frozenset())

            async def drain() -> None:
                async for _ in agent.run(incoming):
                    pass

            task = asyncio.create_task(drain())
            await asyncio.wait_for(waiting.wait(), 2)
            assert agent.cancel_turn()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert isinstance(agent.finalize_cancelled_turn(), TurnCancelled)
            assert not agent.context.messages and len(store.list()) == int(shared)
            assert file.exists() == shared
            assert not (tmp_path / "attachments/private-2.png").exists()


def test_network_diagnostics_omit_auth_and_unexpected_error_bodies() -> None:
    from lingcore.bundled_plugins.browser.session import _error_text
    from lingcore.privacy import diagnostic_url, redact_tool_text

    url = "https://alice:private@example.com/path?api_key=private&sort=recent#token=private"
    assert diagnostic_url(url) == "https://example.com/path"
    safe = redact_tool_text(url)
    assert "private" not in safe and "alice" not in safe
    assert "sort=recent" in safe and safe.count("[REDACTED]") == 3
    assert "private" not in _error_text(RuntimeError("private\ntrace"))


def test_output_limit_advice_without_a_structured_provider_hint() -> None:
    from lingcore.errors import LLMStreamError, incomplete_response_message

    error = LLMStreamError(
        "private response body", retryable=False, finish_reason="length"
    )
    assert error.limit_detail is None
    text = incomplete_response_message("length", detail=error.limit_detail)
    assert "reduce the thinking budget" in text
    assert "private response body" not in text
    assert "thinking budget" not in incomplete_response_message(
        "model_context_window_exceeded"
    )
    explicit = LLMStreamError(
        "private response body",
        retryable=False,
        finish_reason="length",
        limit_hint="thinking",
    )
    assert (
        incomplete_response_message("length", detail=explicit.limit_detail).count(
            "reduce the thinking budget"
        )
        == 1
    )
