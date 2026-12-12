"""Tests for the memory builtin tool — covers all §8 security invariants."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from lingcore.errors import ConfigError, ToolError
from lingcore.message import ToolCall
from lingcore.tools import ToolContext
from lingcore.tools.builtin.memory import (
    _PACKAGE_DIR,
    MEMORY_SUMMARIZER_KEY,
    _compact_memory,
    memory,
)
from tests.fakes import FakeLLMClient, ScriptedTurn, StreamFailure


def _ctx(tmp_path: Path, opts: dict | None = None) -> ToolContext:
    return ToolContext(
        workspace=tmp_path,
        profile_dir=tmp_path,
        options={"memory": opts or {}},
    )


# --------------------------------------------------------------------------- #
# Basic operations                                                             #
# --------------------------------------------------------------------------- #


async def test_remember_and_read(tmp_path):
    ctx = _ctx(tmp_path)
    await memory(memory.args_model(action="remember", key="k", content="v"), ctx)
    result = await memory(memory.args_model(action="read"), ctx)
    assert "## k" in result and "v" in result


async def test_modify(tmp_path):
    ctx = _ctx(tmp_path)
    await memory(memory.args_model(action="remember", key="k", content="old"), ctx)
    await memory(memory.args_model(action="modify", key="k", content="new"), ctx)
    result = await memory(memory.args_model(action="read"), ctx)
    assert "new" in result and "old" not in result


async def test_forget(tmp_path):
    ctx = _ctx(tmp_path)
    await memory(memory.args_model(action="remember", key="k", content="v"), ctx)
    await memory(memory.args_model(action="forget", key="k"), ctx)
    result = await memory(memory.args_model(action="read"), ctx)
    assert "k" not in result


async def test_read_empty(tmp_path):
    ctx = _ctx(tmp_path)
    result = await memory(memory.args_model(action="read"), ctx)
    assert "empty" in result.lower()


# --------------------------------------------------------------------------- #
# Strict key semantics (§8 invariants)                                        #
# --------------------------------------------------------------------------- #


async def test_remember_fails_if_key_exists(tmp_path):
    ctx = _ctx(tmp_path)
    await memory(memory.args_model(action="remember", key="k", content="v"), ctx)
    with pytest.raises(ToolError, match="already exists"):
        await memory(memory.args_model(action="remember", key="k", content="v2"), ctx)


async def test_modify_fails_if_key_missing(tmp_path):
    ctx = _ctx(tmp_path)
    with pytest.raises(ToolError, match="not found"):
        await memory(
            memory.args_model(action="modify", key="missing", content="x"), ctx
        )


async def test_forget_fails_if_key_missing(tmp_path):
    ctx = _ctx(tmp_path)
    with pytest.raises(ToolError, match="not found"):
        await memory(memory.args_model(action="forget", key="missing"), ctx)


# --------------------------------------------------------------------------- #
# max_bytes on final content (§8)                                             #
# --------------------------------------------------------------------------- #


async def test_max_bytes_on_final_content(tmp_path):
    ctx = _ctx(tmp_path, {"max_bytes": 50})
    with pytest.raises(ToolError, match="max_bytes"):
        await memory(
            memory.args_model(action="remember", key="k", content="x" * 100), ctx
        )


async def test_max_bytes_gradual_growth(tmp_path):
    """Two small writes that each fit but together exceed max_bytes."""
    ctx = _ctx(tmp_path, {"max_bytes": 60})
    await memory(memory.args_model(action="remember", key="a", content="x" * 10), ctx)
    with pytest.raises(ToolError, match="max_bytes"):
        await memory(
            memory.args_model(action="remember", key="b", content="x" * 40), ctx
        )


# --------------------------------------------------------------------------- #
# Path confinement (§8)                                                       #
# --------------------------------------------------------------------------- #


async def test_relative_path_escape_rejected(tmp_path):
    ctx = _ctx(tmp_path, {"path": "../../evil.md"})
    with pytest.raises(ToolError, match="escapes"):
        await memory(memory.args_model(action="remember", key="k", content="v"), ctx)


async def test_absolute_path_rejected_by_default(tmp_path):
    ctx = _ctx(tmp_path, {"path": "/tmp/evil.md"})
    with pytest.raises(ToolError, match="allow_absolute_path"):
        await memory(memory.args_model(action="remember", key="k", content="v"), ctx)


async def test_absolute_path_allowed_with_flag(tmp_path):
    target = tmp_path / "sub" / "mem.md"
    ctx = _ctx(tmp_path, {"path": str(target), "allow_absolute_path": True})
    await memory(memory.args_model(action="remember", key="k", content="v"), ctx)
    assert target.is_file()


# --------------------------------------------------------------------------- #
# Built-in package profile guard (§8)                                         #
# --------------------------------------------------------------------------- #


async def test_package_dir_write_blocked(tmp_path):
    """profile_dir inside the installed package must not be writable."""
    package_profile = _PACKAGE_DIR / "some_profile"
    ctx = ToolContext(
        workspace=tmp_path,
        profile_dir=package_profile,
        options={"memory": {}},
    )
    with pytest.raises(ToolError, match="installed package"):
        await memory(memory.args_model(action="remember", key="k", content="v"), ctx)


async def test_absolute_path_inside_package_blocked_even_with_flag(tmp_path):
    """allow_absolute_path must not become a hole to write into the package."""
    target = _PACKAGE_DIR / "sneaky" / "mem.md"
    ctx = _ctx(tmp_path, {"path": str(target), "allow_absolute_path": True})
    with pytest.raises(ToolError, match="installed package"):
        await memory(memory.args_model(action="remember", key="k", content="v"), ctx)
    assert not target.exists()


# --------------------------------------------------------------------------- #
# No profile_dir                                                               #
# --------------------------------------------------------------------------- #


async def test_no_profile_dir_raises(tmp_path):
    ctx = ToolContext(workspace=tmp_path, options={"memory": {}})
    with pytest.raises(ToolError, match="profile_dir"):
        await memory(memory.args_model(action="remember", key="k", content="v"), ctx)


# --------------------------------------------------------------------------- #
# Auto-compaction (opt-in, summarizer injected via MEMORY_SUMMARIZER_KEY)      #
# --------------------------------------------------------------------------- #


def _ctx_summ(tmp_path, summarizer, mem_opts=None):
    return ToolContext(
        workspace=tmp_path,
        profile_dir=tmp_path,
        options={"memory": mem_opts or {}, MEMORY_SUMMARIZER_KEY: summarizer},
    )


async def test_compact_memory_condenses():
    summ = FakeLLMClient([ScriptedTurn(text="## a\nshort\n\n## b\nalso short")])
    original = "## a\n" + "x" * 1000 + "\n\n## b\n" + "y" * 500
    out = await _compact_memory(summ, original, max_bytes=10_000)
    assert out is not None and "## a" in out and "## b" in out


async def test_compact_memory_rejects_unparseable():
    summ = FakeLLMClient([ScriptedTurn(text="plain prose, no headings")])
    assert await _compact_memory(summ, "## a\nx", max_bytes=10_000) is None


async def test_compact_memory_rejects_oversized():
    summ = FakeLLMClient([ScriptedTurn(text="## a\n" + "y" * 500)])
    assert await _compact_memory(summ, "## a\nx", max_bytes=50) is None


async def test_compact_memory_survives_summarizer_failure():
    summ = FakeLLMClient([StreamFailure(text="", reason="boom")])
    assert await _compact_memory(summ, "## a\nx", max_bytes=10_000) is None


class _SlowSummarizer:
    """Returns the input memory after a delay, forcing an await mid-update."""

    def __init__(self) -> None:
        self.calls = 0

    async def stream(self, messages, tools=None):
        self.calls += 1
        await asyncio.sleep(0.02)
        prompt = messages[-1].content
        _, _, content = prompt.partition("format:\n\n")
        yield SimpleNamespace(text_delta=content, tool_calls=None, finish_reason="stop")


async def test_parallel_remembers_are_serialized(tmp_path):
    summarizer = _SlowSummarizer()
    ctx = _ctx_summ(
        tmp_path,
        summarizer,
        {"max_bytes": 10_000, "compact_at_ratio": 0.0, "auto_compact": True},
    )
    # Both calls start from the same empty file; without the per-file lock the
    # second write is based on a stale snapshot and forgets the first key.
    await asyncio.gather(
        memory(memory.args_model(action="remember", key="a", content="A"), ctx),
        memory(memory.args_model(action="remember", key="b", content="B"), ctx),
    )
    result = await memory(memory.args_model(action="read"), ctx)
    assert "## a" in result and "## b" in result
    assert summarizer.calls == 2  # every write observed the prior one


async def test_auto_compact_shrinks_oversized_write(tmp_path):
    summ = FakeLLMClient([ScriptedTurn(text="## a\nshort\n\n## b\ncondensed note")])
    ctx = _ctx_summ(
        tmp_path,
        summ,
        {"max_bytes": 200, "compact_at_ratio": 0.5, "auto_compact": True},
    )
    await memory(memory.args_model(action="remember", key="a", content="x" * 40), ctx)
    # Together these entries exceed the hard cap before condensation.
    out = await memory(
        memory.args_model(action="remember", key="b", content="y" * 180), ctx
    )
    assert "auto-compacted" in out
    result = await memory(memory.args_model(action="read"), ctx)
    assert result == "## a\nshort\n\n## b\ncondensed note\n"
    assert len(result.encode()) <= 200


async def test_summarizer_present_but_auto_compact_off_hard_fails(tmp_path):
    # Defense in depth: even with a summarizer injected, a context that didn't
    # opt into auto_compact must NOT compact — it hits the hard cap like before.
    summ = FakeLLMClient([ScriptedTurn(text="## kept\ncondensed note")])
    ctx = _ctx_summ(tmp_path, summ, {"max_bytes": 50, "compact_at_ratio": 0.5})
    with pytest.raises(ToolError, match="max_bytes"):
        await memory(
            memory.args_model(action="remember", key="k", content="x" * 100), ctx
        )


async def test_compaction_unparseable_falls_back_to_hard_cap(tmp_path):
    # Summarizer present but its reply has no ## sections → _compact_memory
    # returns None, so the original (oversized) content hits the hard cap.
    summ = FakeLLMClient([ScriptedTurn(text="not markdown, no headings")])
    ctx = _ctx_summ(
        tmp_path, summ, {"max_bytes": 50, "compact_at_ratio": 0.5, "auto_compact": True}
    )
    with pytest.raises(ToolError, match="max_bytes"):
        await memory(
            memory.args_model(action="remember", key="k", content="x" * 100), ctx
        )


def test_from_profile_injects_summarizer_when_enabled(tmp_path):
    from lingcore.agent import Agent
    from lingcore.config import AgentProfile

    root = tmp_path / "p"
    root.mkdir()
    (root / "config.yaml").write_text(
        "name: t\nllm:\n  model: m\ntools: [memory]\n"
        "tool_options:\n  memory:\n    auto_compact: true\n",
        encoding="utf-8",
    )
    agent = Agent.from_profile(AgentProfile.load(root), llm=FakeLLMClient([]))
    assert MEMORY_SUMMARIZER_KEY in agent.tool_ctx.options


def test_from_profile_no_summarizer_by_default(tmp_path):
    from lingcore.agent import Agent
    from lingcore.config import AgentProfile

    root = tmp_path / "p"
    root.mkdir()
    (root / "config.yaml").write_text(
        "name: t\nllm:\n  model: m\ntools: [memory]\n", encoding="utf-8"
    )
    agent = Agent.from_profile(AgentProfile.load(root), llm=FakeLLMClient([]))
    assert MEMORY_SUMMARIZER_KEY not in agent.tool_ctx.options


@pytest.mark.parametrize(
    "turn",
    [
        ScriptedTurn(text="## a\nx", finish_reason="length"),
        ScriptedTurn(text="## a\nx", finish_reason="model_context_window_exceeded"),
        ScriptedTurn(text="## a\nx", finish_reason=""),
        ScriptedTurn(
            text="## a\nx", tool_calls=[ToolCall(id="1", name="memory", arguments={})]
        ),
        ScriptedTurn(text="## a\nx\n## a\ny"),
        ScriptedTurn(text="## a\nx\n## b\ny"),
        ScriptedTurn(text="## renamed\nx"),
        ScriptedTurn(text="## a\n"),
        ScriptedTurn(text="preamble\n## a\nx"),
        ScriptedTurn(text="## a\n<!-- entry {} -->\nx"),
        ScriptedTurn(text="## a\n" + "x" * 100),
        ScriptedTurn(text="## a\n" + "y" * 101),
    ],
)
async def test_compaction_rejects_unsafe_rewrites(turn):
    original = "## a\n" + "x" * 100 + "\n"
    assert await _compact_memory(FakeLLMClient([turn]), original, 1000) is None


@pytest.mark.parametrize("fits", [True, False])
async def test_incomplete_compaction_never_replaces_saved_entries(tmp_path, fits):
    path = tmp_path / "memory.md"
    original = "## a\noriginal value\n"
    path.write_text(original)
    summ = FakeLLMClient(
        [ScriptedTurn(text="## a\nx\n## b\ny", finish_reason="length")]
    )
    ctx = _ctx_summ(
        tmp_path, summ, {"max_bytes": 80, "compact_at_ratio": 0, "auto_compact": True}
    )
    value = "z" * (30 if fits else 90)
    args = memory.args_model(action="remember", key="b", content=value)
    if fits:
        assert "auto-compacted" not in await memory(args, ctx)
        assert path.read_text() == original + "\n## b\n" + value + "\n"
    else:
        with pytest.raises(ToolError, match="max_bytes"):
            await memory(args, ctx)
        assert path.read_text() == original
    assert len(summ.calls) == 1


async def test_condensation_keeps_original_metadata_and_order(tmp_path):
    summ = FakeLLMClient([ScriptedTurn(text="## b\nshort\n\n## a\nold")])
    ctx = _ctx_summ(
        tmp_path, summ, {"metadata": True, "auto_compact": True, "compact_at_ratio": 0}
    )
    ctx.session_id = "private-session"
    path = tmp_path / "memory.md"
    stamp = (
        '<!-- entry {"expires": "2000-01-01", "kind": "fact", "source": "prior"} -->'
    )
    path.write_text(f"## a\n{stamp}\nold long entry\n")
    result = await memory(
        memory.args_model(
            action="remember", key="b", kind="preference", content="longer entry"
        ),
        ctx,
    )
    assert "auto-compacted" in result
    current = path.read_text()
    assert current.startswith(f"## a\n{stamp}\nold\n\n## b\n")
    assert (
        '"source": "private-session"' in current and '"kind": "preference"' in current
    )
    assert "<!-- entry" not in summ.calls[0][-1].content
    await memory(memory.args_model(action="forget", key="b"), ctx)
    assert len(summ.calls) == 1 and path.read_text() == f"## a\n{stamp}\nold\n"


@pytest.mark.parametrize("same_key", [True, False])
async def test_compaction_discards_stale_result_after_external_edit(tmp_path, same_key):
    path = tmp_path / "memory.md"
    path.write_text("## a\nold entry\n")

    class ConcurrentEdit:
        async def stream(self, messages, tools=None):
            path.write_text("## a\nnew external entry\n")
            yield SimpleNamespace(
                text_delta="## a\nold" if same_key else "## a\nold\n## b\ny",
                finish_reason="stop",
                tool_calls=None,
            )

    ctx = _ctx_summ(
        tmp_path, ConcurrentEdit(), {"auto_compact": True, "compact_at_ratio": 0}
    )
    if same_key:
        with pytest.raises(ToolError, match="changed during update"):
            await memory(
                memory.args_model(action="modify", key="a", content="my edit"), ctx
            )
        assert path.read_text() == "## a\nnew external entry\n"
        return
    out = await memory(memory.args_model(action="remember", key="b", content="y"), ctx)
    assert "compacted" not in out
    assert path.read_text() == "## a\nnew external entry\n\n## b\ny\n"


async def test_approval_does_not_authorize_compaction(tmp_path):
    summ = FakeLLMClient([ScriptedTurn(text="## a\nx\n## b\ny")])
    ctx = _ctx_summ(
        tmp_path,
        summ,
        {
            "auto_compact": True,
            "max_bytes": 80,
            "compact_at_ratio": 0,
            "confirm_writes": True,
        },
    )
    prompts = []

    async def confirm(prompt):
        prompts.append(prompt)
        return True

    ctx.confirm = confirm
    path = tmp_path / "memory.md"
    path.write_text("## a\noriginal entry\n")
    await memory(memory.args_model(action="remember", key="b", content="approved"), ctx)
    with pytest.raises(ToolError, match="max_bytes"):
        await memory(
            memory.args_model(action="modify", key="b", content="z" * 100), ctx
        )
    assert not summ.calls and len(prompts) == 1
    assert path.read_text() == "## a\noriginal entry\n\n## b\napproved\n"


async def test_memory_options_apply_to_profile_overrides_and_direct_calls(tmp_path):
    from lingcore.agent import Agent
    from lingcore.config import AgentProfile

    (tmp_path / "config.yaml").write_text(
        "llm: {model: m}\ntools: [memory]\ntool_options: {memory: {auto_compact: true}}\n"
    )
    profile = AgentProfile.load(tmp_path)
    for opts in (
        {"auto_compact": "false"},
        {"auto_compact": True, "confirm_writes": True},
    ):
        async with Agent.from_profile(
            profile, llm=FakeLLMClient([]), tool_options={"memory": opts}
        ) as agent:
            assert MEMORY_SUMMARIZER_KEY not in agent.tool_ctx.options
    for opts in (
        {"max_bytes": 0},
        {"inline_bytes": -1},
        {"compact_at_ratio": 1.01},
        {"auto_compact": "invalid"},
    ):
        with pytest.raises(ConfigError, match="tool_options.memory"):
            Agent.from_profile(
                profile, llm=FakeLLMClient([]), tool_options={"memory": opts}
            )
        with pytest.raises(ToolError, match="tool_options.memory"):
            await memory(memory.args_model(action="read"), _ctx(tmp_path, opts))
