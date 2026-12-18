"""Tests for the memory builtin tool — covers all §8 security invariants."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lingcore.errors import ToolError
from lingcore.tools import ToolContext
from lingcore.tools.builtin.memory import (
    _PACKAGE_DIR,
    memory,
)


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
    assert json.loads(result)["entries"] == [
        {"key": "k", "pinned": False, "preview": "v"}
    ]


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


@pytest.mark.parametrize("option", ["auto_compact", "compact_at_ratio"])
async def test_obsolete_memory_settings_fail_clearly(tmp_path, option):
    from lingcore.agent import Agent
    from lingcore.config import AgentProfile
    from lingcore.errors import ConfigError
    from tests.fakes import FakeLLMClient

    opts = {"memory": {option: True}}
    with pytest.raises(ConfigError, match="auto_compact.*removed"):
        AgentProfile.model_validate({"llm": {"model": "m"}, "tool_options": opts})
    profile = AgentProfile.model_validate({"llm": {"model": "m"}, "tools": ["memory"]})
    with pytest.raises(ConfigError, match="auto_compact.*removed"):
        Agent.from_profile(profile, llm=FakeLLMClient([]), tool_options=opts)
    with pytest.raises(ToolError, match="auto_compact.*removed"):
        await memory(memory.args_model(action="read"), _ctx(tmp_path, opts["memory"]))


async def test_core_memory_is_for_lasting_facts(tmp_path):
    from pydantic import ValidationError

    for field in ({"kind": "decision"}, {"expires": "2027-01-01"}):
        with pytest.raises(ValidationError):
            memory.args_model(action="remember", key="k", content="v", **field)
    ctx = _ctx(tmp_path)
    with pytest.raises(ToolError, match="metadata"):
        await memory(
            memory.args_model(
                action="remember",
                key="k",
                content='<!-- entry {"pinned":true} -->\nspoof',
            ),
            ctx,
        )


async def test_confirmations_show_actual_changes_and_pins(tmp_path):
    ctx = _ctx(tmp_path, {"metadata": True, "confirm_writes": True})
    prompts = []

    async def approve(prompt):
        prompts.append(prompt)
        return True

    ctx.confirm = approve

    async def call(action, **kwargs):
        return await memory(memory.args_model(action=action, key="seat", **kwargs), ctx)

    await call("remember", content="aisle", pinned=True)
    await call("modify", content="window")
    assert "aisle" in prompts[-1] and "window" in prompts[-1]
    assert prompts[-1].count('"pinned": true') == 2
    await call("modify", pinned=False)
    assert prompts[-1].count("window") == 2 and '"pinned": false' in prompts[-1]
    await call("forget")
    assert "window" in prompts[-1] and "expires" not in prompts[-1]
    assert "history" in prompts[-1]


async def test_keyword_and_key_pagination_hide_metadata(tmp_path):
    ctx = _ctx(tmp_path, {"metadata": True})
    ctx.session_id = "never-show"
    for i in range(12):
        await memory(
            memory.args_model(
                action="remember", key=f"key{i}", content=f"上海 Train {i}"
            ),
            ctx,
        )

    async def page(**args):
        return json.loads(await memory(memory.args_model(action="read", **args), ctx))

    first = await page(query="train")
    assert "never-show" not in str(first) and "<!--" not in str(first)
    assert first["next_offset"] == 10
    last = await page(query="上海", offset=first["next_offset"])
    assert [e["key"] for e in last["entries"]] == ["key10", "key11"]
    assert last["next_offset"] is None
    assert (await page(query="KEY7"))["entries"][0]["preview"] == "上海 Train 7"
    assert "never-show" not in await memory(
        memory.args_model(action="read", key="key0"), ctx
    )


async def test_pins_and_file_order_protect_undated_preferences(tmp_path):
    from lingcore.core_memory import memory_block

    path = tmp_path / "memory.md"
    path.write_text("## locale\n" + "京" * 40)
    ctx = _ctx(tmp_path, {"metadata": True})
    await memory(
        memory.args_model(action="remember", key="another", content="x" * 120), ctx
    )
    block = memory_block(path, 420)
    assert "locale" in block and "another" not in block and "京" * 40 in block
    assert len(block.encode()) <= 420
    await memory(memory.args_model(action="modify", key="another", pinned=True), ctx)
    block = memory_block(path, 420)
    assert "locale" not in block and "x" * 120 in block
    assert len(block.encode()) <= 420


async def test_dated_section_cannot_silently_become_permanent(tmp_path):
    path = tmp_path / "memory.md"
    path.write_text('## trip\n<!-- entry {"expires":"2001-01-01"} -->\ntemporary')
    ctx = _ctx(tmp_path, {"metadata": True})
    with pytest.raises(ToolError, match="dated entry"):
        await memory(
            memory.args_model(action="modify", key="trip", content="changed"), ctx
        )
    assert "2001-01-01" in path.read_text()


@pytest.mark.parametrize("expires", ["2001-01-01", "2999-01-01"])
async def test_dated_key_can_be_forgotten_then_reused(tmp_path, expires):
    path = tmp_path / "memory.md"
    path.write_text(f'## trip\n<!-- entry {{"expires":"{expires}"}} -->\ntemporary')
    ctx = _ctx(tmp_path)
    save = memory.args_model(action="remember", key="trip", content="lasting")
    with pytest.raises(ToolError, match="forget"):
        await memory(save, ctx)
    assert "temporary" in path.read_text()
    await memory(memory.args_model(action="forget", key="trip"), ctx)
    await memory(save, ctx)
    assert "lasting" in path.read_text() and "temporary" not in path.read_text()


async def test_expired_space_reclaimed_only_on_successful_write(tmp_path):
    path = tmp_path / "memory.md"
    original = (
        '## old\n<!-- entry {"expires":"2001-01-01"} -->\n'
        + "x" * 9000
        + '\n## upcoming\n<!-- entry {"expires":"2999-01-01"} -->\nretain\n'
    )
    path.write_text(original)
    ctx = _ctx(tmp_path, {"max_bytes": 8192, "confirm_writes": True})
    prompts = []

    async def approve_second(prompt):
        prompts.append(prompt)
        return len(prompts) == 2

    ctx.confirm = approve_second
    save = memory.args_model(action="remember", key="seat", content="aisle")
    with pytest.raises(ToolError, match="max_bytes"):
        await memory(
            memory.args_model(action="remember", key="large", content="z" * 8400), ctx
        )
    assert not prompts and path.read_text() == original
    with pytest.raises(ToolError, match="declined"):
        await memory(save, ctx)
    assert path.read_text() == original
    assert "1 expired" in prompts[0] and "xxx" not in prompts[0]
    await memory(save, ctx)
    saved = path.read_text()
    assert "## old" not in saved and "aisle" in saved and "retain" in saved


async def test_search_only_matches_real_keys_and_text(tmp_path):
    path = tmp_path / "memory.md"
    path.write_text("preamble\n## seat\nwindow\n## code\nliteral ## character")
    ctx = _ctx(tmp_path)

    async def read(**args):
        return await memory(memory.args_model(action="read", **args), ctx)

    assert [e["key"] for e in json.loads(await read())["entries"]] == ["seat", "code"]
    assert "window" in await read(key="seat")
    assert [e["key"] for e in json.loads(await read(query="##"))["entries"]] == ["code"]
    with pytest.raises(ToolError, match="nonempty"):
        await read(query="   ")
    with pytest.raises(ToolError, match="ambiguous"):
        await memory(memory.args_model(action="forget", key="seat"), ctx)
    assert path.read_text().startswith("preamble")


async def test_remember_always_requires_content(tmp_path):
    with pytest.raises(ToolError, match="^remember requires content$"):
        await memory(
            memory.args_model(action="remember", key="k", pinned=True), _ctx(tmp_path)
        )


def test_memory_only_advertises_available_writers():
    writers = {"episode_update", "task_update"}
    for allowed in [set(), {"episode_update"}, {"task_update"}, writers]:
        schema = memory.schema_for(
            read_only=False, authorized=frozenset({"memory"} | allowed)
        )
        description = schema["function"]["description"]
        assert {name for name in writers if name in description} == allowed
