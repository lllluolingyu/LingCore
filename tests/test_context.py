"""Tests for WindowContext (M3) — focus on block-aware trimming and compat aliases."""

from __future__ import annotations

import hashlib

import pytest
import tiktoken
import tiktoken.load
import tiktoken.registry

import lingcore.context as context_module
from lingcore.context import WindowContext
from lingcore.message import Message, ToolCall, ToolResult


def test_render_prepends_system():
    ctx = WindowContext(model="gpt-4o")
    ctx.add(Message.user("hi"))
    rendered = ctx.render("SYS")
    assert rendered[0].role == "system"
    assert rendered[0].content == "SYS"
    assert rendered[1].content == "hi"


def test_anthropic_thinking_counts_opaque_state_without_duplicate_summary():
    ctx = WindowContext(model="local/offline")
    snapshot = [
        {"type": "thinking", "thinking": "a" * 40, "signature": "s" * 80},
        {"type": "redacted_thinking", "data": "r" * 160},
        {"type": "text", "text": "ok"},
    ]
    message = Message.assistant("ok", anthropic_content=snapshot)
    with_summary = Message.assistant(
        "ok", reasoning_content="a" * 40, anthropic_content=snapshot
    )
    assert ctx._tokens(message) > 70
    assert ctx._tokens(with_summary) == ctx._tokens(message)
    assert ctx._tokens(Message.assistant("ok")) < ctx._tokens(message)


def test_encoding_is_lazy_and_offline_failure_uses_estimate(monkeypatch):
    calls: list[str] = []

    def unavailable(model: str):
        calls.append(model)
        raise OSError("encoding cache unavailable")

    monkeypatch.setattr(context_module, "_encoding", unavailable)
    ctx = WindowContext(model="local/offline")
    ctx.add(Message.user("hello"))

    assert calls == []  # construction never resolves/downloads a vocabulary
    rendered = ctx.render("system")
    assert calls == ["local/offline"]
    assert rendered[-1].content == "hello"
    assert ctx._tokens(rendered[-1]) > 0
    assert calls == ["local/offline"]  # failed resolution is not retried


@pytest.mark.parametrize("model", ["gpt-4o", "local/offline"])
@pytest.mark.parametrize("cache_state", ["empty", "disabled", "corrupt"])
def test_cold_encoding_never_downloads(monkeypatch, tmp_path, model, cache_state):
    monkeypatch.setattr(tiktoken.registry, "ENCODINGS", {})
    monkeypatch.setenv(
        "TIKTOKEN_CACHE_DIR", "" if cache_state == "disabled" else str(tmp_path)
    )
    if cache_state == "corrupt":
        for name in ("o200k_base", "cl100k_base"):
            url = (
                f"https://openaipublic.blob.core.windows.net/encodings/{name}.tiktoken"
            )
            (tmp_path / hashlib.sha1(url.encode()).hexdigest()).write_bytes(b"bad")

    def forbidden_download(*args, **kwargs):
        pytest.fail("context counting must never download a tokenizer vocabulary")

    monkeypatch.setattr(tiktoken.load, "read_file", forbidden_download)
    ctx = WindowContext(model=model)
    ctx.add(Message.user("hello"))

    assert ctx.render("system")[-1].content == "hello"
    assert ctx._text_tokens("hello") == 2
    assert ctx._text_tokens("你好世界") == 3
    assert ctx._text_tokens("") == 0


def _byte_encoding():
    """A real offline tokenizer, with one token per byte and one special token."""
    return tiktoken.Encoding(
        name="test_bytes",
        pat_str=r"[\s\S]",
        mergeable_ranks={bytes([i]): i for i in range(256)},
        special_tokens={"<|endoftext|>": 256},
    )


def test_cold_encoding_does_not_invoke_constructor(monkeypatch):
    def forbidden_constructor():
        pytest.fail("context counting must not initialize tokenizer plugins")

    monkeypatch.setattr(tiktoken.registry, "ENCODINGS", {})
    monkeypatch.setattr(
        tiktoken.registry,
        "ENCODING_CONSTRUCTORS",
        {"o200k_base": forbidden_constructor},
    )

    assert WindowContext(model="gpt-4o")._text_tokens("hello") == 2


@pytest.mark.parametrize(
    ("model", "encoding_name"),
    [("gpt-4o", "o200k_base"), ("local/offline", "cl100k_base")],
)
def test_context_reuses_loaded_encoding(monkeypatch, model, encoding_name):
    monkeypatch.setattr(
        tiktoken.registry, "ENCODINGS", {encoding_name: _byte_encoding()}
    )
    ctx = WindowContext(model=model)

    assert ctx._text_tokens("hello") == 5
    assert ctx._text_tokens("你好世界") == 12


def test_special_token_spelling_is_counted_as_ordinary_text(monkeypatch):
    monkeypatch.setattr(
        tiktoken.registry, "ENCODINGS", {"o200k_base": _byte_encoding()}
    )
    ctx = WindowContext(model="gpt-4o")
    literal = "<|endoftext|>"
    ctx.add(Message.user(literal))
    ctx.add(
        Message.assistant(
            content=literal,
            tool_calls=[ToolCall(id="c1", name="echo", arguments={"text": literal})],
        )
    )
    ctx.add(
        Message.from_tool_result(ToolResult(call_id="c1", name="echo", content=literal))
    )

    assert ctx._text_tokens(literal) == 13
    assert [message.content for message in ctx.render(literal)] == [literal] * 4


def test_message_count_cap_keeps_recent():
    ctx = WindowContext(max_messages=2, model="gpt-4o")
    for i in range(5):
        ctx.add(Message.user(f"m{i}"))
    rendered = ctx.render("SYS")
    # system + at most 2 most-recent user blocks
    bodies = [m.content for m in rendered if m.role == "user"]
    assert bodies == ["m3", "m4"]


def test_tool_block_never_orphaned():
    """A tool result must never be kept without its assistant tool_call."""
    ctx = WindowContext(max_messages=2, model="gpt-4o")
    ctx.add(Message.user("old"))
    call = ToolCall(id="c1", name="read_file", arguments={"path": "a"})
    ctx.add(Message.assistant(content="", tool_calls=[call]))
    ctx.add(
        Message.from_tool_result(
            ToolResult(call_id="c1", name="read_file", content="x")
        )
    )

    rendered = ctx.render("SYS")
    # If a tool message is present, the message before it must carry tool_calls.
    for i, m in enumerate(rendered):
        if m.role == "tool":
            assert rendered[i - 1].role == "assistant"
            assert rendered[i - 1].tool_calls, "tool result orphaned from its call"


def test_keeps_at_least_one_block_even_over_budget():
    ctx = WindowContext(max_messages=1, max_tokens=1, model="gpt-4o")
    ctx.add(Message.user("a very long message that exceeds the tiny token budget"))
    rendered = ctx.render("SYS")
    # system + the single block (we never return an empty conversation)
    assert any(m.role == "user" for m in rendered)


def test_attachment_estimates_flat_and_fallback_text():
    import base64

    from lingcore.message import Attachment

    ctx = WindowContext(model="gpt-4o")
    png = base64.b64encode(b"\x89PNG\r\n\x1a\nrest").decode("ascii")
    plain = Attachment(kind="image", media_type="image/png", data=png)
    converted = plain.model_copy(update={"fallback_text": "x" * 40_000})

    flat = ctx._tokens(Message.user("m", attachments=[plain]))
    with_text = ctx._tokens(Message.user("m", attachments=[converted]))
    assert flat >= 1_000  # flat per-image estimate
    # A large fallback may be what actually goes on the wire: the estimate
    # must grow with it (40k chars ≈ 10k tokens > the flat 1k).
    assert with_text >= 10_000


# --- prefix-stable (cache-aware) eviction ---------------------------------


def _render_bodies(ctx, sys="SYS"):
    return [(m.role, m.content) for m in ctx.render(sys) if m.role != "system"]


def test_tool_loop_renders_are_append_only():
    """Within a turn (under the cap) each render extends the previous as a
    prefix — the property that makes the tool-call loop cache-hit."""
    ctx = WindowContext(max_tokens=5_000, model="gpt-4o")  # generous: no eviction
    ctx.add(Message.user("do a task"))
    prev = _render_bodies(ctx)
    for i in range(6):
        call = ToolCall(id=f"c{i}", name="read_file", arguments={"path": f"f{i}"})
        ctx.add(Message.assistant(content="", tool_calls=[call]))
        ctx.add(
            Message.from_tool_result(
                ToolResult(call_id=f"c{i}", name="read_file", content=f"contents {i}")
            )
        )
        cur = _render_bodies(ctx)
        assert cur[: len(prev)] == prev  # prior request is a prefix of this one
        prev = cur


def _count_prefix_shifts(evict_to_ratio):
    ctx = WindowContext(
        max_messages=1000, max_tokens=80, evict_to_ratio=evict_to_ratio, model="gpt-4o"
    )
    renders = []
    for i in range(30):
        ctx.add(Message.user(f"message number {i} with a few words"))
        r = _render_bodies(ctx)
        # hard cap is always respected
        assert (
            sum(ctx._tokens(m) for m in ctx.render("SYS") if m.role != "system") <= 80
        )
        renders.append(r)
    shifts = sum(1 for a, b in zip(renders, renders[1:]) if b[: len(a)] != a)
    return shifts, ctx


def test_hysteresis_reduces_prefix_shifts_vs_legacy():
    shifts_half, ctx_half = _count_prefix_shifts(0.5)
    shifts_legacy, _ = _count_prefix_shifts(1.0)
    assert ctx_half._floor > 0  # eviction genuinely happened
    # Chunked eviction shifts the cached prefix far less than slide-every-render.
    assert shifts_half < shifts_legacy


def test_floor_is_monotonic():
    ctx = WindowContext(
        max_messages=1000, max_tokens=60, evict_to_ratio=0.5, model="gpt-4o"
    )
    for i in range(15):
        ctx.add(Message.user(f"msg {i} with padding words here"))
        ctx.render("SYS")
    f1 = ctx._floor
    assert f1 > 0
    ctx.add(Message.user("x"))  # tiny add must never retreat the floor
    ctx.render("SYS")
    assert ctx._floor >= f1


def test_evicted_messages_are_physically_pruned():
    # Eviction must *release* evicted Message objects, not retain them for the
    # life of the process (bounded memory). Over many turns on a small window,
    # the retained set stays near the window size instead of growing with the
    # whole conversation.
    ctx = WindowContext(max_messages=6, max_tokens=100_000, model="gpt-4o")
    for i in range(200):
        ctx.add(Message.user(f"message {i}"))
        ctx.render("SYS")
    assert len(ctx.messages) <= 6  # not 200
    assert ctx.messages[-1].content == "message 199"  # newest kept
    assert ctx._floor >= 190  # the rest were counted as evicted


# --- the memory -> context rename has no compatibility layer -------------


def test_legacy_memory_names_are_rejected(tmp_path):
    import importlib

    from lingcore.agent import Agent
    from lingcore.config import AgentProfile
    from lingcore.delegation.roles import Role
    from lingcore.errors import ConfigError
    from lingcore.tools import ToolContext, ToolRegistry
    from tests.fakes import FakeLLMClient

    legacy_yaml = tmp_path / "legacy.yaml"
    legacy_yaml.write_text("llm:\n  model: test-model\nmemory:\n  max_tokens: 3400\n")
    with pytest.raises(ConfigError, match="memory"):
        AgentProfile.load(legacy_yaml)
    with pytest.raises(ValueError, match="memory"):
        Role.model_validate({"memory": {"max_tokens": 2000}})
    with pytest.raises(TypeError):
        Agent(  # type: ignore[call-arg]
            llm=FakeLLMClient([]),
            tools=ToolRegistry(),
            tool_ctx=ToolContext(workspace=tmp_path),
            composer="sys",
            memory=WindowContext(),
        )
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("lingcore.memory")


def test_trace_compaction_span_is_named_context_compact():
    from lingcore.tracing.models import allow_attributes

    assert allow_attributes(
        "context.compact", {"input_messages": 8, "output_messages": 2}
    ) == {
        "input_messages": 8,
        "output_messages": 2,
    }
