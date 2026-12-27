"""Conversation context window and compaction.

``WindowContext`` keeps the system prompt plus the most recent messages within
both a message-count and a token budget. Two properties matter:

* **Block-aware trimming.** An assistant message carrying ``tool_calls`` and the
  ``tool`` messages answering them form an atomic block. OpenAI rejects a
  ``tool`` message that does not follow its matching ``tool_calls``, so trimming
  drops whole blocks rather than splitting one.
* **Prefix-stable eviction.** Eviction is *hysteretic*: a monotonic floor marks
  how many oldest blocks have been dropped, and it only advances — in one chunk,
  down to ``evict_to_ratio`` of the budget — when a hard cap is breached.
  Between evictions the rendered message list is append-only, so consecutive
  requests share a byte-identical prefix and the model's prompt cache hits. The
  old behaviour (trim to just under the cap on every render) shifted every
  surviving message's position and invalidated the cache; ``evict_to_ratio=1.0``
  restores it.

``SummarizingContext`` layers an LLM compaction step in front of that eviction:
it checks each model request, retaining the active task and recent tool results
while replacing older blocks with a bounded summary.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import tiktoken
import tiktoken.registry

from lingcore.compaction import summarize_history
from lingcore.errors import CompactionError
from lingcore.events import Compacted
from lingcore.message import Message
from lingcore.usage import TokenUsage


class ConversationContext(Protocol):
    def add(self, message: Message) -> None: ...

    def replace(self, messages: list[Message]) -> None: ...

    def render(self, system_prompt: str) -> list[Message]: ...

    async def maybe_compact(self, system_prompt: str = "") -> Compacted | None: ...

    @property
    def messages(self) -> list[Message]: ...


async def compact_for_request(
    context: ConversationContext, system_prompt: str, tools: list[dict[str, Any]]
) -> Compacted | None:
    prepare = getattr(context, "compact_for_request", None)
    if prepare is not None:
        event: Compacted | None = await prepare(system_prompt, tools)
        return event
    return await context.maybe_compact(system_prompt)


def _encoding(model: str) -> tiktoken.Encoding | None:
    """Reuse an already-loaded encoding without initiating I/O.

    The pinned tiktoken loaders can download without a timeout, even when a
    disk cache exists but is corrupt. Only inspect the process cache: a disk
    vocabulary alone is insufficient, and a cold process uses the estimate.
    Never invoke constructors or mutate tiktoken's shared registry.
    """
    try:
        name = tiktoken.encoding_name_for_model(model)
    except KeyError:
        name = "cl100k_base"
    return tiktoken.registry.ENCODINGS.get(name)


@dataclass(frozen=True, slots=True)
class _UsageAnchor:
    """A measured input prefix plus its committed assistant reply."""

    prompt: str
    schemas: str
    client_model: str | None
    count: int
    tokens: int


class WindowContext:
    """Sliding-window context with token + message-count caps, block-aware."""

    def __init__(
        self,
        max_messages: int = 40,
        max_tokens: int = 12_000,
        model: str = "gpt-4o",
        evict_to_ratio: float = 0.5,
        *,
        replay_native: Callable[[Message], bool] | None = None,
    ) -> None:
        self._replay_native = replay_native
        self.max_messages = max_messages
        self.max_tokens = max_tokens
        # Low-water mark (tokens) eviction drops down to when a hard cap is
        # breached. Strictly below max_tokens ⇒ hysteresis: the window refills
        # before the next eviction, so the prefix stays stable across many
        # turns. evict_to_ratio == 1.0 reproduces the legacy slide-every-render.
        self._evict_to_tokens = max(1, int(max_tokens * evict_to_ratio))
        # Encoding lookup stays lazy and never downloads a vocabulary. Reuse
        # an already-loaded encoding, or keep a deterministic estimate for
        # this window's lifetime so counting stays stable across turns.
        self._model = model
        self._enc: tiktoken.Encoding | None = None
        self._encoding_resolved = False
        self._messages: list[Message] = []
        self._anchor: _UsageAnchor | None = None
        # Lifetime count of oldest blocks physically evicted (monotonic, only
        # ever increases). Evicted messages are *removed* from ``_messages``, so
        # retention is bounded by the window rather than growing with the whole
        # conversation — the store keeps full history for resume, not this list.
        self._floor = 0
        # Live state (e.g. the todo list) that must outlive eviction; see
        # ``set_pinned_note``.
        self._pinned_note = ""

    def add(self, message: Message) -> None:
        self._messages.append(message)

    @property
    def usage_window(self) -> WindowContext:
        return self

    def set_pinned_note(self, note: str) -> None:
        """Text that must stay visible to the model after old history goes.

        The note is not rendered on every request, because that would change
        the cached prefix whenever the note changes. Eviction inserts it as one
        synthetic message at the head of the retained set. Compaction appends it
        to the summary. Between those points the rendered list stays append-only.
        Pass ``""`` to clear it.
        """
        self._pinned_note = note.strip()

    def replace(self, messages: list[Message]) -> None:
        """Replace the retained working set and begin a fresh cache epoch."""
        self._messages = list(messages)
        self._anchor = None
        self._floor = 0

    def change_model(self, model: str) -> None:
        """Discard tokenizer and measured baselines without changing the window."""
        self._model = model
        self._enc = None
        self._encoding_resolved = False
        self._anchor = None

    def prepare_usage(self, prompt: str, schemas: str, model: str | None) -> None:
        """A changed request prefix cannot reuse a previous input count."""
        a = self._anchor
        if a and (
            a.prompt != prompt or a.schemas != schemas or a.client_model != model
        ):
            self._anchor = None

    def record_usage(
        self,
        request: list[Message],
        schemas: str,
        model: str | None,
        usage: TokenUsage | None,
        *,
        rewritten: bool,
    ) -> None:
        """Called after committing an assistant. Never infer spend from estimates."""
        if (
            usage is None
            or usage.purpose != "main"
            or usage.input_tokens <= 0
            or usage.output_tokens <= 0
        ):
            return
        # An exceptional raw tool view can differ from the durable history
        # after compaction. Its input count cannot describe this working set.
        if len(request) != len(self._messages) or any(
            sent is not kept for sent, kept in zip(request[1:], self._messages)
        ):
            self._anchor = None
            return
        # Cached input and reasoning are already included. A rewritten reply
        # differs from the measured output, so estimate that message locally.
        self._anchor = _UsageAnchor(
            request[0].content,
            schemas,
            model,
            len(self._messages) - int(rewritten),
            usage.input_tokens + (0 if rewritten else usage.output_tokens),
        )

    def _projected_tokens(self, prompt: str) -> int | None:
        a = self._anchor
        if a is None:
            return None
        if prompt != a.prompt:
            self._anchor = None
            return None
        return a.tokens + sum(map(self._tokens, self._messages[a.count :]))

    @staticmethod
    def _local_budget(target: int, local: int, projected: int | None) -> int:
        # Moving the prefix invalidates the measurement. When the provider
        # counted more than we did, trim a proportional share of local costs
        # so that even locally small histories make progress toward the target.
        if projected is not None and projected > local:
            return target * local // projected
        return target

    def _tokens(self, message: Message) -> int:
        # Approximate but stable: encode content plus any tool-call argument
        # text. Exact accounting is the API's job; this only drives trimming.
        n = self._text_tokens(message.content or "")
        if self._replay_native is None or self._replay_native(message):
            n += self._native_tokens(message)
        for attachment in message.attachments:
            # Floors reflect the wire cost a fallback can't capture: a native
            # image/PDF part (no fallback_text but real tokens), versus text
            # (its inlined content *is* the fallback) and binary (a tiny note).
            if attachment.kind == "image":
                flat = 1_000
            elif attachment.kind == "file":
                flat = 4_000
            elif attachment.kind == "binary":
                flat = 64
            else:  # text — dominated by the inlined fallback length
                flat = 16
            # A text fallback may be what actually goes on the wire; count
            # whichever estimate is larger (over-counting only trims earlier).
            n += max(flat, len(attachment.fallback_text or "") // 4)
        for tc in message.tool_calls:
            n += self._text_tokens(tc.name) + self._text_tokens(str(tc.arguments))
        return n + 4  # per-message overhead fudge

    def _native_tokens(self, message: Message) -> int:
        # Signed Anthropic state can include long opaque signatures or redacted
        # data even when no readable thinking is returned. Count that state,
        # but don't count a duplicated reasoning_content summary twice.
        reasoning_tokens = self._text_tokens(message.reasoning_content or "")
        anthropic_tokens = 0
        for block in message.anthropic_content or []:
            if block.get("type") in {"thinking", "redacted_thinking"}:
                for key in ("thinking", "signature", "data"):
                    value = block.get(key)
                    if isinstance(value, str):
                        anthropic_tokens += self._text_tokens(value)
        responses_tokens = 0
        for item in message.responses_content or []:
            if item.get("type") == "reasoning":
                # Opaque bytes still consume retained context. This is a local
                # eviction estimate, never a claim about provider billing.
                responses_tokens += self._text_tokens(json.dumps(item))
        return max(reasoning_tokens, anthropic_tokens, responses_tokens)

    def _text_tokens(self, text: str) -> int:
        """Count text with tiktoken, or estimate when its data is unavailable.

        UTF-8 bytes divided by four is deliberately simple and deterministic.
        It tracks the common English character/token ratio while avoiding the
        severe under-count that a raw character ratio would produce for CJK
        text. The estimate is only a trimming heuristic; providers remain the
        authority on exact usage.
        """
        if not self._encoding_resolved:
            self._encoding_resolved = True
            try:
                self._enc = _encoding(self._model)
            except Exception:
                # An unavailable/incompatible tokenizer cache must not break
                # local context accounting.
                self._enc = None
        if self._enc is not None:
            return len(self._enc.encode(text, disallowed_special=()))
        if not text:
            return 0
        return math.ceil(len(text.encode("utf-8")) / 4)

    def _blocks(self) -> list[list[Message]]:
        """Group messages into atomic blocks.

        A block starts at a user message or an assistant message and absorbs
        any trailing ``tool`` messages, so a tool_call and its results stay
        together when trimming.
        """
        blocks: list[list[Message]] = []
        for m in self._messages:
            if blocks and (
                m.role == "tool"
                or (m.role == "user" and m.name == "media" and blocks[-1][0].tool_calls)
            ):
                blocks[-1].append(m)
            else:
                blocks.append([m])
        return blocks

    def render(self, system_prompt: str) -> list[Message]:
        projected = self._projected_tokens(system_prompt)
        if (
            projected is None
            or projected > self.max_tokens
            or len(self._messages) > self.max_messages
        ):
            self._evict(self._text_tokens(system_prompt), projected)
        return [Message.system(system_prompt), *self._messages]

    def _evict(self, sys_tokens: int, projected: int | None = None) -> None:
        """Drop whole oldest blocks from the retained set when a hard cap is
        breached — *physically*, so evicted messages (and any attachment
        payloads they carry) are released rather than retained for the life of
        the process.

        Eviction is hysteretic: nothing is dropped while the working set fits
        both caps, so between evictions ``_messages`` only grows by appends and
        the rendered prefix stays byte-stable (the prompt cache hits). When a
        cap is breached, whole oldest blocks are dropped in one chunk down to
        the token low-water mark (and within the message cap), always keeping at
        least one block. ``_floor`` accumulates the lifetime count of evicted
        blocks (monotonic); ``evict_to_ratio == 1.0`` evicts on every render.
        """
        blocks = self._blocks()
        n = len(blocks)
        if n <= 1:
            return  # keep ≥1 block; nothing is evictable
        block_toks = [sum(self._tokens(m) for m in b) for b in blocks]
        block_msgs = [len(b) for b in blocks]
        toks = sys_tokens + sum(block_toks)
        msgs = sum(block_msgs)
        if (
            projected if projected is not None else toks
        ) <= self.max_tokens and msgs <= self.max_messages:
            return  # within budget — prefix stays byte-stable, cache hits
        target = self._local_budget(self._evict_to_tokens, toks, projected)
        if self._pinned_note:
            # Reserve room for the note re-inserted below, or it would push the
            # window straight back over a cap and re-evict on the next render.
            toks += self._tokens(_pinned_message(self._pinned_note))
            msgs += 1
        drop = 0
        while drop < n - 1 and (toks > target or msgs > self.max_messages):
            toks -= block_toks[drop]
            msgs -= block_msgs[drop]
            drop += 1
        if drop:
            # A previous pinned note is always the oldest block, so it is among
            # the dropped ones; filtering is only a guard against duplicates.
            retained = [
                m for block in blocks[drop:] for m in block if not _is_pinned(m)
            ]
            if self._pinned_note:
                retained.insert(0, _pinned_message(self._pinned_note))
            self._messages = retained
            self._anchor = None
            self._floor += drop

    async def maybe_compact(self, system_prompt: str = "") -> Compacted | None:
        """No-op: a plain window only evicts; compaction is SummarizingContext."""
        return None

    # Convenience for tests / inspection.
    @property
    def messages(self) -> list[Message]:
        return list(self._messages)


_PINNED_NAME = "pinned"


def _pinned_message(note: str) -> Message:
    return Message(
        role="user",
        name=_PINNED_NAME,
        content=f"[Earlier conversation was trimmed]\n{note}",
    )


def _is_pinned(message: Message) -> bool:
    return message.role == "user" and message.name == _PINNED_NAME


class SummarizingContext:
    """Compact complete blocks before a generation request crosses a window limit."""

    def __init__(
        self,
        window: WindowContext,
        summarizer: Any,
        *,
        compact_at_ratio: float = 0.85,
        keep_recent_ratio: float = 0.35,
        max_summary_chars: int = 4_000,
        max_summary_calls: int = 3,
    ) -> None:
        self._w = window
        self.usage_window = window
        self._summarizer = summarizer
        self._compact_at = compact_at_ratio
        self._keep_recent = keep_recent_ratio
        self._max_summary_chars = max_summary_chars
        self._max_summary_calls = max_summary_calls
        self._request_view: list[Message] | None = None
        self._checked_prompt: str | None = None
        self._deferred = False

    def change_model(self, model: str, summarizer: Any) -> None:
        self._w.change_model(model)
        self._summarizer = summarizer
        self._request_view = None
        self._checked_prompt = None
        self._deferred = False

    def add(self, message: Message) -> None:
        self._request_view = None
        self._checked_prompt = None
        self._w.add(message)

    def replace(self, messages: list[Message]) -> None:
        self._request_view = None
        self._checked_prompt = None
        self._w.replace(messages)
        self._deferred = False

    def render(self, system_prompt: str) -> list[Message]:
        system = Message.system(system_prompt)
        if self._checked_prompt == system_prompt:
            return [system, *(self._request_view or self._w.messages)]
        messages = self._request_view or self._w.messages
        size = self._w._projected_tokens(system_prompt)
        if size is None:
            size = self._w._tokens(system) + sum(map(self._w._tokens, messages))
        if len(messages) > self._w.max_messages or size > self._w.max_tokens:
            raise CompactionError(
                "Compact the working set before rendering an over-budget request."
            )
        return [system, *messages]

    @property
    def messages(self) -> list[Message]:
        return self._w.messages

    def set_pinned_note(self, note: str) -> None:
        self._w.set_pinned_note(note)

    async def maybe_compact(self, system_prompt: str = "") -> Compacted | None:
        return await self.compact_for_request(system_prompt, [])

    async def compact_for_request(
        self,
        system_prompt: str,
        tools: list[dict[str, Any]],
        *,
        sequences: dict[int, int] | None = None,
        manual: bool = False,
    ) -> Compacted | None:
        self._request_view = None
        self._checked_prompt = None
        result = await self._prepare(system_prompt, tools, sequences, manual)
        self._checked_prompt = system_prompt
        return result

    async def _prepare(
        self,
        system_prompt: str,
        tools: list[dict[str, Any]],
        sequences: dict[int, int] | None,
        manual: bool,
    ) -> Compacted | None:
        w = self._w
        projected = w._projected_tokens(system_prompt)
        if (
            not manual
            and projected is not None
            and projected < self._compact_at * w.max_tokens
            and len(w._messages) < self._compact_at * w.max_messages
        ):
            return None
        reserved = w._tokens(Message.system(system_prompt))
        if tools:
            reserved += w._text_tokens(json.dumps(tools, ensure_ascii=False))
        blocks = w._blocks()
        costs = [sum(map(w._tokens, block)) for block in blocks]
        local = reserved + sum(costs)
        before = projected if projected is not None else local
        if (
            not manual
            and before < self._compact_at * w.max_tokens
            and len(w._messages) < self._compact_at * w.max_messages
        ):
            return None

        # Monitor/schedule turns have their own input, and can occur while a
        # human request is still active. A media hoist is part of a tool result.
        tasks = [
            i
            for i, block in enumerate(blocks)
            if block[0].role == "user"
            and block[0].name in (None, "monitor", "schedule")
        ]
        kept = set(tasks[-1:])
        if manual and not kept:
            return None
        human = next((i for i in reversed(tasks) if blocks[i][0].name is None), None)
        if human is not None:
            kept.add(human)
        task = blocks[tasks[-1]][0] if tasks else None
        fixed = reserved + sum(costs[i] for i in kept)
        count = sum(len(blocks[i]) for i in kept)
        recall = (
            f"\nUse history_read for exact records (seq 0–{max(sequences.values())})."
            if sequences
            else ""
        )

        def note(text: str) -> Message:
            body = "[Earlier conversation, summarized]\n" + text + recall
            if w._pinned_note:
                body += "\n\n" + w._pinned_note
            return Message(role="user", name="summary", content=body)

        overhead = w._tokens(note(""))
        # Profiles can use a small context window with a much larger model.
        # Count prompt and tools towards the target whenever a minimal handoff
        # can fit. Otherwise give history its configured window independently:
        # neither summarizing old turns nor retrying can shrink fixed schemas.
        limit = w.max_tokens
        if reserved + overhead + 1 > limit:
            limit += reserved
        if fixed > limit or count > w.max_messages:
            raise CompactionError("The active request exceeds the context window.")
        hard = before > limit or len(w._messages) > w.max_messages
        if self._deferred and not hard and not manual:
            return None
        view = None
        newest = len(blocks) - 1
        if newest >= 0 and blocks[newest][0].tool_calls:
            raw_cost = fixed + costs[newest]
            raw_count = count + len(blocks[newest])
            if (
                raw_count < w.max_messages
                and raw_cost + overhead + min(32, max(1, w.max_tokens // 8)) <= limit
            ):
                kept.add(newest)
                fixed = raw_cost
                count = raw_count
            elif raw_count <= w.max_messages and raw_cost <= limit:
                if not hard:
                    return None
                # Only the raw group and active inputs fit together. Summarize
                # the group for future iterations, but give generation one
                # verbatim read now. The durable working set stays bounded.
                pins = [_pinned_message(w._pinned_note)] if w._pinned_note else []
                if (
                    raw_count + len(pins) <= w.max_messages
                    and raw_cost + sum(map(w._tokens, pins)) <= limit
                ):
                    view = (
                        pins
                        + [m for i in sorted(kept) for m in blocks[i]]
                        + blocks[newest]
                    )

        # Leave room for a useful note while preserving the configured raw tail.
        allowance = min(
            max(1, w.max_tokens // 8),
            max(1, self._max_summary_chars // 4),
            limit - fixed - overhead,
        )
        keep_budget = min(
            w._local_budget(
                int(self._keep_recent * w.max_tokens), sum(costs), before - reserved
            ),
            limit - fixed - overhead - allowance,
        )
        tail_messages = 0
        tail_cost = 0
        for i in reversed(range(len(blocks))):
            if i in kept:
                continue
            # A manual pass keeps the latest request and answer, even far
            # below the automatic threshold. Never split a tool batch.
            if manual and i != newest:
                break
            if (
                (view is not None and i == newest)
                or blocks[i][0].name in ("summary", "pinned", "media")
                or (not manual and tail_cost + costs[i] > keep_budget)
                or (
                    not manual
                    and tail_messages + len(blocks[i])
                    > self._keep_recent * w.max_messages
                )
                or (manual and fixed + costs[i] + overhead + 1 > limit)
                or count + len(blocks[i]) + 1 > w.max_messages
            ):
                break
            kept.add(i)
            tail_messages += len(blocks[i])
            tail_cost += costs[i]
            count += len(blocks[i])

        head = [m for i, block in enumerate(blocks) if i not in kept for m in block]
        if not head or (
            len(head) == 1 and head[0].name == "summary" and (manual or not hard)
        ):
            return None
        retained = [m for i, block in enumerate(blocks) if i in kept for m in block]
        if manual:
            # Avoid paying for a summary that cannot save any context.
            allowance = min(
                allowance,
                min(local, before)
                - reserved
                - sum(map(w._tokens, retained))
                - overhead
                - 1,
            )
            if allowance < 1:
                return None
        try:
            if allowance < 1 or count + 1 > w.max_messages:
                raise CompactionError(
                    "The retained request leaves no room for a summary."
                )
            summary = await summarize_history(
                self._summarizer,
                head,
                task,
                max_tokens=w.max_tokens,
                note_tokens=allowance,
                max_chars=self._max_summary_chars,
                max_calls=self._max_summary_calls,
                tokens=w._tokens,
                sequences=sequences,
            )
            candidate = [note(summary), *retained]
            after = reserved + sum(map(w._tokens, candidate))
            if (
                after > limit
                or after >= max(local, before)
                or len(candidate) > w.max_messages
            ):
                raise CompactionError(
                    "The completed summary did not reduce the request within its limits."
                )
        except CompactionError:
            if hard or manual:
                raise
            self._deferred = True
            return None
        self.replace(candidate)
        self._request_view = view
        return Compacted(
            summarized_messages=len(head),
            before_tokens=before,
            after_tokens=after,
            manual=manual,
        )
