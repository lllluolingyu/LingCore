"""Reconcile streamed text and final Responses items before authorizing tools."""

from __future__ import annotations

from typing import Any

from lingcore.errors import LLMStreamError


class StreamOutput:
    def __init__(self) -> None:
        self.added: dict[int, dict[str, Any]] = {}
        self.done: dict[int, dict[str, Any]] = {}
        self.invalid_snapshot = False
        self.parts: dict[tuple[int | None, int | None, str | None, str], list[str]] = {}
        self.item_ids: dict[int, str] = {}
        self.emitted: list[str] = []
        self.buffered: set[tuple[int | None, int | None, str | None, str]] = set()
        self.argument_items: set[tuple[int, str | None]] = set()

    def snapshot(self, event: Any) -> None:
        target = self.done if event.type.endswith(".done") else self.added
        index = getattr(event, "output_index", None)
        item = getattr(event, "item", None)
        if (
            type(index) is not int
            or index < 0
            or index in target
            or item is None
            or not hasattr(item, "model_dump")
        ):
            self.invalid_snapshot = True
            return
        snapshot = item.model_dump(exclude_none=True)
        if not isinstance(snapshot.get("type"), str):
            self.invalid_snapshot = True
            return
        target[index] = (
            {key: snapshot[key] for key in ("type", "id", "call_id") if key in snapshot}
            if target is self.added
            else snapshot
        )

    def output(self, response: Any, *, completed: bool) -> list[dict[str, Any]]:
        final = [item.model_dump(exclude_none=True) for item in response.output]
        if final or not completed:
            return final
        ids = [item["id"] for item in self.done.values() if item.get("id")]
        if (
            self.invalid_snapshot
            or len(set(ids)) != len(ids)
            or any(
                self.done.get(i, {}).get("type") != "function_call"
                or (identity and self.done[i].get("id") != identity)
                for i, identity in self.argument_items
            )
            or set(self.done) != set(range(len(self.done)))
            or any(
                index not in self.done
                or any(
                    key in start and start[key] != self.done[index].get(key)
                    for key in ("id", "type", "call_id")
                )
                for index, start in self.added.items()
            )
        ):
            raise LLMStreamError(
                "completion omitted output and item snapshots are incomplete or ambiguous",
                retryable=True,
            )
        return [self.done[i] for i in range(len(self.done))]

    def delta(self, event: Any) -> str:
        index = getattr(event, "output_index", None)
        part = getattr(event, "content_index", None)
        if any(v is not None and (type(v) is not int or v < 0) for v in (index, part)):
            raise LLMStreamError("invalid streamed text index", retryable=True)
        kind = "refusal" if event.type == "response.refusal.delta" else "output_text"
        item_id = getattr(event, "item_id", None)
        if not isinstance(event.delta, str) or (
            item_id is not None and not isinstance(item_id, str)
        ):
            raise LLMStreamError("invalid streamed text delta", retryable=True)
        if index is not None and item_id is not None:
            if self.item_ids.setdefault(index, item_id) != item_id:
                raise LLMStreamError(
                    "streamed output item changed identity", retryable=True
                )
        key = (index, part, item_id if index is None else None, kind)
        self.parts.setdefault(key, []).append(event.delta)
        # Only publish a prefix whose order is known. Later messages/parts can
        # interleave or arrive before an earlier part has sent its final text.
        if (
            key not in self.buffered
            and part == 0
            and index is not None
            and index <= len(self.done)
            and all(
                self.done.get(i, {}).get("type") in ("reasoning", "function_call")
                for i in range(index)
            )
        ):
            self.emitted.append(event.delta)
            return str(event.delta)
        self.buffered.add(key)
        return ""

    def remaining_text(self, output: list[dict[str, Any]], *, completed: bool) -> str:
        parts = []
        for i, item in enumerate(output):
            if item.get("type") != "message":
                continue
            if not isinstance(item.get("content"), list):
                raise LLMStreamError(
                    "missing Responses message content", retryable=True
                )
            for j, part in enumerate(item["content"]):
                kind = part.get("type") if isinstance(part, dict) else None
                if kind not in ("output_text", "refusal"):
                    raise LLMStreamError(
                        "unsupported Responses message content",
                        retryable=False,
                        category="configuration",
                    )
                text = part.get("text" if kind == "output_text" else "refusal")
                if not isinstance(text, str):
                    raise LLMStreamError(
                        "invalid Responses message text", retryable=True
                    )
                parts.append((i, j, item.get("id"), kind, text))
        if completed:
            seen = set()
            for (index, part_index, item_id, kind), fragments in self.parts.items():
                if index is not None:
                    item_id = self.item_ids.get(index)
                matches = [
                    (a, b, text)
                    for a, b, identity, content_type, text in parts
                    if (index is None or index == a)
                    and (part_index is None or part_index == b)
                    and (item_id is None or item_id == identity)
                    and kind == content_type
                ]
                if (
                    len(matches) != 1
                    or matches[0][:2] in seen
                    or not matches[0][2].startswith("".join(fragments))
                ):
                    raise LLMStreamError(
                        "completed text disagrees with streamed text", retryable=True
                    )
                seen.add(matches[0][:2])
        text = "".join(part[-1] for part in parts)
        emitted = "".join(self.emitted)
        if not completed and self.buffered:
            # An incomplete envelope can omit the last, unfinished item.
            ordered = sorted(
                self.parts,
                key=lambda key: (
                    key[0] if key[0] is not None else -1,
                    key[1] if key[1] is not None else -1,
                ),
            )
            partial = "".join("".join(self.parts[key]) for key in ordered)
            if partial.startswith(emitted) and not text.startswith(partial):
                text = partial
        if text.startswith(emitted):
            return text[len(emitted) :]
        if completed:
            raise LLMStreamError(
                "completed text disagrees with streamed text", retryable=True
            )
        return ""
