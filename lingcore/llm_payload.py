"""Bound serialized provider requests while keeping durable attachments intact."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Collection
from typing import Any, TypeVar

from lingcore.errors import LLMStreamError
from lingcore.message import Message

DEFAULT_REQUEST_BYTES = 32 * 1024 * 1024
T = TypeVar("T")


class RequestTooLarge(LLMStreamError):
    def __init__(self, size: int, limit: int) -> None:
        super().__init__(
            f"serialized model request is {size} bytes (limit {limit})",
            retryable=False,
            category="request",
        )
        self.excess = size - limit


def add_session_header(kwargs: dict[str, Any], session_id: str | None) -> None:
    """Bind the session without mutating headers supplied through sampling."""
    if not session_id:
        return
    if not session_id.isascii() or not session_id.isprintable():
        raise ValueError("x-session-id requires a printable ASCII session ID")
    headers = {
        key: value
        for key, value in (kwargs.get("extra_headers") or {}).items()
        if key.lower() != "x-session-id"
    }
    kwargs["extra_headers"] = {**headers, "x-session-id": session_id}


def serialize_request(kwargs: dict[str, Any], limit: int) -> str:
    # extra_body is merged into the JSON by the SDK. Use the compact UTF-8
    # encoding used by HTTPX for the outgoing body.
    payload = {
        k: v
        for k, v in kwargs.items()
        if k not in ("extra_headers", "extra_query", "timeout", "extra_body")
    }
    payload.update(kwargs.get("extra_body") or {})
    data = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    size = len(data.encode())
    if size > limit:
        raise RequestTooLarge(size, limit)
    return data


def check_request_bytes(kwargs: dict[str, Any], limit: int) -> None:
    serialize_request(kwargs, limit)


def _release_images(messages: list[Message], excess: int | None) -> list[Message]:
    batches = [
        i
        for i, m in enumerate(messages)
        if m.role == "user"
        and m.name == "media"
        and any(a.kind == "image" for a in m.attachments)
    ]
    view = list(messages)
    for i in batches[:-1]:
        original = view[i]
        kept = []
        removed = []
        for attachment in original.attachments:
            if attachment.kind == "image" and (excess is None or excess > 0):
                label = attachment.name or attachment.media_type
                removed.append(label)
                if excess is not None:
                    excess -= len(attachment.data) - len(label.encode())
            else:
                kept.append(attachment)
        if removed:
            note = (
                "\n[Earlier tool images omitted for request size: "
                + ", ".join(removed)
                + ". Re-run the source tool if needed.]"
            )
            view[i] = original.model_copy(
                update={"attachments": kept, "content": original.content + note}
            )
        if excess is not None and excess <= 0:
            break
    return view


async def open_media_request(
    messages: list[Message],
    modalities: Collection[str] | None,
    open_request: Callable[[list[Message]], Awaitable[T]],
) -> T:
    """A local size check may shed more images. At most one HTTP 413 is retried."""
    view = messages
    while True:
        try:
            return await open_request(view)
        except Exception as exc:
            local = isinstance(exc, RequestTooLarge)
            if (not local and getattr(exc, "status_code", None) != 413) or (
                modalities is not None and "image" not in modalities
            ):
                raise
            reduced = _release_images(
                view, exc.excess if isinstance(exc, RequestTooLarge) else None
            )
            if all(a is b for a, b in zip(view, reduced)):
                raise
            view = reduced
