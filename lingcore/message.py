"""Canonical message data model.

Everything in LingCore speaks ``Message`` — the loop, context, the LLM client,
and frontends. This module sits at the bottom of the runtime dependency graph;
it only imports standalone validation helpers. ``Message.to_openai`` is the
single place that knows the chat-completions wire shape, keeping the OpenAI
coupling contained.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from copy import deepcopy
from typing import Any, Literal

from pydantic import BaseModel, Field, PrivateAttr, field_validator, model_validator

from lingcore.media_types import (
    FALLBACK_TEXT_MAX_CHARS,
    MAX_ATTACHMENTS,
    TOTAL_ATTACHMENT_MAX_BYTES,
    AttachmentKind,
    decoded_payload_size,
    is_valid_media_type,
    kind_for_media_type,
    max_bytes_for,
    sanitize_name,
    supported_media_types,
    validate_base64_payload,
    validate_binary_payload,
    validate_text_payload,
)

Role = Literal["system", "user", "assistant", "tool"]

# Attachment kinds a chat-completions request carries natively when nothing
# says otherwise. ``to_openai(attachment_modalities=...)`` narrows this set
# per model (see LLMCfg.modalities); ``None`` means "all of them".
NATIVE_MODALITIES: frozenset[str] = frozenset({"image", "file"})


class Attachment(BaseModel):
    """A user-visible media attachment carried alongside message text.

    ``data`` is the raw base64 payload without a ``data:`` URI prefix. The wire
    adapter adds that provider-specific wrapper in ``Message.to_openai``.
    There are four ``kind``s: ``image``/``file`` may ride natively when the
    model accepts them; ``text`` carries a decodable UTF-8 file whose content
    is inlined as prompt text; ``binary`` is an opaque file the model reaches
    only through workspace tools. ``fallback_text`` is an optional text
    stand-in (extracted PDF text, a vision description, an inlined text file,
    or a diagnostic note) computed once at ingest; the original payload is
    always kept so a later modality upgrade restores native delivery.
    """

    kind: AttachmentKind
    media_type: str
    data: str
    name: str | None = None
    fallback_text: str | None = None

    @model_validator(mode="after")
    def _validate_attachment(self) -> Attachment:
        if self.kind in ("image", "file"):
            expected = kind_for_media_type(self.media_type)
            if expected is None:
                raise ValueError(f"unsupported media type: {self.media_type!r}")
            if self.kind != expected:
                raise ValueError(
                    f"attachment kind {self.kind!r} does not match media type "
                    f"{self.media_type!r}"
                )
            normalized, _ = validate_base64_payload(
                self.data,
                media_type=self.media_type,
                max_bytes=max_bytes_for(self.kind),
            )
        else:  # text / binary: free-form media type, no magic signature
            if not is_valid_media_type(self.media_type):
                raise ValueError(f"invalid media type: {self.media_type!r}")
            validate = (
                validate_text_payload
                if self.kind == "text"
                else validate_binary_payload
            )
            normalized, _ = validate(self.data, max_bytes=max_bytes_for(self.kind))
        self.data = normalized
        if self.name is not None:
            self.name = sanitize_name(self.name)
        # Truncate (never reject) an over-long fallback: rejecting would make a
        # stored session row unloadable over a derived, non-essential field.
        if (
            self.fallback_text is not None
            and len(self.fallback_text) > FALLBACK_TEXT_MAX_CHARS
        ):
            marker = "\n[fallback text truncated]"
            self.fallback_text = (
                self.fallback_text[: FALLBACK_TEXT_MAX_CHARS - len(marker)] + marker
            )
        return self


class UserInput(BaseModel):
    """One user turn before it is committed as a ``Message``."""

    text: str = ""
    display_text: str | None = None
    read_only: bool = Field(default=False, exclude=True)
    command_tools: frozenset[str] | None = Field(default=None, exclude=True)
    attachments: list[Attachment] = Field(default_factory=list)

    @field_validator("attachments")
    @classmethod
    def _validate_attachments(cls, attachments: list[Attachment]) -> list[Attachment]:
        return _validate_attachment_list(attachments)


class ToolCall(BaseModel):
    """A single tool invocation requested by the assistant."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    # Invalid JSON must never become an executable call with default arguments.
    # Keep a marker (including an empty string), but omit it from provider wire data.
    invalid_arguments: str | None = Field(default=None, repr=False)

    def to_openai(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": json.dumps(self.arguments),
            },
        }


class ToolResult(BaseModel):
    """The outcome of executing one ``ToolCall``.

    ``ok=False`` marks an in-domain failure (a ``ToolError``); the content is
    still fed back to the model so it can recover. Attachments are intentionally
    not rendered on the tool-role wire message; the agent hoists them into a
    synthetic user message because chat-completions only accepts media parts on
    user messages.
    """

    call_id: str
    name: str
    content: str
    ok: bool = True
    attachments: list[Attachment] = Field(default_factory=list)
    # Dispatch-only control bit. Never serialized or accepted from tool args.
    _end_turn: bool = PrivateAttr(default=False)

    @field_validator("attachments")
    @classmethod
    def _validate_attachments(cls, attachments: list[Attachment]) -> list[Attachment]:
        return _validate_attachment_list(attachments)


class Message(BaseModel):
    """One turn in a conversation.

    A role="assistant" message may carry ``tool_calls``. A role="tool"
    message carries ``tool_call_id`` + ``name`` linking it to the call it
    answers — OpenAI rejects a tool message that does not follow a matching
    assistant tool_call, so the two must never be separated (see WindowContext).
    User messages may carry media attachments; only ``to_openai`` knows how to
    render those into provider wire parts.
    """

    role: Role
    content: str = ""
    # Accepted user text before LingCore appends model-facing attachment ingest
    # notes. ``None`` for legacy rows and non-user/synthetic messages. Keeping
    # this beside the enriched content lets frontends edit what the user wrote
    # without duplicating derived notes when attachments are regenerated.
    input_text: str | None = None
    # Assistant chain-of-thought streamed as ``reasoning_content`` (DeepSeek
    # thinking mode). Kept only when the client preserves reasoning, because
    # such providers require it echoed back on later requests that carry tools.
    reasoning_content: str | None = None
    # A thinking-enabled Anthropic response must be replayed in its original
    # block order, with signatures and redacted data intact. Keep the complete
    # content beside the SDK-independent text/tool projections. Other backends
    # ignore this state; legacy messages have no snapshot.
    anthropic_content: list[dict[str, Any]] | None = None
    # Ordered Responses API output items, including opaque encrypted reasoning.
    # Persist with the turn so replay survives resume, rollback and eviction.
    responses_content: list[dict[str, Any]] | None = None
    # A non-secret route fingerprint binds native replay to its originating model.
    replay_scope: str | None = Field(
        default=None, repr=False, exclude_if=lambda value: value is None
    )
    # Provider completion metadata, persisted but never sent as a request field.
    finish_reason: str | None = None
    # Complete incomplete-response diagnostic, including provider hints/counts.
    finish_detail: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None
    attachments: list[Attachment] = Field(default_factory=list)

    @field_validator("attachments")
    @classmethod
    def _validate_attachments(cls, attachments: list[Attachment]) -> list[Attachment]:
        return _validate_attachment_list(attachments)

    # --- constructors -------------------------------------------------
    @classmethod
    def system(cls, content: str) -> Message:
        return cls(role="system", content=content)

    @classmethod
    def user(
        cls,
        content: str,
        attachments: list[Attachment] | None = None,
        *,
        input_text: str | None = None,
    ) -> Message:
        return cls(
            role="user",
            content=content,
            input_text=input_text,
            attachments=attachments or [],
        )

    @classmethod
    def assistant(
        cls,
        content: str = "",
        tool_calls: list[ToolCall] | None = None,
        *,
        reasoning_content: str | None = None,
        anthropic_content: list[dict[str, Any]] | None = None,
        responses_content: list[dict[str, Any]] | None = None,
        finish_reason: str | None = None,
        finish_detail: str | None = None,
    ) -> Message:
        return cls(
            role="assistant",
            content=content,
            tool_calls=tool_calls or [],
            reasoning_content=reasoning_content,
            anthropic_content=anthropic_content,
            responses_content=responses_content,
            finish_reason=finish_reason,
            finish_detail=finish_detail,
        )

    @classmethod
    def from_tool_result(cls, result: ToolResult) -> Message:
        return cls(
            role="tool",
            content=result.content,
            tool_call_id=result.call_id,
            name=result.name,
        )

    # --- wire format --------------------------------------------------
    def to_responses(
        self, *, attachment_modalities: frozenset[str] | None = None
    ) -> list[dict[str, Any]]:
        """Render ordered Responses input items, replaying native output intact."""
        if self.role == "assistant" and self.responses_content is not None:
            return deepcopy(self.responses_content)
        if self.role == "tool":
            return [
                {
                    "type": "function_call_output",
                    "call_id": self.tool_call_id,
                    "output": self.content,
                }
            ]

        # Reuse modality selection/fallbacks without duplicating ingest policy.
        content = self.to_openai(attachment_modalities=attachment_modalities)["content"]
        if isinstance(content, list):
            parts: list[dict[str, Any]] = []
            for part in content:
                if part["type"] == "text":
                    parts.append({"type": "input_text", "text": part["text"]})
                elif part["type"] == "image_url":
                    parts.append(
                        {
                            "type": "input_image",
                            "image_url": part["image_url"]["url"],
                            "detail": part["image_url"].get("detail", "auto"),
                        }
                    )
                elif part["type"] == "file":
                    parts.append({"type": "input_file", **part["file"]})
            content = parts
        items: list[dict[str, Any]] = []
        if content or self.role != "assistant":
            items.append({"role": self.role, "content": content})
        for call in self.tool_calls:
            items.append(
                {
                    "type": "function_call",
                    "call_id": call.id,
                    "name": call.name,
                    "arguments": call.invalid_arguments
                    if call.invalid_arguments is not None
                    else json.dumps(call.arguments),
                }
            )
        return items

    def to_anthropic(
        self,
        *,
        attachment_modalities: frozenset[str] | None = None,
    ) -> dict[str, Any]:
        """Render to an Anthropic Messages API message dict.

        System messages are returned with role="system" for the caller to
        extract. Tool results become content blocks with type="tool_result".
        """
        if self.role == "system":
            return {"role": "system", "content": self.content}

        if self.role == "assistant" and self.anthropic_content is not None:
            # Never reconstruct signed thinking from the plain reasoning text
            # or regroup interleaved thinking/text/tool blocks.
            return {"role": "assistant", "content": deepcopy(self.anthropic_content)}

        if self.role == "tool":
            return {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": self.tool_call_id,
                        "content": self.content,
                    }
                ],
            }

        content: str | list[dict[str, Any]] = self.content
        if self.role == "user" and self.attachments:
            modalities = (
                NATIVE_MODALITIES
                if attachment_modalities is None
                else attachment_modalities
            )
            parts: list[dict[str, Any]] = []
            fallback_chunks: list[str] = []

            for attachment in self.attachments:
                if attachment.kind not in modalities:
                    fallback_chunks.append(_fallback_block(attachment))
                    continue
                if attachment.kind == "image":
                    parts.append(
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": attachment.media_type,
                                "data": attachment.data,
                            },
                        }
                    )
                elif attachment.kind == "file":
                    parts.append(
                        {
                            "type": "document",
                            "source": {
                                "type": "base64",
                                "media_type": attachment.media_type,
                                "data": attachment.data,
                            },
                        }
                    )

            text = "\n\n".join(
                chunk for chunk in (self.content, *fallback_chunks) if chunk
            )
            if text:
                parts.insert(0, {"type": "text", "text": text})

            content = parts if parts else text

        msg: dict[str, Any] = {"role": self.role, "content": content}

        if self.tool_calls:
            # Anthropic expects tool_use blocks in content
            if isinstance(content, str):
                content = [{"type": "text", "text": content}] if content else []
            elif not isinstance(content, list):
                content = []

            for tc in self.tool_calls:
                content.append(
                    {
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.name,
                        "input": tc.arguments,
                    }
                )
            msg["content"] = content

        return msg

    def to_openai(
        self,
        *,
        attachment_modalities: frozenset[str] | None = None,
        include_reasoning: bool = False,
    ) -> dict[str, Any]:
        """Render to a chat-completions message dict.

        ``attachment_modalities`` narrows which attachment kinds may render as
        native media parts (``None`` = all). An attachment outside the set
        renders as text instead — its precomputed ``fallback_text`` when
        present, else a placeholder note — and when *no* native part remains
        the whole content collapses to a plain string, because text-only
        servers may reject a parts array outright.

        ``include_reasoning`` echoes ``reasoning_content`` on every assistant
        message — an empty string when none was recorded (legacy rows, another
        model's turns), since a reasoning-preserving provider rejects an
        assistant message that omits the field once tools are in play.
        """
        if self.role == "tool":
            return {
                "role": "tool",
                "tool_call_id": self.tool_call_id,
                "content": self.content,
            }
        content: str | list[dict[str, Any]] = self.content
        if self.role == "user" and self.attachments:
            modalities = (
                NATIVE_MODALITIES
                if attachment_modalities is None
                else attachment_modalities
            )
            native_parts: list[dict[str, Any]] = []
            fallback_chunks: list[str] = []
            for attachment in self.attachments:
                if attachment.kind not in modalities:
                    fallback_chunks.append(_fallback_block(attachment))
                    continue
                data_uri = f"data:{attachment.media_type};base64,{attachment.data}"
                if attachment.kind == "image":
                    native_parts.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": data_uri},
                        }
                    )
                else:
                    native_parts.append(
                        {
                            "type": "file",
                            "file": {
                                "filename": attachment.name
                                or _default_filename(attachment),
                                "file_data": data_uri,
                            },
                        }
                    )
            text = "\n\n".join(
                chunk for chunk in (self.content, *fallback_chunks) if chunk
            )
            if native_parts:
                parts: list[dict[str, Any]] = []
                if text:
                    parts.append({"type": "text", "text": text})
                parts.extend(native_parts)
                content = parts
            else:
                content = text
        msg: dict[str, Any] = {"role": self.role, "content": content}
        if include_reasoning and self.role == "assistant":
            msg["reasoning_content"] = self.reasoning_content or ""
        if self.tool_calls:
            msg["tool_calls"] = [tc.to_openai() for tc in self.tool_calls]
        return msg


def _fallback_block(attachment: Attachment) -> str:
    """Text stand-in for an attachment the model can't receive natively."""
    label = attachment.name or _default_filename(attachment)
    if attachment.fallback_text:
        if attachment.kind == "binary":
            # The binary fallback is itself a self-contained note (set at
            # ingest) pointing at the workspace copy — don't re-wrap it.
            return attachment.fallback_text
        header = (
            f"[contents of attached file {label!r} ({attachment.media_type}):]"
            if attachment.kind == "text"
            else f"[{attachment.kind} {label!r} ({attachment.media_type}) as text:]"
        )
        return f"{header}\n{attachment.fallback_text}"
    return (
        f"[{attachment.kind} {label!r} ({attachment.media_type}) is attached, "
        "but this model cannot receive it and no text fallback is available]"
    )


def _default_filename(attachment: Attachment) -> str:
    if attachment.kind == "text":
        return "attachment.txt"
    if attachment.kind == "binary":
        return "attachment.bin"
    if attachment.media_type == "application/pdf":
        return "attachment.pdf"
    subtype = (
        attachment.media_type.split("/", 1)[-1]
        if "/" in attachment.media_type
        else "bin"
    )
    return f"attachment.{subtype or 'bin'}"


def _validate_attachment_list(attachments: list[Attachment]) -> list[Attachment]:
    if len(attachments) > MAX_ATTACHMENTS:
        raise ValueError(
            f"too many attachments ({len(attachments)}; limit {MAX_ATTACHMENTS})"
        )
    try:
        total = sum(decoded_payload_size(attachment.data) for attachment in attachments)
    except Exception:
        raise ValueError("invalid attachment base64 data") from None
    if total > TOTAL_ATTACHMENT_MAX_BYTES:
        raise ValueError(
            f"attachments too large ({total} bytes; limit {TOTAL_ATTACHMENT_MAX_BYTES})"
        )
    known = supported_media_types()
    for attachment in attachments:
        # image/file must name a known native media type; text/binary carry a
        # free-form type already vetted by the per-attachment validator.
        if (
            attachment.kind in ("image", "file")
            and (attachment.kind, attachment.media_type) not in known
        ):
            raise ValueError(f"unsupported media type: {attachment.media_type!r}")
    return attachments


class Conversation(BaseModel):
    """An ordered list of messages. A thin convenience wrapper."""

    messages: list[Message] = Field(default_factory=list)

    def add(self, message: Message) -> None:
        self.messages.append(message)

    def to_openai(self) -> list[dict[str, Any]]:
        return [m.to_openai() for m in self.messages]

    def __len__(self) -> int:
        return len(self.messages)

    def __iter__(self) -> Iterator[Message]:  # type: ignore[override]
        return iter(self.messages)
