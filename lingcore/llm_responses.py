"""Native Responses transport with stateless, durable reasoning/tool replay.

Conversation state belongs to Message/SessionStore, not an API-side response
chain. Only completed output snapshots escape the stream boundary. Therefore
Stop, retries, Edit, compaction and resume all use the same retained history.
"""

from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncIterator
from copy import deepcopy
from typing import Any

import httpx
from openai import AsyncOpenAI

from lingcore._responses_output import StreamOutput
from lingcore._responses_sampling import responses_sampling, siwc_tool_choice
from lingcore.errors import LLMStreamError
from lingcore.llm import (
    _PENDING_CLOSES,
    LLMChunk,
    LLMClient,
    _close_quietly,
    _describe,
    _open_error_category,
    _ToolCallAccumulator,
)
from lingcore.llm_payload import (
    RequestTooLarge,
    check_request_bytes,
    open_media_request,
)
from lingcore.message import Message, ToolCall
from lingcore.usage import usage_from_responses


def _failure(code: str | None, *, siwc: bool = False) -> LLMStreamError:
    # Do not echo arbitrary provider messages containing submitted prompts.
    if code in {"context_length_exceeded", "model_context_window_exceeded"}:
        return LLMStreamError(
            "the context window was exhausted",
            retryable=False,
            finish_reason="model_context_window_exceeded",
        )
    transient = code == "server_error" or (code == "rate_limit_exceeded" and not siwc)
    return LLMStreamError(
        f"Responses request failed ({code or 'unknown error'})",
        retryable=transient,
        category="transient" if transient else "request",
    )


class ResponsesLLMClient(LLMClient):
    """Use /responses; share SDK connection, timeout and opening-retry policy."""

    async def _open_stream(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None
    ) -> Any:
        kwargs: dict[str, Any] = {
            **responses_sampling(self.sampling),
            "model": self.model,
            "input": messages,
            "stream": True,
            "store": False,
        }
        if getattr(self, "_siwc", False):
            if "prompt_cache_key" in kwargs:
                raise ValueError("SIWC does not support prompt_cache_key")
            if "tool_choice" in kwargs:
                kwargs["tool_choice"] = siwc_tool_choice(kwargs["tool_choice"])
        if tools:
            if getattr(self, "_siwc", False):
                namespace_tools = []
                for tool in tools:
                    if tool.get("type") != "function" or "function" not in tool:
                        raise ValueError("SIWC supports registered function tools only")
                    namespace_tools.append(
                        {
                            "type": "function",
                            "strict": False,
                            **deepcopy(tool["function"]),
                        }
                    )
                kwargs["tools"] = [
                    {
                        "type": "namespace",
                        "name": "lingcore",
                        "description": "Tools provided by the LingCore agent.",
                        "tools": namespace_tools,
                    }
                ]
            else:
                converted = []
                for tool in tools:
                    if tool.get("type") != "function" or "function" not in tool:
                        raise ValueError(
                            "Responses backend supports registered function tools only"
                        )
                    # Responses otherwise normalizes optional properties into
                    # required ones. LingCore validates its existing schemas itself.
                    converted.append(
                        {
                            "type": "function",
                            "strict": False,
                            **deepcopy(tool["function"]),
                        }
                    )
                kwargs["tools"] = converted
        if self._prompt_cache_key is not None and not getattr(self, "_siwc", False):
            kwargs["prompt_cache_key"] = self._prompt_cache_key
        check_request_bytes(kwargs, self.max_request_bytes)
        return await self._client.responses.create(**kwargs)

    async def stream(
        self, messages: list[Message], tools: list[dict[str, Any]] | None = None
    ) -> AsyncIterator[LLMChunk]:
        async def open_request(view: list[Message]) -> Any:
            wire = [
                item
                for message in view
                for item in message.to_responses(attachment_modalities=self._modalities)
            ]
            if getattr(self, "_siwc", False):
                for item in wire:
                    if item.get("role") == "system":
                        item["role"] = "developer"
                    if item.get("type") == "function_call":
                        item.setdefault("namespace", "lingcore")
                        name = item.get("name")
                        if isinstance(name, str) and name.startswith("lingcore."):
                            item["name"] = name.removeprefix("lingcore.")
            return await self._open_stream(wire, tools)

        try:
            stream = await open_media_request(messages, self._modalities, open_request)
        except RequestTooLarge:
            raise
        except Exception as exc:
            from lingcore.siwc import SIWCError

            raise LLMStreamError(
                f"request failed: {_describe(exc)}",
                retryable=False,
                category="configuration"
                if isinstance(exc, ValueError)
                else "auth"
                if getattr(self, "_siwc", False) and isinstance(exc, SIWCError)
                else _open_error_category(exc),
            ) from exc

        response: Any = None
        terminal: str | None = None
        items = StreamOutput()
        try:
            async for event in stream:
                kind = event.type
                if terminal is not None:
                    raise LLMStreamError(
                        "events after terminal response", retryable=True
                    )
                if kind in {"response.output_text.delta", "response.refusal.delta"}:
                    if delta := items.delta(event):
                        yield LLMChunk(text_delta=delta)
                elif kind in {
                    "response.output_item.added",
                    "response.output_item.done",
                }:
                    items.snapshot(event)
                elif kind in {
                    "response.function_call_arguments.delta",
                    "response.function_call_arguments.done",
                }:
                    items.argument_items.add(
                        (event.output_index, getattr(event, "item_id", None))
                    )
                elif kind in {
                    "response.completed",
                    "response.incomplete",
                    "response.failed",
                }:
                    response = event.response
                    terminal = kind
                elif kind == "error":
                    raise _failure(
                        getattr(event, "code", None),
                        siwc=getattr(self, "_siwc", False),
                    )
        except LLMStreamError:
            raise
        except Exception as exc:
            raise LLMStreamError(
                f"stream interrupted: {_describe(exc)}", retryable=True
            ) from exc
        finally:
            propagating = sys.exc_info()[1] is not None
            sink_error: Exception | None = None
            try:
                if response is not None:
                    self._report_usage(
                        getattr(response, "model", None),
                        getattr(response, "usage", None),
                    )
            except Exception as exc:
                sink_error = exc
            # A second cancellation must not strand the underlying connection.
            close_task = asyncio.ensure_future(_close_quietly(stream))
            _PENDING_CLOSES.add(close_task)
            close_task.add_done_callback(_PENDING_CLOSES.discard)
            await asyncio.shield(close_task)
            if sink_error is not None and not propagating:
                raise sink_error

        if terminal is None:
            raise LLMStreamError(
                "stream ended without a terminal response (response truncated)",
                retryable=True,
            )
        if getattr(response, "status", None) != terminal.removeprefix("response."):
            raise LLMStreamError(
                "terminal response status disagrees with event", retryable=True
            )
        if terminal == "response.failed":
            raise _failure(
                getattr(getattr(response, "error", None), "code", None),
                siwc=getattr(self, "_siwc", False),
            )
        completed = terminal == "response.completed"
        output = items.output(response, completed=completed)
        if suffix := items.remaining_text(output, completed=completed):
            yield LLMChunk(text_delta=suffix)
        # An incomplete snapshot can omit unfinished text already delivered
        # in deltas. Its declared limit/filter remains authoritative.
        if terminal == "response.incomplete":
            reason = getattr(
                getattr(response, "incomplete_details", None), "reason", None
            )
            raise LLMStreamError(
                "Responses output incomplete: " + str(reason),
                retryable=False,
                finish_reason="length" if reason == "max_output_tokens" else None,
                dropped_tool_calls=sum(
                    item["type"] == "function_call" for item in output
                ),
                category="request",
            )
        calls: list[ToolCall] = []
        call_ids: set[str] = set()
        for item in output:
            if item.get("status") not in {None, "completed"}:
                raise LLMStreamError(
                    "completed response contains an unfinished item", retryable=True
                )
            if item["type"] == "function_call":
                if (
                    not item.get("call_id")
                    or not item.get("name")
                    or not isinstance(item.get("arguments"), str)
                ):
                    raise LLMStreamError(
                        "function call is missing its identity", retryable=True
                    )
                if item["call_id"] in call_ids:
                    raise LLMStreamError(
                        "duplicate function call identity", retryable=True
                    )
                call_ids.add(item["call_id"])
                calls.append(
                    _ToolCallAccumulator(
                        id=item["call_id"],
                        name=(
                            item["name"].removeprefix("lingcore.")
                            if getattr(self, "_siwc", False)
                            else item["name"]
                        ),
                        args_fragments=[item["arguments"]],
                    ).build(cut_off=True)
                )
            elif item["type"] not in {"message", "reasoning"}:
                raise LLMStreamError(
                    "unsupported Responses output item",
                    retryable=False,
                    category="configuration",
                )
        yield LLMChunk(
            tool_calls=calls or None,
            finish_reason="tool_calls" if calls else "stop",
            responses_content=output,
        )

    def _report_usage(self, served_model: str | None, usage: Any) -> None:
        parsed = usage_from_responses(served_model or self.model, usage)
        if self.usage_sink is not None and parsed is not None:
            self.usage_sink(parsed)


class _SIWCAsyncOpenAI(AsyncOpenAI):
    async def _send_request(
        self,
        request: httpx.Request,
        *,
        stream: bool,
        **kwargs: Any,
    ) -> httpx.Response:
        response = await super()._send_request(request, stream=stream, **kwargs)
        if response.status_code == 429 and not response.is_closed:
            try:
                await response.aread()
            except BaseException:
                await response.aclose()
                raise
        return response

    def _should_retry(self, response: httpx.Response) -> bool:
        retry_header = response.headers.get("x-should-retry")
        if retry_header == "true":
            return True
        if retry_header == "false":
            return False
        if response.status_code == 429:
            try:
                payload = response.json()
            except (ValueError, httpx.ResponseNotRead):
                payload = None
            error = payload.get("error") if isinstance(payload, dict) else None
            code = error.get("code") if isinstance(error, dict) else error
            if code in {
                "rate_limit_exceeded",
                "usage_limit_reached",
                "usage_limit_exceeded",
                "insufficient_quota",
            }:
                return False
        return super()._should_retry(response)


class SIWCResponsesLLMClient(ResponsesLLMClient):
    """Responses transport configured for Sign in with ChatGPT constraints."""

    _openai_client_class = _SIWCAsyncOpenAI

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        if kwargs.get("prompt_cache_key") is not None:
            raise ValueError("SIWC does not support prompt_cache_key")
        self._siwc = True
        super().__init__(*args, **kwargs)
