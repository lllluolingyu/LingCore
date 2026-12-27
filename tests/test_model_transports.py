"""Switch actual SDK adapters against local, deterministic HTTP transports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import httpx2
import pytest
from anthropic import AsyncAnthropic
from openai import AsyncOpenAI

from lingcore.agent import Agent
from lingcore.config import AgentProfile
from lingcore.events import Final
from lingcore.llm import LLMClient
from tests.support.llm_anthropic import _SSEBody, _start, _stop, _text, _thinking


def _openai_reply(responses: bool) -> bytes:
    if responses:
        event = {
            "type": "response.completed",
            "sequence_number": 1,
            "response": {
                "id": "resp_1",
                "object": "response",
                "created_at": 1234,
                "status": "completed",
                "model": "test-responses",
                "output": [
                    {
                        "type": "reasoning",
                        "id": "rs_1",
                        "summary": [],
                        "encrypted_content": "responses-private",
                    },
                    {
                        "type": "message",
                        "id": "msg_1",
                        "role": "assistant",
                        "status": "completed",
                        "content": [
                            {
                                "type": "output_text",
                                "text": "responses-visible",
                                "annotations": [],
                            }
                        ],
                    },
                ],
            },
        }
        return f"event: response.completed\ndata: {json.dumps(event)}\n\n".encode()
    chunk = {
        "id": "chat_1",
        "model": "test-chat",
        "object": "chat.completion.chunk",
        "created": 1234,
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "delta": {
                    "content": "chat-visible",
                    "reasoning_content": "chat-private",
                },
            }
        ],
    }
    return f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()


async def test_flash_sends_the_selected_effort_in_chat_completions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[dict[str, Any]] = []

    def record(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_openai_reply(False),
        )

    def sdk(**kwargs: Any) -> AsyncOpenAI:
        client = httpx.AsyncClient(transport=httpx.MockTransport(record))
        return AsyncOpenAI(http_client=client, **kwargs)

    monkeypatch.setattr(LLMClient, "_openai_client_class", staticmethod(sdk))
    (tmp_path / "config.yaml").write_text("llm: {ref: builtin/deepseek}\n")
    (tmp_path / ".env").write_text(
        "LINGCORE_MODEL=deepseek-flash\nLINGCORE_REASONING_EFFORT=xhigh\n"
        "LINGCORE_BASE_URL=https://gateway.example/v1\n"
        "LINGCORE_API_KEY_ENV=TEST_KEY\nTEST_KEY=fixture\n"
    )
    async with Agent.from_profile(AgentProfile.load(tmp_path)) as agent:
        for level in (None, "low", "max", "high"):
            if level:
                await agent.switch_model("default", level)
            events = [event async for event in agent.run("continue")]
            assert isinstance(events[-1], Final)
    assert [r["reasoning_effort"] for r in requests] == ["high", "low", "max", "high"]
    assert all(
        r["model"] == "deepseek-flash" and r["temperature"] == 0.6 for r in requests
    )


async def test_adapter_switch_effort_and_native_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[dict[str, Any]] = []
    headers = {"content-type": "text/event-stream"}

    def openai(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            headers=headers,
            content=_openai_reply(request.url.path.endswith("/responses")),
        )

    def anthropic(request: httpx2.Request) -> httpx2.Response:
        requests.append(json.loads(request.content))
        body = _SSEBody(
            [
                _start(),
                *_thinking(0, ["anthropic-private"], ["signed-block"]),
                *_text("anthropic-visible", index=1),
                *_stop(),
            ]
        )
        return httpx2.Response(200, headers=headers, stream=body)

    def openai_sdk(**kwargs: Any) -> AsyncOpenAI:
        client = httpx.AsyncClient(transport=httpx.MockTransport(openai))
        return AsyncOpenAI(http_client=client, **kwargs)

    def anthropic_sdk(**kwargs: Any) -> AsyncAnthropic:
        client = httpx2.AsyncClient(transport=httpx2.MockTransport(anthropic))
        return AsyncAnthropic(http_client=client, **kwargs)

    monkeypatch.setattr(LLMClient, "_openai_client_class", staticmethod(openai_sdk))
    monkeypatch.setattr("lingcore.llm_anthropic.AsyncAnthropic", anthropic_sdk)
    (tmp_path / "config.yaml").write_text("""
llm:
  select: responses
  options:
    responses:
      backend: openai-responses
      model: test-responses
      effort: {select: low, options: [low, high]}
    messages:
      model: test-messages
      backend: anthropic
      preserve_reasoning: true
      effort: {select: small, options: {small: 1024, large: 2048}}
    chat:
      model: test-chat
      preserve_reasoning: true
      effort: {select: low, options: [low, high]}
    other: {model: second-responses, backend: openai-responses}
""")

    async with Agent.from_profile(AgentProfile.load(tmp_path)) as agent:
        for name, effort in [
            ("responses", "high"),
            ("messages", "large"),
            ("chat", "high"),
            ("other", None),
            ("responses", None),
            ("messages", None),
            ("chat", None),
        ]:
            await agent.switch_model(name, effort, confirm_history=True)
            events = [event async for event in agent.run("continue")]
            assert isinstance(events[-1], Final), events[-1]
    assert len(requests) == 7
    assert requests[0]["reasoning"]["effort"] == "high"
    assert requests[1]["thinking"] == {"type": "enabled", "budget_tokens": 2048}
    assert requests[2]["reasoning_effort"] == "high"
    for index, item in enumerate(requests):
        body = json.dumps(item)
        for i, family in enumerate(("responses", "anthropic", "chat")):
            assert (family + "-visible" in body) == (index > i)
            assert (family + "-private" in body) == (index == i + 4)
        assert ("signed-block" in body) == (index == 5)
        assert "replay_scope" not in body
