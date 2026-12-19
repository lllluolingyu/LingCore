"""Exercise Responses upgrades, real frames and HTTP fallback on loopback."""

from __future__ import annotations

import asyncio
import json
from contextlib import aclosing, asynccontextmanager
from types import SimpleNamespace

import httpx
import pytest
from websockets.asyncio.server import serve

from lingcore.agent import Agent
from lingcore.config import AgentProfile, LLMCfg
from lingcore.errors import LLMStreamError
from lingcore.events import Final, StreamRetry, ToolCallStarted
from lingcore.llm_payload import RequestTooLarge
from lingcore.llm_responses import ResponsesLLMClient, SIWCResponsesLLMClient
from lingcore.message import Message
from lingcore.sessions import SessionStore
from tests.test_llm_responses import Body, call, delta, message, reasoning, terminal


@asynccontextmanager
async def server(*turns, rejections=()):
    upgrades, frames, connections = [], [], []

    def handshake(socket, request):
        upgrades.append(request)
        if len(upgrades) <= len(rejections):
            status, body = rejections[len(upgrades) - 1]
            response = socket.respond(status, body)
            response.headers["retry-after-ms"] = "1"
            return response

    async def handle(socket):
        connections.append(socket)
        async for packet in socket:
            frames.append(json.loads(packet))
            for event in turns[len(frames) - 1]:
                if event == "drop":
                    await socket.close()
                    return
                if event == "stall":
                    await socket.wait_closed()
                    return
                await socket.send(json.dumps(event))

    async with serve(handle, "127.0.0.1", 0, process_request=handshake) as listener:
        port = listener.sockets[0].getsockname()[1]
        async with asyncio.timeout(10):
            yield f"http://127.0.0.1:{port}/proxy/v1", upgrades, frames, connections


def profile_for(url, tmp_path):
    return AgentProfile(
        llm={
            "model": "alias",
            "backend": "openai-responses",
            "transport": "websocket",
            "base_url": url,
            "send_session_id": True,
            "send_prompt_cache_key": True,
            "sampling": {
                "reasoning_effort": "high",
                "extra_headers": {"x-gateway": "one", "X-Session-Id": "old"},
                "extra_query": {"version": "test"},
                "extra_body": {"vendor": "value"},
            },
        },
        tools=["read_file"],
        workspace=str(tmp_path),
    )


async def test_agent_reuses_connection_for_tools_and_turns_then_resumes(tmp_path):
    (tmp_path / "a.txt").write_text("hello")
    output = [reasoning(), call()]
    async with server(
        [terminal(output)],
        [delta("do"), terminal([message()])],
        [terminal([message("again")])],
        [terminal([message("resumed")])],
    ) as (url, upgrades, frames, sockets):
        profile = profile_for(url, tmp_path)
        with SessionStore(tmp_path / "sessions.db") as store:
            async with Agent.from_profile(profile, session_store=store) as agent:
                sid = agent.tool_ctx.session_id
                events = [event async for event in agent.run("read a.txt")]
                assert events[-1] == Final("done")
                assert sum(isinstance(e, ToolCallStarted) for e in events) == 1
                assert [e async for e in agent.run("continue")][-1] == Final("again")
                assert len(sockets) == 1
                assert frames[1]["input"][-3:-1] == output
                assert frames[1]["input"][-1]["output"] == "1\thello"
            await sockets[0].wait_closed()
            assert agent.llm._client.is_closed()
            async with Agent.from_profile(
                profile, session_store=store, session_id=sid
            ) as resumed:
                assert [e async for e in resumed.run("resume")][-1] == Final("resumed")
                assert frames[3]["input"][:-2] == frames[2]["input"]

        assert len(upgrades) == 2 and len(frames) == 4
        for request in upgrades:
            assert request.path == "/proxy/v1/responses?version=test"
            assert request.headers["Authorization"] == "Bearer lingcore-no-key"
            assert request.headers["x-session-id"] == sid
            assert request.headers["x-gateway"] == "one"
        for frame in frames:
            assert frame["type"] == "response.create"
            assert frame["store"] is False and frame["prompt_cache_key"] == sid
            assert frame["reasoning"] == {"effort": "high"}
            assert frame["include"] == ["reasoning.encrypted_content"]
            assert frame["vendor"] == "value"
            assert frame["tools"][0]["name"] == "read_file"
            assert not frame.keys() & {
                "stream",
                "previous_response_id",
                "extra_query",
                "extra_headers",
                "extra_body",
                "timeout",
                "x-session-id",
                "session_id",
            }


async def test_siwc_rechecks_token_and_preserves_usage_and_namespaces(monkeypatch):
    monkeypatch.setenv("OPENAI_ORG_ID", "ambient")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "ambient")
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "X-Other: ambient")
    tokens = iter(["first", "first", "second"])

    async def key():
        return next(tokens)

    usage = []
    async with server(*[[terminal([message()])]] * 3) as (url, upgrades, frames, _):
        async with aclosing(
            SIWCResponsesLLMClient(
                "model",
                key,
                base_url=url,
                transport="websocket",
                session_id="session",
                usage_sink=usage.append,
            )
        ) as client:
            for _ in range(3):
                chunks = [
                    c
                    async for c in client.stream(
                        [Message.system("instruction"), Message.user("hi")],
                        [{"type": "function", "function": {"name": "read_file"}}],
                    )
                ]
                assert chunks[-1].finish_reason == "stop"
        assert [r.headers["Authorization"] for r in upgrades] == [
            "Bearer first",
            "Bearer second",
        ]
        for request in upgrades:
            assert request.headers["x-session-id"] == "session"
            assert not {"openai-organization", "openai-project", "x-other"} & set(
                request.headers
            )
        assert [u.cached_input_tokens for u in usage] == [12, 12, 12]
        for frame in frames:
            assert frame["tools"][0]["type"] == "namespace"
            assert frame["input"][0]["role"] == "developer"
            assert "prompt_cache_key" not in frame


async def test_dropped_stream_retries_on_fresh_socket_with_same_ephemeral_id(tmp_path):
    async with server([delta("partial"), "drop"], [terminal([message()])]) as (
        url,
        upgrades,
        frames,
        _,
    ):
        async with Agent.from_profile(profile_for(url, tmp_path)) as agent:
            events = [e async for e in agent.run("go")]
            assert events[-1] == Final("done")
            assert sum(isinstance(e, StreamRetry) for e in events) == 1
        assert len(upgrades) == 2 and frames[0] == frames[1]
        for request in upgrades:
            assert request.headers["x-session-id"] == frames[0]["prompt_cache_key"]


async def test_concurrent_consumers_do_not_interleave_frames():
    async with server(
        [delta("one"), terminal([message("one")])],
        [terminal([message("two")])],
    ) as (url, upgrades, frames, _):
        async with aclosing(
            ResponsesLLMClient("model", "key", base_url=url, transport="websocket")
        ) as client:
            first = client.stream([Message.user("first")])
            assert (await anext(first)).text_delta == "one"
            second = client.stream([Message.user("second")])
            waiting = asyncio.create_task(anext(second))
            await asyncio.sleep(0)
            assert not waiting.done()
            assert (await anext(first)).finish_reason == "stop"
            assert (await waiting).text_delta == "two"
            assert (await anext(second)).finish_reason == "stop"
            await first.aclose()
            await second.aclose()
        assert len(upgrades) == 1
        assert "x-session-id" not in upgrades[0].headers
        assert [frame["input"][0]["content"] for frame in frames] == ["first", "second"]


async def test_profile_opt_in_per_client_and_ephemeral_session_isolation(tmp_path):
    profile = AgentProfile(
        llm={"model": "main", "modalities": [], "send_session_id": True},
        media_fallback={"image": {"model": "vision"}},
        output_rewrite={
            "enabled": True,
            "llm": {
                "model": "rewrite",
                "backend": "openai-responses",
                "transport": "websocket",
                "send_session_id": True,
            },
        },
        workspace=str(tmp_path),
    )
    async with Agent.from_profile(profile) as agent:
        sid = agent.llm.session_id
        assert sid and agent.tool_ctx.session_id is None
        assert agent.media_adapter.vision.session_id is None
        assert agent.output_rewriter.client.session_id == sid
    assert agent.media_adapter.vision._client.is_closed()
    assert agent.output_rewriter.client._client.is_closed()
    async with Agent.from_profile(profile) as other:
        assert other.llm.session_id != sid


@pytest.mark.parametrize("stop", ["cancel", "timeout", "close"])
async def test_interrupted_request_discards_socket(stop):
    async with server([delta("partial"), "stall"], [terminal([message()])]) as (
        url,
        upgrades,
        frames,
        sockets,
    ):
        async with aclosing(
            ResponsesLLMClient(
                "model", "key", base_url=url, transport="websocket", timeout=0.5
            )
        ) as client:
            stream = client.stream([])
            assert (await anext(stream)).text_delta == "partial"
            if stop == "cancel":
                task = asyncio.create_task(anext(stream))
                await asyncio.sleep(0)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            elif stop == "timeout":
                with pytest.raises(LLMStreamError, match="TimeoutError") as error:
                    await anext(stream)
                assert error.value.retryable
            else:
                await stream.aclose()
            await sockets[0].wait_closed()
            assert [c async for c in client.stream([])][-1].finish_reason == "stop"
        assert len(upgrades) == len(frames) == 2


async def test_second_cancellation_does_not_abort_socket_cleanup(monkeypatch):
    async with server([delta("partial"), "stall"], [terminal([message()])]) as (
        url,
        upgrades,
        _,
        sockets,
    ):
        async with aclosing(
            ResponsesLLMClient("model", "key", base_url=url, transport="websocket")
        ) as client:
            stream = client.stream([])
            assert (await anext(stream)).text_delta == "partial"
            socket = client._websocket._socket
            close = socket.close
            closing, release = asyncio.Event(), asyncio.Event()

            async def delayed_close():
                closing.set()
                await release.wait()
                await close()

            monkeypatch.setattr(socket, "close", delayed_close)
            task = asyncio.create_task(anext(stream))
            await asyncio.sleep(0)
            task.cancel()
            await closing.wait()
            task.cancel()
            try:
                with pytest.raises(asyncio.CancelledError):
                    await task
            finally:
                release.set()
            await sockets[0].wait_closed()
            assert [c async for c in client.stream([])][-1].finish_reason == "stop"
        assert len(upgrades) == 2


async def test_close_during_upgrade_disposes_late_socket_and_prevents_reopening():
    started, release, disconnected = asyncio.Event(), asyncio.Event(), asyncio.Event()
    upgrades, frames = [], []

    async def handshake(socket, request):
        upgrades.append(request)
        started.set()
        await release.wait()

    async def handle(socket):
        async for frame in socket:
            frames.append(frame)
            await socket.send(json.dumps(terminal([message()])))
        disconnected.set()

    async with serve(handle, "127.0.0.1", 0, process_request=handshake) as listener:
        url = f"http://127.0.0.1:{listener.sockets[0].getsockname()[1]}/v1"
        async with (
            asyncio.timeout(5),
            aclosing(
                ResponsesLLMClient("model", "key", base_url=url, transport="websocket")
            ) as client,
        ):
            pending = asyncio.create_task(anext(client.stream([])))
            await started.wait()
            try:
                await client.aclose()
            finally:
                release.set()
            with pytest.raises(LLMStreamError, match="closed") as error:
                await pending
            assert not error.value.retryable
            await disconnected.wait()
            with pytest.raises(LLMStreamError, match="closed"):
                await anext(client.stream([]))
            assert len(upgrades) == 1 and not frames


@pytest.mark.parametrize("proxy", ["socks5://127.0.0.1:1080", "ftp://a:private@proxy"])
async def test_unusable_websocket_proxy_falls_back_once(monkeypatch, proxy):
    queries, requests = [], []

    def get_proxy(uri):
        queries.append(uri)
        return proxy

    async def missing_socks(*args, **kwargs):
        raise ImportError("python-socks is required to use a SOCKS proxy")

    def fallback(request):
        requests.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=Body([terminal([message()])]),
        )

    monkeypatch.setattr("websockets.asyncio.client.get_proxy", get_proxy)
    monkeypatch.setattr("websockets.asyncio.client.connect_socks_proxy", missing_socks)
    async with aclosing(
        ResponsesLLMClient(
            "model",
            "key",
            base_url="https://example.invalid/v1",
            transport="websocket",
            session_id="stable",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(fallback)),
        )
    ) as client:
        for _ in range(2):
            assert [c async for c in client.stream([])][-1].finish_reason == "stop"
    assert len(queries) == 1 and len(requests) == 2
    assert all(r.headers["x-session-id"] == "stable" for r in requests)


async def test_rejected_upgrade_falls_back_before_send_and_remembers_http():
    http_requests = []

    def fallback(request):
        http_requests.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=Body([terminal([message()])]),
        )

    async with server(rejections=[(426, "unsupported")]) as (url, upgrades, frames, _):
        async with aclosing(
            ResponsesLLMClient(
                "model",
                "key",
                base_url=url,
                transport="websocket",
                session_id="stable",
                http_client=httpx.AsyncClient(transport=httpx.MockTransport(fallback)),
            )
        ) as client:
            for _ in range(2):
                assert [c async for c in client.stream([])][-1].finish_reason == "stop"
        assert len(upgrades) == 1 and not frames
        assert upgrades[0].headers["x-session-id"] == "stable"
        assert len(http_requests) == 2
        for request in http_requests:
            assert request.headers["x-session-id"] == "stable"
            body = json.loads(request.content)
            assert body["stream"] is True and "type" not in body


@pytest.mark.parametrize("status, category", [(401, "auth"), (429, "transient")])
async def test_siwc_does_not_retry_rejected_credentials_or_plan_limits(
    status, category
):
    body = '{"error":{"code":"usage_limit_reached","message":"private"}}'
    async with server(rejections=[(status, body)]) as (url, upgrades, frames, _):
        async with aclosing(
            SIWCResponsesLLMClient(
                "model", "key", base_url=url, transport="websocket", max_retries=2
            )
        ) as client:
            with pytest.raises(LLMStreamError) as error:
                [c async for c in client.stream([])]
        assert len(upgrades) == 1 and not frames
        assert not error.value.retryable and error.value.category == category
        assert "private" not in str(error.value)


async def test_transient_handshake_and_nested_error_event():
    tokens = iter(["before-backoff", "refreshed"])

    async def key():
        return next(tokens)

    async with server(
        [{"type": "error", "error": {"code": "context_length_exceeded"}}],
        rejections=[(503, "temporarily unavailable")],
    ) as (url, upgrades, frames, _):
        async with aclosing(
            SIWCResponsesLLMClient(
                "model", key, base_url=url, transport="websocket", max_retries=1
            )
        ) as client:
            with pytest.raises(LLMStreamError) as error:
                [c async for c in client.stream([])]
        assert len(upgrades) == 2 and len(frames) == 1
        assert [r.headers["Authorization"] for r in upgrades] == [
            "Bearer before-backoff",
            "Bearer refreshed",
        ]
        assert error.value.finish_reason == "model_context_window_exceeded"
        assert not error.value.retryable


@pytest.mark.parametrize(
    "client_type,status,code,category,retryable",
    [
        (ResponsesLLMClient, 401, None, "auth", False),
        (ResponsesLLMClient, 404, None, "configuration", False),
        (ResponsesLLMClient, None, "model_not_found", "configuration", False),
        (ResponsesLLMClient, 408, None, "transient", True),
        (ResponsesLLMClient, 409, None, "transient", True),
        (ResponsesLLMClient, 429, None, "transient", True),
        (ResponsesLLMClient, 429, "rate_limit_exceeded", "transient", True),
        (ResponsesLLMClient, 429, "insufficient_quota", "transient", False),
        (SIWCResponsesLLMClient, 429, "temporary_rate_limit", "transient", True),
        (SIWCResponsesLLMClient, 429, "rate_limit_exceeded", "transient", False),
        (SIWCResponsesLLMClient, 429, "usage_limit_reached", "transient", False),
        (SIWCResponsesLLMClient, 429, "usage_limit_exceeded", "transient", False),
        (SIWCResponsesLLMClient, 429, "insufficient_quota", "transient", False),
    ],
)
async def test_in_band_error_on_reused_socket(
    client_type, status, code, category, retryable
):
    failure = {
        "type": "error",
        "status": status,
        "error": {"code": code, "message": "private"},
    }
    async with server([terminal([message()])], [failure]) as (url, upgrades, frames, _):
        async with aclosing(
            client_type("model", "key", base_url=url, transport="websocket")
        ) as client:
            assert [c async for c in client.stream([])][-1].finish_reason == "stop"
            with pytest.raises(LLMStreamError) as error:
                [c async for c in client.stream([])]
        assert len(upgrades) == 1 and len(frames) == 2
        assert error.value.category == category
        assert error.value.retryable is retryable
        assert "private" not in str(error.value)


async def test_typed_nested_error_code(monkeypatch):
    async def events():
        yield SimpleNamespace(
            type="error", error=SimpleNamespace(code="model_not_found")
        )

    async def open_stream(messages, tools):
        return events()

    async with aclosing(ResponsesLLMClient("model", "key")) as client:
        monkeypatch.setattr(client, "_open_stream", open_stream)
        with pytest.raises(LLMStreamError) as error:
            [c async for c in client.stream([])]
    assert error.value.category == "configuration"


async def test_request_size_checked_before_connecting():
    async with server() as (url, upgrades, frames, _):
        async with aclosing(
            ResponsesLLMClient(
                "model",
                "key",
                base_url=url,
                transport="websocket",
                max_request_bytes=150,
            )
        ) as client:
            with pytest.raises(RequestTooLarge):
                [c async for c in client.stream([Message.user("長" * 100)])]
        assert not upgrades and not frames


def test_websocket_requires_responses_and_controls_frame_fields():
    assert LLMCfg(model="m").transport == "http"
    assert not LLMCfg(model="m").send_session_id
    for backend in ("openai", "anthropic"):
        with pytest.raises(ValueError, match="transport"):
            LLMCfg(model="m", backend=backend, transport="websocket")
    for field in ("type", "generate", "stream_id", "previous_response_id", "stream"):
        with pytest.raises(ValueError, match="cannot override"):
            LLMCfg(
                model="m",
                backend="openai-responses",
                transport="websocket",
                sampling={"extra_body": {field: "invalid"}},
            )
