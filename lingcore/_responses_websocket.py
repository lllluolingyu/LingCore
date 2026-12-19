"""One reusable Responses socket per client, with one request in flight."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import httpx
from openai import AsyncOpenAI
from openai._models import FinalRequestOptions
from openai.resources.responses.responses import AsyncResponsesConnection
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import InvalidHandshake, InvalidProxy, InvalidStatus
from websockets.protocol import State

from lingcore.errors import LLMStreamError
from lingcore.llm import _MAX_CONNECT_SECONDS, _start_close
from lingcore.llm_payload import DEFAULT_REQUEST_BYTES, serialize_request

_TERMINAL = {"response.completed", "response.failed", "response.incomplete", "error"}


class _Connect(connect):
    # Never forward a bearer token or custom headers to a redirect target.
    def process_redirect(self, exc: Exception) -> Exception:
        return exc


async def _headers(client: AsyncOpenAI, kwargs: dict[str, Any]) -> httpx.Headers:
    # The SDK resolves async keys automatically only on its HTTP path.
    await client._refresh_api_key()
    headers = httpx.Headers(client.auth_headers)
    if client.organization:
        headers["OpenAI-Organization"] = client.organization
    if client.project:
        headers["OpenAI-Project"] = client.project
    headers.update(client._custom_headers)
    headers.update(kwargs.get("extra_headers") or {})
    if any(
        not key.isprintable() or not value.isprintable()
        for key, value in headers.items()
    ):
        raise ValueError("invalid Responses WebSocket header")
    return headers


class ResponsesWebSocket:
    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._socket: ClientConnection | None = None
        self._handshake: tuple[httpx.URL, httpx.Headers] | None = None
        self._unsupported = False
        self._closed = False

    async def aclose(self) -> None:
        # Never wait for the stream lock here. A consumer may be blocked in recv().
        self._closed = True
        await self._disconnect()

    async def _disconnect(self) -> None:
        socket, self._socket = self._socket, None
        self._handshake = None
        if socket is not None:
            await asyncio.shield(_start_close(socket))

    async def _ensure_open(self, client: AsyncOpenAI) -> None:
        if self._closed or client.is_closed():
            # A handshake can finish after aclose() has already returned.
            await self._disconnect()
            raise ValueError("Responses client is closed")

    async def open(
        self, client: AsyncOpenAI, kwargs: dict[str, Any], limit: int
    ) -> AsyncIterator[Any] | None:
        """Return None for HTTP fallback only before sending response.create."""
        await self._ensure_open(client)
        if self._unsupported:
            return None
        frame = dict(kwargs, type="response.create")
        del frame["stream"]
        data = serialize_request(frame, limit)
        timeout = kwargs.get("timeout") or client.timeout
        if not isinstance(timeout, httpx.Timeout):
            timeout = httpx.Timeout(timeout)

        await self._lock.acquire()
        try:
            socket = await self._connect(client, kwargs, timeout)
            await self._ensure_open(client)
            if socket is not None:
                # The iterator owns the lock through completion or aclose().
                return self._events(socket, data, timeout)
        except BaseException:
            self._lock.release()
            raise
        self._lock.release()
        return None

    async def _connect(
        self, client: AsyncOpenAI, kwargs: dict[str, Any], timeout: httpx.Timeout
    ) -> ClientConnection | None:
        base = client.base_url
        if base.scheme not in {"http", "https"}:
            raise ValueError("Responses base_url must use http or https")
        url = base.copy_with(
            scheme="wss" if base.scheme == "https" else "ws",
            path=base.path.rstrip("/") + "/responses",
        ).copy_merge_params(kwargs.get("extra_query") or {})

        # A prior caller may have disabled upgrades while we waited for the lock.
        if self._unsupported:
            return None
        for attempt in range(client.max_retries + 1):
            await self._ensure_open(client)
            # Recheck credentials before reuse and after every retry delay.
            headers = await _headers(client, kwargs)
            if (
                self._socket is not None
                and self._socket.state is State.OPEN
                and self._handshake == (url, headers)
            ):
                return self._socket
            await self._disconnect()
            await self._ensure_open(client)
            try:
                self._socket = await _Connect(
                    str(url),
                    additional_headers=headers,
                    user_agent_header=client.user_agent,
                    open_timeout=min(
                        timeout.connect or _MAX_CONNECT_SECONDS, _MAX_CONNECT_SECONDS
                    ),
                    close_timeout=1,
                    max_size=DEFAULT_REQUEST_BYTES,
                )
            except InvalidStatus as exc:
                status = exc.response.status_code
                if status in {200, 400, 404, 405, 426, 501}:
                    self._unsupported = True
                    return None
                # Preserve the SDK's retry hints and SIWC's quota policy for
                # upgrade rejections. Do not expose the server's error body.
                response = httpx.Response(
                    status,
                    headers=list(exc.response.headers.raw_items()),
                    # websockets can return a bytearray, which HTTPX would
                    # otherwise treat as an unread streaming response.
                    content=bytes(exc.response.body),
                    request=httpx.Request("GET", url),
                )
                if attempt >= client.max_retries or not client._should_retry(response):
                    raise client._make_status_error(
                        f"WebSocket upgrade failed (HTTP {status})",
                        body=None,
                        response=response,
                    ) from exc
                delay = client._calculate_retry_timeout(
                    client.max_retries - attempt,
                    FinalRequestOptions.construct(method="get", url=str(url)),
                    response.headers,
                )
                await asyncio.sleep(delay)
            except (InvalidProxy, ImportError):
                # Missing SOCKS support or an unusable proxy. Leave routing to
                # HTTPX and never expose the proxy URL in a rendered exception.
                self._unsupported = True
                return None
            except (OSError, InvalidHandshake):
                # A transient connection failure doesn't disable future upgrades.
                return None
            else:
                self._handshake = url, headers
                return self._socket
        raise AssertionError("unreachable")

    async def _events(
        self, socket: ClientConnection, data: str, timeout: httpx.Timeout
    ) -> AsyncIterator[Any]:
        # Reuse the SDK's typed event parser, without its reconnect/send queue.
        # Only the agent loop can retry once a generation may have started.
        connection = AsyncResponsesConnection(socket)
        complete = False
        try:
            async with asyncio.timeout(timeout.write):
                await socket.send(data)
            while True:
                async with asyncio.timeout(timeout.read):
                    event = await connection.recv()
                yield event
                if event.type in _TERMINAL:
                    complete = event.type == "response.completed"
                    break
        except Exception as exc:
            raise LLMStreamError(
                f"Responses WebSocket interrupted ({type(exc).__name__})",
                retryable=True,
            ) from exc
        finally:
            try:
                # Stop, an abandoned iterator, or a broken stream may leave
                # unread frames. Never let the next request consume them.
                if not complete:
                    await self._disconnect()
            finally:
                self._lock.release()
