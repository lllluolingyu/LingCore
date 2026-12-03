"""Wire-level request byte handling shared by Chat, Responses and Anthropic."""

import base64

import httpx
import httpx2
import pytest

from lingcore.errors import LLMStreamError
from lingcore.llm import LLMClient
from lingcore.llm_anthropic import AnthropicLLMClient
from lingcore.llm_responses import ResponsesLLMClient
from lingcore.message import Attachment, Message


@pytest.mark.parametrize(
    "client_type,transport",
    [(LLMClient, httpx), (ResponsesLLMClient, httpx), (AnthropicLLMClient, httpx2)],
)
async def test_provider_413_retries_a_smaller_request_once(client_type, transport):
    def photo(tag):
        return Attachment(
            kind="image",
            name=f"{tag}.png",
            media_type="image/png",
            data=base64.b64encode(b"\x89PNG\r\n\x1a\n" + tag.encode() * 512).decode(),
        )

    user, old, new = [photo(tag) for tag in ("user", "old", "new")]
    messages = [
        Message.user("question", [user]),
        Message(role="user", name="media", attachments=[old]),
        Message(role="user", name="media", attachments=[new]),
    ]
    bodies = []

    def reject(request):
        bodies.append(request.content)
        return transport.Response(
            413, json={"error": {"type": "request_too_large", "message": "too large"}}
        )

    async with transport.AsyncClient(transport=transport.MockTransport(reject)) as http:
        client = client_type("test", "test", http_client=http, max_retries=0)
        with pytest.raises(LLMStreamError):
            [c async for c in client.stream(messages)]
    first, retry = bodies
    assert len(retry) < len(first)
    assert old.data.encode() in first and old.data.encode() not in retry
    assert user.data.encode() in retry and new.data.encode() in retry
    assert messages[1].attachments == [old]


@pytest.mark.parametrize(
    "client_type,transport",
    [(LLMClient, httpx), (ResponsesLLMClient, httpx), (AnthropicLLMClient, httpx2)],
)
async def test_irreducible_request_fails_preflight_before_network(
    client_type, transport
):
    requests = []

    def reject(request):
        requests.append(request)
        return transport.Response(400)

    async with transport.AsyncClient(transport=transport.MockTransport(reject)) as http:
        client = client_type("test", "test", http_client=http, max_request_bytes=300)
        with pytest.raises(LLMStreamError, match="serialized model request"):
            [c async for c in client.stream([Message.user("長" * 1000)])]
    assert not requests
