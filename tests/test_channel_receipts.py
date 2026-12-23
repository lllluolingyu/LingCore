"""Native receipts are best effort and never generated for refused input."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

from lingcore.integrations.lark.application import SDKSender
from lingcore.integrations.lark.protocol import LarkResource
from lingcore.integrations.telegram.application import PTBSender, _normalize_message
from lingcore.integrations.telegram.protocol import TelegramFile, TelegramMessage
from tests.support import lark_bridge as lark
from tests.support import telegram_bridge as telegram


async def test_channel_adapters_target_the_incoming_message():
    bot = SimpleNamespace(set_message_reaction=AsyncMock())
    message = _normalize_message(
        SimpleNamespace(
            effective_message=SimpleNamespace(message_id=42, text="hello"),
            effective_chat=SimpleNamespace(id=11, type="private"),
            effective_user=SimpleNamespace(id=11),
            update_id=123,
        )
    )
    assert message is not None
    await PTBSender(bot).acknowledge(message)
    bot.set_message_reaction.assert_awaited_once_with(
        chat_id=11, message_id=42, reaction="👀"
    )
    channel = SimpleNamespace(
        add_reaction=AsyncMock(return_value=SimpleNamespace(success=True))
    )
    await SDKSender(channel).acknowledge(lark.message())
    channel.add_reaction.assert_awaited_once_with("om_1", "CheckMark")


async def test_telegram_acknowledges_once_after_attachment_validation(
    tmp_path, monkeypatch
):
    _, _, bridge = telegram._setup(tmp_path, monkeypatch)
    sender = telegram.FakeSender()
    sender.acknowledge = AsyncMock(side_effect=RuntimeError("reactions unavailable"))
    try:
        bad = TelegramMessage(
            1,
            11,
            11,
            "private",
            document=TelegramFile("missing", "a.txt"),
            message_id=1,
        )
        await bridge.handle_message(bad, sender)
        await telegram._finish(bridge)
        sender.acknowledge.assert_not_awaited()
        accepted = TelegramMessage(2, 11, 11, "private", text="hello", message_id=9)
        await bridge.handle_message(accepted, sender)
        await bridge.handle_message(accepted, sender)
        await telegram._finish(bridge)
        sender.acknowledge.assert_awaited_once_with(accepted)
        assert "reply" in sender.messages.values()
    finally:
        await bridge.shutdown()


async def test_lark_slow_reaction_never_delays_reply_or_shutdown(tmp_path, monkeypatch):
    _, _, bridge, sender = lark.setup_bridge(tmp_path, monkeypatch)
    entered = asyncio.Event()
    cancelled = asyncio.Event()

    async def slow(_message):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    sender.acknowledge = AsyncMock(side_effect=slow)
    try:
        await bridge.handle_message(
            lark.message(resources=(LarkResource("missing", "file", "a.txt"),))
        )
        await lark.finish(bridge)
        sender.acknowledge.assert_not_awaited()
        sender.sent_event.clear()
        request = lark.message("om_2", text="/compact")
        await bridge.handle_message(request)
        await bridge.handle_message(request)
        await asyncio.wait_for(entered.wait(), 1)
        await asyncio.wait_for(sender.sent_event.wait(), 1)
        sender.acknowledge.assert_awaited_once_with(request)
        assert not cancelled.is_set()
    finally:
        await asyncio.wait_for(bridge.shutdown(), 1)
    assert cancelled.is_set()
