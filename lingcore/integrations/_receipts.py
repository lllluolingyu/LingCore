"""Optional native acknowledgements for channel-owned user messages."""

from __future__ import annotations

import asyncio
import logging

_LOG = logging.getLogger(__name__)


def acknowledge(
    sender: object, message: object, tasks: set[asyncio.Task[None]]
) -> None:
    """Mark an admitted input without putting reaction I/O on the reply path."""
    react = getattr(sender, "acknowledge", None)
    if react is None or not getattr(message, "message_id", None):
        return

    async def send() -> None:
        try:
            async with asyncio.timeout(3):
                await react(message)
        except Exception as exc:
            # Reactions may be disabled. Never log token-bearing SDK errors.
            _LOG.debug("Delivery reaction unavailable: %s", type(exc).__name__)

    task = asyncio.create_task(send(), name="lingcore-receipt")
    tasks.add(task)
    task.add_done_callback(tasks.discard)
