"""Interactive client for the Home console's text and approval frames."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import ExitStack
from functools import partial
from typing import TYPE_CHECKING

from rich.text import Text

from lingcore.events import UsageReported
from lingcore.io._cli.attachments import _parse_attachments
from lingcore.io._cli.editor import _InputCompleter
from lingcore.io._cli.status import show_status
from lingcore.io.cli import CLIFrontend
from lingcore.plugins.commands import discover_commands
from lingcore.session_commands import SESSION_COMMANDS, SessionStatus
from lingcore.usage import TokenUsage

if TYPE_CHECKING:
    from lingcore.config import AgentProfile


async def interactive_chat(
    frames: AsyncIterator[tuple[str, str]],
    writer: asyncio.StreamWriter,
    profile: AgentProfile | None,
    principal: str = "owner",
) -> bool:
    """Use the regular editor on capable terminals. Return False for plain I/O."""
    cli = CLIFrontend(agent_name="home", model=profile.llm.model if profile else None)
    if not cli._rich_prompt:
        return False
    # Commands run on the daemon. Attachments are read on the client.
    builtins = [
        "/sessions",
        "/new",
        "/resume",
        "/fork",
        *SESSION_COMMANDS,
        "/exit",
        "/help",
    ]
    commands = builtins.copy()
    if profile:
        cli.set_commands(discover_commands(profile))
        commands.extend(
            c.qualified_name
            for c in cli._commands.commands
            if c.qualified_name not in builtins and c.qualified_name != "/quit"
        )
    completer = _InputCompleter(cli._commands, words=commands)
    cli._session_label = principal
    prompt = 0
    stopping = False

    def stop(expected: int) -> bool:
        nonlocal stopping
        if stopping or prompt != expected:
            return False
        stopping = True
        writer.write((json.dumps({"stop": prompt}) + "\n").encode())
        return True

    async def send(text: str | dict) -> None:
        writer.write((json.dumps(text, ensure_ascii=False) + "\n").encode())
        await writer.drain()

    async def read_message() -> str:
        editor, _ = cli._sessions()
        editor.completer = completer
        while True:
            reply = await cli._read_message()
            if reply.strip() != "/help":
                return reply
            cli.console.print(Text("  ".join(commands)))

    try:
        with ExitStack() as turn:
            async for kind, text in frames:
                if kind == "input":
                    turn.close()
                    cli._flush()
                    if cli._turn_usage.requests:
                        cli._end_turn()
                    prompt += 1
                    stopping = False
                    try:
                        reply = await read_message()
                    except (KeyboardInterrupt, EOFError):
                        return True
                    if reply.strip().partition(" ")[0] in {"/new", "/resume", "/fork"}:
                        cli.attach({})
                        cli._session_label = principal
                    if "@" in reply and reply.strip().partition(" ")[0] not in builtins:
                        incoming, warnings = await asyncio.to_thread(
                            _parse_attachments, reply
                        )
                        for warning in warnings:
                            cli.console.print(Text(warning, style="yellow"))
                        for attachment in incoming.attachments:
                            cli.console.print(
                                Text(
                                    "Attached "
                                    + (attachment.name or attachment.media_type)
                                )
                            )
                        await send(
                            incoming.model_dump(include={"text", "attachments"})
                            if incoming.attachments
                            else reply
                        )
                    else:
                        await send(reply)
                    cli._start_turn()
                    turn.enter_context(cli.interrupt_scope(partial(stop, prompt)))
                elif kind == "status":
                    turn.close()
                    cli._flush()
                    if not stopping:
                        await show_status(SessionStatus(**json.loads(text)))
                elif kind == "usage":
                    cli.render(UsageReported(TokenUsage(**json.loads(text))))
                elif kind == "confirm":
                    if stopping:
                        continue
                    cli._flush()
                    cli.console.print(Text(text, style="yellow"))
                    answer = await cli._ask("Approve? [bold](y/N)[/] ")
                    if not stopping:
                        approved = (answer or "").lower() in {"y", "yes"}
                        await send("yes" if approved else "no")
                        cli._show_working("thinking")
                elif kind == "delta":
                    if not stopping:
                        cli._feed(text)
                else:
                    if stopping:
                        cli._discard()
                    else:
                        cli._flush()
                    if text:
                        cli.console.print(Text(text))
    finally:
        cli._stop_live()
    return True
