"""Private local text/confirmation end for a running home process."""

from __future__ import annotations

import asyncio
import json
import sys
from contextlib import aclosing
from pathlib import Path
from typing import Any

from lingcore.agent import Agent
from lingcore.config import AgentProfile
from lingcore.errors import SessionError
from lingcore.events import Error, Final, StreamRetry, TextDelta, ToolCallStarted
from lingcore.sessions import open_store


async def emit(writer: asyncio.StreamWriter, kind: str, text: str) -> None:
    writer.write((json.dumps([kind, text]) + "\n").encode())
    await writer.drain()


async def conversation(
    profile: AgentProfile,
    queue: asyncio.Queue[str],
    writer: asyncio.StreamWriter,
    *,
    llm: Any = None,
) -> None:
    store, notice = open_store(profile)

    confirmation = asyncio.Lock()

    async def confirm(prompt: str) -> bool:
        async with confirmation:
            await emit(writer, "confirm", prompt)
            return (await queue.get()).strip().lower() == "yes"

    def build(sid: str | None) -> Agent:
        return Agent.from_profile(
            profile, llm=llm, confirm=confirm, session_store=store, session_id=sid
        )

    agent = None
    try:
        agent = build(None)
        while True:
            await emit(writer, "input", "You")
            text = await queue.get()
            if text.strip() in {"/exit", "/quit"}:
                return
            if not text.strip():
                continue
            cmd, _, value = text.strip().partition(" ")
            if cmd in {"/sessions", "/fork", "/resume", "/new"}:
                if store is None:
                    await emit(writer, "message", notice or "Sessions disabled")
                    continue
                try:
                    if cmd == "/sessions":
                        await emit(
                            writer,
                            "message",
                            "\n".join(
                                f"{m.id[:8]} {m.title}" for m in store.list(limit=20)
                            )
                            or "No sessions.",
                        )
                        continue
                    sid = (
                        None
                        if cmd == "/new"
                        else store.resolve_prefix(value.strip()).id
                    )
                    if cmd == "/fork" and sid:
                        sid = store.fork_session(sid).id
                    if sid != agent.tool_ctx.session_id or cmd == "/new":
                        new = build(sid)
                        await agent.aclose()
                        agent = new
                    await emit(
                        writer, "message", f"Session {agent.tool_ctx.session_id}"
                    )
                except SessionError as exc:
                    await emit(writer, "message", str(exc))
                continue
            incoming = agent.commands.resolve(text, reserved=()) or text
            streaming = profile.guardrail.policy == "noop"
            streamed = False
            async with aclosing(agent.run(incoming)) as turn:
                async for event in turn:
                    if streaming and isinstance(event, TextDelta):
                        await emit(writer, "delta", event.text)
                        streamed = True
                    elif isinstance(event, Final):
                        await emit(writer, "message", "" if streamed else event.content)
                    elif streamed and isinstance(event, (ToolCallStarted, StreamRetry)):
                        await emit(
                            writer,
                            "message",
                            "\nRetrying the interrupted response."
                            if isinstance(event, StreamRetry)
                            else "",
                        )
                        streamed = False
                    elif isinstance(event, Error):
                        await emit(
                            writer,
                            "message",
                            ("\n" if streamed else "") + event.message,
                        )
    finally:
        try:
            if agent:
                if agent.turn_pending_finalization:
                    agent.finalize_cancelled_turn()
                await agent.aclose()
        finally:
            if store:
                store.close()


async def connection(
    profile: AgentProfile,
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    *,
    llm: Any = None,
) -> None:
    queue: asyncio.Queue[str] = asyncio.Queue(maxsize=1)

    async def receive() -> None:
        while line := await reader.readline():
            text = json.loads(line)
            if not isinstance(text, str):
                return
            await queue.put(text)

    tasks = {
        asyncio.create_task(receive()),
        asyncio.create_task(conversation(profile, queue, writer, llm=llm)),
    }
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    except Exception as exc:
        try:
            await emit(
                writer, "message", f"Home connection closed ({type(exc).__name__})."
            )
        except OSError:
            pass
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        writer.close()
        await writer.wait_closed()


async def chat(path: Path) -> None:
    reader, writer = await asyncio.open_unix_connection(path, limit=1024 * 1024)
    try:
        while line := await reader.readline():
            kind, text = json.loads(line)
            text = "".join(ch for ch in text if ch in "\n\t" or ch.isprintable())
            if kind in {"input", "confirm"}:
                prompt = text + (" [yes/no] " if kind == "confirm" else "> ")
                if sys.stdin.isatty():
                    print(prompt, end="", flush=True)
                elif kind == "confirm":
                    print(prompt, file=sys.stderr)
                reply = await asyncio.to_thread(sys.stdin.readline)
                if not reply:
                    break
                writer.write((json.dumps(reply.rstrip("\n")) + "\n").encode())
                await writer.drain()
            else:
                print(text, end="" if kind == "delta" else "\n", flush=True)
    finally:
        writer.close()
        await writer.wait_closed()
