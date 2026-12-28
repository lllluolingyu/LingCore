"""Private local text/confirmation end for a running home process."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lingcore.errors import SessionError
from lingcore.events import (
    Error,
    Final,
    StreamRetry,
    TextDelta,
    ToolCallStarted,
    UsageReported,
)
from lingcore.home.activity import HomeActivity
from lingcore.message import UserInput
from lingcore.model_readiness import ModelUnavailable

if TYPE_CHECKING:
    from lingcore.agent import Agent
    from lingcore.config import AgentProfile


async def emit(writer: asyncio.StreamWriter, kind: str, text: str) -> None:
    writer.write((json.dumps([kind, text], ensure_ascii=False) + "\n").encode())
    await writer.drain()


@dataclass
class _Control:
    # An interrupt racing the next input prompt belongs to the previous turn.
    prompt: int = 0
    stopped: asyncio.Event = field(default_factory=asyncio.Event)


@dataclass
class _Hello:
    principal: str
    usage: bool
    status: bool = False


async def conversation(
    profile: AgentProfile,
    queue: asyncio.Queue[str | UserInput | _Hello],
    writer: asyncio.StreamWriter,
    *,
    llm: Any = None,
    control: _Control | None = None,
    activity: HomeActivity | None = None,
) -> None:
    from lingcore.agent import Agent
    from lingcore.integrations._profiles import principal_profile
    from lingcore.sessions import open_store

    control = control or _Control()
    activity = activity or HomeActivity()
    control.prompt = 1
    await emit(writer, "input", "You")
    first = await queue.get()
    report_usage = False
    report_status = False
    if isinstance(first, _Hello):
        profile = principal_profile(profile, first.principal)
        report_usage = first.usage
        report_status = first.status
        first = await queue.get()
    store, notice = open_store(profile)

    confirmation = asyncio.Lock()

    async def confirm(prompt: str) -> bool:
        async with confirmation:
            await emit(writer, "confirm", prompt)
            answer = await queue.get()
            return isinstance(answer, str) and answer.strip().lower() in {"y", "yes"}

    def build(sid: str | None) -> Agent:
        return Agent.from_profile(
            profile, llm=llm, confirm=confirm, session_store=store, session_id=sid
        )

    agent = None
    try:
        agent = build(None)
        pending: str | UserInput | _Hello | None = first
        del first
        while True:
            if pending is None:
                control.prompt += 1
                control.stopped.clear()
                await emit(writer, "input", "You")
                pending = await queue.get()
            frame, pending = pending, None
            if isinstance(frame, _Hello):
                raise SessionError("principal is fixed for this connection")
            text = frame.text if isinstance(frame, UserInput) else frame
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
                except ModelUnavailable:
                    await emit(
                        writer,
                        "message",
                        "Saved history needs model confirmation. Resume in the interactive "
                        "CLI or LingChat to review the destination, or use /new.",
                    )
                except SessionError as exc:
                    await emit(writer, "message", str(exc))
                continue
            expanded = agent.commands.resolve(text, reserved=())
            if expanded is not None and isinstance(frame, UserInput):
                expanded.attachments = frame.attachments
            incoming = expanded or frame
            with activity.admit() as admitted:
                if not admitted:
                    await emit(
                        writer, "message", "Home is stopping. Reconnect and retry."
                    )
                    return
                await _respond(
                    agent,
                    incoming,
                    writer,
                    control.stopped,
                    streaming=profile.guardrail.policy == "noop",
                    report_usage=report_usage,
                    report_status=report_status,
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


async def _respond(
    agent: Agent,
    incoming: str | UserInput,
    writer: asyncio.StreamWriter,
    stopped: asyncio.Event,
    *,
    streaming: bool,
    report_usage: bool = False,
    report_status: bool = False,
) -> None:
    streamed = False

    async def drive() -> None:
        nonlocal streamed
        async with aclosing(agent.run(incoming)) as turn:
            async for event in turn:
                if report_usage and isinstance(event, UsageReported):
                    await emit(writer, "usage", json.dumps(asdict(event.usage)))
                elif streaming and isinstance(event, TextDelta):
                    await emit(writer, "delta", event.text)
                    streamed = True
                elif (
                    isinstance(event, Final)
                    and event.status is not None
                    and report_status
                ):
                    await emit(writer, "status", json.dumps(asdict(event.status)))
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
                        writer, "message", ("\n" if streamed else "") + event.message
                    )

    async def interrupt() -> None:
        await stopped.wait()
        agent.cancel_turn()

    # Only the driver is cancelled by Stop. The connection and its session
    # lease live until the user exits or the peer disconnects.
    async with asyncio.TaskGroup() as group:
        driver = group.create_task(drive())
        watcher = group.create_task(interrupt())
        driver.add_done_callback(lambda _: watcher.cancel())
    if driver.cancelled() and agent.turn_pending_finalization:
        terminal = agent.finalize_cancelled_turn()
        if report_usage:
            for usage in agent.drain_usage():
                if isinstance(usage, UsageReported):
                    await emit(writer, "usage", json.dumps(asdict(usage.usage)))
        if isinstance(terminal, Final):
            message = "" if streamed else terminal.content
        else:
            message = (
                terminal.message if isinstance(terminal, Error) else terminal.reason
            )
        await emit(writer, "message", ("\n" if streamed else "") + message)


async def connection(
    profile: AgentProfile,
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    *,
    llm: Any = None,
    activity: HomeActivity | None = None,
) -> None:
    queue: asyncio.Queue[str | UserInput | _Hello] = asyncio.Queue(maxsize=1)
    control = _Control()

    async def receive() -> None:
        while line := await reader.readline():
            text = json.loads(line)
            if isinstance(text, dict) and set(text) == {"stop"}:
                if text["stop"] == control.prompt:
                    control.stopped.set()
                continue
            if isinstance(text, dict) and text.get("hello") == 2:
                await queue.put(
                    _Hello(
                        str(text.get("principal", "owner")),
                        text.get("usage") is True,
                        text.get("status") is True,
                    )
                )
                continue
            if isinstance(text, dict) and set(text) == {"text", "attachments"}:
                await queue.put(UserInput.model_validate(text))
                continue
            if not isinstance(text, str):
                return
            await queue.put(text)

    tasks = {
        asyncio.create_task(receive()),
        asyncio.create_task(
            conversation(
                profile, queue, writer, llm=llm, control=control, activity=activity
            )
        ),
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


async def _frames(reader: asyncio.StreamReader) -> AsyncIterator[tuple[str, str]]:
    while line := await reader.readline():
        kind, text = json.loads(line)
        yield kind, "".join(ch for ch in text if ch in "\n\t" or ch.isprintable())


async def chat(
    path: Path, *, profile: AgentProfile | None = None, principal: str = "owner"
) -> None:
    reader, writer = await asyncio.open_unix_connection(path, limit=1024 * 1024)
    try:
        frames = _frames(reader)
        interactive = sys.stdin.isatty() and sys.stdout.isatty()
        if interactive or principal != "owner":
            writer.write(
                (
                    json.dumps(
                        dict(
                            hello=2,
                            principal=principal,
                            usage=interactive,
                            status=interactive,
                        )
                    )
                    + "\n"
                ).encode()
            )
            await writer.drain()
        if interactive:
            from lingcore.home.terminal import interactive_chat

            if await interactive_chat(frames, writer, profile, principal):
                return
        async for kind, text in frames:
            if kind == "status":
                from lingcore.session_commands import SessionStatus

                print(SessionStatus(**json.loads(text)).text())
                continue
            if kind == "usage":
                continue
            if kind in {"input", "confirm"}:
                prompt = text + (" [y/N] " if kind == "confirm" else "> ")
                if sys.stdin.isatty():
                    print(prompt, end="", flush=True)
                elif kind == "confirm":
                    print(prompt, file=sys.stderr)
                reply = await asyncio.to_thread(sys.stdin.readline)
                if not reply:
                    break
                if kind == "confirm" and reply.strip().lower() == "y":
                    reply = "yes"
                writer.write(
                    (json.dumps(reply.rstrip("\n"), ensure_ascii=False) + "\n").encode()
                )
                await writer.drain()
            else:
                print(text, end="" if kind == "delta" else "\n", flush=True)
    finally:
        writer.close()
        await writer.wait_closed()
