from __future__ import annotations

import json

import pytest

from lingcore.agent import Agent
from lingcore.errors import ToolError
from lingcore.home.scheduler import context
from lingcore.home.state import database
from lingcore.tools.builtin.daily import schedule
from tests.fakes import FakeLLMClient, ScriptedTurn
from tests.support.daily_home import daily


async def test_lark_home_drains_queued_messages_in_order(tmp_path, monkeypatch):
    import asyncio

    from tests.support.lark_bridge import PROFILE, FakeSender, message, setup_bridge

    entered, gate, done = asyncio.Event(), asyncio.Event(), asyncio.Event()

    class Sender(FakeSender):
        async def send_text(self, msg, text):
            if msg.message_id == "first" and text == "reply":
                entered.set()
                await gate.wait()
            await super().send_text(msg, text)
            if msg.message_id == "third" and text == "reply":
                done.set()

    _, _, bridge, sender = setup_bridge(
        tmp_path, monkeypatch, sender=Sender(), profile_text=PROFILE + "home: {}\n"
    )
    try:
        await bridge.handle_message(message("first"))
        await asyncio.wait_for(entered.wait(), 2)
        await bridge.handle_message(message("second", "next"))
        await bridge.handle_message(message("third", "last"))
        gate.set()
        await asyncio.wait_for(done.wait(), 2)
        assert [m.message_id for m, text in sender.sent if text == "reply"] == [
            "first",
            "second",
            "third",
        ]
    finally:
        gate.set()
        await bridge.shutdown()


async def test_home_console_and_single_service_shutdown(tmp_path, monkeypatch):
    import asyncio

    from lingcore.errors import ConfigError
    from lingcore.home import service

    _, p = daily(tmp_path, {"owner": {}})
    real_connection = service.connection
    llm = FakeLLMClient([ScriptedTurn(text="hello from home")])

    async def connect(profile, reader, writer, *, activity):
        await real_connection(profile, reader, writer, llm=llm, activity=activity)

    monkeypatch.setattr(service, "connection", connect)
    directory = tmp_path / ("long-profile-" * 8) / "home"
    directory.parent.mkdir()
    socket = service.home_socket_path(directory, create=True)
    assert socket.parent != directory
    daemon = asyncio.create_task(service.serve(p, directory))
    try:
        async with asyncio.timeout(5):
            while not socket.exists():
                await asyncio.sleep(0.01)
            with pytest.raises(ConfigError, match="already owns"):
                await service.serve(p, directory)
            reader, writer = await asyncio.open_unix_connection(socket)
            assert json.loads(await reader.readline())[0] == "input"
            writer.write(b'"hello"\n')
            await writer.drain()
            chunks = []
            while True:
                kind, body = json.loads(await reader.readline())
                if kind == "message":
                    assert not body
                    break
                assert kind == "delta"
                chunks.append(body)
            assert "".join(chunks) == "hello from home"
            assert json.loads(await reader.readline())[0] == "input"
    finally:
        daemon.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(daemon, 3)
    assert not socket.exists()
    writer.close()
    await writer.wait_closed()


async def test_lark_linked_dm_can_fork_while_other_end_owns_session(
    tmp_path, monkeypatch
):
    from lingcore.sessions import open_store
    from tests.support.lark_bridge import PROFILE, message, setup_bridge

    profile, _, bridge, _ = setup_bridge(
        tmp_path,
        monkeypatch,
        profile_text=PROFILE
        + "home: {principals: {owner: {identities: ['feishu:ou_alice']}}}\n",
    )
    store, _ = open_store(profile)
    try:
        async with Agent.from_profile(
            profile,
            session_store=store,
            llm=FakeLLMClient([ScriptedTurn(text="private")]),
        ) as cli:
            async for _ in cli.run("from CLI"):
                pass
            target = cli.tool_ctx.session_id
            runtime = await bridge.runtime_for(message())
            assert runtime.store.db_path == store.db_path
            group = await bridge.runtime_for(
                message(chat_type="group", chat_id="oc_group", mentioned_bot=True)
            )
            assert group.store.db_path != store.db_path
            await bridge.handle_message(message(text=f"/fork {target}"))
            assert runtime.agent.tool_ctx.session_id != target
            assert (
                runtime.store.get(
                    runtime.agent.tool_ctx.session_id
                ).fork.parent_session_id
                == target
            )
    finally:
        await bridge.shutdown()
        store.close()


@pytest.mark.parametrize("transport", ["lark", "telegram"])
async def test_reconnect_to_leased_channel_session_persists_fresh_selection(
    tmp_path, monkeypatch, transport
):
    from lingcore.sessions import open_store

    if transport == "lark":
        from tests.support.lark_bridge import PROFILE, message, setup_bridge

        profile, config, first, sender = setup_bridge(
            tmp_path,
            monkeypatch,
            profile_text=PROFILE
            + "home: {principals: {owner: {identities: ['feishu:ou_alice']}}}\n",
        )
        constructor = (profile, config, sender)
        endpoint = (message(),)
    else:
        from tests.support.telegram_bridge import PROFILE, FakeSender, _setup

        profile, config, first = _setup(
            tmp_path,
            monkeypatch,
            profile_text=PROFILE
            + "home: {principals: {owner: {identities: ['telegram:11']}}}\n",
        )
        constructor = (profile, config)
        endpoint = (11, 11, FakeSender())

    try:
        original = (await first.runtime_for(*endpoint)).agent.tool_ctx.session_id
    finally:
        await first.shutdown()

    async def reconnect():
        bridge = type(first)(*constructor, llm_factory=first.llm_factory)
        try:
            return (await bridge.runtime_for(*endpoint)).agent.tool_ctx.session_id
        finally:
            await bridge.shutdown()

    store, _ = open_store(profile)
    with store:
        async with Agent.from_profile(
            profile, session_store=store, session_id=original, llm=FakeLLMClient([])
        ):
            replacement = await reconnect()
            assert replacement != original
        assert await reconnect() == replacement


async def test_home_console_serializes_parallel_tool_confirmations(
    tmp_path, monkeypatch
):
    import asyncio

    from lingcore.home import console
    from lingcore.message import ToolCall

    root, profile = daily(tmp_path, {"owner": {}})
    approval_prompts = asyncio.Queue()
    user_prompts = asyncio.Queue()
    answers = asyncio.Queue(maxsize=1)

    async def capture(writer, kind, text):
        if kind == "confirm":
            await approval_prompts.put(text)
        elif kind == "input":
            await user_prompts.put(text)

    monkeypatch.setattr(console, "emit", capture)
    llm = FakeLLMClient(
        [
            ScriptedTurn(
                tool_calls=[
                    ToolCall(
                        id="m",
                        name="memory",
                        arguments={
                            "action": "remember",
                            "key": "seat",
                            "content": "window",
                        },
                    ),
                    ToolCall(
                        id="s",
                        name="schedule",
                        arguments={
                            "action": "create",
                            "condition": {"file": "trip.md", "expires": "2099-01-01"},
                        },
                    ),
                ]
            ),
            ScriptedTurn(text="done"),
        ]
    )
    task = asyncio.create_task(console.conversation(profile, answers, None, llm=llm))
    try:
        async with asyncio.timeout(5):
            await user_prompts.get()
            await answers.put("Remember my seat preference and watch the trip file")
            for _ in range(2):
                prompt = await approval_prompts.get()
                # Let the other tool reach its confirmation while the user reads.
                await asyncio.sleep(0)
                assert approval_prompts.empty()
                await answers.put(" Y " if "persistent memory" in prompt else "no")
            await user_prompts.get()
            await answers.put("/exit")
            await task
        assert "window" in (root / "memory.md").read_text()
        with database(context(profile)) as db:
            assert not db.execute("SELECT 1 FROM schedules").fetchone()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_home_stop_during_approval_retains_session_and_ignores_late_stop(
    tmp_path,
):
    import asyncio
    from unittest.mock import AsyncMock, Mock

    from lingcore.home.console import connection
    from lingcore.message import ToolCall

    root, profile = daily(tmp_path, {"owner": {}})
    llm = FakeLLMClient(
        [
            ScriptedTurn(
                tool_calls=[
                    ToolCall(
                        id="m",
                        name="memory",
                        arguments={
                            "action": "remember",
                            "key": "seat",
                            "content": "window",
                        },
                    )
                ]
            ),
            ScriptedTurn(text="recovered"),
        ]
    )
    reader = asyncio.StreamReader()
    replies = asyncio.Queue()
    writer = Mock(
        write=Mock(side_effect=replies.put_nowait),
        drain=AsyncMock(),
        wait_closed=AsyncMock(),
    )

    async def frame():
        return json.loads(await replies.get())

    task = asyncio.create_task(connection(profile, reader, writer, llm=llm))
    try:
        async with asyncio.timeout(5):
            assert (await frame())[0] == "input"
            reader.feed_data(b'"remember seat"\n')
            assert (await frame())[0] == "confirm"
            reader.feed_data(b'{"stop":1}\n')
            assert await frame() == ["message", "stopped by user"]
            assert (await frame())[0] == "input"
            reader.feed_data(b'"next"\n{"stop":1}\n')
            chunks = []
            while (reply := await frame())[0] == "delta":
                chunks.append(reply[1])
            assert "".join(chunks) == "recovered"
            assert reply == ["message", ""]
            assert (await frame())[0] == "input"
            reader.feed_data(b'"/exit"\n')
            await task
        assert (
            not (root / "memory.md").exists()
            or "window" not in (root / "memory.md").read_text()
        )
        assert [
            m.content.splitlines()[0] for m in llm.calls[-1] if m.role == "user"
        ] == [
            "remember seat",
            "next",
        ]
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_interactive_home_chat_sends_scoped_stop_and_explicit_approval(
    monkeypatch,
):
    from io import StringIO
    from unittest.mock import AsyncMock, Mock

    from rich.console import Console

    from lingcore.home import terminal

    cli = terminal.CLIFrontend()
    cli._tty = True
    output = StringIO()
    cli.console = Console(file=output, force_terminal=True, _environ={"TERM": "xterm"})
    editor = Mock()
    monkeypatch.setattr(terminal, "CLIFrontend", lambda **kw: cli)
    monkeypatch.setattr(cli, "_sessions", lambda: (editor, None))
    monkeypatch.setattr(
        cli, "_read_message", AsyncMock(side_effect=["first\nline", "second", "/exit"])
    )
    answers = iter([None, "", "Y"])

    async def ask(prompt):
        answer = next(answers)
        if answer is None:
            cli._request_stop()
        return answer

    monkeypatch.setattr(cli, "_ask", ask)
    writer = Mock(drain=AsyncMock())

    async def frames():
        yield "input", "You"
        yield "confirm", "save?"
        yield "message", "stopped by user"
        yield "input", "You"
        yield "confirm", "save?"
        yield "confirm", "save again?"
        yield "delta", "**answer**"
        yield "usage", json.dumps({"model": "fake", "input_tokens": 42})
        yield "message", ""
        yield "input", "You"

    assert await terminal.interactive_chat(frames(), writer, None)
    assert [json.loads(call.args[0]) for call in writer.write.call_args_list] == [
        "first\nline",
        {"stop": 1},
        "second",
        "no",
        "yes",
        "/exit",
    ]
    assert cli._turn_usage.requests == 0 and cli._session_usage.input_tokens == 42
    assert "/fork" in editor.completer.words
    assert "answer" in output.getvalue() and "**answer**" not in output.getvalue()
    assert cli._live is None and cli._request_stop is None


async def test_cli_workspace_override_displays_authored_home_location(
    tmp_path, monkeypatch
):
    from lingcore import __main__ as cli

    root, profile = daily(tmp_path, {"owner": {}})
    other = tmp_path / "other"
    factory = Agent.from_profile
    monkeypatch.setattr(
        Agent,
        "from_profile",
        lambda profile, **kw: factory(profile, llm=FakeLLMClient([]), **kw),
    )

    async def session(agent, frontend):
        assert agent.tool_ctx.workspace == other
        prompts = []

        async def decline(prompt):
            prompts.append(prompt)
            return False

        agent.tool_ctx.confirm = decline
        with pytest.raises(ToolError, match="declined"):
            await schedule(
                schedule.args_model(
                    action="create",
                    condition={"file": "note.txt", "expires": "2099-01-01"},
                ),
                agent.tool_ctx,
            )
        assert f"Home workspace: {profile.workspace_path()}\n" in prompts[0]

    monkeypatch.setattr(cli, "run_session", session)
    assert (
        await cli._main_async(
            cli._parse_args(["-p", str(root), "--workspace", str(other)])
        )
        == 0
    )


async def test_home_handshake_isolates_sessions_and_forwards_attachments_and_usage(
    tmp_path,
):
    import asyncio
    from unittest.mock import AsyncMock, Mock

    from lingcore.home.console import connection
    from lingcore.media import attachment_from_path
    from lingcore.usage import TokenUsage

    root, profile = daily(tmp_path, {"owner": {}, "guest": {}})
    llm = FakeLLMClient(
        [ScriptedTurn(text="ok", usage=TokenUsage("fake", input_tokens=12))]
    )
    reader = asyncio.StreamReader()
    replies = asyncio.Queue()
    writer = Mock(
        write=Mock(side_effect=replies.put_nowait),
        drain=AsyncMock(),
        wait_closed=AsyncMock(),
    )
    path = tmp_path / "note.txt"
    path.write_text("Guest attachment")
    attachment = attachment_from_path(path)
    task = asyncio.create_task(connection(profile, reader, writer, llm=llm))
    try:
        async with asyncio.timeout(5):
            assert json.loads(await replies.get())[0] == "input"
            for frame in [
                dict(hello=2, principal="guest", usage=True),
                dict(text="Read this", attachments=[attachment.model_dump()]),
            ]:
                reader.feed_data((json.dumps(frame) + "\n").encode())
            frames = {}
            while (reply := json.loads(await replies.get()))[0] != "input":
                frames[reply[0]] = reply[1]
            assert json.loads(frames["usage"])["input_tokens"] == 12
            reader.feed_data(b'"/exit"\n')
            await task
        assert "Guest attachment" in str(llm.calls[0][-1])
        assert (root / ".lingcore/home/principals/guest/sessions.db").exists()
        assert not (root / ".lingcore/sessions.db").exists()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
