"""Exercise recall through the real profile, stores, tools and session leases."""

from __future__ import annotations

import json

from lingcore.agent import Agent
from lingcore.delegation.roles import load_roles
from lingcore.home.scheduler import context
from lingcore.integrations._profiles import linked_profile
from lingcore.message import Message
from lingcore.sessions import SessionStore, new_session_id, open_store
from lingcore.tools.builtin.memory import memory
from tests.fakes import FakeLLMClient, ScriptedTurn
from tests.support.daily_home import daily, yes
from tests.support.episodes import call, invoke


async def test_forgotten_snapshot_in_live_resumed_and_forked_sessions(tmp_path):
    root, profile = daily(tmp_path, {"owner": {}})
    ctx = context(profile)
    ctx.confirm = yes

    async def update(action, **changes):
        await memory(memory.args_model(action=action, key="color", **changes), ctx)

    await update("remember", content="violet")
    with SessionStore(root / "sessions.db") as store:
        async with Agent.from_profile(
            profile, llm=FakeLLMClient([ScriptedTurn(text="ok")]), session_store=store
        ) as a:
            [e async for e in a.run("hello")]
            sid = a.tool_ctx.session_id
            assert "violet" in a.composer.read_core_memory()
            fork = store.fork_session(sid)
            await update("forget")
            assert "violet" not in a.composer.read_core_memory()
        await update("remember", content="orange")
        for session in [sid, fork.id]:
            llm = FakeLLMClient([ScriptedTurn(text="ok")])
            async with Agent.from_profile(
                profile, llm=llm, session_store=store, session_id=session
            ) as agent:
                [e async for e in agent.run("hello again")]
                prompt = llm.calls[0][0].content
                assert "violet" not in prompt
                if session == fork.id:
                    assert "orange" in prompt
                assert (
                    "violet"
                    not in store._conn.execute(
                        "SELECT meta FROM sessions WHERE id=?", (session,)
                    ).fetchone()[0]
                )


async def test_recent_conversation_survives_thanks_and_follows_edit_stop_delete(
    tmp_path,
):
    root, p = daily(tmp_path, {"owner": {}})
    with SessionStore(root / "sessions.db", profile_name=p.name) as store:
        fake = FakeLLMClient(
            [
                ScriptedTurn(text="We need the blue folder."),
                ScriptedTurn(text="Welcome."),
            ]
        )
        async with Agent.from_profile(p, session_store=store, llm=fake) as agent:
            [e async for e in agent.run("Where is the agenda?")]
            [e async for e in agent.run("thanks")]
            sid = agent.tool_ctx.session_id
        async with Agent.from_profile(
            p, session_store=store, llm=FakeLLMClient([])
        ) as reader:
            sessions = (await invoke(reader, "daily_recall"))["sessions"]
            assert len(sessions) == 1 and sessions[0]["session_id"] == sid
            assert "summary_excerpt" not in sessions[0]
            matches = (await invoke(reader, "daily_recall", query="ＢＬＵＥ folder"))[
                "sessions"
            ]
            assert matches[0]["start_seq"] == 1 and matches[0]["match"] == "message"
            assert not (await invoke(reader, "daily_recall", query="yellow"))[
                "sessions"
            ]

            async def read(**extra):
                return await invoke(reader, "daily_recall", session_id=sid, **extra)

            rows = (await read())["records"]
            assert [r["seq"] for r in rows] == [0, 1, 2, 3]
            assert "blue folder" in rows[1]["text"] and rows[2]["text"] == "thanks"
            assert (await read(start_seq=1))["records"] == rows[1:]
            store.rewind_to_user_message(sid, 2)
            assert (await read())["records"] == rows[:2]
            user = store.append(sid, Message.user("Stopped question"))
            store.append(sid, Message.assistant("Never show partial"))
            store.truncate_after(sid, user)
            assert (await read())["records"][-1]["text"] == "Stopped question"
            store.delete(sid)
            assert (await invoke(reader, "daily_recall"))["sessions"] == []
            await read(error="unavailable")
        assert not (root / ".lingcore" / "daily.sqlite3").exists()


async def test_recall_summary_validation_and_projection(tmp_path):
    root, p = daily(tmp_path, {"owner": {}})
    with SessionStore(root / "sessions.db") as store:
        sid = new_session_id()
        store.append(sid, Message.user("secret hook context", input_text="/plan"))
        store.append(
            sid, Message.assistant(tool_calls=[call("task_list", query="secret call")])
        )
        store.append(
            sid,
            Message(
                role="tool",
                content="secret output",
                tool_call_id="episode-test",
                name="task_list",
            ),
        )
        answer = Message.assistant(
            "京" * 6300,
            reasoning_content="secret reasoning",
            responses_content=[{"secret": "opaque"}],
        )
        store.append(sid, answer)
        store.save_compaction(
            sid,
            messages=[
                Message(
                    role="user", name="summary", content="Decided on Kyoto [seq 0]"
                ),
                answer,
            ],
            summarized_messages=3,
            before_tokens=100,
            after_tokens=50,
        )
        store.append_event(
            sid,
            message_seq=3,
            kind="compaction",
            payload={"messages": [{"content": "corrupt"}]},
        )
        async with Agent.from_profile(
            p, session_store=store, llm=FakeLLMClient([])
        ) as reader:
            assert not (await invoke(reader, "daily_recall", query="secret"))[
                "sessions"
            ]
            assert (await invoke(reader, "daily_recall", query="Kyoto"))["sessions"][0][
                "match"
            ] == "summary"
            listing = await invoke(reader, "daily_recall")
            assert (
                listing["sessions"][0]["summary_excerpt"] == "Decided on Kyoto [seq 0]"
            )
            first = await invoke(reader, "daily_recall", session_id=sid, start_seq=0)
            assert [r["seq"] for r in first["records"]] == [0, 3]
            assert first["records"][0]["text"] == "/plan"
            second = await invoke(reader, "daily_recall", **first["next"])
            assert (
                first["records"][-1]["text"] + second["records"][0]["text"]
                == answer.content
            )
            assert "secret" not in json.dumps([listing, first, second])
            store.rewind_to_user_message(sid, 0)
            assert (await invoke(reader, "daily_recall"))["sessions"] == []


async def test_recall_handles_missing_text_and_requires_a_sequence_for_offsets(
    tmp_path,
):
    root, profile = daily(tmp_path, {"owner": {}})
    with SessionStore(root / "sessions.db") as store:
        sid = new_session_id()
        store.append(sid, Message.user("question"))
        store.append(sid, Message.assistant("answer"))
        async with Agent.from_profile(
            profile, session_store=store, llm=FakeLLMClient([])
        ) as reader:
            await invoke(
                reader, "daily_recall", session_id=sid, offset=2, error="start_seq"
            )
            page = await invoke(
                reader, "daily_recall", session_id=sid, start_seq=0, offset=2
            )
            assert [row["text"] for row in page["records"]] == ["estion", "answer"]
            with store._conn as db:
                db.execute(
                    """UPDATE messages SET payload = CASE role
                       WHEN 'user' THEN json_remove(payload, '$.input_text', '$.content')
                       ELSE json_set(payload, '$.content', null) END
                       WHERE session_id=?""",
                    (sid,),
                )
            page = await invoke(reader, "daily_recall", session_id=sid)
            assert [row["text"] for row in page["records"]] == ["", ""]


async def test_recall_scope_is_enforced_for_explicit_ids_too(tmp_path):
    from lingcore._sessions.runs import RunJournal

    root, p = daily(
        tmp_path,
        {
            "owner": {"identities": ["feishu:alice:family"]},
            "bob": {"identities": ["telegram:2"]},
        },
    )
    assert "daily_recall" not in load_roles(p)["general"].tools
    assert "daily_recall" not in linked_profile(p, "feishu:alice:family").tools
    other = linked_profile(p, "telegram:2")
    other_store, _ = open_store(other)
    sid, child, live = (new_session_id() for _ in range(3))
    with other_store, SessionStore(root / "sessions.db") as store:
        other_store.append(sid, Message.user("other account"))
        store.append(child, Message.user("worker"))
        RunJournal(store).lineage(child, {"worker": "hidden"})
        lease = store.acquire_session(live)
        store.append(live, Message.user("pending"), lease=lease)
        async with Agent.from_profile(
            p, session_store=store, llm=FakeLLMClient([])
        ) as a:
            assert (await invoke(a, "daily_recall"))["sessions"] == []
            for target in [sid, child, live, a.tool_ctx.session_id]:
                await invoke(a, "daily_recall", session_id=target, error="unavailable")
            store.release_session(lease)
            assert (await invoke(a, "daily_recall"))["sessions"][0][
                "session_id"
            ] == live
    async with Agent.from_profile(p, llm=FakeLLMClient([])) as a:
        await invoke(a, "daily_recall", error="persistent session")


async def test_session_and_message_pages(tmp_path):
    root, p = daily(tmp_path, {"owner": {}})
    with SessionStore(root / "sessions.db") as store:
        for n in range(7):
            sid = new_session_id()
            for i in range(10):
                store.append(sid, Message.user(f"{n}-{i}"))
        async with Agent.from_profile(
            p, session_store=store, llm=FakeLLMClient([])
        ) as reader:
            first = await invoke(reader, "daily_recall")
            second = await invoke(reader, "daily_recall", **first["next"])
            assert (
                len(
                    {
                        row["session_id"]
                        for row in first["sessions"] + second["sessions"]
                    }
                )
                == 7
            )
            assert (await invoke(reader, "daily_recall", session_id=sid))["records"][0][
                "seq"
            ] == 2
            page = await invoke(reader, "daily_recall", session_id=sid, start_seq=0)
            assert (await invoke(reader, "daily_recall", **page["next"]))["records"][0][
                "seq"
            ] == 8


async def test_read_only_tool_schemas_match_dispatch_and_restore_next_turn(tmp_path):
    from lingcore.events import ToolResultEvent

    root, p = daily(tmp_path, {"owner": {}})
    (root / "memory.md").write_text("## seat\nwindow")
    llm = FakeLLMClient(
        [
            ScriptedTurn(
                tool_calls=[
                    call("memory", action="read", query="window"),
                    call("memory", action="modify", key="seat", pinned=True),
                    call("daily_recall"),
                ]
            ),
            ScriptedTurn(text="agenda"),
            ScriptedTurn(text="next"),
        ]
    )
    async with Agent.from_profile(p, llm=llm, confirm=yes) as a:
        incoming = a.commands.resolve("/today", reserved=())
        results = [
            e.result async for e in a.run(incoming) if isinstance(e, ToolResultEvent)
        ]
        assert [r.ok for r in results] == [True, False, False]
        assert "window" in results[0].content and "unknown tool" in results[2].content
        assert (root / "memory.md").read_text() == "## seat\nwindow"
        [e async for e in a.run("back to normal")]

    def fields(schemas):
        return {
            s["function"]["name"]: s["function"]["parameters"]["properties"]
            for s in schemas
        }

    limited = fields(llm.tool_schemas[0])
    normal = fields(llm.tool_schemas[-1])
    assert set(limited["memory"]) == {"action", "key", "query", "offset"}
    assert limited["memory"]["action"]["const"] == "read"
    assert not {"cursor", "include_detached", "id"} & limited["episode_read"].keys()
    assert "daily_recall" not in limited and "daily_recall" in normal
    assert (
        "pinned" in normal["memory"] and "forget" in normal["memory"]["action"]["enum"]
    )
    assert not {"expires", "kind"} & normal["memory"].keys()
