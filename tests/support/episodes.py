"""Shared episode fixtures through the agent dispatch path."""

import json

from lingcore.message import ToolCall


def call(name, **args):
    return ToolCall(id="episode-test", name=name, arguments=args)


async def invoke(agent, name, *, error=None, **args):
    (result,) = await agent._dispatch([call(name, **args)])
    if error:
        assert not result.ok and error in result.content, result.content
        return result.content
    assert result.ok, result.content
    if (
        name == "task_update"
        or name.startswith("calendar_")
        or (name == "schedule" and args.get("action") != "list")
    ):
        return result.content
    if name == "episode_read":
        assert len(result.content.encode()) <= 8192
    return json.loads(result.content)


async def save(agent, text="Shinjuku has a direct train", **kwargs):
    return await invoke(
        agent, "episode_update", action="save", kind="decision", summary=text, **kwargs
    )


LINK = [{"type": "task", "id": "1"}]
