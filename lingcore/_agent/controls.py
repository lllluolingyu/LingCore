"""Session controls run under the normal turn lease without adding a chat turn."""

from __future__ import annotations

import json
import math
from copy import copy
from typing import TYPE_CHECKING

from lingcore.composer import ComposeContext, LayeredComposer
from lingcore.context import SummarizingContext, WindowContext
from lingcore.events import Compacted
from lingcore.message import Message, UserInput
from lingcore.permissions import access_prompt
from lingcore.session_commands import SessionStatus
from lingcore.sessions import SessionContext

if TYPE_CHECKING:
    from lingcore.agent import Agent


def _status(
    agent: Agent,
    window: WindowContext,
    automatic: SummarizingContext | None,
    prompt: str,
    schemas: str,
    tools: int,
) -> SessionStatus:
    # Do not render the window. Rendering can evict blocks, and a status
    # check must not discard an anchor even if the next prompt will change.
    anchor = window._anchor
    if anchor and (
        anchor.prompt != prompt
        or anchor.schemas != schemas
        or anchor.client_model != getattr(agent.llm, "model", None)
    ):
        anchor = None
    measured = window._projected_tokens(prompt) if anchor else None
    size = (
        measured
        if measured is not None
        else (
            window._tokens(Message.system(prompt))
            + (window._text_tokens(schemas) if tools else 0)
            + sum(map(window._tokens, window.messages))
        )
    )
    metrics = agent._metrics
    last = metrics.last_input
    history = metrics.compactions
    return SessionStatus(
        model=agent._session_model,
        profile=agent._profile_name,
        runtime=agent._runtime_label,
        session=agent._session_id[:8] if agent._session_id else None,
        tokens=size,
        max_tokens=window.max_tokens,
        messages=len(window.messages),
        max_messages=window.max_messages,
        tools=tools,
        compact_tokens=math.ceil(automatic._compact_at * window.max_tokens)
        if automatic
        else None,
        compact_messages=math.ceil(automatic._compact_at * window.max_messages)
        if automatic
        else None,
        input_tokens=last.input_tokens if last else None,
        cached_tokens=last.cached_input_tokens if last else None,
        context_measured=measured is not None,
        session_input_tokens=metrics.input_tokens,
        session_cached_tokens=metrics.cached_tokens,
        compaction_count=history.count,
        last_compact_seconds_ago=history.seconds_ago(),
        last_compact_before_tokens=history.before,
        last_compact_after_tokens=history.after,
    )


async def execute(
    agent: Agent, command: str, incoming: str | UserInput
) -> tuple[str | SessionStatus, Compacted | None]:
    text = incoming if isinstance(incoming, str) else incoming.text
    if len(text.split(None, 1)) != 1 or (
        isinstance(incoming, UserInput) and incoming.attachments
    ):
        return f"Send {command} on its own, without arguments or attachments.", None
    context = agent.context
    inner = context._inner if isinstance(context, SessionContext) else context
    automatic = inner if isinstance(inner, SummarizingContext) else None
    window = getattr(inner, "usage_window", None)
    if not isinstance(window, WindowContext):
        return "This context provider does not support session controls.", None

    composer = agent.composer
    if isinstance(composer, LayeredComposer):
        # Looking at the context must not freeze memory for the first real turn.
        composer = copy(composer)
        composer.saved_snapshot = None
    prompt = await composer.compose(
        ComposeContext(
            user_message="",
            turn_index=agent._turn_index,
            session_id=agent._session_id,
            active_skills=tuple(agent.skill_state.active) if agent.skill_state else (),
        )
    )
    prompt = access_prompt(prompt, agent.tool_ctx.access_mode)
    tools = agent._effective_tool_schemas()
    schemas = json.dumps(tools, ensure_ascii=False)
    if command == "/status":
        return _status(agent, window, automatic, prompt, schemas, len(tools)), None

    compactor = (
        automatic or agent._manual_compactor or SummarizingContext(window, agent.llm)
    )
    window.prepare_usage(prompt, schemas, getattr(agent.llm, "model", None))
    if agent.todo_state is not None:
        window.set_pinned_note(agent.todo_state.pinned_note())
    with agent.usage_meter.purpose("summary"), agent.recorder.span("context.compact"):
        if isinstance(context, SessionContext):
            context.set_compaction_turn_index(agent._turn_index)
            event = await context.compact_for_request(
                prompt, tools, manual=compactor, usage_meter=agent.usage_meter
            )
        else:
            event = await compactor.compact_for_request(prompt, tools, manual=True)
    if event is None:
        return (
            "Nothing to compact yet. History is unchanged.",
            None,
        )
    agent.tool_ctx.compaction_count += 1
    agent._metrics.compactions = agent._metrics.compactions.add(event)
    return (
        f"Summarized {event.summarized_messages:,} earlier messages. "
        f"Context ~{event.before_tokens:,} → ~{event.after_tokens:,} tokens. "
        f"{len(window.messages):,} messages in context.",
        event,
    )
