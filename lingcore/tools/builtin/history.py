"""Read bounded pages of the active session's visible transcript."""

from __future__ import annotations

import asyncio

from pydantic import BaseModel, ConfigDict, Field

from lingcore.errors import ToolError
from lingcore.tools import ToolContext, tool


class HistoryArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start_seq: int = Field(
        default=0, ge=0, le=2**63 - 2, description="First message sequence (inclusive)."
    )
    offset: int = Field(
        default=0,
        ge=0,
        description="Character offset within the first record, for continuation.",
    )


@tool(
    description="Read exact earlier messages and tool results from this conversation branch. Start at a sequence cited in a summary. Follow the returned cursor for more."
)
async def history_read(args: HistoryArgs, ctx: ToolContext) -> str:
    if ctx.read_history is None:
        raise ToolError("history_read requires a persistent session")
    return await asyncio.to_thread(ctx.read_history, args.start_seq, args.offset)
