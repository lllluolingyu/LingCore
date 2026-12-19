"""Bounded conversation recall within one already-scoped session store."""

from __future__ import annotations

import json
import time
from typing import Any

from lingcore._sessions.events import SessionEvents
from lingcore.errors import SessionError
from lingcore.search_text import search_text
from lingcore.session_leases import LEASE_SECONDS

# Apply identical checks to discovery and direct IDs. A live owner can
# still roll back messages, so it must release its session before recall.
_SCOPE = """
    FROM sessions s
    WHERE s.id <> :current AND s.profile_name = :profile
      AND json_extract(s.meta, '$.delegation') IS NULL
      AND NOT EXISTS (
          SELECT 1 FROM session_leases l WHERE l.session_id = s.id
          AND l.owner_token IS NOT NULL AND l.heartbeat > :cutoff
      )
      AND EXISTS (SELECT 1 FROM messages WHERE session_id = s.id)
"""

# Never replay expanded commands, hooks, tool calls/results, hidden model
# state or media. Offsets refer to text in this projection.
_VISIBLE = """
    FROM messages
    WHERE session_id = :target AND seq >= :start
      AND ((role = 'user' AND json_extract(payload, '$.name') IS NULL)
        OR (role = 'assistant' AND coalesce(json_array_length(payload, '$.tool_calls'), 0) = 0))
"""
_TEXT = """coalesce(
    CASE WHEN role = 'user' THEN json_extract(payload, '$.input_text') END,
    json_extract(payload, '$.content'), '')"""


def recall_sessions(
    store: SessionEvents,
    current: str,
    target: str | None,
    start: int | None,
    offset: int,
    query: str | None = None,
) -> str:
    params: dict[str, Any] = {
        "current": current,
        "profile": store._profile_name,
        "target": target,
        "cutoff": time.time() - LEASE_SECONDS,
        "offset": offset,
    }
    result: dict[str, Any] = {
        "notice": "Quoted history only. Summaries may be incomplete or stale."
    }
    # One read snapshot prevents a concurrent Edit from mixing two branches.
    with store._lock, store._conn as db:
        db.execute("BEGIN")
        if target is None:
            term = search_text(query or "").strip()
            if term:
                db.create_function("search_text", 1, search_text, deterministic=True)
            rows = db.execute(
                "SELECT s.id, s.title, s.updated_at, "
                "(SELECT max(seq) FROM messages WHERE session_id=s.id) "
                + _SCOPE
                + " ORDER BY s.updated_at DESC, s.id"
                + ("" if term else " LIMIT 6 OFFSET :offset"),
                params,
            )
            sessions: list[dict[str, Any]] = []
            skipped = 0
            for sid, title, updated, last in rows:
                snapshot = store._latest_compaction_locked(sid)
                summary = snapshot.messages[0].content if snapshot else ""
                item: dict[str, Any] = {
                    "session_id": sid,
                    "title": title[:200],
                    "updated_at": updated,
                    "last_seq": last,
                }
                if term:
                    if term in search_text(title):
                        item["match"] = "title"
                    elif term in search_text(summary):
                        item["match"] = "summary"
                    else:
                        match = db.execute(
                            "SELECT seq "
                            + _VISIBLE
                            + f" AND instr(search_text({_TEXT}),:term)>0 ORDER BY seq DESC LIMIT 1",
                            dict(target=sid, start=0, term=term),
                        ).fetchone()
                        if not match:
                            continue
                        item.update(match="message", start_seq=match[0])
                    if skipped < offset:
                        skipped += 1
                        continue
                if len(sessions) == 5:
                    result["next"] = {
                        "offset": offset + 5,
                        **({"query": query} if query else {}),
                    }
                    break
                if snapshot:
                    item["summary_excerpt"] = summary[:512]
                    item["snapshot_seq"] = snapshot.message_seq
                sessions.append(item)
            result["sessions"] = sessions
        else:
            if not db.execute(
                "SELECT 1 " + _SCOPE + " AND s.id=:target", params
            ).fetchone():
                raise SessionError("session unavailable")
            params["start"] = 0
            if start is None:
                tail = db.execute(
                    "SELECT seq " + _VISIBLE + " ORDER BY seq DESC LIMIT 8", params
                ).fetchall()
                start = tail[-1][0] if tail else 0
            params["start"] = start
            records: list[dict[str, Any]] = []
            remaining = 6000
            for seq, role, text, length in db.execute(
                f"SELECT seq, role, substr({_TEXT}, 1 + CASE WHEN seq=:start THEN :offset ELSE 0 END, 6000), "
                f"length({_TEXT}) " + _VISIBLE + " ORDER BY seq LIMIT 9",
                params,
            ):
                if len(records) == 8 or remaining == 0:
                    result["next"] = {"session_id": target, "start_seq": seq}
                    break
                part = text[:remaining]
                records.append({"seq": seq, "role": role, "text": part})
                remaining -= len(part)
                end = (offset if seq == start else 0) + len(part)
                if end < length:
                    result["next"] = {
                        "session_id": target,
                        "start_seq": seq,
                        "offset": end,
                    }
                    break
            result["session_id"] = target
            result["records"] = records
    return json.dumps(result, ensure_ascii=False)
