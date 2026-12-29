# Context and sessions

The context window controls what the model receives on its next request.
The session store keeps the conversation available across launches.
Compaction can shorten the current request while preserving the full
transcript for later reading.

## Choose a context budget

The [coding profile](../profiles/coding/config.yaml) uses the following
settings. The [Daily profile](../profiles/daily/config.yaml) allows up
to 200 messages and 128,000 tokens.

```yaml
context:
  max_messages: 400
  max_tokens: 120000
  evict_to_ratio: 0.5
  compaction:
    enabled: true
    compact_at_ratio: 0.85
    keep_recent_ratio: 0.35
    max_summary_chars: 8000
    max_summary_calls: 3
```

With compaction enabled, LingCore checks the message and token budgets
before each model request, including tool follow-ups. It counts the
system prompt and active tool schemas. If those leave too little room
even for a minimal summary, the token budget applies separately to
retained conversation content. Summary calls still respect the configured
token budget.

When measured usage is available for a completed main request, LingCore
uses that as a baseline and estimates new content. Changing the prompt,
model or tool schemas, restoring a session or rewriting history can
invalidate the baseline. Local estimates use a tokenizer already loaded
in the process or a UTF-8 byte estimate. Rendering never downloads a
vocabulary. [Usage reports](coding-cli.md#inspect-and-compact-context)
show provider-reported spend separately from context estimates.

## Compact or evict history

Automatic compaction starts at `compact_at_ratio`. It keeps the current
request, the newest fitting tool group and the live checklist. Older
records are summarized in bounded batches. `keep_recent_ratio` sets the
target for recent history and must be below the trigger. Each pass allows
up to `max_summary_calls` requests, including any call to shorten an
oversized note. A failed early summary can wait until a hard limit.
At that limit, failure stops the turn with an error and preserves the
transcript.

With automatic compaction off, the window keeps appending until a hard
cap is crossed, then removes whole oldest blocks toward `evict_to_ratio`.
An assistant tool call and all its results stay together. This keeps
the request prefix stable between evictions. A ratio of `1.0` trims only
to the cap. Use [`/status` and `/compact`](coding-cli.md#inspect-and-compact-context)
to check headroom or request a summary manually. Summary calls can
incur usage charges.

The separate `llm.max_request_bytes` setting defaults to 32 MiB. On a
local size overflow or HTTP 413, the client can omit older tool images
from an outgoing request. User attachments, the newest tool-image batch
and the stored messages keep their original data. See [attachments](workspace-tools.md#attachments)
and [session routing](providers.md#websockets-and-session-routing).

## Store and restore conversations

```yaml
sessions:
  enabled: true
  path: sessions.db
  allow_absolute_path: false
```

By default each profile stores history in SQLite beside its configuration.
A relative path must stay under the profile. An absolute path requires
`allow_absolute_path: true`. If the path would write into an installed
package, LingCore disables persistence with a notice. New databases use
private permissions on POSIX. Protect existing databases, too. They may
contain transcripts, tool results, attachment payloads and original file
bytes for CLI rewind.

A new session appears with its first message. `--no-session` disables
persistence and rewind for a CLI run. It leaves workspace files and other
profile state in place. Set `sessions.enabled: false` for a profile-wide
default. With persistence and `history_read` enabled, compaction summaries
include sequence references for paging through the current branch. Daily
also offers [earlier conversation lookup](daily-home.md#earlier-conversations).

Resume loads the newest valid compaction snapshot and the messages after
it. Only the latest two full snapshot bodies are kept. Older metadata
remains available. A session with no usable snapshot still loads its
complete history, including attachments, before windowing. Dynamic skills
are checked against current permissions. Session-only shell approvals
expire when the agent is replaced.

## Ownership and branching

A saved session allows one attached agent across CLI and web processes.
The owner renews its lease every 15 seconds. After a crash the lease
expires 60 seconds after the last heartbeat. Close a live frontend before
attaching another or start an independent branch. Stop older frontends
before upgrading. Back up a closed database if you may need to downgrade.
Opening it here migrates session history to schema v6. Older versions
will refuse a v6 database.

New workspace uploads are associated with the messages that reference
them. Forks in the same store share references. Deleting a session can
remove an unchanged app-created copy after its last reference disappears.
Cleanup checks the store, directory, file identity and content. It skips
ambiguous, changed, linked and legacy files. A transient I/O failure
leaves a local retry record for the next time the workspace is opened.
A caller deleting via a freshly opened `SessionStore` can supply the
trusted `workspace=` path or call `cleanup_uploads(workspace)`.

With history disabled, accepted files can still be saved to the workspace.
Chat deletion does not remove independent copies, memory, user files, backups,
external service data or provider records.

| Action | What survives |
| --- | --- |
| Stop | The submitted message and reported spend remain. Partial assistant and tool history rolls back. Completed external effects can remain. |
| [Steer](coding-cli.md#steer-while-the-agent-works) | The submitted message and complete tool batches remain for the next instruction. A running command finishes first. |
| Edit a stored message | `Agent.rebuild_for_edit` commits the rewind only after the new agent loads the surviving prefix. If it fails, the original agent keeps the session and its full history. |
| Same-profile fork | A validated prefix, compatible events and retained checkpoints are copied with new event IDs. The source is preserved. |
| [Cross-profile resume](coding-cli.md#resume-across-profiles) | The selected profile receives a transcript copy with its own permissions. The destination provider can receive the copied content, including attachments. Source grants and file checkpoints stay behind. |
| [CLI rewind](coding-cli.md#review-and-rewind-changes) | Chat rewind starts a branch before a selected prompt. File restoration is a separate, confirmed operation. |

Branches share the workspace. A conversation fork never restores files on
its own. Library users can call `SessionStore.fork_session` for a local
fork. For an edit, pass a synchronous factory to `await agent.rebuild_for_edit(seq, factory)`.
It receives the original user message and builds a replacement on the same
store and session. Install the returned agent, close the old one, and reuse
the returned message's attachments when regenerating the turn.
Close an agent with `await agent.aclose()` or `async with agent`.
Direct `attach_session` callers close the returned context. See
[session invariants](invariants.md#14-session-storage-and-replay) for
transaction boundaries, recovery and event cursors.

[Documentation index](README.md)
