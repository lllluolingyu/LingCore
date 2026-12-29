# Runtime invariants

These numbers match references in source comments and tests. Keep them
stable. Use the [architecture map](architecture.md) to find the code
responsible for a behavior.

| When changing… | Check |
| --- | --- |
| A model adapter or the loop | [1](#1-model-clients), [3](#3-frontend-events-and-cancellation), [5](#5-errors-and-retries), [6](#6-context-windows), [10](#10-prompt-composition), [15](#15-attachments) |
| A tool or plugin | [2](#2-tool-context), [4](#4-profile-environment), [7](#7-shell-execution), [8](#8-workspace-paths), [9](#9-network-access), [11](#11-tool-authorization), [13](#13-module-loading), [18](#18-plugin-hooks-and-background-input) |
| Stored state or retrieval | [6](#6-context-windows), [12](#12-profile-memory), [14](#14-session-storage-and-replay), [16](#16-knowledge-retrieval) |
| A frontend or worker | [3](#3-frontend-events-and-cancellation), [14](#14-session-storage-and-replay), [17](#17-chat-channels), [18](#18-plugin-hooks-and-background-input), [delegation](#delegation-and-workflows) |

## 1. Model clients

Keep provider SDKs out of the loop. The loop calls a duck-typed
`stream(messages, tools=...)`. Scripted clients implement the same
interface. Each adapter owns transport, stream assembly and provider
error classification. Keep Chat Completions message rendering in
`Message.to_openai()`.

Preserve provider-native message state in order for valid tool and session
replay. This includes Responses output items with encrypted reasoning
and Anthropic thinking signatures and redacted blocks. Keep readable
reasoning separate from reply text. Never expose opaque state in traces.
Responses uses `store: false` and local replay. Honor the
[backend-specific settings](providers.md) for transport, credentials,
usage and cache routing. Close clients the agent creates. Injected
clients remain caller-owned.

## 2. Tool context

Pass `ToolContext` to each tool. Keep the workspace, mutable options,
confirmations, plugin instances, progress callbacks, environment and
background inbox scoped to their agent. Share state such as `SkillState`
and `TodoState` within that context only. Never store mutable session state
in a module global. Use `ctx.getenv(name)` for environment values. Keep
secrets out of the copied and mutable `options` tree.

## 3. Frontend events and cancellation

Frontends consume `AgentEvent`. Keep the generic `run_session` driver
independent of provider SDKs and individual UIs. Run one turn per agent
at a time. Close event streams explicitly on early exit, and call
`Agent.aclose()` on replacement and shutdown.

**Usage and order.** Every request made on behalf of the turn reports
provider usage to its `UsageMeter` when available. Never invent missing
usage. Input includes cached tokens and output includes reasoning tokens.
The per-turn tally survives drains. Yield `UsageReported` before the next
event following the request. Emit the final `TurnStatsReported` immediately
before `Final` or `Error` for a committed user turn. Blocked input has no
turn stats. Stopped turns persist stats without emitting that event.
`model_ms` excludes tool batches including approval time, the user-message
hook and retry backoff.

Keep usage purpose labels through traces, storage and replay. Count
`output_rewrite` and `approval_review` toward spend. Only main requests
update the last chat input gauge. Missing labels in old records mean
`main`. Track [worker usage](#delegation-and-workflows) separately.
`PluginNotice` and `ToolProgress` are transient. Render notices before the
terminal event and progress before batch results. Neither belongs in
conversation history.

**Stop.** Cancel the turn driver with `Agent.cancel_turn()` and await it.
While `turn_pending_finalization` is true, the checkpoint stays reserved.
Capture `drain_plugin_notices()` before `finalize_cancelled_turn()`, then
render `drain_usage()`, the saved notices and the returned terminal event.
Normal Stop restores context, dynamic skills, approvals and todos to
their checkpoint, retaining the exact accepted user message. A Stop
during the observe-only `turn_end` hook returns the committed outcome.
Propagate cancellation of the enclosing session after cleanup.

**Steering.** `Agent.request_steer()` interrupts generation or waits for
a running command to finish. Keep the accepted input and complete
assistant/tool groups at the safe boundary. Suppress pending calls that
have not started. Check steering around command preparation and pending
Auto review. A steered `TurnCancelled` carries `steered=True`. The CLI
submits the queued message on the next read. Ordinary Stop returns queued
input to the editor as an unsent draft, including `/exit`. A live socket
host owns the queued instruction across disconnects. After the driver
stops, finalize once and submit the instruction through normal admission.
Reconnect must never resubmit it. See
[steering](coding-cli.md#steer-while-the-agent-works).

## 4. Profile environment

Resolve only the `.env` beside the selected YAML. Parse it literally before
YAML variable expansion and never mutate `os.environ`. Profile values
override exported variables. An empty profile value masks the environment,
causes required key lookup to fail and lets `${NAME:-default}` or
`ctx.getenv(name, default)` use its fallback.

Use variable names in configuration and commit only secret-free examples.
Keep values out of exceptions, diagnostic output and object representations.
Reject unknown profile fields. Preserve explicitly supported provider
sampling options. [Doctor](getting-started.md#connect-a-model) checks
names, sources and example coverage without creating runtime state,
contacting model providers or importing plugin code. Inspecting model
options must not refresh credentials or change the selection. Record
the destination even for a single model. If the previous destination is
unknown or changes, require explicit consent. Recheck the approved
destination under the session lease and publish it only after successful
initialization.

## 5. Errors and retries

- A tool failure becomes `ToolResult(ok=False)`. Reject malformed or
  non-object arguments via `ToolCall.invalid_arguments` before validation,
  hooks or execution, even if the tool has defaults. Preserve cancellation,
  budget exceptions and runner control signals such as `ProtocolFailure`.
- The SDK handles transient failures while opening a request, within
  `max_retries` and `timeout`. Classify a mid-stream interruption, stall
  or missing finish reason with `LLMStreamError`. The loop drops the
  unfinished response, emits `StreamRetry`, backs off with jitter and
  retries within `stream_retries`. Never silently replay partial tokens.
- On a provider output or context limit, discard all proposed tool calls
  and the incomplete native snapshot. Run `post_output` on partial text.
  Store the guarded result with `finish_reason` and `finish_detail`.
  `Error.partial_content` is authoritative, including the empty string.
  A value of `None` means no replacement. Do not retry a declared limit.
- A terminal client failure, exhausted retry budget or iteration cap emits
  `Error`. Propagate the SDK-independent error category into
  `ExecutionOutcome` so evaluation can distinguish transient failures,
  authentication and configuration errors without importing SDK types.

## 6. Context windows

Keep an assistant’s calls and all corresponding tool results in one
block. Preserve at least one block. `WindowContext` evicts whole oldest
blocks in a single pass toward `evict_to_ratio` after a hard cap is
breached. Remove evicted objects and payloads physically and advance the
monotonic `_floor`. Keep the rendered prefix append-only between evictions
when instructions and active schemas are stable.

Use a tokenizer already loaded in the process or a deterministic UTF-8
byte estimate. Lookup is lazy. Never download vocabulary data when
assembling an agent or rendering context. Count special-token spellings
as ordinary input. Invalidate measured context baselines on incompatible
prompt, schema, model or history changes.

`SummarizingContext` checks both caps before each model request. Pin the
current request and newest fitting tool group. Keep latest todos in a
pinned note appended to a summary or inserted as a synthetic `pinned`
head message on eviction. Do not put changing todos in the system prompt.
Defer a failed proactive pass while the request fits. Report a failed
mandatory pass without losing the canonical transcript. Persist the
working set at its transcript watermark. See [context limits](sessions.md).

## 7. Shell execution

Treat confirmation and isolation as independent. Honor the configured
[runner and timeouts](sandboxing.md). Missing or failed sandbox setup
must fail closed. Omitting the sandbox selects host execution. Only
explicit CLI Full_access overrides a configured sandbox for foreground
`run_shell` calls. Never mutate the profile’s runner, worker settings or
the process plugin’s sandbox requirement as a side effect.

Ask requires fresh consent on every shell call. Edit follows the configured
policy and eligible token prefixes. Auto may review only a genuine command
request from the active context. Keep review tool-free, with an independent
stable prompt prefix and usage purpose. Honor a `DENY` verdict. Ask the
user on uncertainty, provider refusal, invalid output, missing authority
or failure. Plugin, skill, network and snapshot confirmations retain
their own gates. See
[mode behavior](coding-cli.md#choose-permissions).

Keep command stdin disconnected from the frontend. Drain stdout/stderr
even after reaching the capture cap. Kill and reap the process group or
container on timeout and cancellation. Cleanup errors must preserve the
primary failure and leave an OCI watchdog armed if removal fails.

## 8. Workspace paths

An unset workspace resolves to `<profile>/workspace/`. An explicit relative
workspace resolves from the launch directory. Normalize a blank workspace
override to unset. Honor explicit state roots for isolated executions.

Use `resolve_confined` for static containment checks. For sensitive mutable
state use `confined_directory` and hold the validated directory descriptor
through the operation. Walk parents with `O_DIRECTORY|O_NOFOLLOW` and use
descriptor-relative enumeration, bounded regular-file reads, exclusive
creation, stat, unlink and atomic replace. Refuse unsupported operations.
Never reopen a validated path by name. Preserve these protections
for attachment ingest, Canvas transfers, search, staged output, file
restoration and the knowledge index.

## 9. Network access

Follow the [shared web policy](workspace-tools.md#web-access) for every
`fetch_url` redirect. Validate scheme, credentials, port and all resolved
addresses, including alternate numeric IP spellings. Bound resolution
and response size. Keep approved addresses pinned with the original
hostname for HTTP and TLS. Require confirmation for non-public targets
unless the operator explicitly exempts them. Scope one fetch approval
to its host and address.

Keep `NetworkPolicy` under `tool_options.fetch_url`. The bundled browser
uses the same settings and a per-session SOCKS5 proxy to vet and pin
connections, including subresources and redirects. Only explicit
navigation may request hostname approval. A [bridged port](frontend.md#port-bridge)
reaches just its isolated server. Document the weaker guarantees of
[attaching to Chromium](frontend.md#attaching-to-a-running-browser).
Never treat a network question as approval for a shell prefix.

## 10. Prompt composition

Call `composer.compose` with an immutable `ComposeContext` on every
iteration. Use `StaticComposer` for a fixed prompt and `LayeredComposer`
for live context. Re-read the first usable project instruction file via
bounded, confined reads. Changes to skills take effect on the next
request. Composition never grants tool access.

Keep approved [environment snapshots](coding-cli.md#save-an-environment-snapshot)
separate from authored `world.md`. Require fresh approval for the exact
text, destination and revision. Lock and atomically replace mutable state.
Keep runtime observations out of isolated evaluation identities.

## 11. Tool authorization

Apply the same authorization to schema advertisement and dispatch. The
profile’s `tools` list is the ceiling for builtins, skills and plugins.
Narrow the starting set with either `initial_tools` or `skill_gated_tools`.
Active skills can enable only their requested tools within the ceiling.
Snapshot permissions once for a whole model-produced batch. Skill changes
must never authorize or revoke sibling calls.

Static engagement counts as operator consent. For dynamic activation,
offer only instruction-only skills or those with at least one authorized
request. Require an affirmative confirmation for high-risk grants and
record the exact set approved. Union the configured name-based list with
every authorized tool declaring `high_risk=True`. The latter cannot be
overridden away. Check grants on both restore and dispatch. Do not mutate
the base registry when a skill changes.

Host-supplied `extra_tools` live in a private registry. Only those named
in `terminal_tools` may honor `ToolOutput.end_turn`, after all calls in
the batch finish. Command policies and [access modes](coding-cli.md#choose-permissions)
can further narrow what the model can use.

## 12. Profile memory

Resolve memory against the profile directory using the effective tool
options, including caller overrides. Reject relative escapes. Absolute
paths require `allow_absolute_path: true`. Never write inside the installed
package. Check `max_bytes` against the final file. `remember` requires a
new key and `modify` and `forget` require existing keys.

Keep `inline_bytes` separate from storage capacity. Daily pins a framed
snapshot on first composition. Reuse it on resume and forks only while
every selected entry identity remains present. Prioritize pinned entries
within the snapshot budget. Show old and proposed values when requesting
consent. Never automatically rewrite memory with a model. See
[Daily memory settings](daily-home.md#memory-settings).

## 13. Module loading

Discover plugin manifests without executing their Python. Explicit
`plugins` enablement is required for third-party code and for hooks,
commands and prompt layers. A broken unrelated plugin should be reported
without breaking other profiles. Observe [discovery order and shadowing](plugins.md#discovery-and-consent).

Load eligible skill and plugin modules before taking a registry subset.
Use resolved paths for module identity. Reject declared collisions,
missing or undeclared registrations and replacement of existing objects.
Validate plugin name prefixes, including skill modules. On failure,
restore the registry and synthetic import state. Previously loaded code
cannot confer consent on a later profile.

## 14. Session storage and replay

Use [profile-local session storage](sessions.md#store-and-restore-conversations)
with the same path rules as memory. A package-internal database path
disables persistence with a visible notice. Create ordinary session rows
in the first message transaction. A silent session leaves no empty row.
For attached agents check the lease token and epoch inside every write
transaction. Expired owners cannot renew, mutate or close a replacement’s
lease.

- **Transcript.** Keep stable message sequences. `trim_dangling` removes
  incomplete tool-call blocks anywhere in history and any orphan results.
  A lone trailing user message is valid. Store accepted user text in
  `Message.input_text` separately from context and expansions.
- **Events.** Anchor compaction, dynamic skill state, todo snapshots and
  turn statistics to message sequences. Use monotonic event IDs that
  survive branch deletion without reuse. Write `turn_stats` against the
  turn’s own user row after rollback. Skip them on pending rollback.
  A statistics write failure cannot change the turn outcome.
- **Restore.** Validate snapshots newest first against ordered, complete
  canonical blocks, the synthetic summary and assistant turn count.
  Legacy snapshots require an exact canonical suffix. Replay only the
  later tail. Keep two full snapshot bodies plus older metadata. Corrupt
  derived state must leave the transcript usable. A corrupt latest skill
  state fails closed. Restore only currently offered skills with compatible
  grants and respect the concurrent-skill setting.
- **Stop and Edit.** Use the exact sequence returned by the user append.
  Stop keeps that row and atomically removes the assistant/tool tail and
  derived events for the cancelled turn. Retry failed durable cleanup
  before another turn. Edit accepts only ordinary user messages, keeps
  original attachments for regeneration, removes the selected row and
  later history, releases ownership and rebuilds from surviving state.
- **Forks.** Validate a complete inclusive prefix. Copy messages and
  compatible events under `BEGIN IMMEDIATE` with fresh event IDs and
  immediate parent, root and boundary metadata. Preserve the source.
  [Cross-profile resume](coding-cli.md#resume-across-profiles) requires
  explicit consent before copying a consistent workspace-bound CLI
  transcript. Commit the branch, destination and new lease together after
  startup succeeds. Do not import source permissions, usage, opaque provider
  state or file checkpoints.
- **File checkpoints.** Keep tracked writes distinct from observations
  around commands. Read content and mode from the same file descriptor.
  Omit verified net-zero changes. Keep conflicts visible and refuse
  incomplete or mismatched restores. Stop does not reverse external effects.
  See [CLI rewind](coding-cli.md#review-and-rewind-changes) for limits.

## 15. Attachments

Validate image and PDF signatures against extensions and enforce byte
limits. Accept `text` only for valid UTF-8 without NULs. Classify other
data as `binary`. Stage every accepted user attachment with a collision-safe
exclusive create under `attachments/`. Keep all parents open through the
operation. Inline capped text and describe binary locations at ingest.

Run blocking ingest off the event loop, then prepare PDF and vision
fallbacks once before commit. If a prepared-message policy needs to inspect
the conversion, ingest locally in memory and publish files only on approval.
Join in-flight writes on cancellation and release uncommitted reservations.
Failures become notes and cancellation still propagates. Retain original payloads. At render time select native
parts by `llm.modalities`. Render plain text for Chat Completions when
no native part remains. A fallback vision model must accept images. See
[attachment limits and examples](workspace-tools.md#attachments).

## 16. Knowledge retrieval

Keep `grep` and status checks offline. Require explicit embedding opt-in
for indexed and hybrid search. Reranking is independent. Resolve only
the configured provider’s credentials through `ToolContext`. Bound calls,
batches, candidates, excerpts and total return size.

Use deterministic chunks, content-hash vector reuse and stable source
references. Exclude runtime artifacts. A full build removes deleted
documents. Check metadata and content hashes before citing indexed data.
Serialize writes under a persistent, confined advisory lock shared by
tasks and processes. Support cancellation while waiting. Read SQLite
through a bounded descriptor into memory and publish the serialized
database via exclusive create and atomic replace. Never reopen an
attacker-swappable workspace pathname. See [knowledge retrieval](knowledge.md).

## 17. Chat channels

Keep optional transport SDKs behind their channel adapters. For the
standalone [Telegram bridge](telegram.md), admit only allowlisted users
in private chats. Scope mutable state and profiles per user. Serialize
update dispatch, own turn tasks explicitly and bound deduplication. Keep
the active session selection durable. Replace an invalid selection only
after a new runtime builds successfully. For [Lark and Feishu](lark.md),
isolate by conversation and sender and enforce group allowlists and mentions.
[Daily home](daily-home.md) shares state only through configured principals.

Bind approvals to the requesting user and conversation. Refuse automatic
shell approvals and background process launches in standalone chat
bridges. Stop and shutdown deny pending approvals. Keep consuming a
turn after a rendering failure. Preserve committed results, attempt bounded
delivery and log only safe diagnostics. Exception text can contain tokens.

## 18. Plugin hooks and background input

Create one instance per enabled plugin per agent. Freeze hook context,
options and event views. Apply bounded calls in profile order, fail closed
by default and propagate cancellation. A `user_message` block precedes
workspace ingest, media requests and transcript commit. The optional
`prepared_message` hook runs after conversion and before publication.
`before_tool` follows authorization and validation.
Hook approval never bypasses tool approval. The frontend bounds human
response time. `after_tool` can patch content before commit while
preserving tool identity, success and attachments.

Run `turn_end` after commit. The synchronous `turn_rolled_back` observes
restored context on Stop, failure or abandoned streams, even if durable
cleanup is pending. It must not block. Close instances in reverse order.
For prompt templates, screen both expanded text and the original command
held in `display_text`. Keep expansions out of the cached system prefix.
See the [hook API](plugins.md#stable-python-hook-api).

An opted-in frontend can turn events from `BackgroundInbox` into a new
turn. Producers never block or start requests. The inbox holds 64 events,
limits each to 2,000 characters, delivers at most 16 together and reports
overflow. Monitor input is untrusted, grants no authority and uses
`name="monitor"` and `input_text=None`. It cannot be edited as user input.
Pause wakeups on user Stop until the next submitted message. Preserve
drafts when an event wakes an idle editor. Closing the inbox releases
waiters. [Process monitors](frontend.md#monitor-command-output) must
cancel their source and discard queued events on rollback or shutdown.

## Delegation and workflows

Charge foreground workers through `DelegatedUsageReported` and
`TurnStats.delegated`. Drain both usage channels after Stop. Legacy
records without `delegated` load an empty tuple. Worker spend and transient
progress must not alter the main context gauge. Background run sources
use the same bounded, untrusted inbox.

Intersect role permissions with the authorizing parent batch, requested
narrowing and inherited limits. Stop and Edit detach affected run journals
without deleting them. Never replay a started workflow node with possible
side effects. The superagent domain engine owns ticket decisions.
Approval authority comes only from verified host callbacks. Chat text
and model arguments cannot grant authority. See
[workflows and superagents](workflows-and-superagents.md).

[Documentation index](README.md)
