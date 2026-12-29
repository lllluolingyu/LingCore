# Changelog

Notable user-facing changes to LingCore are documented here. The project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.8.4] - 2026-12-29

### Security and privacy

- Keep approval reuse limited to exact foreground actions. Use `/mode clear`
  to revoke CLI grants. Auto reviews discard prior turns and skip recognized
  credentials.
- Apply input admission before upload and conversion. Plugins can check derived
  text with `prepared_message`. Custom output filters run before release and replay.
- Limit private files in search and indexing, mask recognized credentials, isolate
  external CLI environments and show safe provider diagnostics.
- Track managed uploads through forks and deletion. The first open upgrades
  sessions to schema v6. Stop older frontends and back up before upgrading.

### Fixed

- Saved chats now record the model destination even on single-model
  profiles. An unknown or changed destination requires confirmation before
  sharing history. Update LingCore and LingChat together. In Home, Telegram
  or Lark, use `/new` to start fresh when a saved chat needs confirmation.
- Cross-profile `-c`, `--resume` and `/resume` ask before copying history,
  tool results or attachments. A failed startup leaves no branch behind.

## [0.8.3] - 2026-12-28

### Added

- Check [Daily Home](docs/daily-home.md#start-home) with
  `lingcore home status -p profiles/daily`. Add `--json` for the owner lock,
  scheduler freshness, database readability and notification counts.
  The check leaves missing and older databases untouched.
- Home hosts can wait for terminal turns and scheduled deliveries before
  stopping. Deferred notifications remain queued for the next scan.
- Hosts can check whether the chat store is readable without loading
  conversation content. This release keeps the existing session and Home
  schemas.

## [0.8.2] - 2026-12-28

### Added

- [Check every configured model](docs/model-selection.md#check-all-choices-before-starting)
  with `lingcore doctor --all-models`. Start one new CLI conversation with
  `--model ALIAS`. If a saved model is unavailable, the interactive CLI
  can offer configured alternatives and asks before sharing the chat.

### Changed

- [Frontend, Teaching and Team](docs/model-selection.md#choose-a-starting-model)
  now offer ChatGPT and DeepSeek. Frontend and Teaching start with ChatGPT.
  Team starts with DeepSeek. Review the provider before starting an existing
  deployment with the new templates.
- Daily keeps its optional editor settings in
  [`models/rewrite.yaml`](profiles/daily/models/rewrite.yaml). Use
  [profile upgrade](docs/daily-home.md#upgrade-a-daily-copy) to bring the
  definition and its reference into a writable copy together.

## [0.8.1] - 2026-12-27

### Added

- Profiles can [share model definitions](docs/model-selection.md). Use
  `/model` and `/effort` between turns to change the model or reasoning
  level for the current conversation. Saved chats remember the selection.
- The [emotional support profile](docs/psycho.md) includes check-ins,
  listening prompts and personal notes that require approval to save.

### Fixed

- `Agent.rebuild_for_edit` commits the rewind and session handoff together.
  If the replacement agent fails to load, the original agent keeps the
  conversation and can accept another turn. Use LingChat 0.8.1 or later
  for this protection in the browser.

## [0.8.0] - 2026-12-24

### Upgrade notes

- Close all frontends before upgrading. Opening a session database with
  LingCore 0.8.0 migrates it to schema v5. Older versions cannot reopen
  the migrated database. Upgrade [LingChat](https://github.com/lllluolingyu/LingChat)
  to 0.8.0 if you share profiles with the web app.

### Added

- The [coding CLI](docs/coding-cli.md) accepts steering while the agent
  works. A running command finishes before the next message takes effect.
- Local file summaries and `/rewind` for chat, tracked file edits or both.
- Ask, Edit, Auto and Full_access modes. Auto uses the main model by default
  for command reviews and asks the user when uncertain.
- A workspace session picker and cross-profile resume. The selected profile
  receives a new conversation branch with its own permissions.
- [Telegram](docs/telegram.md) and [Lark](docs/lark.md) acknowledge accepted
  messages with a reaction when the channel permits it.

### Changed

- `-c` selects the most recent workspace-bound CLI conversation. Older local
  sessions can be selected with `--resume`.
- The CLI lists `/exit` once in help and completion. Stopping a running
  command returns queued input, including `/exit`, to the editor as a draft.
- File summaries show permission changes. Temporary files removed during
  the turn and edits fully undone by commands leave no stale rewind entries.
- The [documentation index](docs/README.md) groups setup, usage, extension
  and contributor guides. The README now includes a short first session.

## [0.7.5] - 2026-12-22

### Added

- Every profile supports `/status` and `/compact`. Check context headroom,
  cache hits for the latest chat request and the whole session, and recent
  compaction history. Manual summaries keep the latest exchange when it fits.
- Select an argument-free slash command to run it. Tab still inserts the
  command. Press Esc to return from the terminal status panel.
- Hook plugins can set `silent: true` to hide routine context notices.
  Errors and blocked actions remain visible.

### Changed

- Context estimates use reported usage for an unchanged request prefix and
  estimate only new messages. Billing totals still use provider reports.
- Daily uses a 128,000-token window, SIWC WebSocket transport, a silent clock
  and a shorter `/today` briefing that skips verified empty groups.
- Daily allows the TUN proxy fake-IP ranges by default. The proxy controls
  how those hostnames resolve. Set `tool_options.fetch_url.allowed_networks`
  to `[]` to restore approval prompts for those addresses.

## [0.7.4] - 2026-12-20

### Breaking changes

- Daily state uses schema 2 and requires a fresh database per principal.
  Existing version 1 databases are left untouched. See the
  [Home setup guide](docs/daily-home.md#upgrade-a-daily-copy).

- Daily no longer copies requests and replies into a journal. Remove
  `journal_read` and `tool_options.journal_read` from existing profiles.
  Enable `daily_recall` for interactive access to earlier conversations.
- The `memory` tool no longer accepts `kind` or `expires`. Use
  [episodes](docs/daily-home.md#saved-episodes) for dated decisions,
  reasons and outcomes. Remove `auto_compact` and `compact_at_ratio`
  from `tool_options.memory`. Conversation compaction is unchanged.
- `memory(action="read")` now lists keys and short previews in pages of
  ten. Pass `query` to search keys and text or `key` to read one entry.

### Added

- Daily can switch between an API key and Sign in with ChatGPT through
  `LINGCORE_DAILY_BACKEND` in its local `.env`.
- [Daily Home](docs/daily-home.md) adds task and schedule reminders in
  agendas, keyword searches across closed sessions, episode aliases, task
  archiving, recurring alerts and a single approval for a task with a reason.
  Private scheduled agendas can opt into linked notes.
- Calendar imports support weekly and monthly BYDAY rules. Home can
  refresh read-only HTTPS and Webcal subscriptions.
- Home retries failed notifications with backoff, resumes multipart sends,
  and keeps delivered items for 90 days by default. Use `lingcore home retry`
  to resume paused deliveries after fixing the cause.
- `lingcore home chat` supports principal selection, stopping a turn,
  interactive attachments, completion, Markdown and token usage.

- [Persistent WebSocket requests](docs/providers.md#websockets-and-session-routing)
  for OpenAI Responses and Sign in with ChatGPT, with HTTP fallback when
  the endpoint declines the upgrade. All LLM backends can send a stable
  `x-session-id` header. The bundled `coding` profile enables both features.
- [`daily_recall`](docs/daily-home.md#earlier-conversations) lists closed
  sessions and available summary excerpts in the user's session store.
  Read recent messages or jump to a sequence number. Results reflect Edit,
  Stop and session deletion. Scheduled runs, linked group chats and
  delegated workers cannot use this tool.
- Tool authors can use [`ToolPolicy`](docs/plugins.md#prompt-template-commands)
  to declare read-only arguments, tool dependencies and permitted subcalls.

### Changed

- LingCore and its Harbor bridge now use the
  [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE). See [NOTICE](NOTICE)
  for earlier Apache-2.0 grants.
- The CLI loads providers on demand and incrementally parses streaming
  Markdown. Basic terminals and pipes retain line-oriented input.

- The [Daily template](docs/daily-home.md#memory-settings) sets an 8 KiB
  file limit and keeps the 4 KiB prompt budget. Set `pinned: true` to
  prioritize an entry. Entries with equal priority keep their file order.
- Memory confirmations show the stored and proposed values. Successful
  writes reclaim space from expired entries in older files.

### Fixed

- Git snapshot capture and worker patches now work on macOS. Git enters
  the opened repository directory in an isolated child process.
- `fetch_url` normalizes numeric IPv4 addresses before checking the
  network policy so macOS and Linux agree on addresses with leading zeros.
- Superagent databases and the LingChat approval panel now open on macOS
  and other supported platforms without Linux procfs.
- Offline evaluation accepts the standard macOS temporary directory even
  when its path includes a symlink.
- Forgetting a preference refreshes affected snapshots on their next use,
  including after resume or fork. Temporary read failures preserve the
  saved snapshot, and warnings clear when the file fits again.
- The home scheduler can load Daily's plugins before the first agent starts.

## [0.7.3] - 2026-12-12

### Added

- Daily's [`agenda_read`](docs/daily-home.md#daily-commands) combines
  appointments, conflicts, open tasks and authorized linked notes in one
  call. It flags incomplete coverage and uncertain event times. `home_status`
  reports service activity, delivery configuration and pending failures.
- [Tasks](docs/daily-home.md#tasks-and-history) support edits, cancellation,
  priorities, history, calendar links, fixed intervals in days and one-time
  reminders. `schedule` also supports standalone reminders.
- [Daily profile upgrades](docs/daily-home.md#upgrade-a-daily-copy) can
  preview changes with `lingcore profile diff daily` and update unchanged
  template files with `lingcore profile upgrade daily`. Local edits and
  deletions are preserved. Doctor checks Daily capabilities and configuration.
- [Command templates](docs/plugins.md#prompt-template-commands) can limit
  tools per turn with `tools`, declare `required_tools` for scheduled runs
  and disable scheduling with `schedulable: false`. Frontends that rebuild
  resolved inputs must preserve `UserInput.command_tools` and `read_only`.
- `calendar_list(agenda_day=...)` returns a structured view in the user's
  clock timezone. Both `calendar_update` and `calendar_remove` accept typed
  occurrence selectors. Replacement calendars can supply an alarm reader
  through `calendar_alarms`.

### Changed

- Repeating event removal requires an explicit scope and confirmation.
  Cancel one occurrence using its original start, including after a move.
  Removing an ordinary event with visible linked notes also requires
  confirmation. The notes remain available as history.
  Home reads alarms only from the authorized calendar provider.
- Daily commands limit tool access per turn. Only `/today` and `/plan` among
  the six bundled Daily commands support scheduled runs. Check existing
  command schedules before upgrading the templates.
- `task_list` returns pagination metadata when a result exceeds the page
  limit. Short lists retain their array format unless paging is requested.
  Cancelled tasks omit `done`. Reopen a completed task before cancelling it.

## [0.7.2] - 2026-12-12

### Added

- [Daily episodes](docs/daily-home.md#saved-episodes) preserve decisions,
  observations and outcomes across sessions. Use `episode_update` to save,
  correct or forget an episode with confirmation and `episode_read` to
  recall it. Episodes can expire and link to tasks, events, series or
  individual meetings.
- Interactive `/today` allows one lookup of linked episodes and blocks
  writes. Scheduled agendas exclude episodes. Profiles with episodes
  disable scheduled journal reads by default.
- Command authors can set `read_only: true` to restrict a turn to local
  reads and skip its journal handoff. Frontends pass that setting through
  `UserInput.read_only`. Turns that use episode tools also skip the handoff.
- Calendar listings expose original occurrence selectors for linking
  decisions to individual meetings. A replacement `calendar_list` can
  provide a `calendar_resolver` to verify links against its own data.

### Changed

- Profiles enabling `episode_update` must also enable `episode_read`.
  To permit scheduled journal reads explicitly, set
  `tool_options.journal_read.allow_scheduled` to `true`. Profile validation
  checks memory settings and rejects unknown journal options.

### Fixed

- Persistent memory compaction rejects incomplete responses and changes
  to the set of keys, preserves metadata, and skips confirmed writes and
  deletions. Compaction runs outside the inter-process file lock.
- The Daily template now allows 64 KiB on disk while keeping the framed
  session snapshot within 4 KiB. Snapshots omit metadata and expired entries
  before selecting whole entries. The memory tool can read a single key.
  [Existing profiles keep their configured limits](docs/daily-home.md#memory-settings).
- Calendar duration edits preserve the original start and floating time
  form. Moving a meeting preserves the original occurrence identity.
  Agendas keep appointments visible when a link cannot be verified and
  omit notes with unverified calendar links, even on a matching task.

## [0.7.1] - 2026-12-12

### Breaking changes

- Rename the profile's top-level `memory:` section to `context:` and each
  role's `memory:` section to `context_window:`. The old keys fail validation.
  Keep persistent memory settings under `tool_options.memory`.
- In Python, switch from `lingcore.memory` to `lingcore.context`. Replace
  `MemoryCfg` with `ContextCfg`, `ShortTermMemory` with `ConversationContext`,
  `WindowMemory` with `WindowContext` and `SummarizingMemory` with
  `SummarizingContext`. In `lingcore.sessions`, `SessionMemory` becomes
  `SessionContext`. Use `Agent(context=...)` and `Agent.context`. The old
  names have no aliases.
- Traces and Harbor ATIF trajectories now use the `context.compact` span.
  ATIF projections skip older `memory.compact` events.
- Evaluation locks created before the rename report profile drift because
  the profile identity now includes `context` in place of `memory`. Keep old
  locks for historical jobs and resolve a new lock for further runs.
- LingChat 0.7.1 requires the renamed API and `SessionBusyError`. Its
  compatibility code for older 0.7.x cores has been removed.

### Added

- [Sign in with ChatGPT](docs/providers.md#sign-in-with-chatgpt-for-open-source-use)
  is available through `llm.backend: openai-siwc`. Use `lingcore siwc login`
  to connect an account and `lingcore siwc models` to list available models.
  Switch registrations with `lingcore siwc accounts --select <client-id>`
  and disconnect with `lingcore siwc logout`. Doctor checks saved credentials
  and plan-use consent locally.
- [Daily home](docs/daily-home.md) connects local sessions and explicitly
  linked Telegram, Lark and Feishu identities to a shared workspace,
  calendar, memory and session store per principal. Use `lingcore home serve`
  to run the service, `lingcore home chat` to join it and
  `lingcore home inbox` to read local notifications. The console and chat
  channels support `/fork` to continue a copy of another session.
- Lark and Feishu support approval cards with **Approve** and **Deny**
  buttons. If a card cannot show the full request or fails to send,
  the bot falls back to text with `/approve` and `/deny` commands.
- Daily adds `task_list` and `task_update` for commitments and due dates,
  `journal_read` for dated session handoffs and `schedule` for approved,
  expiring command schedules and file watches. Home delivers calendar
  alarms, file changes and read-only scheduled replies with quiet hours
  and retries across restarts.
- [Worker controls](docs/workflows-and-superagents.md#delegate-independent-tasks)
  let the parent continue working after `spawn_agent`, collect reports with
  `wait_agent` and stop a worker with `interrupt_agent`. Unfinished workers
  started this way stop at the end of the turn. Coding adds a read-only
  `explorer` role.
- In persistent sessions, `history_read` retrieves earlier messages and
  tool results by sequence number on the current branch. Compaction
  summaries can cite these records.
- `apply_patch` validates paths and hunks for a group of file additions,
  updates, moves and deletions before applying edits. The single-file
  `patch_file` tool still accepts unified diffs.
- [`browser_flow`](docs/plugins.md#bundled-browser-plugin) batches up to
  50 actions and assertions. It reports progress on failure and can return
  a shorter diff against a previous snapshot with `since_snapshot`.

### Changed

- The bundled coding profile now defaults to `openai-siwc` and
  `gpt-6.2-sol`. Run `lingcore siwc login` before first use. Existing
  profile copies keep their configured backend.
- Daily now asks before changing core memory and records entry metadata
  and optional expiry. A session keeps its initial snapshot on resume.
  The 0.7.1 template sets both storage and inline limits to 4 KiB.
  Version 0.7.2 raises the storage limit.
- Daily output rewriting is opt-in via `LINGCORE_REWRITE_ENABLED=true`.
  The example environment now defaults to SearXNG. Set `SEARXNG_URL` or
  select another provider with `LINGCORE_SEARCH_PROVIDER`. The template
  also drops the default proxy network exemptions for web fetches.
- With compaction enabled, LingCore checks the prompt, tool schemas and
  history before each request, including tool follow-ups. By default, each
  pass uses at most three model calls for summaries
  (`context.compaction.max_summary_calls`). If compaction fails at a hard
  limit, LingCore retains the transcript.
- `llm.max_request_bytes` defaults to 32 MiB. Oversized requests and HTTP
  413 responses can trigger a retry without older tool images. User
  attachments, the newest tool-image batch and stored history stay intact.
- Agent assembly and plugin discovery cache parsed plugin manifests and skill
  front matter by file content, instead of re-parsing every bundled YAML file
  for each Agent.
- The test suite runs in parallel with `pytest-xdist` (`uv run pytest -q -n
  auto`), and CI uses it for full LingCore runs.

### Fixed

- The Responses backend assembles interleaved content in output order.
  When the final output list is empty, it checks completed stream items
  before executing tools.
- Small context windows can still compact the retained conversation when
  the system prompt and tool schemas leave too little room for a summary.
- Home reserves the service lock at startup. Session clients can catch
  `SessionBusyError` when another live agent owns the selected session.
- Opening a new daily state database from two connections at once (the home
  tick and an inbox read on a fresh profile) no longer fails one of them with
  "database is locked"; the second waits while the first switches it to WAL.

## [0.7.0] - 2026-11-15

### Fixed

- Restore the high-risk confirmation floor, use current frontend confirmation
  callbacks, and validate panel approvals against published service authority.
- Settle terminal launch effects, preserve router identity across restarts, and
  avoid duplicate final reports or successful approval-card deliveries.
- Validate workflow collection types, preserve Python orchestration errors and
  child blocks, align resume context with workers, and stream artifact I/O.
- Prevent repository-controlled Git filters and helpers from executing on the host
  during snapshot finalization or builtin Git inspection.
- Isolate ticket lifetimes from router rollback; deliver executor follow-ups and
  approver cards, preserve progress/final distinctions, and honor configured slots.
- Bound superagent history and idle database work; retain failed routing decisions
  for correction and initialize GitHub cursors without replaying old comments.
- Preserve optional results and blocked dependencies, apply output guards to worker
  submissions, and report background deadlines. Resume, retention, frozen-input
  verification and channel confirmations now respect their lifecycle boundaries.

### Added

- Role-based delegation with inherited authorization, typed terminal results,
  ancestor budgets, separate worker usage, and cancellable progress.
- Session schema 4 run journals, worker lineage, frozen/snapshot/scratch workspaces,
  retained patches, background completion, continuation, and retention commands.
- Bounded declarative and explicitly consented Python workflows, pipelined maps,
  safe value-based resume, model-facing workflow tools, and a 40-worker review example.
- Superagent domain engine, durable effects/outbox, host-verified per-ticket tool
  approvals, sandboxed executors, restart recovery, source adapters and team template.
- Run/service CLI commands, offline diagnostics, frontend progress and an authenticated
  LingChat needs-person panel in the companion workspace.

## [0.6.1] - 2026-11-10

### Added

- Lark/Feishu conversational channel via `lingcore[lark]` (or `[feishu]`),
  with WebSocket reception, allowlisted DMs/groups, isolated persistent sessions,
  image/file attachments, expiring tool approvals, and offline `doctor` checks.
  Run `lingcore lark` or `lingcore feishu`; see [setup](docs/lark.md).
- Coding `/init` command and `world` tool for inspecting the runtime and saving
  an explicitly approved environment snapshot in private `.lingcore/world.md`
  state, without modifying authored profile instructions. Saves use atomic
  publication, a cross-process lock, and revision checks; chat state is per user.
- Experimental output rewriting, enabled in the daily profile, with independent
  model, endpoint, and credential configuration. Completed replies are buffered,
  rewritten, guarded, and persisted; failed or incomplete rewrites retain the
  original response, and Stop and execution budgets remain effective.

### Fixed

- Rewrite usage retains its purpose in live events and saved turn statistics,
  allowing frontends to include its spend without replacing the main context
  gauge. Legacy usage records default to `main`.
- Runtime world state no longer imposes its size or symlink restrictions on
  authored `world.md`, or suppresses an inline persona after restart.
- Evaluation documentation explains lock migration after tool/profile changes;
  private host snapshots remain outside isolated candidate identity.

## [0.6.0] - 2026-11-01

### Added

- Native OpenAI Responses backend (`llm.backend: openai-responses`) with
  streamed text/function calls, encrypted reasoning replay across tools and
  session resume, image/PDF inputs, and provider-reported token usage.
- Opt-in local tracing with request usage, tool/hook/approval spans, bounded
  redacted content, and `lingcore trace show` for offline inspection.
- Native evaluation suites with fresh workspaces and profile state, scripted
  turns, execution budgets, deterministic artifact/tool-policy graders, and
  reports that distinguish execution failures from grading failures.
- Offline `eval resolve` and `eval validate`, locked execution plans,
  interrupted-job recovery with `eval resume`, and evidence-only `eval regrade`.
  Attempts remain immutable; infrastructure retries are independent of scores,
  and reports account for selected and all-attempt usage separately.
- An isolated Harbor 0.25.0 bridge for Docker terminal tasks, with supervised
  command execution, cleanup, reward reports, separate-verifier regrading, and
  ATIF trajectory export. Harbor remains outside the base installation.
- Publisher verification for Terminal-Bench 4.0.0 task packages and
  capability-based selection of CPU development subsets. Full benchmark
  eligibility requires the complete release and its repetition/reward policy;
  development subsets are not leaderboard results.
- Nightly synthetic Harbor Docker integration checks at 03:17 UTC, also
  available through manual CI dispatch. These use fake model clients; the
  nightly schedule does not run the unrelated CI matrix or paid benchmarks.
- A five-case native regression suite with three repetitions, covering files,
  source citations, retrieval after source updates, calendar DST recurrence,
  and multi-turn invoice updates. The suite and cases live in
  [tests/fixtures/evaluation](tests/fixtures/evaluation).
- Offline `eval compare` for compatible preserved jobs, including selected
  regrades, per-case regressions/improvements, paired latency and usage deltas,
  and deterministic case-level bootstrap intervals. Incomplete evidence
  suppresses aggregate scores and uncertainty; stale report summaries are
  reconciled against the execution ledger without rewriting the source jobs.

### Fixed

- Evaluation and trace paths accept `..` locators, including external Harbor
  datasets and locks stored in a separate directory, while retaining symlink
  protection.
- Harbor regrades retain identities for ungradable cases and carry updated
  reward details into comparisons. `--grades latest` selects the latest
  completed grading pass; failed and interrupted passes remain available by ID.
- Incomplete Responses output retains its declared error and partial text even
  when the terminal snapshot omits streamed text. Malformed sampling settings
  are rejected during profile validation and offline diagnostics.
- Resuming the active Telegram session retains its agent. Failed interactive
  CLI session switches preserve the current session and its state.
- Failed SQLite lease release stops heartbeat renewal, and compaction, skill,
  and todo snapshots validate ownership before reading their transcript anchor.
- Generator cancellation preserves the cancelled execution outcome and the
  frontend's explicit turn-finalization handshake.
- Oversized Harbor artifacts are recorded as `oversized` in the evidence
  manifest without invalidating a verifier result. Confined reads distinguish
  byte-limit failures from unsafe-path errors, which still fail collection.
- Concurrent frontends can no longer attach agents to the same stored session.
  Schema v3 adds renewable leases with owner tokens and monotonically increasing
  epochs. Writes, runtime events, Stop, Edit, and deletion check ownership in a
  SQLite write transaction, preventing interleaved transcripts and stale
  rollbacks from removing another agent's work. Edit invalidates the previous
  working set; closing an old agent cannot release its replacement's lease.
  A crashed owner's lease expires after 60 seconds; live owners renew every
  15 seconds. Close existing frontends before upgrading the session database.

## [0.5.1] - 2026-10-26

### Fixed

- Malformed or non-object tool arguments are rejected before hooks or execution,
  instead of accidentally running tools with default arguments.
- Provider output/context limits produce an explicit incomplete-response error,
  preserve output-guarded partial text and completion metadata in session history,
  and never execute a cut-off tool batch. Provider hints and dropped-call counts
  survive replay, and Telegram fallbacks retain the guarded partial reply.
  These limits are not retried as transport failures.
- Browser observations wait for configurable, bounded DOM quiet across navigation
  and popup changes. Typing focuses fields without clicking and supports editable
  iframe/frame bodies, including inputs covered by styled labels or overlays.
- Calendar listings keep unsupported recurring series visible even after their
  original occurrence, with an explicit incomplete-coverage warning. Adding an
  event also warns when those series prevent a complete overlap check.
- Calendar events preserve explicitly chosen instants during the repeated hour
  at the end of daylight saving, compare timed endpoints in UTC, and retain
  elapsed durations across offset changes. Recurrences skip nonexistent local
  times without consuming `COUNT`. A repeating event starting in the second
  occurrence of an ambiguous time uses `EXDATE`/`RDATE` to preserve that instant
  while keeping future occurrences at the same local time.

### Added

- `process_monitor` runs bounded command watches and queues output as background
  input, waking the Agent between turns without another user message. Monitor
  input remains distinct from human messages in stored history and summaries.
- Interactive CLI monitor wakeups preserve the current input draft and cursor.
  Stop pauses automatic wakeups until the next user message; watches close with
  the Agent and retain the profile's sandbox and approval rules.
- `browser_scroll` scrolls the page independently of editor focus and returns
  actual movement, a fresh snapshot, and a viewport screenshot. The frontend
  profile enables it.
- `calendar_update` patches saved events atomically by id, retaining omitted
  details, imported properties and alarms. Repeating events require an explicit
  whole-series or single-occurrence scope; a moved occurrence retains its
  original start as its selector and other occurrences remain visible.
- The daily profile enables `calendar_update` and adds `/today`, a short agenda
  using the clock's date, that day's calendar and saved preferences, without
  writing new events or promising reminder delivery.
- `calendar_remove` takes events off the calendar by the id that
  `calendar_list` and `calendar_add` now show; a repeating event is removed as
  a whole series.
- `calendar_add` reports saved events that a new event overlaps, and
  `calendar_list` takes a `query` that finds an arrangement by its title, place
  or notes, searching ten years ahead when no `end` is given.

### Changed

- The coding and frontend templates now use `gpt-6-astra` by default.
  Teaching switches to `claude-opus-5-5`, enables automatic compaction
  and raises its context budget to 64,000 tokens and its turn limit to
  40 iterations.
- The `calendar` plugin keeps **one** calendar per profile instead of a new
  `.ics` file per call: `tool_options.calendar.path` (default `calendar.ics`)
  resolves against the profile directory and is confined like `memory.md` (no
  escape, an absolute path needs `allow_absolute_path: true`, never inside the
  installed package), so every session, whatever its workspace, reads and adds
  to the same arrangements. Each change rereads the file under a persistent
  lock beside it and replaces it atomically, so concurrent sessions never lose
  events. Components other apps wrote (to-dos, hand-added events, calendar
  properties) are kept, and a file that is not one UTF-8 `VCALENDAR` is left
  unchanged with an error. The zone's `VTIMEZONE` is regenerated to cover all
  of its events.
- `tool_options.calendar.directory` and `calendar_list`'s `path` argument are
  removed; a profile that still sets `directory` gets an error naming it. Files
  0.5.0 saved under `workspace/calendar/` stay there and are no longer read;
  open them in a calendar app to keep their events. `list_days` defaults to 90.
- The Telegram channel gives each allowed user their own `calendar.ics` beside
  their memory file.
- The `daily` profile adds `calendar_remove` and tells the model to check the
  calendar before planning or suggesting a time, and to look up long-term
  arrangements there.

## [0.5.0] - 2026-10-19

### Added

- `process_start` can bridge a declared `port` from a Linux OCI container
  (Docker or Podman) on a Linux host, not only from Bubblewrap. The relay runs
  on the image's `python3` and connects once, before the command starts, to a
  socket LingCore mounts into the container; the listener is closed right
  after, so the command cannot take its place. Windows containers and
  non-Linux hosts are still refused, as is `network: true` for both backends.
- A bundled `clock` plugin. Each user message carries a
  `[clock] Now: <weekday> <date> <time> <zone> (<offset>)` line, so the model
  knows the current date and time. It is added through the `user_message`
  hook, outside the cached system prompt, and stored with the message.
  `tool_options.clock.timezone` takes an IANA name; blank uses the host's zone.
- A bundled `calendar` plugin with `calendar_add` and `calendar_list`. Events
  (all-day or timed, with location, reminders and daily/weekly/monthly/yearly
  repeats) are saved as a new RFC 5545 `.ics` file in the workspace's
  `calendar/` folder for any calendar app to import. Files are never
  overwritten, and repeats keep their local time across daylight-saving
  changes. `calendar_list` lists saved or user-provided events in a date range.
- The `daily` profile enables both plugins (`LINGCORE_TIMEZONE` in its `.env`)
  and ships `/plan`, `/brief`, `/compare`, `/summarize` and `/event`
  prompt-template commands.

### Changed

- MCP plugin components, previously planned for v0.4.x, are postponed with no
  target release. Trusted in-process plugins remain the way to integrate
  external services; the roadmap keeps the original MCP scope for later.

### Fixed

- Closing a finished turn's event stream late, after the next turn had
  started, could consume that next turn's usage tally and timing, so its
  `TurnStatsReported` and `turn_stats` event were lost. A turn's stats are
  now captured before its last events are yielded and belong to that turn only.

## [0.4.2] - 2026-10-19

### Added

- A bundled `search` plugin with `search_web` for SearXNG (no API key), Exa,
  and DeepSeek's Search API. It returns bounded source links and snippets,
  shares the public-web network policy, and resolves API keys per profile.

- Per-turn usage and timing. After a turn's last `UsageReported` and right
  before its outcome, the loop yields `TurnStatsReported` with every request
  the turn billed and its generation time (wall time less tool runs, approvals
  and retry backoff). Session stores keep it as a `turn_stats` event on the
  turn's user message, so Stop, Edit and Fork treat it like other turn state.
  The CLI footer adds the turn's tok/s.

### Changed

- The daily profile offers web search and local note search directly, without
  `activate_skill` or the coding-oriented `code-review` option. Its workflow
  finds sources, verifies current details, and cites links for everyday tasks.
- Daily research keeps a 64k-token working set with automatic compaction and
  allows up to 50 tool iterations per turn for search and source verification.

### Fixed

- Search errors do not echo custom API-key variable settings. Malformed Unicode
  in provider text is replaced and unencodable result URLs are discarded.
- SearXNG endpoint construction normalizes empty trailing query and fragment
  delimiters before adding the search path and query.

## [0.4.1] - 2026-10-19

### Added

- The browser plugin can attach to an already running Chromium on loopback
  (`tool_options.browser.cdp_url`) instead of launching one. The session adopts
  the browser's default context, tabs and preferences and only disconnects on
  close, cleaning up tabs and popups created by its tools. Its network policy
  uses HTTP routing and a reversible page WebSocket guard, without the vetting
  proxy's address pinning or redirect-hop coverage.
- `browser_snapshot` takes optional `ref` and `depth` arguments to return one
  element's subtree or only the top levels of the page.
- Browser tool results report console warnings and errors, uncaught page errors,
  failed requests, and HTTP error responses as bounded, deduplicated notes.
- `browser_resize` changes the active tab's viewport during a session, within
  the startup viewport bounds, to check responsive layouts. It changes only the
  size and is refused for an attached browser.
- The bundled `process` plugin (`process_start`, `process_logs`,
  `process_stop`, `process_list`) runs dev servers and watchers in the
  background in the `run_shell` sandbox, which it requires. Every start is
  confirmed, with its own `allow_patterns`. Logs are byte-bounded and
  normalized. Processes stop at `process_stop`, at `max_lifetime` (one hour by
  default), on `Agent.aclose`, and when the turn that started them is rolled
  back. A declared `port` (Bubblewrap with `network: false`) is bridged to the
  same Agent's browser at `http://localhost:<port>/` without an approval
  prompt, while the server itself keeps no network. Telegram refuses the tool.
- A synchronous, observe-only `turn_rolled_back(event)` plugin hook runs after
  a turn's conversation state is voided (Stop, a failed turn, an abandoned
  stream). `TurnRolledBackEvent` carries `reason` and the turn's `started_at`.
- `profiles/frontend/`: the coding agent with the `browser` and `process`
  plugins engaged and a frontend workflow (type-check, lint, tests, build,
  then snapshot, screenshot and breakpoint checks).

### Changed

- Every `run_shell` runner, the host runner included, now gives commands
  `/dev/null` as stdin instead of inheriting the frontend's terminal.
- The CLI, LingChat and agentgui frame `process_start` confirmations as
  commands and never offer "always allow" for them.
- File searches skip frontend build output and cache directories.
- Update Playwright to `1.64.0`.

### Fixed

- `patch_file` anchors reads and writes to a validated directory descriptor so
  symlink swaps cannot redirect them outside the workspace, and preserves CRLF
  and CR line endings when applying LF-written patches.
- The Bubblewrap sandbox places `HOME` under its temporary filesystem so package
  manager caches and configuration do not accumulate in the workspace.

### Removed

- The `coding_ollama` profile and template. Point `profiles/coding` at a local
  OpenAI-compatible server instead with `LINGCORE_BASE_URL`, `LINGCORE_MODEL`
  and any placeholder `LLY_API_KEY` (see the README).

## [0.4.0] - 2026-10-10

### Added

- Versioned plugins with strict API v1 manifests, import-free bundled/pip/local
  discovery, explicit `plugins:` enablement, shadowing reports and prefixed tool
  registration through the atomic skill loader. Every tool still requires an
  explicit entry in the profile's `tools:` ceiling.
- Per-Agent Python lifecycle hooks for startup, user input, tool policy and
  result content, turn observation and reverse-order shutdown. Calls have
  timeouts, fail-closed defaults, immutable scoped context and cancellation
  propagation. All frontends render transient `PluginNotice` events. A hook's
  `ask` waits on the frontend's confirmation timeout rather than the hook
  timeout, and Stop during `turn_end` keeps the committed reply.
- A broken installed or profile-local plugin is skipped and reported by doctor
  and `plugin list`; it fails only profiles that enable or engage it.
- Prompt-template slash commands with qualified names, unambiguous bare names,
  Telegram aliases, CLI help/completion and LingChat autocomplete. The expanded
  input passes through guardrails and hooks while history and Edit preserve the
  typed command (itself guardrail-screened) through `UserInput.display_text` and
  `Message.input_text`. Names resolve case-insensitively; CRLF frontmatter works.
- `lingcore plugin list`, `info` and atomic `new` scaffolding, plus the stable
  hook API and pip packaging guide in `docs/plugins.md`.
- A bundled `browser` plugin (optional `lingcore[browser]` extra, Playwright
  1.63.0) with navigate, snapshot, click, type, select, press, back, screenshot
  and close tools. Each Agent gets its own lazily launched, ephemeral headless
  Chromium, closed with the Agent. Pages are read as accessibility snapshots
  with element refs, and every page request follows `fetch_url`'s public-web
  policy: URLs are validated like `fetch_url`'s, and Chromium connects only
  through a per-session vetting SOCKS5 proxy that resolves, checks and pins
  every connection, redirect hops included. That policy
  (`allow_private_hosts`, `confirm_private_hosts`, `allowed_networks`) is
  configured once under `tool_options.fetch_url` for both tools, with user
  approval for private hosts. Because of that proxy the browser ignores
  `HTTP(S)_PROXY` and system proxy settings, which `fetch_url` honours.
- Plugin manifests can declare `requires.modules`, which doctor checks without
  importing them; doctor also warns when a plugin with hooks is engaged without
  `plugins:` consent.
- Idempotent `Agent.aclose()` and async context management, wired into CLI
  switches/exits, Telegram replacement/shutdown and LingChat rebuild/disconnect.

### Changed

- Canvas, Codex and Claude Code tools/skills move to first-party bundled plugins;
  existing profiles retain their skill and tool behavior without configuration
  edits, including profile-local skills that shadow a bundled skill with their
  own tool module. Instruction-only code-review stays in the core skill catalog.
- Doctor uses plugin environment, executable and required-option declarations
  instead of a hard-coded Canvas branch; inspection stays value-free and does
  not execute plugin code. LingChat now targets LingCore 0.4.x.
- Pin Anthropic to `1.11.0`, matching the lockfile and exact dependency convention.
- `tool_options.fetch_url.allow_private_hosts` and `confirm_private_hosts` are
  validated as strict booleans at profile load. Previously a quoted environment
  expansion such as `"${VAR:-false}"` arrived as the string `"false"`, which
  counted as true and silently disabled the private-host check.
- MCP is deferred to a v0.4.x plugin component; tracing and evaluations remain next.

## [0.3.1] - 2026-10-08

### Added

- The native Anthropic Messages backend (`llm.backend: anthropic`) supports
  prompt caching, thinking settings and replay of signed thinking blocks
  across tool calls and session resume. Set `llm.prompt_caching: false` for
  endpoints that reject the default cache markers.
- `llm.preserve_reasoning` retains provider reasoning separately from reply
  text for models that need it on later requests.
- The interactive CLI streams formatted Markdown and adds a multiline
  editor, input history, slash-command and `@path` completion, and a status bar.
- `todo_write`, a task-checklist tool for multi-step work. Each call replaces
  the whole list (`content` + `pending`/`in_progress`/`completed`, at most one
  in progress, `tool_options.todo_write.max_items` default 30). The loop emits
  a new `TodoUpdated` event after the tool batch that changed it, persists the
  list as a `todo_state` session event (no schema migration; older releases
  skip the kind), restores it on resume and fork, and rolls it back with Stop
  and Edit. Compaction appends the live list verbatim to its summary, and
  window eviction re-inserts it as one synthetic message at the head of the
  retained history (new `set_pinned_note` memory hook), so the model keeps
  seeing the list after its tool result is gone. The list never enters the
  system prompt, keeping the cached prefix stable. The CLI and
  Telegram render it; both coding profiles enable it.
- `persona.project_instructions`: workspace-relative instruction files (for
  example `AGENTS.md`, `CLAUDE.md`) tried in order, with the first regular file
  re-read into the system prompt on every request. Reads are confined and
  no-follow, larger files are truncated or skipped with a note, and the content
  is framed as repository context that cannot grant tools.
- `run_shell` accepts a per-call `timeout`, clamped to the new
  `tool_options.run_shell.max_timeout` (default: `timeout`, so a call can only
  shorten it unless the profile raises the ceiling).
- CLI: Ctrl-C stops the running turn through the cancel -> await -> finalize
  handshake instead of quitting (a second Ctrl-C quits). `run_session` runs each
  turn in its own task and accepts an optional frontend `interrupt_scope(stop)`.
- CLI: `/new`, `/sessions`, `/resume <id>`, `/usage` and `/help`; diff previews
  for `edit_file`/`patch_file`; a per-turn token-usage footer; and the shell
  confirmation prompt now shows the exact pattern `[A]` would allow.
- `tool_options.fetch_url.allowed_networks`: CIDR ranges that are accepted
  without asking even though they are not public, checked before every other
  rule and validated at profile load (host bits are rejected, so a typo cannot
  widen the range). Meant for TUN-mode fake-IP proxies (Clash/mihomo, Surge,
  ...), which answer every DNS query from the `198.18.0.0/15` and
  `2001:2::/48` benchmarking ranges; both bundled keyed profiles enable those
  two. Addresses inside an exempted range are still pinned to the vetted
  address, but the exemption hands the final address choice to the proxy, so a
  hostname whose real record is private is no longer caught (IP literals and
  `localhost` still are).

### Changed

- The Daily template switches to `deepseek-flash` with native image and
  file input and reasoning preservation. Its default credential variable
  is `DEEPSEEK_API_KEY`.
- `fetch_url` now asks instead of refusing when a target is local or resolves
  to a non-public address, naming the URL and the resolved address; the
  approved address stays pinned, and a denial, a frontend without a
  confirmation handler, or the new
  `tool_options.fetch_url.confirm_private_hosts: false` refuses it
  (`allow_private_hosts: true` still skips the check entirely). A frontend can
  tell this prompt apart from a shell one: the CLI shows the "run shell
  command?" framing with "always allow" only for the turn's `run_shell`
  commands, and other confirmations (this fetch, skill activation, an external
  agent's write mode) get a plain approval.
- The coding profiles are sized for real repositories: a 120k-token working set
  (32k for `coding_ollama`, which now also compacts), 100 tool iterations per
  turn (60 local), a 120 s default shell timeout with a 30 min ceiling, and
  project instructions enabled. The coding prompt layers were rewritten around
  an explore -> plan -> edit -> verify -> report workflow with explicit safety
  rules.
- CLI session allowlists are deep-copied per session, so an `[A]` approval no
  longer mutates the loaded profile's `tool_options` or survives `/new`.

### Fixed

- `write_file`/`edit_file` now hold a validated parent directory descriptor
  through the actual write, so swapping an intermediate directory for a
  symlink cannot redirect a write outside the workspace. `edit_file` matches
  LF-written `old` text against a CRLF/CR file (as `read_file` displays it)
  and keeps the file's own line endings.
- Sandbox cleanup now signals the original process group even after its leader
  has exited, so orphaned descendants that still hold stdout are killed on
  timeout or cancellation.
- Concurrent `memory` updates are serialized for the whole
  read/modify/compact/write sequence; an auto-compaction await can no longer
  let one successful update overwrite another.
- Reindexing a touched-but-unchanged knowledge source refreshes its stored
  metadata, so a successful reindex no longer leaves the source reported stale.
- `read_file` pages files larger than 256 KiB with a streaming, no-follow
  descriptor instead of rejecting the whole file, so staged tool output can be
  read with `offset`/`limit` as instructed. The streamed window splits lines
  exactly like small files (CR, CRLF, and the other `str.splitlines()`
  boundaries), detects a remainder by peeking rather than reading the next
  (possibly huge) line, and runs in a worker thread.
- `LLMClient.stream` finalizes the provider stream and reports any received
  usage even when a consumer closes the generator early, such as Stop during
  rendering. Usage is reported before the close is awaited, the SDK close is
  shielded so a cancellation cannot leave transport cleanup half done, and a
  failing usage sink never replaces an in-flight `CancelledError`.
- The `knowledge` grep backend uses timed `regex` matching in a worker thread,
  so catastrophic backtracking cannot block the event loop or exceed its scan
  budget. The budget also covers literal-fallback queries and skipped
  binary files, and queries keep stdlib `re` semantics: a non-repeat `{…}`
  (e.g. `(?:cat){e<=1}`) or a `[` inside a character class stays literal
  instead of becoming `regex` fuzzy matching or a POSIX class.
- `sessions.allow_absolute_path` paths are now checked against the installed
  package tree too, gracefully disabling persistence instead of creating a
  database inside package code.
- `fetch_url` preserves the brackets in an IPv6 literal's pinned `Host` header.

## [0.3.0] - 2026-09-29

### Added

- Opt-in `run_shell` sandboxing through `tool_options.run_shell.sandbox`:
  a Bubblewrap backend (empty mount namespace, read-only system paths,
  private namespaces, dropped capabilities, bounded `/tmp`, networking off by
  default) and a Docker/Podman OCI backend (fresh non-root container per
  command, read-only root, mandatory CPU/memory/PID/storage budgets, and a
  watchdog that removes containers after cancellation or process death).
  Configured backends fail closed and never fall back to the host; every
  result names its runner. `lingcore doctor` checks sandbox configuration and
  executables. See `docs/sandboxing.md`.
- Provider-reported token usage: `lingcore/usage.py` (`TokenUsage`/`UsageMeter`),
  `stream_options.include_usage` on every streamed request (opt out with
  `llm.stream_usage: false`), and a `UsageReported` agent event covering the
  main model, the compaction/memory summarizer, and the vision fallback.
  `Agent.drain_usage()` returns usage billed before a Stop landed.

- A structured, read-only `git` builtin for coding profiles, covering status,
  diff, log, show, and branch inspection without shell approval while keeping
  repository-changing and networked operations behind `run_shell`.
- `lingcore profile list/init`, an explicit clean wheel-template manifest, and
  atomic initialization into writable per-user application state.
- Profile-selected guardrails through dotted Python targets or the
  `lingcore.guardrails` entry-point group, including constructor options.
- Ruff lint/format and package-wide mypy gates, plus a LingChat-main
  compatibility job on every LingCore change.
- First-party Telegram Bot API channel in the main package, installable with
  `lingcore[telegram]`, with polling and single-process webhook runners.
- Allowlisted private-chat routing, per-user workspaces/memory/session stores,
  durable active-session selection, streaming reconciliation, bounded
  attachment downloads, rate-limited delivery, confirmation callbacks, Stop,
  and graceful shutdown.
- PTB-free Telegram configuration diagnostics through
  `lingcore doctor --telegram-config`.
- Bundled `codex` and `claude-code` collaboration skills: named, resumable
  conversations with an external Codex or Claude Code CLI, read-only
  consultation by default, confirmation-gated implementation mode, bounded
  supervised execution, hardened non-interactive sandbox/configuration
  boundaries, and `lingcore doctor` validation of their options and executables.
- `skill_gated_tools:` — the exclusion form of `initial_tools:` for hiding a
  few ceiling tools until a skill grants them.
- `@tool(high_risk=True)` lets a tool (builtin, skill-shipped, or third-party)
  declare that skill activation must confirm before granting it, alongside the
  name-based builtin baseline.

### Changed

- Rebuilt the `search` builtin with scoped literal/regex matching, recursive
  filename lookup, configurable pruning and hard scan/time/result budgets,
  worker-thread execution, confined no-follow regular-file reads, context
  rendering, deterministic coverage reports, and oversized-output offloading.
  Search no longer follows symlinked files or directories, including links
  whose targets remain inside the workspace; search the target's real path.
- `WindowMemory` reuses tiktoken encodings already loaded in the process and
  otherwise uses a deterministic UTF-8 byte-ratio estimate. Rendering never
  downloads vocabulary data, including when the disk cache is missing.
- Release wheels include immutable profile templates and a `py.typed` marker;
  writable workspaces, memory, and sessions are created only in initialized
  external/user-state profiles.
- The CLI dispatches Telegram synchronously before `asyncio.run`, allowing PTB
  to own its event loop and signal handlers.
- `Agent.turn_pending_finalization` exposes the cancellation readiness check as
  a public read-only lifecycle predicate.

### Fixed

- Regex searches interrupt expensive individual matches at the scan deadline,
  retain earlier matches, and report partial coverage. Matching uses the timed
  `regex` VERSION0 engine; Unicode case folding can differ from stdlib `re`.
- Concurrent knowledge index updates are serialized across tasks and processes
  so partial updates cannot silently overwrite each other.
- Skill modules missing a declared tool roll back all their registrations and
  their module-cache entry, allowing a corrected module to be loaded again.
- Token counting treats special-token-like text as ordinary text instead of
  raising an error while rendering retained history.
- Telegram delivery failures no longer abort and roll back an otherwise valid
  Agent turn; terminal replies use a best-effort plain-message fallback.
- Invalid active-session selections self-heal to a fresh session instead of
  permanently blocking messages and `/new`.
- Shell cancellation, timeout, and exit-code diagnostics are no longer replaced
  by a secondary sandbox cleanup failure; OCI cleanup failures leave the
  removal watchdog armed.

### Compatibility

- Requires Python 3.11 or newer. `regex` is a new base dependency; Telegram
  support is the optional `lingcore[telegram]` extra.
- The bundled `coding` and `coding_ollama` profiles now run `run_shell` inside
  Bubblewrap (`/usr/bin/bwrap`). Without it, shell calls fail closed with a tool
  error; install Bubblewrap, switch the profile to the OCI backend, or remove
  the `sandbox` block to return to the legacy host runner. Custom profiles that
  omit `sandbox` keep the host runner unchanged.
- The bundled coding profiles also enable `activate_skill` with the `codex` and
  `claude-code` skills; their tools stay hidden until a confirmed activation.
- Usage is requested on every stream via `stream_options.include_usage`. Set
  `llm.stream_usage: false` for an OpenAI-compatible server that rejects it.
- Session databases need no migration; schema v2 is unchanged.
- LingChat builds that consume `UsageReported`/`drain_usage()` or
  `skill_gated_tools` require `lingcore>=0.3.0`.

## [0.2.0] - 2026-07-20

### Added

- Knowledge 1.0: offline grep plus opt-in indexed and hybrid retrieval, stable
  source chunks and citations, incremental content-hash reuse, stale/deleted
  source handling, and provider-neutral embedding and reranking seams.
- Durable session runtime events for compaction snapshots and dynamic skill
  state, with bounded snapshot retention and validation against the canonical
  transcript on restore.
- Stable message/event cursors, stop-safe truncation, editable user-message
  rewind, and atomic session-prefix forks with parent/root provenance.
- Explicit turn cancellation through `cancel_turn()`,
  `finalize_cancelled_turn()`, and the `TurnCancelled` frontend event.
- Multimodal attachment ingest with workspace copies, native image/PDF support,
  text and binary fallbacks, and optional PDF/image-to-text conversion.
- Profile-scoped `.env` loading, offline `lingcore doctor` diagnostics,
  layered prompt composition, persistent memory tooling, dynamic skills, and
  bundled coding, daily, teaching, Canvas, and Ollama examples.

### Changed

- Context windows now use block-aware, prefix-stable eviction and optional
  summarize-then-evict compaction. Persisted snapshots allow bounded resume
  hydration when a valid compaction is available.
- Restored dynamic skills are intersected with the current profile ceiling and
  their recorded high-risk approvals, preventing permission drift from
  widening consent.
- Stored user messages retain the accepted user-authored text separately from
  model-facing attachment notes so frontends can edit and regenerate cleanly.
- Model streaming has typed retry classification, mid-stream recovery events,
  bounded retries, and prompt-cache routing support.

### Fixed

- Unexpected guardrail, persistence, compaction, skill-state, and other turn
  failures now roll back partial state, emit an `Error`, and release the turn
  lease instead of permanently wedging the agent. `CancelledError` retains the
  deliberate two-step cancellation contract, while `aclose()` repairs an
  abandoned generator.
- Hardened workspace, attachment, knowledge-index, Canvas, shell, and web-fetch
  paths against traversal, symlink races, unbounded output, DNS rebinding, and
  unsafe authorization fallbacks.

### Compatibility

- Requires Python 3.11 or newer.
- Existing schema-v1 session databases migrate additively to schema v2 when
  opened. Canonical message history remains intact.
- Direct `Agent(system_prompt=...)` construction and a positional static prompt
  remain supported; new integrations should prefer a `PromptComposer`.
- Custom `ShortTermMemory` implementations must provide the complete v0.2
  protocol: `messages`, `replace()`, and `maybe_compact()` in addition to
  `add()` and `render()`. Transactional cancellation snapshots `messages` and
  restores through `replace()`.
- Wheels contain the runtime but not the source repository's writable example
  profiles. An installed CLI therefore requires an explicit external
  `--profile`; source checkouts retain the four examples under `profiles/`.
- LingChat 0.1 requires `lingcore<0.2.0`. Use LingChat 0.2.0 with this
  release for compatible dependencies and turn cancellation.
- PDF extraction remains optional through `lingcore[pdf]` because PyMuPDF is
  not part of the Apache-2.0 base dependency set.

## [0.1.0] - 2026-06-08

- Initial tagged preview of the config-driven async agent runtime, with
  workspace file tools, search, shell execution, `fetch_url` and unified
  diffs through `patch_file`.
- The `v0.1.0` tag still reports `0.0.1` in both the package metadata and
  `lingcore.__version__`.

[Unreleased]: https://github.com/lllluolingyu/LingCore/compare/v0.8.4...HEAD
[0.8.4]: https://github.com/lllluolingyu/LingCore/compare/v0.8.3...v0.8.4
[0.8.3]: https://github.com/lllluolingyu/LingCore/compare/v0.8.2...v0.8.3
[0.8.2]: https://github.com/lllluolingyu/LingCore/compare/v0.8.1...v0.8.2
[0.8.1]: https://github.com/lllluolingyu/LingCore/compare/v0.8.0...v0.8.1
[0.8.0]: https://github.com/lllluolingyu/LingCore/compare/v0.7.5...v0.8.0
[0.7.5]: https://github.com/lllluolingyu/LingCore/compare/v0.7.4...v0.7.5
[0.7.4]: https://github.com/lllluolingyu/LingCore/compare/v0.7.3...v0.7.4
[0.7.3]: https://github.com/lllluolingyu/LingCore/compare/v0.7.2...v0.7.3
[0.7.2]: https://github.com/lllluolingyu/LingCore/compare/v0.7.1...v0.7.2
[0.7.1]: https://github.com/lllluolingyu/LingCore/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/lllluolingyu/LingCore/compare/v0.6.1...v0.7.0
[0.6.1]: https://github.com/lllluolingyu/LingCore/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/lllluolingyu/LingCore/compare/v0.5.1...v0.6.0
[0.5.1]: https://github.com/lllluolingyu/LingCore/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/lllluolingyu/LingCore/compare/v0.4.2...v0.5.0
[0.4.2]: https://github.com/lllluolingyu/LingCore/compare/v0.4.1...v0.4.2
[0.4.1]: https://github.com/lllluolingyu/LingCore/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/lllluolingyu/LingCore/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/lllluolingyu/LingCore/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/lllluolingyu/LingCore/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/lllluolingyu/LingCore/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/lllluolingyu/LingCore/releases/tag/v0.1.0
