# LingCore

A lightweight, config-driven async agent framework.

The same runtime becomes a different kind of agent — coding assistant,
role-play character, teaching helper, psych consultant — purely by loading a
different **profile**. Adding a new agent type is a config file, not new code.

Supports OpenAI Chat Completions and Responses, plus Anthropic Messages,
through their native SDKs. The Chat Completions backend also works with local
servers like **Ollama** and **vLLM**, or other OpenAI-compatible endpoints,
by pointing at a different `base_url`.

> Status: MVP. The coding agent runs over the CLI or the sibling LingChat web
> app. Role-play / teaching / psych profiles use the same runtime.

## Features

- **Delegation and workflows** — bounded role-based workers, isolated snapshots,
  typed results, pipelined review and durable resume. The coding profile includes
  a 40-worker review workflow. [Usage and configuration](docs/workflows-and-superagents.md).
- **Team superagents** — policy-gated tickets, exact human tool approvals, durable
  execution/reply queues, Lark/Telegram/schedule/GitHub sources, and an authenticated
  LingChat needs-person panel. Start from `profiles/team`.

- **Profile-driven** — model, endpoint, persona, tool list, workspace, context,
  and sampling all live in a YAML file. Secrets stay in exported environment
  variables or an optional profile-local `.env`, never in YAML.
- **Thin async core** — a small, owned agent loop with streaming, parallel tool
  calls, and a hard iteration cap. No heavyweight orchestration framework.
- **Pluggable tools** — a tool is an `async` function plus a pydantic args
  model and a `@tool` decorator. The coding agent ships with file read/write/
  edit, patch, directory listing, search, URL fetch, structured read-only Git
  inspection, a confirmation-gated shell, and a `todo_write` task checklist.
- **Task checklist** — `todo_write` lets the agent keep a whole-list-replaced
  todo list for multi-step work. The list persists with the session, rolls back
  with Stop/Edit, survives compaction verbatim, and frontends render it from a
  `TodoUpdated` event. It is never injected into the system prompt, so updates
  do not invalidate the cached prompt prefix.
- **Multi-file editing** — `apply_patch` accepts one `*** Begin Patch` block
  with `Add File`, `Update File`, `Move to` and `Delete File` operations.
  LingCore checks every hunk and path before it installs the edits. Use
  `patch_file` for a single file in unified-diff format.
- **Safe bounded workspace search** — recursive content and filename lookup
  supports path scoping, globs, literal/regex and case-insensitive matching,
  context lines, directory pruning, and hard time/file/hit budgets. Candidate
  files are bounded no-follow reads, symlinks are skipped, and every result
  reports scan coverage.
  Regex matching shares the scan deadline, including time spent inside a
  single expensive match; timed-out searches retain earlier results and report
  partial coverage. Patterns use Python regex syntax with the `regex` package's
  VERSION0 matching; Unicode case-insensitive matches can differ from stdlib `re`.
- **Knowledge retrieval** — the `knowledge` tool keeps offline grep as its
  no-index default, with opt-in incremental semantic and hybrid retrieval over
  a local SQLite index. Stable source chunks retain page/line citations,
  unchanged vectors are reused by content hash, deleted and stale sources are
  handled explicitly, and remote embedding/reranking credentials stay in the
  environment.
- **Cache-aware context** — built so the request prefix stays stable and
  provider prompt-caching actually hits. Tool output is kept lean and
  deterministic (`read_file` is paginated + line-numbered; `search` has stable
  ordering and coverage; heavy `search` / `run_shell` / `fetch_url` output is
  offloaded to a workspace file and read back on demand);
  profiles with conversation compaction enabled check the system prompt, active
  tool schemas and history before every model request. After a completed main
  request, the window uses reported input and output tokens as a baseline
  and estimates only the new messages. A changed prompt, tool set, model,
  restored session or rewritten history starts a fresh local estimate.
  Daily uses a 128,000-token window and up to 200 messages. Compaction keeps the current
  task, live todos and the newest tool batch when it fits. Older records are
  summarized in bounded batches. If the system prompt and tools leave too little
  room for even a minimal summary, `context.max_tokens` applies to the
  retained conversation separately. Summary requests still use the configured
  token budget. `context.compaction.max_summary_calls` defaults
  to three model calls per pass, including shortening an oversized note.
  If summarization fails while the request fits, the agent continues and retries
  at a hard limit. At that limit it reports an error and retains the transcript.
  Persistent sessions with `history_read` enabled include sequence references
  in summaries. The tool reads paginated text and tool results from that branch.
  The separate `llm.max_request_bytes` setting defaults to 32 MiB. When the
  serialized body exceeds that limit, or a provider returns HTTP 413, LingCore
  can omit older tool images from the outgoing request. User attachments, the
  newest tool-image batch, and the stored transcript keep their original data.
  Optional [session headers and prompt cache keys](#websockets-and-session-routing)
  let compatible providers group related requests. Daily keeps a
  [bounded snapshot of lasting preferences](docs/daily-home.md#memory-settings).
  Token counting reuses an encoding already loaded in the process, or uses a
  deterministic UTF-8 byte estimate. Rendering never downloads tokenizer data;
  a disk cache alone does not enable exact token counting.
- **Multimodal with graceful degradation** — attach any file via CLI `@path`
  or the web UI; it is copied into the workspace and announced to the model,
  and the agent can also attach a workspace image/PDF with `read_file`. A
  profile registers which modalities its model natively accepts
  (`llm.modalities`); anything else degrades to text — PDFs via markdown
  extraction, images via a description from a configured fallback vision model
  (`media_fallback`), and other text files inlined directly.
- **[Interactive coding CLI](docs/coding-cli.md)** — steer a running turn,
  choose between Ask, Edit, Auto and Full_access, review a local change
  summary and rewind the conversation, file edits or both.
- **Session history & resume** — each profile stores conversations in SQLite.
  The CLI finds conversations across profiles for the same workspace. Resume
  the latest with `-c`, choose with `--resume`, inspect with
  `--list-sessions`, or opt out with `--no-session` /
  `sessions.enabled: false`. Stable message sequences and explicit rewind/
  truncate primitives let frontends stop a turn safely or edit an earlier user
  message and regenerate its branch. Compacted working-set snapshots and
  dynamic skill state are durable too: restart restores the newest valid
  snapshot plus its raw tail and re-enables only skills still allowed by the
  current profile, without widening an old approval to newly high-risk tools.
  Snapshot tails are checked against the canonical transcript, and only two
  full snapshot bodies are retained; older event metadata remains available.
  Both are recorded as message-anchored events with monotonic replay cursors;
  rewinding a branch removes its derived events as well. A
  validated transcript prefix can also be forked atomically into a new session,
  carrying compatible snapshots/skill state with fresh cursors while preserving
  parent/root provenance. Cross-process leases allow one attached agent per
  session and prevent stale owners from writing after another agent takes over.
- **Local tracing and evaluations** — opt-in JSONL traces record request usage
  and tool/hook/approval timings. Evaluation suites run with fresh state,
  execution budgets, locked plans, recovery, regrading, and offline comparison.
  Native cases use deterministic graders; an isolated Harbor bridge supports
  Docker terminal tasks. See [tracing and evaluation](docs/evaluation.md).
- **Frontend-agnostic** — the loop emits events consumed by the CLI, official
  Telegram channel, and sibling LingChat web app; another
  frontend can render the same contract without touching core.
- **First-party Telegram channel** — an allowlisted private-chat Bot API
  frontend with streaming, attachments, confirmations, Stop, session
  switching, per-user workspaces/memory/history, polling, and webhook runners.

## Install

Requires Python ≥3.11. Uses [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/lllluolingyu/LingCore.git
cd LingCore
uv sync
```

The source checkout includes the example profiles used below. Wheels include
immutable copies of the same templates; initialize one into writable user state
before the first installed-wheel run:

```bash
lingcore profile list
lingcore profile init                 # initializes the SIWC `coding` default
lingcore siwc login
lingcore siwc models
lingcore doctor
lingcore
```

On Linux the default root follows `XDG_STATE_HOME` (falling back to
`~/.local/state/lingcore`); macOS and Windows use their normal application-state
locations. `LINGCORE_STATE_HOME` overrides the LingCore state root. Templates
are copied atomically and never overwrite an existing profile. Use
`--destination` for an explicit location, or initialize the local profile as
the installed default with, for example, `lingcore profile init frontend --name coding`.

PDF text extraction (the `pdf2md` tool and the automatic PDF→text fallback)
needs PyMuPDF, an optional dependency licensed under AGPL-3.0. The dev group
includes it with `uv sync`. For a plain install, enable the PDF extra.

```bash
pip install 'lingcore[pdf]'
```

Telegram support is shipped in the main wheel but its runtime dependency is an
opt-in extra:

```bash
pip install "lingcore[telegram]"
```

The extra pins `python-telegram-bot[rate-limiter,webhooks]==22.8`; it supports
the same Python 3.11–3.14 matrix and shares LingCore's `httpx==0.28.1`.

The bundled `browser` plugin drives headless Chromium through Playwright, also
an opt-in extra. Install it plus a Chromium build once:

```bash
pip install 'lingcore[browser]'
playwright install chromium
```

## Quick start

### Sign in with ChatGPT

The bundled `coding` profile uses OpenAI SIWC and selects `gpt-6.2-sol`.
Connect the account once, then start the profile:

```bash
uv run lingcore siwc login
uv run lingcore siwc models
uv run lingcore doctor --profile profiles/coding
uv run lingcore
```

### Keyed provider (OpenAI API, etc.)

For a profile configured with a keyed provider, put values in its gitignored
`.env`. The bundled `frontend` profile is an example:

```dotenv
# profiles/frontend/.env
LINGCORE_BASE_URL=https://api.openai.com/v1
LINGCORE_MODEL=gpt-4o
LINGCORE_API_KEY_ENV=OPENAI_API_KEY   # names the var holding your key
OPENAI_API_KEY=sk-...
```

Then launch normally:

```bash
uv run lingcore doctor --profile profiles/frontend
uv run lingcore --profile profiles/frontend
```

`lingcore doctor` is offline and read-only. It validates the profile YAML,
reports missing/empty required variables and whether each is sourced from the
profile `.env` or the process environment, checks `.env.example` coverage, and
exits nonzero for configuration errors. It never prints values, opens sessions,
creates a workspace, builds the agent, or contacts a provider.

Exporting the same variables remains supported as a fallback when the selected
profile's `.env` does not define them, which is useful for CI and production
secret injection.

### Local OpenAI-compatible server (Ollama, vLLM)

The same profile works against a local server. Local servers ignore the key,
but the profile names one, so give it any value:

```dotenv
# profiles/frontend/.env
LINGCORE_BASE_URL=http://localhost:11434/v1
LINGCORE_MODEL=qwen2.5-coder:7b
LLY_API_KEY=local
```

For a text-only model, set `llm.modalities: []` in your copy of the profile so
attached images and PDFs degrade to text instead of failing the request. Set
`llm.send_prompt_cache_key: false` if the server rejects that field.

### Lark / Feishu

Run a conversational bot over an outbound WebSocket connection:

```bash
pip install "lingcore[lark]"
cp lark.yaml.example profiles/coding/lark.yaml
# Set LARK_APP_ID and LARK_APP_SECRET in profiles/coding/.env, then set
# domain and allowed_user_ids in lark.yaml.
lingcore doctor -p profiles/coding --lark-config profiles/coding/lark.yaml
lingcore lark -p profiles/coding  # `lingcore feishu` is an alias
```

The channel supports direct messages and allowlisted groups that mention the
bot, isolated sessions, images/files, and tool approvals. Both CLI aliases use
`lark.yaml`; `domain: feishu` selects Feishu and `domain: lark` selects
international Lark. See [Lark / Feishu setup](docs/lark.md) for app permissions,
event subscriptions, commands, and configuration.

### Telegram

Telegram is a conversational Bot API frontend (not a broadcast-channel
publisher). Install the extra, copy the safe example into the selected profile,
and fill the *named* variable in that profile's `.env`:

```bash
pip install "lingcore[telegram]"
cp telegram.yaml.example profiles/coding/telegram.yaml
cp profiles/coding/.env.example profiles/coding/.env  # if needed
```

```dotenv
# profiles/coding/.env
TELEGRAM_BOT_TOKEN=<token from BotFather>
TELEGRAM_WEBHOOK_SECRET=<long random value>  # webhook mode only
```

Add your numeric Telegram user ID to `allowed_user_ids`, then diagnose and run:

```bash
lingcore doctor --profile profiles/coding \
  --telegram-config profiles/coding/telegram.yaml
lingcore telegram --profile profiles/coding
```

Use `--telegram-config <path>` to select a different file and
`--telegram-mode polling|webhook` for a one-run mode override. Telegram mode
does not accept the interactive CLI's `--continue`, `--resume`, `--no-session`,
`--list-sessions`, or `--workspace` flags; users switch sessions in chat with
`/new`, `/sessions`, and `/resume <id-prefix>`, and cancel with `/stop`.

Only allowlisted numeric users in private chats reach an Agent. Each user has a
separate workspace, memory file, session database, live Agent/profile copy, and
mutable tool options:

```text
<state_dir>/
  bridge.sqlite3
  users/<telegram-user-id>/
    workspace/
    memory.md
    sessions.db
```

`bridge.sqlite3` durably records the explicitly active session, so a `/resume`
selection survives a silent restart. An invalid stored selection is ignored and
replaced with a fresh session after its runtime builds successfully. Inbound
update and album deduplication is bounded in memory and therefore does **not**
survive a process restart. Telegram deployments are single-process;
cross-process leases and a durable update queue are not provided.

Polling retains pending updates:

```bash
lingcore telegram --profile /path/to/profile --telegram-mode polling
```

For webhook deployment, set `mode: webhook`, an externally reachable HTTPS
`webhook.public_url`, and `webhook.secret_token_env`. LingCore derives the
listener path from that URL, validates Telegram's secret header through PTB,
and listens on plain HTTP at `webhook.listen:webhook.port`; terminate TLS at a
trusted reverse proxy:

```bash
lingcore telegram --profile /path/to/profile --telegram-mode webhook
```

Where reactions are available, the bot marks the original message with 👀
once it has accepted the turn and validated any attachment. The reply or
command result follows separately. Missing reactions never trigger a resend.

Telegram accepts text/captions with one photo or document (5 MiB image and
10 MiB file limits). Albums, voice, video, stickers, and other media are
rejected. Streaming output is plain text; tool activity shows tool names and
success/failure only, never full result bodies. PTB rate-limits requests and
retries one `RetryAfter`; if rendering still fails, LingCore keeps the completed
turn and makes a best-effort plain-message delivery instead of rolling it back.

### Interactive CLI

Type a message and press **Enter**. On a terminal you can submit another
message while the agent works. This interrupts generation and keeps completed
tool results. A running command finishes first. **Ctrl-C** with an empty
editor stops the turn, keeping your submission and discarding partial
conversation state. A message queued behind a command returns to the editor
as a draft. Files already written remain on disk.

Edit is the default. The coding profile asks before shell commands, with
`A` to allow an eligible prefix for this session. After changes the CLI
prints a local file summary. See the [coding CLI guide](docs/coding-cli.md)
for permission boundaries, review costs, and which edits can be restored.

| Command | Effect |
|---|---|
| `/new` | start a fresh session |
| `/sessions` | list workspace conversations across profiles |
| `/resume [id]` | choose a conversation or enter a unique id prefix |
| `/rewind` | choose a prompt, then restore chat, file edits or both |
| `/mode [name]` | choose Ask, Edit, Auto or Full_access |
| `/plan` | enter Ask mode when the profile has no `/plan` command |
| `/usage` | token usage for the current session |
| `/status` | show the model, context headroom, recent and session cache hit rates, and compaction history |
| `/compact` | summarize older messages now, keeping the latest exchange when it fits |
| `/init [focus]` | coding profile: inspect the environment and save an approved snapshot |
| `/help` | list commands |
| `/exit` | exit the CLI. Ctrl-D waits for the current turn to finish. |

Every profile supports `/status` and `/compact`. Send either command on its own.
Press Enter on a unique prefix like `/sta`, select a suggestion with the arrow
keys and Enter, or click it in a mouse-capable terminal. Commands that accept
arguments leave the editor open. Tab always completes without running.
Their results stay out of the model conversation. `/status` runs locally.
The meter marks the automatic compaction threshold and shows how many tokens
or messages remain before reaching it. **Last input** uses the latest measured
chat request. **Session average** divides all cached input tokens by all
reported input tokens for this agent on the current branch, including summary
requests. The compaction count includes both manual and automatic summaries.
The latest entry shows when it ran and the context size before and after.
In an interactive terminal, use **↑** and **↓** to scroll the status panel and
press **Esc** to return to chat. Piped sessions print a plain text snapshot.
`/compact` can make billed, tool-free summary requests even when automatic
compaction is off. It skips histories too short to shrink. With session storage
enabled, the full transcript stays available and resuming restores the summary.
Compacting changes the prompt prefix, so cache hits can drop on the next request.

By default the agent works in a `workspace/` folder inside the profile
directory (auto-created) — point it at a real project with
`--workspace /path/to/project` or `LINGCORE_WORKSPACE`.

In the coding profile, `/init` inspects the OS, CPU/memory/disk resources,
available toolchains and installed packages through the configured shell.
An optional focus, such as `/init Python and GPU`, guides the inspection.
Normal shell confirmations apply. Saving with `world` separately requires
approval of the exact snapshot, including its destination and the fact that it
will become system-prompt context in later sessions. No confirmation handler,
denial, or cancellation means no save. This gate also applies when `world` is
already in a profile's default tools or is reached through a chat channel.

Snapshots go to `<profile>/.lingcore/world.md`, which is ignored by Git for the
bundled checkout profiles; the authored `world.md` stays untouched. The next
model request sees the timestamped observations. Re-run `/init` after changing
workspace or environment. Explicit execution state directories and chat users
get their own runtime file. Configure `tool_options.world.path` to choose another
runtime location (absolute paths require `allow_absolute_path: true`); it cannot
target the source profile's authored `world.md` or escape explicit execution
state. Custom profiles in a repository should ignore their runtime directory.
Authored files retain their original loading behavior, including symlinks and
large files; the 64 KiB, no-follow limit applies only to mutable runtime state.
Saves hold a persistent advisory lock and reject an approval whose snapshot
revision has changed, so concurrent sessions must re-read and re-approve.

Earlier development versions wrote a managed section into the authored
`world.md`. Inspect and remove any old host-specific section before committing
that file; new saves neither rewrite nor automatically migrate it. For locked
evaluations, see the [profile-change migration](docs/evaluation.md#run-lock-and-resume).

Conversations are saved automatically. Use the same project path to pick
up work with another profile. The selected profile gets a separate branch
with its own permissions. The original conversation stays intact.

```bash
uv run lingcore -p profiles/coding -w . --mode ask
uv run lingcore -p profiles/frontend -w . -c
uv run lingcore -p profiles/coding -w . --resume
uv run lingcore -p profiles/coding --resume 3ca5
uv run lingcore -p profiles/coding --list-sessions --all
```

Each session admits one attached agent across CLI and web processes. Close the
current frontend before resuming elsewhere, or use the frontend's fork action
(`SessionStore.fork_session` in Python) to continue a separate branch. Idle agents
renew ownership every 15 seconds; after a crash, ownership expires within
60 seconds of the last heartbeat. Stale agents cannot write or roll back a new
owner's messages. Edit releases the previous working set and rebuilds the agent.
Stop existing frontends before upgrading. Session schema v5 migrates existing
history automatically. Library callers must close agents with `aclose()`
(or use `async with`) before attaching a replacement. Direct `attach_session`
callers release ownership with the returned context's `close()`.

History and CLI file checkpoints live in `<profile>/sessions.db` by default.
A private [index of store locations](docs/coding-cli.md#resume-across-profiles)
enables discovery. Each cross-profile branch holds its own copy. Checkout
profiles live at the repo root (`profiles/`); wheel templates are copied into
writable user state by `lingcore profile init`. Both therefore keep history
without writing into installed package code. A manually selected profile inside
an installed package still runs ephemeral with a one-line notice.

`tiktoken` vocabularies are resolved lazily on the first context render. If the
cache is empty and resolution is unavailable offline, LingCore falls back to a
deterministic UTF-8 byte/token estimate; local agent assembly and Ollama use do
not require that download.

## Profiles

A profile is a **directory** containing a `config.yaml` and optional Markdown
prompt-layer files. The source repository and wheel template manifest include
four examples (`lingcore profile list` shows the installed set):

- `profiles/coding/` — default coding profile, using OpenAI SIWC with
  `gpt-6.2-sol`.
- `profiles/frontend/` — the coding agent plus the `browser` and `process` plugins for running dev servers and checking web UIs (needs the `lingcore[browser]` extra; see [Frontend development](#frontend-development)).
- `profiles/daily/` — everyday assistant with web research, workspace notes,
  recurring tasks, core memory and [decisions linked to tasks and calendar events](docs/daily-home.md#saved-episodes).
  [`daily_recall`](docs/daily-home.md#earlier-conversations) reads earlier conversations on demand.
  [`/today`](docs/daily-home.md#daily-commands) combines local appointments,
  overlaps, deadlines and relevant decisions. Run `lingcore profile diff daily`
  to [preview changes to an existing copy](docs/daily-home.md#upgrade-a-daily-copy).
  The [daily home service](docs/daily-home.md) links
  private state across ends and delivers reminders, scheduled commands and
  workspace file changes. The bundled [`search` plugin](docs/plugins.md#bundled-search-plugin)
  uses SearXNG by default. Set `SEARXNG_URL` or select DeepSeek or Exa in the
  profile environment. The
  [`clock` plugin](docs/plugins.md#bundled-clock-plugin) tells the model the
  current date and time (set `LINGCORE_TIMEZONE`, or leave it blank for the
  host's zone), the [`calendar` plugin](docs/plugins.md#bundled-calendar-plugin)
  keeps a local `calendar.ics` for each principal, and the
  `/today`, `/plan`, `/brief`, `/compare`, `/summarize` and `/event` commands are
  profile-local prompt templates in `profiles/daily/commands/`.
- `profiles/teaching/` — teaching assistant built on the Canvas skill (courses, due dates, file sync).

```
my-agent/
  .env           # optional local variables/secrets (gitignored; never commit)
  .env.example   # secret-free setup template (commit this when env is needed)
  config.yaml    # llm, tools, context, loop, guardrail, sessions
  world.md       # optional — environment / setting context
  role.md        # optional — persona
  workflow.md    # optional — operating method
  memory.md      # auto-created by the memory tool (opt-in)
  sessions.db    # auto-created session history (on by default; sessions.enabled: false to opt out)
  workspace/     # default working dir for the agent's tools (auto-created; workspace: / --workspace overrides)
```

`world.md`, `role.md`, and `workflow.md` are loaded automatically if present and
composed in that order to form the system prompt. `config.yaml` may also set
`persona.system_prompt` as an inline fallback and `persona.include` for extra files.
`persona.project_instructions` lists workspace-relative instruction files (the
coding profiles use `[AGENTS.md, CLAUDE.md]`): the first regular file found is
re-read into the prompt on every request, through no-follow confined reads and
bounded in size. It is read-only context and can never grant a tool.

`--profile` accepts a directory or a direct path to any YAML file. LingCore
loads only the `.env` beside that selected YAML—never one discovered from the
current directory or a parent—before expanding `${VAR}` and
`${VAR:-default}`. Values stay scoped to the loaded profile (they are not copied
into global `os.environ`) and override same-named variables inherited from the
launching process. Real `.env` files are gitignored; commit a secret-free
`.env.example` when a profile or skill needs setup documentation. The example
`coding`, `frontend`, `daily`, and `teaching` profiles include one. Run `lingcore doctor --profile <path>` after copying
or editing one. To create a new agent type, add a directory—no code required.

**Experimental output rewriting** is opt-in in the `daily` profile and off
elsewhere. A separate model polishes completed replies for more natural wording;
this is a runtime stage configured in the profile. Its model, backend, base URL,
and API key are independent of the main model:

```yaml
output_rewrite:
  enabled: true
  llm:
    model: your-rewrite-model
    backend: openai  # also openai-responses or anthropic
    base_url: https://your-rewrite-provider.example/v1
    api_key_env: REWRITE_API_KEY
    max_retries: 1
    stream_retries: 1
  timeout_seconds: 30
```

Set the named key in the profile's `.env`. For `daily`, use
`LINGCORE_REWRITE_MODEL`, `LINGCORE_REWRITE_BASE_URL`, and
`LINGCORE_REWRITE_API_KEY_ENV` (plus `LINGCORE_REWRITE_BACKEND` when needed).
Its defaults use a separate DeepSeek request with the existing `DEEPSEEK_API_KEY`.
Set `LINGCORE_REWRITE_ENABLED=true` to enable it in `daily`.

The wording model receives only the draft reply, with no tools, conversation
history, or attachments. Replies are buffered while rewriting; the output
guardrail then checks the result before it is displayed or saved in history.
Tool calls and incomplete replies skip rewriting. Failed, empty, incomplete,
or oversized rewrites fall back to the original reply. The pass has a total
wall-time limit (`timeout_seconds`, default 30 seconds); drafts larger than
`max_input_chars` skip it, and rewrites exceeding `max_output_chars` are rejected
(both default to 32,000 characters). `prompt` can customize the editing style.
This adds model latency and usage, included in the normal usage totals and
recorded as `output_rewrite` requests in traces.
`UsageReported.purpose` identifies these requests; the label is also persisted
with token usage in `turn_stats` so the CLI, LingChat, and AgentGUI count the
extra spend without using it for the main context gauge after replay. Older
usage records without a label default to `main`.

Model replies that reach an output or context limit end with an explicit
incomplete-response error, preserving the output-guarded partial text and the
provider's `finish_reason` in session history. CLI and web history show the
warning, including provider hints and the number of tool calls not run.
A cut-off tool batch never runs. Continue
explicitly after reviewing the partial reply, or adjust the profile's output
budget/context; these limits do not trigger transport retries. Malformed tool
arguments are returned as failed tool results so the model can correct them.

### Native OpenAI Responses

Select `backend: openai-responses` for the native `/v1/responses` API:

```yaml
llm:
  backend: openai-responses
  model: gpt-6.1-sol
  api_key_env: OPENAI_API_KEY
  sampling:
    reasoning:
      effort: high
    max_output_tokens: 32000
```

The default endpoint is `https://api.openai.com/v1`; a custom `base_url` must
support Responses. Existing `backend: openai` profiles keep Chat Completions.
The common `sampling.reasoning_effort` and `sampling.max_tokens` (or
`max_completion_tokens`) aliases are translated; conflicting native values
are rejected. Other sampling options use the Responses API's names.

LingCore sends `store: false` and replays completed output items from local
conversation history, including encrypted reasoning and function calls in
their original order. This state survives session resume, follows local
rollback/compaction, and is excluded from trace content. `preserve_reasoning`
is not required for this native replay. API-side continuation through
`previous_response_id` or `conversation` is not used. Registered tools retain
their optional arguments (`strict: false` unless explicitly specified).

The stream assembles text in output-item and content-part order. A gateway that
finishes with an empty output list can supply the completed items through
`response.output_item.done`. LingCore verifies the sequence before running tools.

Streaming supports text/refusals, function tools, images/PDFs, and reported
input/output/cache/reasoning usage. Output limits discard the entire tool
batch and preserve the incomplete-response diagnostic. Hosted OpenAI tools
are not registered by this backend. `stream_usage` controls Chat Completions'
usage request; Responses usage is read from its terminal response.
See the official [reasoning-state guidance](https://developers.openai.com/api/docs/guides/reasoning)
and [function-calling guide](https://developers.openai.com/api/docs/guides/function-calling).

### WebSockets and session routing

The bundled `coding` profile enables both settings below. To enable them in an
existing `openai-responses` or `openai-siwc` profile, add the two settings to
its `llm` block and keep the current model and credentials.

```yaml
llm:
  backend: openai-siwc
  model: gpt-6.2-sol
  transport: websocket
  send_session_id: true
```

`transport` defaults to `http`. In [WebSocket mode](https://developers.openai.com/api/docs/guides/websocket-mode),
each Responses client reuses one connection across tool calls and turns.
Keep the usual `https://` or `http://` base URL. LingCore derives the
`wss://` or `ws://` address and checks credentials before each connection
attempt. Each request includes the full retained history with `store: false`.

If the endpoint doesn't support the upgrade, the WebSocket proxy is invalid,
or SOCKS support is unavailable, the client falls back to HTTP before
sending the request. Subsequent requests use the HTTP client's proxy settings.
A dropped or stalled stream runs through the usual `stream_retries` policy
on a fresh connection. Stop discards the interrupted socket.

`send_session_id` defaults to `false` and works independently on all backends.
Enabling it sends the LingCore session ID in the `x-session-id` HTTP header or
WebSocket handshake. Resuming a saved session reuses the ID. Without a saved
session or an explicit ID, LingCore generates one per agent. Vision and
output rewriting clients opt in separately. Enable this only for endpoints
you want to receive the ID.

Gateways can use the header for routing. Cache hits still depend on the
provider and a [matching prompt prefix](https://developers.openai.com/api/docs/guides/prompt-caching).
`send_prompt_cache_key` separately controls the JSON field for Chat Completions
and API-key Responses. When both settings are enabled, they use the same
session ID. Leave `send_prompt_cache_key` off for SIWC.

If you construct a client directly, pass `session_id="..."` to set the header
and call `await client.aclose()` when finished. An agent closes clients that
it builds from a profile. Callers retain ownership of injected clients.

### Sign in with ChatGPT for open-source use

LingCore also supports OpenAI's Sign in with ChatGPT flow for locally run
open-source applications. It uses dynamic client registration, PKCE, and a
loopback callback. Credentials are stored under
`~/.config/lingcore/siwc/credentials.json` with owner-only file and directory
permissions. Each installation keeps a stable host ID and saves separate
records for issued account registrations.

Connect an account and view its available model slugs:

```bash
lingcore siwc login
lingcore siwc models
```

For the Daily template, set the following in its local `.env` after checking
the model catalog. Adjust the model and effort to suit your account.

```dotenv
LINGCORE_DAILY_BACKEND=openai-siwc
LINGCORE_SIWC_MODEL=gpt-6.3-astra
LINGCORE_REASONING_EFFORT=xhigh
```

Daily's `llm.select` chooses one complete block from `llm.options` before
expanding that block's variables. The default `openai` option uses the
API-key settings. The `openai-siwc` option uses the selected ChatGPT
account and reuses a [WebSocket connection](#websockets-and-session-routing)
to the OpenAI Responses endpoint, with HTTP fallback. Web search and
optional output rewriting have separate provider settings.

For a profile with a single `llm` block, set the backend and a model from
your account's catalog directly in the YAML.

```yaml
llm:
  backend: openai-siwc
  model: gpt-6.2-sol
```

The SIWC backend streams non-stored requests over HTTPS or WSS at
`api.openai.com/v1/responses`. LingCore continues to execute registered
tools locally. SIWC's documented Responses restrictions are validated in the
profile, and local credentials refresh automatically before expiry. Use
`lingcore doctor` to check the saved account and plan-use consent locally. It
does not refresh tokens or contact OpenAI. Use
`lingcore siwc accounts` to view saved registrations, `lingcore siwc accounts
--select <client-id>` to switch the active registration, and
`lingcore siwc login --account <client-id> --consent` to request plan-use
consent again. `lingcore siwc logout` revokes the selected renewable session
when the revocation endpoint is available and clears its local tokens.

### Native Anthropic, caching, and thinking

Select `backend: anthropic` to use the native Messages API. Its default endpoint
is `https://api.anthropic.com`; set `base_url` explicitly for a compatible proxy.

Prompt caching is enabled by default (`llm.prompt_caching: true`). The adapter
places explicit five-minute `cache_control` breakpoints on the last tool
definition, the system prompt, and the last two user/tool-result turns. Keeping
the previous turn's breakpoint lets large parallel tool batches reuse the
previous cache entry beyond the normal 20-block lookup window. This uses at
most four breakpoints and leaves signed thinking blocks unchanged.

Set `llm.prompt_caching: false` to disable these default markers for a proxy
that rejects them. Native `sampling.cache_control` (or its `extra_body`
equivalent), explicit block-level markers, and `extra_body` overrides of tools,
system, or messages take precedence over the default policy. For example,
`sampling.cache_control: {type: ephemeral, ttl: 1h}` selects Anthropic's automatic
one-hour caching on endpoints that support it. `llm.send_prompt_cache_key`
applies only to OpenAI; it does not enable Anthropic caching.

A first request writes the cache; subsequent requests can read it while the
prefix remains identical. Cache hits still depend on the provider/proxy
honoring the markers, the model's minimum cacheable length, and the cache TTL.
Changing tools or the system prompt, or compacting history, invalidates affected
prefixes. Check `UsageReported.usage.cached_input_tokens` for reported cache
reads. See [Anthropic's prompt-caching documentation](https://platform.claude.com/docs/en/build-with-claude/prompt-caching).

For a model that supports adaptive thinking:

```yaml
llm:
  backend: anthropic
  model: claude-sonnet-4-6
  api_key_env: ANTHROPIC_API_KEY
  preserve_reasoning: true
  sampling:
    max_tokens: 16000
    thinking:
      type: adaptive
      display: summarized
      block_binding:
        prefix_mismatch_behavior: drop_block
    extra_headers:
      anthropic-beta: thinking-binding-controls-2026-08-01
```

The binding control and matching beta header let Anthropic drop stale thinking
after prompt/tool changes or history trimming. Keep both settings for models
with prefix-bound thinking: LingCore's skill activation and context compaction
can change earlier context, and omitting these controls can then cause a 400.
See [Anthropic's preserved-thinking guidance](https://platform.claude.com/docs/en/build-with-claude/preserved-thinking).

For models that support manual extended thinking, use
`thinking: {type: enabled, budget_tokens: 10000}` instead. Set `max_tokens` high
enough for both thinking and the answer. Mode availability and budget rules
depend on the model; see [Anthropic's thinking documentation](https://platform.claude.com/docs/en/build-with-claude/thinking).

Returned thinking signatures and redacted blocks are always preserved in order
through tool calls and saved sessions, including when a model thinks by default.
`preserve_reasoning: true` additionally stores readable thinking in
`Message.reasoning_content` and streams it as `LLMChunk.reasoning_delta` to direct
client callers. The agent keeps this separate from reply text. This flag does
not enable thinking; the `sampling.thinking` setting controls that.
Provider-reported thinking tokens appear in `UsageReported.usage.reasoning_tokens`.

### Guardrails

`guardrail.policy: noop` remains the default. A profile can select a third-party
implementation without editing LingCore by naming either a
`lingcore.guardrails` package entry point or a Python target; `options` are
passed to its class/factory as keyword arguments:

```yaml
guardrail:
  policy: my_safety_package.guardrails:PsychGuardrail
  options:
    crisis_message: "Contact local emergency services now."
```

The loaded object must provide async `pre_input(text)` and `post_output(text)`
methods. LingCore ships only the no-op policy; domain-specific safety behavior
belongs to the selected profile/package.

## Knowledge retrieval

Enable the `knowledge` tool in a profile to search a configured workspace
corpus. Its default is deliberately offline and embedding-free:

```yaml
tools:
  - knowledge

tool_options:
  knowledge:
    backend: grep
    sources: ["docs/**/*.md", "notes/**/*.txt", "papers/**/*.pdf"]
    embedding:
      enabled: false  # default even when this block is omitted
```

`action: query` then searches live files and returns `path:line` matches;
`action: index` is a no-op. To opt into semantic retrieval, switch to `index`
(embedding ranking) or `hybrid` (SQLite full-text + embedding ranking), supply
the named key, and build the index once:

```yaml
tool_options:
  knowledge:
    backend: hybrid
    sources: ["docs/**/*.md", "papers/**/*.pdf"]
    embedding:
      enabled: true
      provider: siliconflow
      base_url: https://api.siliconflow.cn/v1
      api_key_env: SILICONFLOW_API_KEY
      model: Qwen/Qwen3-VL-Embedding-8B
      dimensions: 768
      batch_size: 32
    reranker:
      enabled: false  # optional second API call; also off by default
      provider: siliconflow
      base_url: https://api.siliconflow.cn/v1
      api_key_env: SILICONFLOW_API_KEY
      model: Qwen/Qwen3-VL-Reranker-8B
```

```dotenv
# my-agent/.env (or export the same variable)
SILICONFLOW_API_KEY=...
```

```bash
uv run lingcore --profile my-agent --workspace /path/to/corpus
# Ask the agent to call knowledge with action=index, then action=query.
```

The index lives at `<workspace>/.lingcore/knowledge.sqlite3` by default and is
updated incrementally. Concurrent index updates are serialized across tasks
and processes using a persistent adjacent `.lock` file; waiting for the lock
can be cancelled. A full index removes deleted files; `paths` on the
`index` action updates only selected workspace-relative files/directories/globs.
Queries never return changed or deleted indexed content: they show a stale-index
notice until it is rebuilt. UTF-8 text is chunked with line ranges; PDFs are
extracted page by page when the optional PDF dependency is installed. Retrieval
output is capped by `max_hits`, `max_excerpt_chars`, and `max_context_chars`.
Offline grep uses timed `regex` matching in a worker thread with a wall-clock
scan budget (`time_budget_ms`, default 2000) and a 250 ms per-match ceiling; a
timed-out query returns partial matches plus a coverage note instead of
blocking the turn.
The provider adapters follow SiliconFlow's
[embedding](https://api-docs.siliconflow.cn/docs/api/embeddings-post) and
[reranking](https://api-docs.siliconflow.cn/docs/api/rerank-post) contracts;
alternate providers can implement the small `EmbeddingProvider` and
`RerankingProvider` protocols in `lingcore/knowledge.py`.

## Plugins

Plugins are the v0.4.0 packaging unit for skills, prefixed tools, lifecycle
hooks, slash commands and static prompt context. Install one with pip or place
it under `<profile>/plugins/<name>/`, then explicitly enable it with `plugins:`.
Every tool still needs its own entry in the profile's `tools:` ceiling.

```bash
uv run lingcore plugin new hello -p profiles/coding
uv run lingcore plugin list -p profiles/coding
uv run lingcore plugin info hello -p profiles/coding
```

Merge `plugins: [hello]` and `hello_echo` into the profile's lists. The skeleton
includes a tool, skill, optional hooks and `/hello:hello` prompt template;
`/hello world` also works when unambiguous. CLI completion/help, Telegram menus
and LingChat autocomplete expose enabled commands. Guardrails and hooks see the
expanded input while session history and Edit retain the command you typed.

Discovery and doctor never execute plugin code. Hooks run per Agent in enablement
order, with bounded calls, fail-closed defaults and visible notices. They can
block input, deny or confirm tool calls, annotate results and observe turns;
they cannot bypass authorization or the tool's own confirmation. Canvas, Codex
and Claude Code now ship as bundled plugins; existing profiles keep working.
See [the manifest, stable API and packaging guide](docs/plugins.md).

The bundled `browser` plugin gives an agent a headless Chromium for pages that
need JavaScript or interaction. Enable it explicitly and authorize the tools you
want (each Agent gets its own ephemeral browser, closed with the Agent):

```yaml
plugins: [browser]
tools: [browser_navigate, browser_snapshot, browser_flow, browser_click, browser_type,
        browser_select, browser_press, browser_back, browser_screenshot,
        browser_resize, browser_close]
```

Use `browser_flow` to batch actions and assertions, such as filling a form,
submitting it and checking the saved value. It returns one snapshot and
reports how many steps completed if an action or assertion fails.

It shares `fetch_url`'s public-web policy and its `tool_options.fetch_url`
settings, and `tool_options.browser.cdp_url` attaches it to an already running
Chromium instead of launching one; see
[the browser section](docs/plugins.md#bundled-browser-plugin).

### Frontend development

`profiles/frontend/` is the coding agent with the browser and background
processes engaged: it enables `plugins: [browser, process]`, authorizes the
`browser_*` and `process_*` tools, statically engages both skills, and carries
a frontend workflow (type-check, lint, tests and a production build, then a
snapshot, screenshot and `browser_resize` check of the changed page).

```bash
uv sync --extra browser && uv run playwright install chromium
cp profiles/frontend/.env.example profiles/frontend/.env
uv run lingcore doctor -p profiles/frontend
uv run lingcore -p profiles/frontend --workspace /path/to/web-app
```

The agent starts dev servers itself with `process_start`, after you confirm
each command. They run in the same Bubblewrap sandbox as `run_shell` and keep
running across turns until stopped, at a lifetime limit (an hour by default),
or when the session ends. Declaring the server's `port` bridges it to the
agent's browser at `http://localhost:<port>/`, while the sandbox network stays
off: the server reaches nothing, and the browser reaches only that port. See
[the process plugin](docs/plugins.md#bundled-process-plugin).

A server you run on your machine still works: give the agent its URL, and its
first `browser_navigate` to `localhost` asks you once. That approval covers
the hostname for the rest of the browser session.

The sandbox keeps `network: false`, so install dependencies yourself, or opt
in with `network: true` (the host network namespace, unfiltered). A
distribution Node in `/usr` is visible as is; a user-space toolchain (nvm, fnm,
Bun) must be added through `read_only_mounts` and `path`, as the profile's
comments show.

## Skills

A **skill** is a reusable bundle in its own directory: a `skill.md` (YAML
frontmatter + an instruction body) and, optionally, a Python module that ships
its own tools. A profile engages a skill either statically (a `skills:` list,
always-on) or dynamically via the model-invoked `activate_skill` tool.

```
lingcore/bundled_plugins/canvas/
  plugin.yaml      # version, module, prefixed tools and environment declarations
  .env.example     # variable names only; values stay profile-owned
  canvas_tools.py  # @tool functions registered when the plugin is engaged
  skills/canvas/skill.md  # requested_tools + instructions
```

A code-shipping skill declares the tools it registers via `provides:` and the
module that defines them via `module:`. Crucially, **a skill cannot widen the
profile's permissions**: a shipped tool is only reachable if the profile also
lists its name under `tools:` — the `tools:` list is the single hard ceiling,
whether a tool is a builtin or skill-shipped. The bundled `canvas` plugin and skill (used
by the `teaching` profile) is the worked example: an async Canvas LMS client
exposing `canvas_courses`, `canvas_assignments`, `canvas_announcements`, and
`canvas_sync`. Its access token is read from an env var named by
`tool_options.canvas.token_env` — never stored in YAML — and downloads are
confined to the workspace. The required variables are documented beside the
skill, but the actual values belong to the profile that engages it:

```dotenv
# profiles/teaching/.env
CANVAS_URL=https://<school>.instructure.com
CANVAS_TOKEN=<your-canvas-token>
```

Start from the teaching profile's combined safe template, then edit the copied
file and check it before launch:

```bash
cp profiles/teaching/.env.example profiles/teaching/.env
uv run lingcore doctor --profile profiles/teaching
uv run lingcore --profile profiles/teaching   # "what's due this week?"
```

Do not put the real token in `lingcore/bundled_plugins/canvas/`: that directory is
package code shared by every profile and may be committed or replaced during an
upgrade. The Canvas template covers the skill's variables only; also set the LLM
provider key named by the teaching profile if it is not already exported. A
`CANVAS_TOKEN` in the teaching profile's `.env` overrides an exported value, so
each profile reliably selects its own Canvas account.

The bundled instruction-only `code-review` skill remains available to profiles
that expose `activate_skill` and authorize its requested tools. To make it
always-on, add `skills: [code-review]` and authorize the tools it should receive.
The `daily` profile uses its everyday tools directly and does not offer coding
skills.

Two bundled first-party plugins contribute collaboration skills connecting LingCore to independently installed
coding-agent CLIs:

- `codex` provides `codex_agent` for persistent Codex CLI consultation or an
  explicitly confirmed implementation handoff.
- `claude-code` provides `claude_code_agent` for the equivalent Claude Code
  workflow.

The coding profiles authorize both tools but hide them until their skill is
activated, using the exclusion form of the initial-tool gate:

```yaml
tools: [read_file, ..., activate_skill, codex_agent, claude_code_agent]
skill_gated_tools: [codex_agent, claude_code_agent]   # everything else starts enabled
```

(`initial_tools:` is the equivalent inclusion form; declare one or the other.)
Both tools mark themselves `high_risk`, so activating either skill requires
confirmation — it sends a task and workspace context to an external agent.
Consultation is read-only; implementation mode asks again before allowing
workspace edits. Codex invocations pin the non-interactive approval boundary;
Claude Code invocations disable inherited customizations and MCP servers and
confine built-in file tools to the workspace. Each tool has a `conversation`
argument (default: `default`): reuse a name for follow-up turns, or pass
`restart: true` to point that name at a fresh external session. Aliases are
isolated by workspace and LingCore session and survive resuming the LingCore
session; a run without a persisted session (`--no-session`) falls back to a
workspace-wide alias namespace. Install and authenticate the corresponding CLI
separately; LingCore uses the executable on `PATH`, or the path configured under
`tool_options.codex_agent.executable` /
`tool_options.claude_code_agent.executable` (`~` is expanded; a blank value is
treated as unset). Runner timeouts and output limits are configurable under
those same keys, and `lingcore doctor` validates them and reports whether each
CLI resolves.

## Writing a tool

A tool is an async function whose first argument is a pydantic model (its
schema, advertised to the model) and whose second is the `ToolContext`:

```python
from pydantic import BaseModel, Field
from lingcore.tools import ToolContext, tool


class GreetArgs(BaseModel):
    name: str = Field(description="Who to greet.")


@tool(description="Return a friendly greeting.")
async def greet(args: GreetArgs, ctx: ToolContext) -> str:
    return f"Hello, {args.name}!"
```

The `@tool` decorator registers it; a profile activates it by listing `greet`
under `tools`. `ctx` carries the workspace path and a confirmation callback —
tools never reach for globals, so concurrent sessions stay isolated. A tool that
runs code or mutates the workspace should declare `@tool(..., high_risk=True)`:
a skill requesting it then needs user confirmation before activation, the same
gate the builtin `run_shell`/`write_file`/`edit_file`/`patch_file` get by name.

## Architecture

```
message.py   canonical messages, tool calls/results, and attachment models
llm.py       async Chat Completions client over the OpenAI SDK
llm_responses.py  native Responses client + ordered reasoning/tool replay
llm_anthropic.py  native Anthropic Messages client + caching/thinking
events.py    AgentEvent union the loop emits
agent.py / _agent/  public Agent API + profile assembly, run loop, and lifecycle
composer.py  PromptComposer seam: per-turn system-prompt assembly
config.py    AgentProfile + scoped profile .env + YAML ${ENV} expansion
world.py     approved private runtime snapshots, confined writes, locking, revision checks
output_rewrite.py  experimental wording pass with an independently configured model
doctor.py    offline profile/env/.env.example diagnostics (never prints values)
sandbox.py   host/Bubblewrap/OCI shell runners + process supervision
sandbox_config.py  validated shell and sandbox configuration
outer_agents.py  shared runner/aliases/spec for the codex + claude-code skills
paths.py     confined path validation + no-follow directory traversal/I/O
knowledge.py provider-neutral embedding/reranking seams + SiliconFlow adapters
context.py   ConversationContext protocol + WindowContext (prefix-stable eviction) + SummarizingContext (compaction)
sessions.py / _sessions/  public session API + transcript, snapshots, replay, rewind, fork
session_leases.py  cross-process ownership and stale-writer fencing
execution.py execution budgets, typed outcomes, and scripted frontend
tracing/     local trace journals, request instrumentation, and offline inspection
evaluation/  native/Harbor evaluations, locks, recovery, regrading, and comparison
skills.py    Skill / SkillState / load_skill_tools — skills, incl. code-shipping
guardrails.py  Guardrail protocol + NoopGuardrail (pre/post hooks)
profiles.py  immutable template manifest + writable user-state initialization
tools/       Tool / @tool / ToolRegistry / ToolContext, plus builtin tools
io/          Frontend protocol + run_session driver + Rich CLI
integrations/telegram/  PTB-light bridge/state/rendering + thin PTB adapter
integrations/lark/      Lark/Feishu WebSocket channel + isolated conversation state
```

Two seams keep the design open: the loop talks only to an `LLMClient`-shaped
object (a different backend can drop in), and frontends consume only
`AgentEvent`s (a web/chat frontend can drop in). See [AGENTS.md](AGENTS.md)
for the full set of invariants.

## Roadmap

The roadmap is ordered by leverage: first make the existing single-agent
experience more useful and measurable, then expand its integrations and
workflow model. The version groupings are directional rather than release
commitments.

1. **Interaction and onboarding**
   - Implemented: the official Telegram Bot API channel provides private-chat
     allowlisting, per-user state isolation, streaming, attachments,
     confirmations, session commands, polling, and single-process webhooks.
   - Implemented: LingCore exposes an explicit cancellation lifecycle and
     stop-safe session truncation; LingChat adds Stop, rejects concurrent turns,
     and lets users edit any stored user message to rewind and regenerate that
     branch while preserving its attachments.
   - Implemented: the additive session-schema v2 persists compaction snapshots
     and dynamic skill state as message-anchored runtime events. Resume restores
     snapshot + raw tail, LingChat replays compaction/skill transitions after a
     restart, and monotonic cursors support incremental event consumers.
   - Implemented: atomic session-prefix forks preserve the source branch, remint
     copied event cursors, and record parent/root provenance. LingChat can fork
     and regenerate from a user message or continue from a final assistant reply.
   - Implemented: `lingcore doctor` performs offline, secret-safe profile and
     environment diagnostics. `lingcore profile init/list` separates immutable
     wheel templates from writable sessions, memory, and workspaces in the
     user's application-state directory, so a wheel works without a checkout.
   - Implemented: `run_shell` has strict, opt-in Bubblewrap and Docker/Podman
     backends with fail-closed startup, explicit mounts/environment, network
     isolation, OCI resource budgets, and supervised cleanup. The bundled
     coding profiles select Bubblewrap; the legacy host runner remains only for
     profiles that omit the `sandbox` block.

2. **v0.2 — Knowledge 1.0**
   - Implemented: the `knowledge` tool's incremental `index` and `hybrid`
     backends now provide stable chunks, content-hash vector reuse, full-text
     plus embedding ranking, deletion/stale handling, and provider-independent
     embedding/reranking seams. Embedding remains explicitly opt-in.
   - Source path/page/line metadata and verifiable tool-result citations are in
     place; add structured retrieval events and render them natively in each
     frontend.
   - Keep explicit tool-driven retrieval as the baseline, then add opt-in
     `auto_retrieve` prompt injection with a hard context budget.
   - Implemented: native regression cases check source citations and retrieval
     after source updates using the offline grep backend.
   - Add broader relevance and semantic/hybrid stale-index evaluations.

3. **v0.4 — Plugins**
   - Implemented: versioned manifests, import-free discovery, explicit enablement,
     atomic prefixed tools and bundled Canvas/Codex/Claude Code plugins.
   - Implemented: in-process hooks, prompt-template slash commands, per-Agent
     lifecycle cleanup and `lingcore plugin list/info/new`.
   - The explicit `tools:` ceiling and profile-owned environment remain binding.

4. **v0.5 — Frontend development and the daily assistant**
   - Implemented: a separate `profiles/frontend/` profile (rather than widening
     `coding`) enables `plugins: [browser]` and the `browser_*` tools, carries
     a frontend workflow (type-check, lint, tests, build, then snapshot,
     screenshot and breakpoint checks), and documents opting the sandbox into
     `network: true` and mounting user-space Node toolchains through
     `read_only_mounts`.
   - Implemented: `browser_resize` changes the active tab's viewport during a
     session, so one session can check mobile and desktop breakpoints.
   - Implemented: the bundled `process` plugin runs dev servers and watchers
     in the background (start/logs/stop/list, kill+reap on Stop, `Agent.aclose`
     and a lifetime limit, a sandbox requirement, Telegram refused). A port
     bridge lets the host-side browser reach a sandboxed server whose network
     stays off; see [the process plugin](docs/plugins.md#bundled-process-plugin).
   - Implemented: the port bridge also works in Linux OCI containers (Docker,
     Podman) on a Linux host, through a single-use socket mounted into the
     container.
   - Implemented: `process_monitor` runs a bounded watch and delivers output
     lines as events, waking the Agent when idle or waiting for its current
     turn. LingChat/AgentGUI keep watches alive across tab closure; the
     interactive CLI preserves drafts when an event arrives. See
     [the process plugin](docs/plugins.md#bundled-process-plugin).
   - Implemented: the `daily` profile gains the bundled `clock` plugin (the
     current date, time and timezone with every message, outside the cached
     system prompt), the bundled `calendar` plugin (offline `.ics` event files
     with reminders and DST-correct repeats, plus listing saved events), and
     the `/today`, `/plan`, `/brief`, `/compare`, `/summarize` and `/event` commands.
   - Later for daily: a documented Telegram setup and `knowledge` over saved
     notes.

5. **v0.6 — Tracing and evaluations**
   - Implemented: opt-in local JSONL traces, request usage,
     tool/hook/approval timings, bounded redacted content, and
     `lingcore trace show <run-directory>`. Tracing remains disabled by default.
   - Implemented: execution budgets, typed outcomes, separate profile state,
     a scripted frontend, and `lingcore eval run <suite> --output <directory>`
     with fresh state, deterministic artifact/tool-policy graders, and per-case
     reports. Direct suite runs are unlocked development evaluations.
   - Implemented: offline `eval resolve` / `eval validate`,
     `eval run --lock`, immutable attempt records, `eval resume`, bounded
     infrastructure retries, and `eval regrade` over saved evidence. Reports
     include selected and all-attempt usage. See
     [tracing and evaluation](docs/evaluation.md).
   - Implemented: Harbor evaluations use an isolated Python ≥3.12 bridge,
     local Docker tasks, measured source locks, terminal tools, rewards, resume,
     separate-verifier regrade, and ATIF export. The synthetic workflow uses
     fake model clients; public Terminal-Bench runs remain manual. See the
     [Harbor setup and suite configuration](docs/evaluation.md#harbor-and-terminal-bench).
   - Implemented: offline `eval compare`, paired per-case changes, case-level
     bootstrap intervals, and a five-case native regression suite covering
     citations, source freshness, calendar recurrence, and multi-turn file work.
   - Implemented: the native Responses backend supports streamed text and tool
     calls, image/PDF inputs, usage reporting, and encrypted reasoning replay
     across tools and session resume.
   - Implemented: session schema v3 adds cross-process leases that prevent
     concurrent attachment and fence stale writes.
   - Later: optional exporters, distributed evaluation, and additional
     benchmark capabilities.

6. **Later — Durable workflows**
   - Implemented in LingChat/AgentGUI: server-owned sessions keep turns and
     background processes alive across browser disconnects. Reconnect restores
     progress and pending approvals; backend shutdown interrupts all runtimes
     and reaps their processes before closing stores.
   - Add durable checkpoints for interactive and background work so it can
     recover across backend restarts, beyond current process-lifetime ownership.
   - Extend edit/fork flows with regenerate-without-edit and merge/export controls.
   - Add schema-validated results behind the existing LLM seam.

7. **Postponed — MCP as a plugin component**
   - Postponed in favor of trusted, in-process tools and the plugin API. To
     reach an external service today, wrap it in a plugin whose declared tools
     stay under the `tools:` ceiling.
   - The original scope stands if this resumes: stdio and Streamable HTTP MCP
     transports behind the plugin manifest, initially for tools and later for
     resources and prompts; namespaced tools with explicit ceiling entries;
     untrusted server descriptions; consent, cancellation and progress through
     frontend contracts.

Multi-agent handoffs, Discord/voice frontends, marketplaces, and additional
persona profiles remain later possibilities. They should follow retrieval,
tracing, and evaluations so added autonomy is observable and testable.

## Development

```bash
uv run pytest -q -n auto  # full suite, parallel (pytest-xdist)
uv run pytest tests/test_agent.py -q
```

Tests drive the loop with a scripted fake LLM client (`tests/fakes.py`), so the
suite needs no network or API key.

### Safety note

`run_shell` executes arbitrary commands, so confirmation and sandboxing are
separate controls. The shipped coding profiles require confirmation and use
Bubblewrap with no network, an empty filesystem view, `/usr` read-only, the
workspace read-write, dropped capabilities, and a bounded tmpfs. Profiles may
instead select Docker or Podman; Linux containers use a read-only root,
non-root user, no-new-privileges, dropped capabilities, and mandatory CPU,
memory, PID, and temporary-storage budgets. Native Windows containers require
Docker Hyper-V isolation and CPU, memory, and storage budgets. A configured
backend fails closed and never falls back to the host runner.

Omitting `tool_options.run_shell.sandbox` deliberately preserves the legacy
unsandboxed host runner for existing custom profiles; every result names its
runner. No commands are auto-approved by the shipped profiles. A configured
multi-token allow pattern deliberately matches trailing arguments, while shell
control syntax (`;`, `&`, `&&`, pipes, redirects, substitutions, and newlines)
always falls back to confirmation. See [Sandboxed shell runner](docs/sandboxing.md)
for backend configuration, platform requirements, doctor checks, and the threat
model.

Security-sensitive workspace operations (attachment ingest, Canvas downloads,
search traversal, staged tool output, and the knowledge index) use no-follow
directory descriptors for every parent component and keep the validated parent
open through reads and atomic create/rename. The SQLite knowledge database is
loaded through a bounded no-follow descriptor and serialized back atomically,
so it never has to reopen an attacker-swappable workspace path. Swapping a
checked directory for a symlink therefore cannot redirect the operation
outside the workspace; platforms without the required secure descriptor
operations fail closed.

The coding profiles expose a structured, read-only `git` builtin for status,
diff, log, show, and branch inspection, so those routine operations do not need
shell approval. It accepts no raw flags or shell text, disables pathspec magic,
external diff/textconv helpers, hooks, filesystem monitors, credential helpers,
lazy fetching, and optional index locks. Parent checkouts, linked/separate
worktrees, and alternate object stores are refused so Git metadata stays rooted
in the workspace. Repository-changing and networked Git commands still go
through confirmation-gated `run_shell`.

`fetch_url` reduces SSRF risk by resolving each host (and every redirect hop)
and flagging any that maps to a loopback, link-local, or private address —
alternate IP encodings (decimal/hex/octal) count too, and credentialed URLs are
rejected. It then pins the connection to the vetted IP (the Host header and TLS
verification stay on the hostname), so DNS rebinding can't redirect the request
after the check. DNS resolution and downloaded body size are bounded.

A flagged target is put to the user rather than refused outright: on a frontend
with a confirmation handler (CLI, LingChat, Telegram) `fetch_url` asks for
approval, naming the URL and the address it resolved to, and still pins the
approved address. A denial, a frontend without a handler, or
`tool_options.fetch_url.confirm_private_hosts: false` refuses it. Profiles can
skip the check entirely with `allow_private_hosts: true` for trusted local
workflows (e.g. a local Ollama or an internal API).

Narrower exemptions go in `tool_options.fetch_url.allowed_networks`, a list of
CIDR ranges whose addresses are accepted without asking while every other check
(and the pinning) stays on. Its main use is a TUN-mode fake-IP proxy
(Clash/mihomo, Surge, ...), which answers every DNS query from the
`198.18.0.0/15` and `2001:2::/48` benchmarking ranges. The bundled `coding`,
`frontend` and `daily` profiles exempt these two ranges by default. The proxy
chooses the final address, so a private destination behind a proxied hostname
can go undetected. Other private addresses and `localhost` still require
approval. Set `allowed_networks: []` to remove the exemptions.

These three keys are the network policy for the bundled browser plugin too, so
one setting covers both tools. They are strict booleans/lists: a quoted
`"${VAR:-false}"` expansion is a string and fails profile load instead of
silently counting as true.

Telegram refuses to start a profile that enables `run_shell` unless
`require_confirmation` is true and `allow_patterns` is empty. Every shell call
therefore needs an inline, user-bound approval; approvals time out, cannot be
reused by another user/chat, and are denied on Stop or shutdown. This is still
consent, not sandboxing: a custom Telegram profile may still choose the legacy
host runner. Keep the bundled sandbox block or deploy such a bot as a minimally
privileged user.

## License

LingCore uses the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE).
It permits commercial use and excludes Anthropic and the other parties
defined in Section 2. See [NOTICE](NOTICE) for prior licensing terms.
