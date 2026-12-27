# Daily home

The [Daily profile](../profiles/daily/config.yaml) can plan your day,
manage a calendar and recall earlier decisions. Start a single conversation
with `lingcore -p profiles/daily`. Run the Home service for [scheduled
work](#automation), a local inbox or connected chat accounts.

## Start Home

Daily's `openai` alias uses DeepSeek by default. Supply `DEEPSEEK_API_KEY`
in the shell or the [profile's private `.env`](../profiles/daily/.env.example).
For ChatGPT, run `lingcore siwc login` and set
`LINGCORE_DAILY_BACKEND=openai-siwc`. Use the same profile directory
and service account for setup and launch. The [chat selection](model-selection.md)
leaves [optional rewriting](profiles.md#optional-output-rewriting) and
web search independent. For search, time zones and calendar options, see
[Daily plugins](daily-plugins.md). In a checkout, prefix each command
with `uv run`. With an [installed wheel](getting-started.md#from-an-installed-wheel),
initialize a writable Daily profile and substitute its path below.

```sh
lingcore doctor -p profiles/daily
lingcore home serve -p profiles/daily
```

Leave the service running. From a second terminal, open a conversation
and try [`/today`](#daily-commands). Type `/exit` to return to the shell
and check your local inbox.

```sh
lingcore home chat -p profiles/daily
lingcore home inbox -p profiles/daily
lingcore home status -p profiles/daily
```

Run one service per profile on the machine holding its data. Use a
service manager for continuous operation. Clients find the service through
a private Unix socket. The lock lives under `.lingcore/home/` in the
profile. Long profile paths use a shorter socket address in the
account-private `/tmp/lingcore-<uid>/` directory.

For a browser and paired phone, the
[LingChat Home service manager](https://github.com/lllluolingyu/LingChat/blob/main/docs/home-service.md)
installs a per-user launchd agent on macOS or a systemd user unit on Linux.
Use `lingchat service install -p profiles/daily` from this directory with
your existing mobile settings. Stop the foreground Home first, or add
`--no-start` and run `lingchat service start` after it exits. The terminal
command `lingcore home chat` connects to the same scheduler.

`lingcore home status -p profiles/daily --json` reads the owner lock,
last scan and notification counts without starting Home or initializing a
database. A scan is recent for the longer of 90 seconds or three configured
ticks. The command exits with 0 for a running, current scheduler with
no pending delivery failures, 1 for a problem and 2 for a configuration
error. Use `lingchat service status` for relay, chat storage and model checks.

### Use the console

Home opens as `owner` by default. A [principal](#link-ends-and-choose-delivery)
is a named user with a workspace, calendar, inbox and saved conversations.
Pass `--principal NAME` to `home chat` or `home inbox` to select another
configured user from the service account. The inbox lists the last 100
local notifications.

- Use `/help` for commands. Switch conversations with `/sessions`, `/new`
  or `/resume PREFIX`. Use `/fork PREFIX` to continue an independent copy.
- [`/status` and `/compact`](coding-cli.md#inspect-and-compact-context)
  show the context budget and summarize older messages. Only compaction
  can incur model charges. Use the arrow keys to scroll and Esc to close
  the status panel.
- Press Enter or click a suggestion to run an argument-free command.
  Tab completes it. Shift+Enter, Alt+Enter and Ctrl-J insert a new line.
  Use `@path` to attach a file. Basic terminals and pipes use plain text
  and treat file references literally.
- Type `y` or `yes` to approve a request. An empty reply declines it.
  Ctrl-C stops a turn or pending approval and returns to the same session.
  Interactive replies include Markdown and reported token usage.

### Open the web inbox

[LingChat](https://github.com/lllluolingyu/LingChat) can run both the
service and web app with `lingchat --home -p profiles/daily`. If Home
already runs on the same host, use `lingchat -p profiles/daily`.

With authentication enabled, LingChat and AgentGUI show the owner’s
notifications in **Home inbox**. The unread count updates while the
inbox is closed. Mark one or all items read, clear the list or select
**Follow up** to quote a notification in the draft. Clearing the list
preserves delivery receipts. AgentGUI can also start a new chat from a
copy of a Home conversation.

### Connect chat accounts

Set up [Lark](lark.md) or [Telegram](telegram.md), including credentials
and the inbound allowlist. [Link each account](#link-ends-and-choose-delivery)
and choose a private delivery route. Stop standalone bridges for the
same bots, then restart Home with the desired channels.

```sh
lingcore home serve -p profiles/daily \
  --lark-config profiles/daily/lark.yaml \
  --telegram-config profiles/daily/telegram.yaml
```

Use only the flags for channels you configured. Explicit paths resolve
from the working directory. Home uses Telegram polling and the Lark SDK
WebSocket connection. The standalone CLI and bridges also understand
principal storage. The scheduler runs in Home.

## Upgrade a Daily copy

This revision requires a fresh Daily state database (schema 2) for each
principal. It rejects version 1 without migrating or deleting it. Use a
fresh profile directory for disposable data. Update the service, clients
and web frontends together and restart Home.

Installing LingCore leaves your existing profile in place. After updating
the package, inspect its template changes and apply them to your copy.

```sh
lingcore profile diff daily
lingcore profile upgrade daily --dry-run
lingcore profile upgrade daily
lingcore doctor --profile /path/to/your/daily
```

The first three commands default to the user profile named `daily`. Use
`--name NAME` for another managed copy or `-d PATH` for a specific directory.
Both previews list each template file and the proposed action. Upgrade
compares files with the fingerprints in `.lingcore/template.json`. For
older copies without that receipt, it recognizes unchanged Daily files
from 0.7.1 and 0.7.2. It preserves local edits and deletions while adding
new files introduced since those releases. Review
conflicts manually, especially the tool list in `config.yaml` and the
permissions in `commands/*.md`. Keep the new `local/rewrite` reference
and [`models/rewrite.yaml`](../profiles/daily/models/rewrite.yaml) together.
The file is read even when rewriting is off. If you already have a file
at that path, compare its endpoint and key variable with the template
before applying the upgrade. The command leaves `.env`, calendars,
memories, databases, sessions and workspace files alone.

Doctor reports startup tools, timezone, home service state, delivery route
type, PDF support and search configuration. These are local checks. A
configured provider may still be unreachable. Restart home and open a
fresh session after changing the profile.

## Daily commands

Each template narrows the tools available during its turn. A command cannot
grant a tool the profile has disabled.

| Command | Interactive use | Can run on a schedule |
| --- | --- | --- |
| `/today` | Local agenda, linked reasons, status and saved context | Yes, with local reads only |
| `/plan` | Calendar, tasks, context, optional web research | Yes, with calendar and task reads required |
| `/event` | List and add events, check home status | No |
| `/brief`, `/compare` | Web research and selected local reads | No |
| `/summarize` | Read a page, workspace file or attachment | No |

Only `/event` can change the calendar. For edits and cancellations, ask
in an ordinary message. Specify one occurrence or the entire series.
Cancelling a moved meeting uses its original start and leaves its siblings
and saved history intact.

`/today` uses `agenda_read(brief=true)` to skip empty local groups and
routine service details. On an empty day, expect one short sentence.
Incomplete reads and delivery problems stay visible to the assistant.
Ask for a full breakdown to include empty categories and service status.

`agenda_read` defaults to the full view through the authorized calendar,
task, reminder, home and episode tools. It combines up to 50 of today's local
one-time reminders, scheduled commands and task alerts. The task alert
query is independent of task pagination. Check `has_more`, `task_coverage`
and `incomplete` before drawing conclusions. An event's `saved_alarm_minutes`
describes only that event. Delivery, real-world task outcomes and external
availability stay unknown. Timed appointments use the clock timezone even if
the calendar has a different timezone. All-day dates stay on their stated
day. The view reports timing and overlaps for up to 60 events, plus up to
10 open tasks per group (overdue, today, undated and upcoming). It reports
truncation and unavailable sources. An imported single event with an
unknown timezone stays visible using the calendar's zone as an assumption.
Its timing and conflicts are unverified. For a replacement calendar that
only supports date ranges, the agenda can show a bounded text listing
with a coverage warning. Check the individual tools for more.
Elapsed time cannot establish attendance, and a gap only describes this
calendar.

## Link ends and choose delivery

Add the following section to the profile YAML, replacing the example identities
with allowlisted IDs for your bots. Restart home after editing the profile.

```yaml
home:
  tick_seconds: 30
  delivery_attempts: 8
  retention_days: 90
  principals:
    owner:
      identities: ["feishu:ou_example", "telegram:123456"]
      notify: "feishu:ou_example"
      quiet_hours: ["22:00", "07:30"]
      scheduled_agenda_episodes: false
      # calendar_feeds:
      #   holidays: https://example.org/holidays.ics
      prompts:
        agenda:
          command: /today
          at: "08:00"
          weekdays: [0, 1, 2, 3, 4]
      conditions:
        itinerary:
          file: notes/itinerary.md
    partner:
      identities: ["telegram:987654"]
      notify: "telegram:987654"
```

The local CLI is the `owner`. A bound Feishu or Lark identity uses the channel's
configured domain (`feishu:` or `lark:`) and open ID. Telegram uses the numeric
user ID from a private message. The allowlist still applies at ingress and on
delivery. Group identity requires an additional exact chat ID, for example
`feishu:ou_example:oc_family`. Linking it makes the principal's information
available in replies visible to that group. Unlinked chats retain their
isolated state. Reminder destinations are private identities or `local`.

The owner adopts the existing CLI workspace, calendar, memory and sessions
in place. Other named principals live under `.lingcore/home/principals/NAME/`.
Each end keeps its own active session, confirmation requests and live agent.
Use `/fork PREFIX` to continue a copy of a conversation held by another end.
Linking a previously isolated chat selects its principal's store. Its original
store and selection are retained. Review any old notes or events you want to
bring across. Home does not merge divergent histories.

## What persists

Use live tasks and calendar entries to check what is open or scheduled.
A saved reason can explain a decision, but an event ending does not show
that someone attended it, and a task being completed does not verify an
external outcome. See the [recall checks](evaluation.md#daily-recall-checks)
for how to test that distinction.

- Keep lasting facts and preferences in `memory.md`. Daily asks before
  writing. A change shows the old and proposed text and pin status. A
  deletion shows the stored value and explains what survives.
- Put a dated decision, observation, outcome or temporary reason in an
  [episode](#saved-episodes). Use tasks for commitments and due dates,
  the calendar for appointments and schedules for reminders. Keep long
  reference material in workspace files.
- Use `history_read` for exact messages and tool results in the current
  conversation. Use `daily_recall` for earlier conversations. Daily no
  longer copies each turn's request and reply to a separate journal.

### Earlier conversations

Ask “Where did we leave off?” to find a previous discussion. The bundled
Daily plugin provides `daily_recall` when the profile lists it in `tools`.
It uses the attached session store. With persistence disabled, earlier
conversations are unavailable.

1. Call `daily_recall()` for five recent closed sessions. Each row includes
   a session ID, title, update time and last sequence. If a validated
   compaction summary exists, the row also includes an excerpt and the
   snapshot's sequence. Short conversations usually have no summary.
   Pass `query` to search titles, the latest valid compaction summary and
   visible user and assistant text. Literal search normalizes Unicode and
   ignores case. A message match includes a `start_seq` for the next read.
2. Pass a returned `session_id` to read the last eight visible records, or
   add `start_seq` to begin at a particular message. The tool returns up to
   6,000 characters of user text and assistant replies per page. Follow
   `next` for more. The sequence numbers match the original transcript.
   When listing sessions, `offset` skips sessions. Within a session, a
   nonzero `offset` skips characters in the message named by `start_seq`.
   Tool calls, tool results, attachment payloads and reasoning are excluded
   from these pages. Summaries and replies may still mention those details.
3. Use live tasks or calendar tools to verify current status. A summary can
   omit details, and later messages may have changed the plan.

Both listing and lookup enforce the same store and profile scope. The
current conversation, sessions with a live lease and delegated sessions
are excluded. Linked private chats share the principal's store. Linked
groups, scheduled commands and delegated workers cannot use this tool.
Edit and Stop change what later lookups see, and deleting a session
removes it from recall. Forks, previously returned results in another
conversation, traces and backups have independent lifetimes.

### Tasks and history

Each task keeps its ID through edits, cancellation, completion and reopening.
Use `archive` on a completed or cancelled task to hide it from ordinary
lists. Inspect archived items with `task_list(archived=true, status="all")`
and use `unarchive` to restore one. Its revisions and links remain intact.

- `task_update` accepts `add`, `edit`, `complete`, `cancel` and `reopen`.
  Only open tasks can be cancelled. Reopen a completed task first.
  Cancelled tasks show `status: "cancelled"` and omit the legacy `done` flag.
  Use the latest `expected_revision` to detect a concurrent edit. Edit only
  the fields that change. For example, `clear: ["due", "repeat_days"]`
  removes the due date and repeat interval.
- Set priority to `high`, `normal` or `low`. With a due date and
  `repeat_days: 7`, completion moves the same open task forward seven
  days from its previous due date by default (`repeat_mode: one_step`).
  Choose `next_future` to skip overdue cycles and advance to the first
  due date after today. `remind_at` fires once. Set `reminder_time: "09:00"`
  with optional `reminder_days_before: 1` for a due-relative local reminder.
  Completion recalculates the next alert if its time is still in the future.
- The optional `calendar` field uses the same event, series or occurrence
  reference as an episode. A task change leaves the appointment intact.
- `task_list` filters by `query`, `priority`, `status`, `through` and
  `window`. Request `paged: true` for `tasks`, `total`, `offset` and
  `has_more`. Use `limit` (up to 100) and `offset` to page. Short lists
  keep their original array format by default. Longer lists automatically
  include pagination details. Use `history_id` to page through revisions.

### Saved episodes

Ask Daily to remember a particular decision, observation or outcome. For
example, “Add a task to book a hotel. Remember that we chose Shinjuku for
the direct train.” On a new task, `task_update` can include a `decision` in
one preview. Approval saves the task and linked decision together. A decline
or failed write leaves neither record. Use `episode_update` for an existing task.
Completing or reopening the task preserves its history.

In a new chat, ask “Why Shinjuku?” or “What did we decide about the hotel?”
Daily can search saved summaries by keyword, date, task or calendar entry.
For literal searches in another language, save up to eight `aliases` of up
to 64 characters each, such as `["新宿", "Shinjuku"]`. A task or event link
also works across languages. Episode text stays out of the core memory snapshot.

For a recurring meeting, specify whether the decision applies to one
meeting or the entire series. Moving a single meeting preserves its link
to the original occurrence. Changing a whole series can leave old notes
detached. You can still search for them and confirm a new link. A calendar
change and a saved decision each commit separately. If the second save
fails, retry just the decision.

You can correct a saved reason or change its expiry even when the linked
meeting has been removed or the calendar cannot be read. Daily keeps the
historical link unless you explicitly change it.

Interactive `/today` checks the live agenda and can make one combined
lookup for relevant appointments and tasks. It keeps listed appointments
on the agenda even if their memory links cannot be verified. It omits
notes with any unverified meeting link and reports missing context.
Without calendar access it can still recall task-only notes. It cannot update
tasks, events or memories. Scheduled agendas omit episodes by default.
Set `scheduled_agenda_episodes: true` for a principal to allow its private
or local scheduled `/today` to include context linked to the listed items.
Only `agenda_read` can perform that lookup. The model cannot issue its own
episode search.

The Daily template enables `episode_read` and `episode_update`. To adopt
them in an existing profile, add both names to `tools` or just the reader
for read-only access. Enable `task_list` for task links and `calendar_list`
for calendar links. The task list's `notes` field counts active linked
episodes when episode reading is enabled. To adopt the current agenda in a
customized profile, also enable `agenda_read`, `reminder_list` and `home_status` and merge
the bundled [command](../profiles/daily/commands/today.md) and
[workflow](../profiles/daily/workflow.md) during the
[upgrade](#upgrade-a-daily-copy).

- `episode_update` saves up to 512 characters and eight links per
  episode. A correction or deletion requires the current ID and revision.
  Every change needs confirmation. Saving the same entry with different
  retention requires a correction. An omitted expiry on a correction
  preserves it. Explicit null clears it.
- `episode_read` returns up to five records per page within 8 KiB. A lookup
  by ID includes source details when available. Source references do not
  grant access to transcripts.

Each principal's approved episodes live in its Daily SQLite database.
Linked chats and groups share that principal's records. An expiry date
includes the entire day in the original zone. Expired entries disappear
from reads and the next successful change removes them. Forgetting an
episode removes its links too. Tasks, calendar entries, prior messages,
traces and backups remain.

### Memory settings

The Daily template sets `tool_options.memory.max_bytes` to 8192 and
`inline_bytes` to 4096. The file budget includes entry metadata. The prompt
budget includes the untrusted-data framing, escaped text and any omission
notice. Only whole entries fit. Set `pinned: true` on `remember` or
`modify` to give an entry priority. A pinned entry still has to fit.
Within each priority, entries keep their file order.
Omit `pinned` to preserve the existing setting.

`memory(action="read")` lists ten keys and short previews. Add `query`
for case-insensitive literal search in keys and text, or give `key` for
one entry in pages of 4,000 characters. Pass the returned offset to
continue. Reads use the current file and omit internal metadata. Search
requires a nonblank keyword and matches only key names and entry text.
The list skips any prose before the first heading. Move that prose under
a heading before updating the file through the tool.

Daily keeps a session's prompt prefix stable across additions, edits and
resume. When a selected entry disappears, the next prompt rebuilds the
snapshot, including in resumed sessions and forks. A dormant session may
still contain the old snapshot until it is opened. If the file is unreadable,
Daily withholds the snapshot and retries on the next request. A warning
that no entries fit is also temporary. Forgetting a preference does not
erase discussion of it in transcripts, traces or backups.

Core entries no longer accept `kind` or `expires`. For a key with an old
expiry date, use `forget` before saving a lasting fact under that key.
Daily excludes expired entries from reads and removes them on the next
successful write. The confirmation shows how many will be removed.
The options
`tool_options.memory.auto_compact` and `tool_options.memory.compact_at_ratio`
are rejected. Shorten a large entry explicitly or move longer text into a
workspace note. Conversation compaction still uses `context.compaction`.

## Automation

For a standalone reminder, ask “Remind me to call in 20 minutes.”
`schedule` with action `once` takes a message and either `after_minutes` or
an ISO timestamp `at` with a UTC offset. Use `list` and `remove` to cancel
it before delivery. For a specific task, set `remind_at` with a UTC offset.
Completing or cancelling the task clears that reminder. Both forms need
approval and a linked home principal. They survive restarts, respect quiet
hours and use no model calls at delivery time.

After the service records delivery, the current task list and agenda hide
the one-time reminder. Task history keeps the original timestamp. Quiet
hours or a failed send can leave a past reminder visible while it waits.

`home_status` reports the service lock, last scan, route type, quiet hours,
calendar alarm scanning, active and expired schedule counts, and pending
notifications. `pending_after_failure` counts pending sends that failed
at least once. A successful retry clears that count. Check individual
events for their saved alarms. Neither the lock nor a saved alarm proves
that the recipient received a notification.

Local calendar imports support weekly weekday sets such as
`FREQ=WEEKLY;BYDAY=MO,WE,FR` and monthly rules such as
`FREQ=MONTHLY;BYDAY=-1FR` for the last Friday. The same expansion drives
listings, conflicts, linked context and local alarms.

For read-only subscriptions, set `calendar_feeds` on the principal to a
mapping of names to public HTTPS or Webcal URLs. Protect URLs containing
private tokens. Home fetches up to eight feeds over HTTPS every 15 minutes,
without redirects, up to 2 MiB and 2,000 events per feed. After 30 minutes
without a successful refresh, listings flag incomplete coverage. Subscription
events participate in listings and conflict checks. They stay separate from
the writable calendar and never trigger Home alarms.

The calendar file supplies reminder times. The service expands supported
recurrences in the calendar timezone and delivers relative DISPLAY alarms saved
by the calendar tools, including occurrence overrides. Alarm and file-change
delivery use zero model requests. File conditions compare the contents of one
workspace-relative regular file, up to 1 MiB. Creation, edits and removal
after the initial observation produce notifications. Changes that happen and
revert between polls are invisible.

Scheduled commands expand a profile command template into a separate,
read-only turn. It can use enabled calendar and task listing tools and
search and read workspace files. Scheduled turns exclude conversation
recall and direct episode access. The command can still receive the
bounded core snapshot when the profile enables memory at startup.

Each invocation has a 90-second limit,
eight model requests and 24 tool calls. Quiet hours defer generation and
delivery. The `schedule` tool can create command schedules or file conditions
with an expiry date and explicit approval. Its list/remove operations apply to
tool-created schedules. Operator-defined schedules are managed in YAML.

SQLite checkpoints and a per-principal outbox survive restarts. The first scan
covers one polling interval. Later scans catch up on up to 24 hours of missed
alarms and scheduled commands. Failed items retry after 30 seconds with
exponential backoff up to one hour. Independent items can proceed. After
`delivery_attempts` failures (default 8) Home pauses that item and records
a local warning. After fixing the cause, run
`lingcore home retry -p profiles/daily --principal owner` to reset the
principal's failures for the next scan. Daily cleanup removes delivered
items and expired tool-created schedules older than `retention_days`
(default 90). Separate task receipts prevent duplicate reminders.

Long external notifications split at up to 4,000 UTF-16 units, preferring
line breaks. Delivery resumes after the last acknowledged part. Lark receives
a stable deduplication key per part. Telegram can
duplicate a message if the process dies after Telegram accepts it but before
the local acknowledgement commits. An interrupted model attempt leaves a
notice and is not billed again automatically.

[Documentation index](README.md)
