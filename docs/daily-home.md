# Daily home

Run one home process on the machine that holds the profile. It owns the scheduler,
local console connections and any chat transports you enable. A private Unix
socket and a profile lock allow several local console sessions and one service.
For an installed wheel, initialize a writable daily profile first and pass its
directory to each command.

```sh
lingcore home serve -p profiles/daily
lingcore home chat -p profiles/daily
lingcore home inbox -p profiles/daily
```

Run the first command under your usual service manager for continuous operation.
LingChat can host the same service and a browser end in one process with
`lingchat --home -p profiles/daily`. If home already runs elsewhere on this
host, use `lingchat -p profiles/daily` alongside it. LingChat and AgentGUI
display the owner's local notifications in **Home inbox**. AgentGUI can also
start a new chat from a copy of a native home conversation.
Long profile paths use a short socket address under the account-private
`/tmp/lingcore-<uid>/` directory. The service lock stays under
`.lingcore/home/` in the profile. The console locates the service automatically.
The console supports profile commands such as `/today`, fresh approvals,
`/sessions`, `/new`, `/resume PREFIX`, `/fork PREFIX`, and `/exit`.
`inbox` shows the owner's last 100 local notifications. Use
`inbox --principal NAME` to inspect another configured principal's local inbox
from the service account. To receive messages on a phone,
configure a private route and start the corresponding transport inside home.

```sh
lingcore home serve -p profiles/daily --lark-config profiles/daily/lark.yaml --telegram-config profiles/daily/telegram.yaml
```

Explicit channel config paths are relative to the working directory.
Set up each desired channel using the repository's `lark.yaml.example` or
`telegram.yaml.example`, its credentials and its inbound allowlist.
Home uses Telegram polling and the Lark SDK
WebSocket connection. Stop any standalone bridge for the same bot before
starting its home transport. The existing standalone CLI and bridges also
understand principal storage. The scheduler runs in `home serve`.

## Upgrade a Daily copy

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
permissions in `commands/*.md`. The command leaves `.env`, calendars,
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

`agenda_read` builds today's view through the authorized calendar, task,
home and episode tools. Timed appointments use the clock timezone even if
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
  principals:
    owner:
      identities: ["feishu:ou_example", "telegram:123456"]
      notify: "feishu:ou_example"
      quiet_hours: ["22:00", "07:30"]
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

- The Daily template stores up to 64 KiB in `memory.md`. Writes show the
  proposed entry for confirmation and record its kind, update date, source
  session and optional expiry. Legacy Markdown entries remain readable.
- The first prompt pins a snapshot of up to 4 KiB, including the data framing
  and JSON escaping. Resume keeps the same snapshot. New snapshots skip
  expired entries and omit metadata. When space is tight, newer entries get
  priority, with later file positions breaking ties. Entries appear whole or
  are omitted. The `memory` tool's `read` action accepts an optional `key` and
  reads the current file, including metadata and expired entries. Expired
  entries still occupy disk space until removed.
- Keep reference material in workspace notes and search it on demand. Use
  `task_update` and `task_list` for commitments, due dates and completion state.
- `journal_read` reads dated handoffs. An ordinary completed interactive turn
  refreshes that session's handoff for the local day with a bounded request
  and reply. Read-only commands and turns that call either episode tool
  skip this step, even if the call fails.
  Switching sessions, stopping the service or crossing midnight retains earlier
  days without a summary model call.

### Tasks and history

Each task keeps its ID through edits, cancellation, completion and reopening.
The first read of an older store adds the new tables in place. History for
an existing task starts with the state before its first change after upgrade.

- `task_update` accepts `add`, `edit`, `complete`, `cancel` and `reopen`.
  Only open tasks can be cancelled. Reopen a completed task first.
  Cancelled tasks show `status: "cancelled"` and omit the legacy `done` flag.
  Use the latest `expected_revision` to detect a concurrent edit. Edit only
  the fields that change. For example, `clear: ["due", "repeat_days"]`
  removes the due date and repeat interval.
- Set priority to `high`, `normal` or `low`. With a due date and
  `repeat_days: 7`, completion moves the same open task forward seven
  days from its previous due date. Each completion advances one interval.
  A task reminder fires once, even on a repeating task.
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
the direct train.” Daily can save the task first and then show a separate
approval for the reason. A declined episode leaves the task intact.
Completing or reopening the task preserves its history.

In a new chat, ask “Why Shinjuku?” or “What did we decide about the hotel?”
Daily can search saved summaries by keyword, date, task or calendar entry.
The search matches literal terms in the same script. Linking the task or
event makes it possible to find a reason even when the question uses a
different language. Episode text stays out of the core memory snapshot.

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
tasks, events or memories. Scheduled agendas have no episode access.

The Daily template enables `episode_read` and `episode_update`. To adopt
them in an existing profile, add both names to `tools` or just the reader
for read-only access. Enable `task_list` for task links and `calendar_list`
for calendar links. The task list's `notes` field counts active linked
episodes when episode reading is enabled. To adopt the current agenda in a
customized profile, also enable `agenda_read` and `home_status` and merge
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
journal entries, traces and backups remain.

### Memory settings

Existing profile copies retain their configured limits. To adopt the new
Daily limits, set `tool_options.memory.max_bytes` to `65536` and leave
`tool_options.memory.inline_bytes` at `4096`. Restart the service and start a
new session to see the new snapshot. No file conversion is needed. Files
larger than the greater of 64 KiB and `max_bytes` require manual shortening
or archiving before the tool can read them.

Optional `tool_options.memory.auto_compact` applies only to profiles with
`confirm_writes` disabled. Daily keeps confirmation enabled. For profiles
that opt in, a `remember` or `modify` above `compact_at_ratio × max_bytes`
(default ratio 0.8) can ask the model to shorten entry bodies. The model
can change wording and lose detail. LingCore requires a complete, smaller
result with the same keys and restores metadata locally. If condensation
fails, a normal edit that fits can still succeed. An edit that would grow
the file beyond its limit fails without replacing the file.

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

The calendar file supplies reminder times. The service expands supported
recurrences in the calendar timezone and delivers relative DISPLAY alarms saved
by the calendar tools, including occurrence overrides. Alarm and file-change
delivery use zero model requests. File conditions compare the contents of one
workspace-relative regular file, up to 1 MiB. Creation, edits and removal
after the initial observation produce notifications. Changes that happen and
revert between polls are invisible.

Scheduled commands expand a profile command template into a separate,
read-only turn. It can use enabled calendar and task listing tools and
search and read workspace files. Episode tools are unavailable. In profiles
with episode access, scheduled journal reads default to off because a
later reply can repeat a private detail in a handoff. To allow this, set
`tool_options.journal_read.allow_scheduled` to `true`. Profiles without
episodes keep their previous default. The journal tool must also be enabled.

Each invocation has a 90-second limit,
eight model requests and 24 tool calls. Quiet hours defer generation and
delivery. The `schedule` tool can create command schedules or file conditions
with an expiry date and explicit approval. Its list/remove operations apply to
tool-created schedules. Operator-defined schedules are managed in YAML.

SQLite checkpoints and a per-principal outbox survive restarts. The first scan
covers one polling interval. Later scans catch up on up to 24 hours of missed
alarms and scheduled commands. After a send failure the delivery remains
pending for retry. Lark receives a stable deduplication key. Telegram can
duplicate a message if the process dies after Telegram accepts it but before
the local acknowledgement commits. An interrupted model attempt leaves a
notice and is not billed again automatically.
