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

- Core memory holds up to 4096 UTF-8 bytes in the daily template. Writes show
  the proposed entry for confirmation and record its kind, update date, source
  session and optional expiry. Legacy Markdown entries remain readable.
  The first prompt pins a framed snapshot in session metadata. Resume uses the
  same snapshot. New sessions omit expired entries. The memory tool can read
  the current file explicitly. An oversized legacy file stays intact and
  readable while you transfer long notes to the workspace.
- Keep reference material in workspace notes and search it on demand. Use
  `task_update` and `task_list` for commitments, due dates and completion state.
- `journal_read` reads dated handoffs. Each completed interactive turn refreshes
  that session's handoff for the local day with a bounded request and reply.
  Switching sessions, stopping the service or crossing midnight retains earlier
  days without a summary model call.

## Automation

The calendar file supplies reminder times. The service expands supported
recurrences in the calendar timezone and delivers relative DISPLAY alarms saved
by the calendar tools, including occurrence overrides. Alarm and file-change
delivery use zero model requests. File conditions compare the contents of one
workspace-relative regular file, up to 1 MiB. Creation, edits and removal
after the initial observation produce notifications. Changes that happen and
revert between polls are invisible.

Scheduled commands expand a profile command template into a separate,
read-only turn. It can use the enabled calendar, task and journal listing tools
and can search and read workspace files. Each invocation has a 90-second limit,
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
