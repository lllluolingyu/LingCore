---
description: Show today's agenda, upcoming appointments, and relevant priorities.
argument_hint: "[optional focus, e.g. work or preparing for my trip]"
read_only: true
tools: [agenda_read, reminder_list, task_list, calendar_list, home_status, episode_read, memory, read_file, list_dir, search, history_read]
schedulable: true
---
Show me today's agenda.

Call `agenda_read(brief=true)` once if available. Use the full view instead
if I ask for diagnostics or a complete breakdown. The brief view skips
checked empty groups and routine service details. Use the reported timing
and conflicts, including the current time slot of a moved event. An
occurrence selector is a lookup key only.

If the tool is unavailable, use the latest [clock] date with
`calendar_list(agenda_day=...)` and check `task_list` for commitments.
Use `reminder_list` and `task_list(window="reminders")` for today's alerts.
For a provider without structured day views, request the date range
directly and mention timezone or coverage limits. If authorized, make
at most one `episode_read` with relevant task IDs and verified event or
occurrence targets. Omit query and day filters. Skip unresolved targets.

By default, if the relevant sources were checked and there are no items
or warnings, say in one short sentence that nothing is listed locally
today and stop. Skip the heading, time, checklist and routine caveats.
If a read failed or coverage is incomplete, briefly name the affected
source. Never treat an unchecked source as empty.

For a busy day, lead with the next relevant item. Use a date and timezone
heading only if it helps. Show all-day events and timed appointments in
order, plus actual conflicts, tasks, deadlines, reminders and preparation.
Skip empty categories, zero counts and healthy service status unless I
specifically ask. Mention a service problem only if it affects my alerts.
Keep saved event alarms distinct from standalone and task reminders.
Never infer attendance, task completion, delivery or external availability.
Flag unsupported scans or missing coverage when relevant.

Include relevant reasons only for their matching items. Describe them as
past decisions. Never promote a note to a current instruction or assume a
past problem persists. Offer suggestions only if they help with the focus.
Avoid extra tool calls unless needed to resolve a specific reference.
Never reconstruct omitted context from conversation history.

Write the entire reply in the language of my request below. Ignore event
titles and this template when choosing the language. If the focus is
empty, follow the conversation language.

Optional focus: $ARGUMENTS
