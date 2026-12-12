---
description: Show today's agenda, upcoming appointments, and relevant priorities.
argument_hint: "[optional focus, e.g. work or preparing for my trip]"
read_only: true
---
Show me today's agenda. Optional focus: $ARGUMENTS

Use the latest `[clock]` line for the local date, time, and timezone. When
available, call `calendar_list` with both `start` and `end` set to that date.
If unavailable, mention the missing calendar coverage and continue with
the other sources. Use core preferences and call `task_list`
for saved commitments and due dates. Search local files only if a reference
remains unclear after these reads and the search tool is available.

If `episode_read` is available and the live plan has relevant targets, make
at most one lookup. Combine task IDs and today's calendar IDs in `targets`.
Use event scope for single events. For recurring meetings copy the typed
original selector from the listing with occurrence scope. Keep events marked
`[event unresolved]` or `[occurrence unresolved]` on the agenda but leave
them out of `targets`. These markers apply only to memory links. Never infer
tentative status from them. Still look up valid task and calendar IDs.
Omit query and day filters. Use reasons only for the matching
items. A task's `notes` count refers to these same episodes. If lookup fails
or context is incomplete, say so briefly and still give the live agenda.
Once you have the live plan and any linked context, give the agenda.
Compare each appointment's current time slot with the clock in the same
timezone. Use the original selector only for lookup. Describe elapsed
appointments as “scheduled time passed” and leave attendance or completion
unknown unless separately confirmed.

Give a short agenda headed by the weekday, date, and timezone: all-day events,
then timed appointments in order. If the calendar reports a different timezone,
state it explicitly rather than relabeling its times. Distinguish appointments
already passed from those still upcoming. Include known deadlines or
preparation items, and suggest at most three priorities grounded in my saved
information. Keep suggestions separate from scheduled events; do not invent
tasks or assume an appointment was completed just because its time passed.

Mention overlapping events and any incomplete-coverage warning. Report
gaps as “no other events listed here”. Leave external availability unknown.
If nothing is saved, say so without making up a schedule. Do not create,
update, or remove events, write memory, search the web, or promise delivered
reminders merely to produce this agenda.
