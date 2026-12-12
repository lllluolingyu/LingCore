---
description: Plan a day, a week, or a task into concrete, timed steps.
argument_hint: "[what to plan, e.g. tomorrow, this weekend, moving house]"
read_only: true
tools: [task_list, calendar_list, episode_read, memory, search_web, fetch_url, read_file, list_dir, search, home_status, agenda_read]
schedulable: true
required_tools: [calendar_list, task_list]
---
Help me plan: $ARGUMENTS

Use the `[clock]` line for today's date. First check what is already on my
calendar for that period with `calendar_list`. Use the core preferences supplied
with this session and check `task_list` for commitments that matter. If the
goal, time window, or constraints are unclear, ask me at most three short questions before planning.

Then give a plan as a short ordered list: what to do, when, roughly how long,
and anything to prepare or book beforehand. Keep realistic gaps for travel and
breaks, and flag conflicts with saved events. Look up opening hours, travel
times, or prices only when the plan depends on them and web tools are
available. Cite the sources. Flag facts you cannot verify.

Leave the calendar unchanged. If the user wants to save an item, suggest
using /event in a separate message.
