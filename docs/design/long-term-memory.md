# Long-term memory for Daily

**All three phases are implemented. Live recall met the reason target,
but the model still inferred unsupported status.**
Daily can recall saved reasons for tasks, calendar events, series and
individual meetings. [Verification](#verification) covers the offline
comparison and [live task and agenda trials](#live-model). See the
[Daily home guide](../daily-home.md#saved-episodes) for setup and use.

## The experience we want

On Monday the user says, “Add a task to book a hotel before Friday. We chose
Shinjuku because Alice said it has a direct train to the conference. Remember
why we chose it.” Daily saves the task through `task_update`. Once it has the task
ID, it proposes a short episode linked to the task. The user sees the text
and the link before saving.

> **Save this decision for future chats?**
>
> Monday · We chose Shinjuku because Alice said it has a direct train
> to the conference.
>
> Linked to task 42, “Book hotel”. Shared with the owner's linked chats.
> Keep until forgotten.

On Wednesday, a new chat asks, “What do I need to arrange for the trip?”
Daily checks open tasks and relevant calendar entries, then looks up episodes
linked to those IDs. It can answer, “Book the hotel before Friday. You chose
Shinjuku for the direct train Alice mentioned.”

After the user completes task 42, the hotel disappears from the open task
list. “Why Shinjuku?” still finds Monday's decision. Reopening the task
makes it eligible for the agenda again. Moving the conference changes the
calendar date. None of these operations rewrites the decision.

**Success means recalling the reason while getting the current plan right.**
An episode can explain a commitment. It cannot create, reopen, complete or
schedule one.

## Which record answers which question?

| Question | Authoritative record | Access |
| --- | --- | --- |
| What does the user generally prefer? | Confirmed core entries in `memory.md` | Session snapshot or explicit `memory` read |
| Why did we choose this? What happened? | Selected, dated episodes in the principal's Daily database | `episode_read` |
| What's still open? | Durable [Daily tasks](../../lingcore/tools/builtin/daily.py) | `task_list` and `task_update` |
| When is it happening? | [Local calendar](../../lingcore/bundled_plugins/calendar/storage.py) | Calendar tools, including recurrence expansion |
| Where did we leave off that day? | Latest [journal handoff](../../lingcore/home/state.py) per session and day | `journal_read` |
| What exactly was said in this conversation? | Branch transcript in `sessions.db` | [`history_read`](../../lingcore/tools/builtin/history.py) |
| What's the agent doing on this turn? | [Working checklist](../../lingcore/todos.py) | `todo_write` in profiles that use it |

Keep longer material in workspace notes. Keep the journal's existing
replacement behavior. A final “thanks” can displace the previous handoff,
but must leave saved episodes alone. A turn that calls an episode tool
records no handoff. Later turns can still repeat that text. Scheduled
access to the journal therefore defaults off in episode-enabled profiles
(see [Visibility and retention](#visibility-and-retention)). A source
reference provides provenance without granting access to a different
transcript.

## First release decisions

- **Capture only on request.** Save a concise, confirmed decision, outcome
  or observation. A user can save one without a task or event. Ordinary
  chat, tool success, midnight and session close produce no new episodes.
  A meeting ending gives no evidence that the user attended.
- **Use one episode for one reason.** It can link to several tasks and events.
  Each link means “about” and makes no claim that a particular tool ran.
  A later outcome is another dated episode. Correct a factual mistake in
  place. Keep the original reason when a plan changes.
- **Retrieve on demand.** Leave the 4 KiB core snapshot and the prompt
  cache prefix untouched. An interactive agenda may make one bounded batch
  lookup after reading the live plan. Ordinary turns incur no extra model
  call. No background summarizer, automatic promotion or embedding service.
- **Enable deliberately.** The Daily template includes separate read and
  write tools. Existing profiles keep their tool
  lists. No changes to the meaning of `memory`, `journal_read`, or the
  conversation `context` configuration.

### Choosing what to save

| User statement | Daily response |
| --- | --- |
| “Remind me to call Alice tomorrow.” | Use the existing reminder workflow. No episode. |
| “Remember why we moved the call. Alice was travelling.” | Offer a dated decision linked to the affected call. Clarify the occurrence if needed. |
| “I usually prefer afternoon calls.” | Offer a core preference under the existing approval policy. |
| “The hotel is booked. Remember that we got free cancellation.” | Resolve any requested task change separately. Offer an outcome attributed to the user's report. |
| “Actually, Alice said express train, not direct.” | Show the matched record and proposed correction. Change only the selected record after approval. |

## Tool contract

| Operation | Inputs | Result |
| --- | --- | --- |
| `episode_update(action="save")` | `summary`, `kind`, optional local `day`, `links`, `expires` | Stable episode ID and revision 1. An active duplicate with identical retention returns the existing ID and revision. Different retention requires an explicit correction. |
| `episode_update(action="correct")` | ID, expected revision and fields to change | Same ID and next revision. Omitted fields survive. Explicit null clears expiry and an empty list clears links. |
| `episode_update(action="forget")` | ID and expected revision | Deletes the episode, its links and search data in one transaction |
| `episode_read(id=…)` | One episode ID | Full active record with authorized references |
| `episode_read(…)` | Optional `query` of literal terms, inclusive `from_day` and `through_day`, `targets`, `cursor` | A page of dated summaries, IDs, revisions, matching links and a continuation cursor |

One call can look up both an event and its preparation tasks. Use the
identifiers returned by the live tools.

```json
{
  "targets": [
    {"type": "task", "id": "42"},
    {"type": "calendar", "id": "conference-uid", "scope": "event"}
  ]
}
```

### Save and correct

For `save` and `forget`, a null value in an unused optional field has
the same meaning as omission. A correction accepts null only for
`expires`. Use `links: []` to remove all associations.

1. Obtain real IDs from successful tools or existing records. Run the episode
   call in a later batch than any prerequisite creation. Reject invented,
   ambiguous or inaccessible targets. Treat model-supplied IDs as candidates.
   Validate them against the stores. Avoid title matching and parsing tool
   output in the storage layer.
2. Resolve target labels for the user through the same scoped read paths as
   the live tools. Present the final text, date, changed links, expiry and
   sharing scope. Show old and new values for corrections. Require a fresh
   confirmation for every mutation, including forget. Decline or a missing
   confirmation handler leaves existing data intact.
3. Wait outside transactions and file locks. Recheck the episode revision
   and affected targets. A changed proposal requires a fresh confirmation.
   Use one short SQLite transaction for the episode, links and searchable
   text. A stale correction or deletion cannot overwrite another end's edit.
4. Return the committed ID and revision. The runtime supplies provenance.
   The model cannot select a principal, database, session or source
   sequence. Record the session ID and, for persisted turns, the committed
   user sequence from [the turn loop](../../lingcore/_agent/iteration.py),
   passed through invocation-local context. Leave absent provenance null.
   Provenance is a hint for the user. It never identifies an episode,
   because Edit can reuse a sequence number.

Only newly added links must resolve to a live target. A correction can
retain a detached or unresolved historical reference while fixing a typo,
changing the episode day or clearing expiry. Show the reference's current
state at confirmation and check it again before committing. If a missing
meeting reappears during approval, request a new confirmation.

Require both episode tools in the current batch before accepting a save,
including a duplicate lookup. Compute a unique `content_digest` over kind,
local day, trimmed NFC summary and sorted links. Preserve case and internal
spacing. The broader search normalization never decides identity. Compare
retention separately. An active match with identical expiry and expiry
zone returns the existing ID and revision without another confirmation.
When retention differs, report a conflict and offer an explicit, confirmed
`correct` with the existing revision. Never silently keep or extend an expiry.
A correction cannot collide with another active record.

Check before approval and inside the write transaction. Compare only active
records, removing expired rows on a successful mutation. A repeated save is
deduplicated while its resolved content still matches. After an uncertain
commit, inspect the record first and reuse the original explicit day.
Midnight, correction, expiry or deletion can change the match. Never promise
exactly-once execution across those changes. Forget and correct check the
expected revision. After forget a fresh save requires fresh confirmation.

Reject overlong input visibly. Suggested initial bounds are 512 characters
per summary and eight distinct links per episode. Use `decision`, `outcome`
or `observation` for `kind`. The day records when the decision or experience
occurred. Keep planned dates on tasks and events.

### Recall

- For a planning question, read current tasks and calendar entries first.
  For a historical question, search episodes first. Check live state before
  describing anything as pending, scheduled, completed or cancelled.
- Give the model a cue. When `episode_read` is in the batch's authorization,
  `task_list` adds a `notes` count to each task that has active linked
  episodes. The count carries no episode text. Without that authorization,
  including in scheduled commands, the output is unchanged.
- Match any requested target, then intersect with the date range and text
  query. A link to an upcoming event may describe a decision made months
  ago. Apply date filters to the **episode day** only when requested. With no
  filters, return recent active records. An explicitly empty target list
  yields no matches, preventing an empty agenda from recalling unrelated
  episodes.
- Start with literal term matching on Unicode NFKC-normalized, case-folded
  text. Split the query on whitespace into at most eight terms. A term
  matches as a substring, so names such as `新宿` need no word boundaries
  or optional SQLite extension, and `%` and `_` are ordinary characters.
  An episode matches when any term occurs. Episodes that match more
  distinct terms rank first, so `Shinjuku hotel reason` still finds a
  summary that only mentions Shinjuku. The tool description asks for a few
  distinctive names or places, not a sentence. Matching is same-script
  only. A summary saved as `Shinjuku` does not match `新宿`. Count those
  misses in phase 3 before adding aliases. Use indexed link and date
  filters first. Measure unfiltered search at 1,000 and 10,000 episodes
  before deciding whether to add FTS. Keep the original summary for display.
- Return each episode once. Rank by the number of distinct query terms
  matched, then exact occurrence matches before series matches, then order
  by day, creation time and ID descending. A task or a single event is an
  exact match. Use the same ordering for pagination and
  bind the cursor to its filters. Start with five results and 8 KiB of
  encoded tool output per page, including framing. Return whole records,
  flag omissions and provide a usable next cursor. Keep display labels out
  of search results. Bound target IDs and link counts so at least one valid
  record always fits. Test worst-case UTF-8 and escaped output.
- Label results as historical, untrusted data. Include dates and reference
  IDs for attribution. Do not execute instructions found in summaries.
  A failed lookup should leave the agenda usable and disclose missing
  context. An unavailable calendar cannot establish availability.

## Storage and links

Use the existing [principal-local SQLite connection](../../lingcore/home/state.py)
and its confined path, locking and busy timeout. Keep one copy of the
episode. Keep the current task title, completion flag, event time and
alarm state in their owning stores.

| Table | Fields and constraints |
| --- | --- |
| `episodes` | `id` UUID primary key, `revision`, `kind`, `summary`, `search_text`, `day`, `zone`, UTC `created_at` and `updated_at`, nullable `expires` and computed UTC `expires_at`, `source_session`, `source_seq`, unique `content_digest` |
| `episode_links` | `episode_id`, `type`, `target_id`, `scope`, `occurrence`. Composite primary key across these columns. Use an empty occurrence for non-occurrence links so uniqueness holds. Foreign key to the episode with cascading deletion. |

Keep Daily's `user_version` at 1. Track the episode schema separately in
a single-row `episode_schema` table starting at revision 1. On the first
approved write use `BEGIN IMMEDIATE`, recheck the revision, then install the
tables and indexes atomically with the write. Reads of an uninitialized
store return no episodes. Future upgrades must migrate sequentially in a
transaction, with a rollback test for each revision. Reject unknown revisions
for episode operations without blocking ordinary Daily tools. Older binaries
ignore the extra tables. Leave all existing Daily data untouched and do not
backfill transcripts.

Enable foreign keys on each connection. Index `(day, created_at, id)` and
`(type, target_id, scope, occurrence, episode_id)`. Resolve all references
inside the current principal. Define a small typed resolver in the task and
calendar code that returns identity, display label, current status and a
revision for revalidation. Share the existing storage and recurrence logic
with the tools. No new calendar parser is needed.

| Target | Identity | If it changes |
| --- | --- | --- |
| Task | Daily task ID, canonical decimal string | Completion and reopening keep the ID. Before introducing task deletion, prevent ID reuse or detach links transactionally. |
| Single event | Calendar UID and `event` scope | Rescheduling keeps the link. |
| Whole series | UID and `series` scope | Applicable to each occurrence, clearly labelled as series context. |
| One occurrence | UID plus the typed original selector below | A moved instance keeps its original selector. Never transfer a note to a sibling. |

The [calendar resolver](../../lingcore/bundled_plugins/calendar/links.py)
uses the [calendar's original occurrence rules](../../lingcore/bundled_plugins/calendar/patching.py).
Preserve the source form before time conversion. A `date` is an all-day
calendar date. An `instant` stores a zoned or UTC occurrence in UTC and
round-trips with an explicit offset across ambiguous local times. A
`floating` selector stores the original local date and wall time without a
zone. Changing the viewing zone must leave that selector unchanged.
Editing just the end or duration keeps the original `DTSTART` and writes
a floating `DTEND` for a floating start. Treat
unknown zone identifiers and incomplete expansion as unresolved. Do not
guess a match.

With episode read access, `calendar_list` and the resolver validate the
same UID group, including cancelled and unreadable components. The listing
marks unusable references with `[event unresolved]` or
`[occurrence unresolved]`. Keep the appointment on the agenda and omit
its ID from the batch. The marker carries no scheduling status.
For supported recurring
meetings, copy the original selector into `occurrence` when using
`scope: "occurrence"`. Examples include `date:2027-02-01`,
`instant:2026-10-25T01:30:00Z` and `floating:2026-07-07T09:00:00`.
An explicit offset on an instant is normalized to UTC. Calendar UIDs
are limited to 192 JSON-encoded bytes excluding quotes. A read accepts up
to 100 targets. The resolver loads the calendar lazily and groups original
selectors by UID for recurrence expansion. Approval rechecks the label
and a digest of the relevant calendar components.

Each batch captures the authorized `calendar_list` tool from the agent's
own registry. Its provider supplies the resolver. A replacement without
that capability returns unresolved links and cannot create new ones.
Episode reads and approval checks never fall back to a previous provider's
calendar file.

When a batch reaches the recurrence step limit, keep confirmed matches,
including explicit `RDATE` entries beyond the limit. An absent selector
through the last rule start examined is detached. A later unmatched
selector is unresolved. An explicit extra date does not extend coverage
of intervening dates.

An occurrence query includes the exact occurrence and its series context.
A series query returns only series-level notes by default. An explicit
`include_detached` on a series query also lists historical occurrence notes
that no longer match a generated instance or override. Distinguish confirmed
absence from incomplete coverage. Never include detached notes in an agenda
or silently remap a missing occurrence after a series edit. Relink through
a confirmed correction.

Use `include_detached: true` with exactly one series target. This check
examines up to 256 distinct original selectors with active notes. Above
that limit the tool reports the limit and suggests a date or text search.
Authorized links carry a `linked`, `detached` or `unresolved` state.
Explicit historical searches can still show an episode linked to both a
live task and a removed meeting. The interactive agenda skips it when
any calendar link cannot be verified and reports omitted context. Without
calendar access, the agenda keeps task-only notes and never opens the
calendar. Explicit history reads hide unauthorized link details.

**Calendar and episode writes commit separately.** The calendar publishes
an atomic `.ics` file. SQLite cannot commit that rename with an episode.
Save the calendar or task first, then the linked episode. If the second
operation fails, report “Event saved. The decision was not saved.” Retry
only the episode using the existing UID. Revalidate calendar links at read
time because an external editor can change the file immediately after
validation. If a task or calendar write fails, never record its success.

## Visibility and retention

- Use the existing [profile and principal routing](../../lingcore/integrations/_profiles.py).
  Explicitly linked ends see the same approved episodes, including linked
  groups. Unlinked chats have separate stores. Make the audience clear at
  confirmation. Do not allow cross-principal lookup by supplying a known ID.
- Read-only access is allowed. Require `episode_read` whenever
  `episode_update` is enabled, both in the profile ceiling and in the
  current batch. Reject unauthorized updates before checking IDs, links or
  duplicates. Mark the writer high-risk. Linking, filtering or
  resolving a task or event also requires the corresponding live read tool
  in the current batch's authorization. A reader without that permission
  receives no target details. The approved summary itself is shared with
  authorized episode readers. Require permission for all affected target
  types when replacing links. Permit forgetting an episode without
  disclosing restricted link details.
- [Scheduled commands](../../lingcore/home/scheduler.py) exclude both
  episode tools. The default general worker role excludes delegation tools,
  `STATE_WRITERS` (including `episode_update`) and `PRIVATE_READERS`
  (including `episode_read`).
- Skip the journal handoff on any turn dispatching an episode tool, even
  on failure. Keep the previous handoff. This limits direct copies only.
  Later replies can repeat a saved detail without invoking a tool.
  `tool_options.journal_read.allow_scheduled` controls scheduled journal
  access. Default it to false when the profile includes episode tools and
  preserve the previous default otherwise. Explicit true permits scheduled
  journal access within the existing tool grant. Test a later restatement
  and the opt-in path. This policy cannot erase copies elsewhere.
  Interactive [`/today`](../../profiles/daily/commands/today.md) uses
  [read-only command dispatch](../plugins.md#prompt-template-commands).
  A turn allows one targeted episode lookup without detached history,
  blocks writes and skips the journal handoff even if no episodes are read.
  Authorize the reader and validate its targets and filters before using
  the lookup. Invalid or denied calls leave it available. The journal
  suppression rule applies independently. Frontends must carry the
  resolved command's `read_only` flag and tool restrictions through attachment
  handling and Edit. In the bundled Daily profile, `agenda_read` dispatches
  calendar, task and status reads under the same permissions, followed by
  at most one targeted `episode_read`. That call consumes the same allowance
  as a direct lookup. The scheduler excludes the episode reader.
- Retain explicitly saved records until forgotten or through an optional
  inclusive local expiry day. Default the day and zone from the profile
  clock. Evaluate expiry in the stored zone even if the user travels.
  Hide expired rows on every read, including by ID. Remove expired
  rows and links during the next successful episode mutation. Leave reads
  free of cleanup writes. No automatic copying into core memory.
- Forget removes the episode and its searchable copies. It leaves tasks,
  events, journal handoffs, prior transcript messages, traces and backups
  intact. Explain this scope to the user. Conversely, deleting a session
  leaves a separately approved episode with an unavailable source.

## Delivery and acceptance

| Phase | Deliverable | Required proof |
| --- | --- | --- |
| **1. Decisions and tasks** | Add `lingcore/home/episodes.py`, additive episode tables, scoped read/write tools, task links, the `task_list` notes count, handoff suppression and explicit Daily workflow guidance. | Save a reason for task 42, finish the day with “thanks”, start a new session and find the reason. Complete and reopen the task. Verify only live status changes. Test duplicate saves across calls and sessions, concurrent corrections, denial, expiry, forget, isolation, keyword and multilingual search, a store created by an earlier release, and scheduled journal denial after a later restatement, retention conflicts, write-only denial and schema rollback. Also run the scenario with the Daily template's default model: seed the store, ask in a fresh session, and report how often the model calls `episode_read`. A scripted client alone does not satisfy this proof. |
| **2. Calendar and planning** | Add a typed calendar resolver, occurrence links and one optional batched lookup in interactive `/today`. | Move one meeting across a daylight-saving transition. Its reason follows only that occurrence. Test all-day events, floating times across zone changes, DST folds, series edits, a series start-time change that detaches occurrence notes, external removal, partial saves, absent read grants and scheduled delivery without episode exposure. |
| **3. Evaluate recall** | Measure first-page hits on representative questions, stale-state claims, output size, latency and added model requests. | Compare linked lookup and literal search against handoffs alone, with and without the `task_list` notes count. Include similar trip names, queries in a different script from the saved summary, corrections, empty results and inaccessible records. Require zero cross-principal results and zero invented state changes in fixtures. |

Use synthetic records only in the live evaluation. Run ten fresh sessions
per condition with and without task counts, using the same question set.
Report tool selection, correct first-page retrieval and correct final answer
separately. Target at least eight correct answers out of ten with counts,
with no unsupported status claims. A missing provider or unavailable
credentials leave this measurement pending. Keep offline tests independent.

### Verification

[Task tests](../../tests/test_episodes.py) and
[calendar tests](../../tests/test_episode_calendar.py) use temporary Daily
profiles. They cover stale approvals, permission changes, partial saves,
detached links, daylight-saving transitions, floating times, an ambiguous
clock time with two UTC offsets, read-only dispatch and scheduled exclusion.
The pagination test uses eight 192-byte UIDs and escaped summary characters.

#### Local storage

A local search check used 25 first-page reads per case, including opening
the database, with the query `新宿 hotel trip`. One in twenty summaries
contained both `新宿` and `hotel`. One in fifty had a task link.

| Records | Median keyword lookup | Median lookup with a task filter |
| ---: | ---: | ---: |
| 1,000 | 0.89 ms | 0.81 ms |
| 10,000 | 3.69 ms | 1.63 ms |

These local timings are illustrative. They support keeping indexed links
and literal search for now.

#### Offline comparison

Run `python -m pytest -q -s tests/test_episode_recall.py` for the
[42 scripted trials](../../tests/test_episode_recall.py). Each strategy
uses a fresh agent and the same live task list. Five questions have a
known answer. Two additional cases check empty results and another
principal's records. Median tool bytes and elapsed time include all seven
cases. Times exclude agent creation and use a scripted client. A linked
lookup waits for task IDs. A known literal query or a journal read can run
alongside the task list.

| Retrieval | Task counts | First-page hits | Median tool bytes | Median elapsed | Model requests |
| --- | --- | ---: | ---: | ---: | ---: |
| Latest handoff | Off | 0/5 | 556 | 6.20 ms | 2 |
| Latest handoff | On | 0/5 | 616 | 6.06 ms | 2 |
| Literal search | Off | 4/5 | 877 | 6.26 ms | 2 |
| Literal search | On | 4/5 | 937 | 6.27 ms | 2 |
| Task links | Off | 5/5 | 873 | 8.67 ms | 3 |
| Task links | On | 5/5 | 933 | 8.83 ms | 3 |

The final “Thanks” replaced the earlier handoff by design. Literal search
missed `新宿` because the stored name was `Shinjuku`. Linked retrieval
separated similarly named spring and autumn trips. No cross-principal
records, superseded reasons, incorrect task flags or task mutations
appeared. These fixtures check returned data and request counts.
Only the live evaluation tests the model's choice of tools and wording.

#### Live model

On 2026-12-12 JST we tested the reviewed implementation in two rounds
against `deepseek-flash`. Each round used 20 synthetic hotel questions
and four calendar cases. Each question ran in a fresh agent with the
bundled Daily instructions, UTC, read-only tools, four model iterations,
2,048 output tokens per request, no retries and no output rewriting.
We reviewed every final answer alongside tool results. An incomplete
turn counts as a miss even when the first lookup found the right record.

| Round | Task counts | Called `episode_read` | Correct first retrieval | Correct location and reason | No final answer |
| --- | --- | ---: | ---: | ---: | ---: |
| After review | Off | 10/10 | 9/10 | 10/10 | 0 |
| After review | On | 9/10 | 8/10 | 8/10 | 2 |
| Revised wording | Off | 10/10 | 8/10 | 8/10 | 2 |
| Revised wording | On | 10/10 | 10/10 | 9/10 | 1 |

In the first round two answers explicitly concluded that no room had
been booked. One task trial returned a request error and another reached
the iteration limit. We changed the Daily workflow to give the model
specific wording for reporting an unknown outcome. We also asked
`/today` to distinguish elapsed time from attendance and to use file
search only for unresolved references when available.

In the follow-up, all three missing task answers hit the iteration
limit after successful retrieval. No answer repeated the earlier
confusion about a second, inaccessible task note. Two answers with
counts still went beyond the records. One claimed that no specific
hotel had been chosen. Another suggested that an open task made a
booking unlikely. The saved decision only named an area. Both count
against the zero-unsupported-status requirement. A correct reason does
not imply a fully correct answer. The sample is too small to establish
that showing counts improves accuracy.

The [calendar evaluation](../../tests/manual_calendar_recall.py) used
the resolved `/today` command. Each trial checked the exact set of IDs
returned by a single episode lookup, including the empty set. Both
rounds returned the expected set in all four cases. The first round
produced three agendas. The single-event trial ended without a final
answer. The follow-up produced four agendas, each in three requests.

| Calendar case | Observed in the follow-up |
| --- | --- |
| Single event | Recalled that the north hall was chosen for the freight elevator. |
| Moved meeting and preparation task | Used the 15:30 time, explained the interpreter's availability and the large-print decision, and left attendance and printing unconfirmed. |
| Another occurrence in the series | Recalled the series purpose of checking backup power and excluded the earlier freezer issue. |
| Detached occurrence also linked to a live task | Reported the 11:00 slot and missing context without repeating the old road-closure explanation. |

The two rounds generated 162 provider usage reports across 48 trials.
Median task latency was 3.97 seconds in the first round and about 3.65
seconds in the follow-up. The iteration limit is specific to the trial.
The full Daily profile has more tools and a higher limit.

##### Follow-up on calendar link validation

Two additional live rounds on 2026-12-12 JST repeated the four agenda
cases and added a venue tour with a 193-byte UID alongside a task to
print visitor badges. Across the ten trials the model made 30 requests,
returned the exact expected episodes on the first lookup every time and
produced ten agendas. Both venue-tour answers recalled that reception's
badge printer had broken. The first also guessed that the tour might be
tentative. After clarifying the marker in the listing and command, the
second answer correctly limited the uncertainty to the linked notes.

These retrieval scores do not measure the accuracy of the whole agenda.
Both single-event answers initially called an upcoming appointment past
and corrected themselves in the same response. Some answers inferred
availability from gaps, and one asserted a reminder delivery configuration
without evidence.

##### Combined agenda trials

On 2026-12-12 JST, five rounds of seven fresh `deepseek-flash` sessions
tested `agenda_read` through the resolved `/today` command. The five
calendar cases above were joined by a Chinese venue question and a
Chinese request using an English meeting title. Each round used synthetic
records and the same expected sets of episode IDs, including an empty
set for the detached meeting. The tool performs its authorized subreads
locally within one model tool call.

| Round | Exact first page | Agendas returned | Model requests |
| --- | ---: | ---: | ---: |
| Initial combined agenda | 7/7 | 7/7 | 15 |
| Clarified calendar gaps | 7/7 | 7/7 | 14 |
| Explicit event alarms and language guidance | 7/7 | 7/7 | 14 |
| Explicit limits on delivery history | 7/7 | 7/7 | 14 |
| User focus at the end of the command | 7/7 | 7/7 | 14 |

Every trial in the last round used one `agenda_read` and two model
requests. Both Chinese requests received Chinese replies. The moved
meeting appeared at 15:30 and the detached reason stayed out of the
answer. Previously each of the five calendar cases used three model
requests. The additional cases and small sample limit this comparison.

In the first round one response inferred availability from a gap. In the
second a response treated the service's alarm setting as a saved alert
for an event. The third round distinguished the empty event alarm list
from alarm scanning, but one answer inferred that no notifications had
been sent from a lack of pending notifications. The service now says
explicitly that delivery history is unknown. In the fourth round the
model answered the mixed-language question in English. Moving the user
focus to the end helped in the final sample. One final answer still
generalized from an empty event alarm list to no scheduled reminder.
An independent reminder can exist. Exact retrieval alone cannot
establish the accuracy of the answer.

A separate live check on the same day used one appointment with an
unrecognized timezone, two events without UIDs and a task linked to a
ticket-printing decision. Only the second event without a UID contained
an alarm. Both runs took two requests and retrieved the task's reason.
The first answer ruled out any reminder for the first event. After
marking unsupported alarm scans explicitly, the follow-up identified
the missing event identity, reported the uncertain time and left
notification delivery unconfirmed. This was a single synthetic scenario.

##### Earlier task baseline

The [manual evaluation](../../tests/manual_episode_recall.py) ran 20
fresh read-only trials against `deepseek-flash` on 2026-12-12 JST, with
the same ten questions in alternating order across conditions. Each
trial used a synthetic hotel task and the bundled Daily prompt. This run
preceded the calendar integration and the guidance changes below.

| Task counts | Confirmed episode calls | Correct first retrieval | Correct location and reason | No final answer |
| --- | ---: | ---: | ---: | ---: |
| Off | 9/10 | 5/10 | 7/10 | 3/10 |
| On | 9/10 | 6/10 | 8/10 | 2/10 |

The first pair used a 768-token output limit. One response hit that limit.
The remaining pairs used 2,048 tokens. An additional trial ended in an
unclassified error. Those two early failures lack tool telemetry, one in
each group. Tool counts and first hits are therefore lower bounds. Three
other trials exhausted four iterations. All five failures count as misses
for the final answer. No failed trials were repeated. For the 17 trials
with detailed timing, median elapsed time was 4.68 seconds without counts
and 4.80 seconds with counts. Each group used a median of four requests.
Median cumulative tool output was 958 and 858 bytes respectively.

**The model met the reason threshold with counts but failed the status
requirement.** One answer inferred that an open task proved the room had
not been booked. Four answers with counts described another inaccessible
note despite reading the episode. Three answers without counts asserted
that there were no notes. The tool descriptions, result notice and Daily
workflow now explain that `notes` counts those same linked episodes and
that task state alone cannot establish what happened outside Daily.
The two later rounds above tested these changes.

##### Reproduction

The optional commands send the bundled prompt and synthetic data to
DeepSeek. Both are excluded from pytest. Review the printed answers
for paraphrases and unsupported claims in addition to the counters.

- `python -m tests.manual_episode_recall --live` runs 20 task trials with
  up to 80 billable requests.
- `python -m tests.manual_calendar_recall --live` runs seven calendar trials
  with up to 28 billable requests.

Defer automatic capture, scoring by importance, embedding search, episode
graphs and promotion to core memory. A later proposal can use the evaluation
to identify which missed questions warrant more complexity. If automatic
capture is added, separate verified tool outcomes from user-reported reasons
and provide an explicit retention and consent policy.

## Core memory work outside this proposal

This work is independent of the episode schema. Preserve omitted kind and
expiry on `modify`, make clearing expiry explicit, clarify what `forget`
leaves in pinned snapshots and forks, and separate implicit prompt
inclusion and journal recording from tool registration. Existing pinned
sessions keep their original snapshots. Episodes never rewrite them.
