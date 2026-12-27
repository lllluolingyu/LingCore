# Daily plugins

The [Daily profile](../profiles/daily/config.yaml) uses the bundled
[web search](#bundled-search-plugin), [clock](#bundled-clock-plugin)
and [calendar](#bundled-calendar-plugin) plugins. Other profiles can
enable them separately. For tasks, earlier conversations, memory and
scheduled commands, see [Daily home](daily-home.md).

## Bundled search plugin

The `search` plugin exposes `search_web` for everyday research, including local
services, travel planning, opening hours, and current information. It uses the
existing HTTP dependency and needs no additional SDK or browser. The provider
is selected by the profile. The model cannot switch providers or endpoints.

```yaml
plugins: [search]
tools: [search_web, fetch_url]
tool_options:
  search_web:
    provider: searxng              # searxng (default), exa, or deepseek
    # searxng_url: https://your-instance.example  # or SEARXNG_URL in .env
    # api_key_env: MY_SEARCH_KEY   # optional override for an API provider
    max_bytes: 1048576            # response cap; 1024–2097152 bytes
    timeout: 20                   # per-request network timeout; 1–60 seconds
```

Set `tool_options.search_web.confirm_queries: true` to require approval of
the query and provider host before a search. A host without an approval
callback will decline the search. See the [emotional support profile](psycho.md)
for an example.

`search_web(query, max_results=5)` accepts a nonblank query of up to 128 Unicode
characters and returns up to 10 deduplicated results with titles, direct HTTP(S)
URLs, snippets, and publication dates when supplied. Include relevant places,
dates, and search operators in the query. Results are untrusted source data;
use `fetch_url` to verify important details and cite their source URLs. A search
never fetches the returned URLs itself.

| Provider | Configuration | Request |
| --- | --- | --- |
| SearXNG | `SEARXNG_URL` or `searxng_url`; no API key | `GET <instance>/search?format=json&q=…` |
| Exa | `EXA_API_KEY` (or `api_key_env`) | `POST https://api.exa.ai/search`, with highlights |
| DeepSeek | `DEEPSEEK_API_KEY` (or `api_key_env`) | `POST https://api.deepseek.com/v1/tools/search`, with summaries and no full page content |

SearXNG requires an instance with `json` enabled in `search.formats`; many public
instances disable it and return HTTP 403. The plugin does not pick an arbitrary
public instance. Configure one you operate or trust. See the official
[SearXNG Search API](https://docs.searxng.org/dev/search_api.html),
[Exa Search API](https://exa.ai/docs/reference/search), and
[DeepSeek Search API](https://api-docs.deepseek.com/guides/search/) contracts.

Daily defaults to SearXNG. Set `SEARXNG_URL` or choose a different
provider with `LINGCORE_SEARCH_PROVIDER` in the
[profile environment](../profiles/daily/.env.example). Use `deepseek`
with `DEEPSEEK_API_KEY` or `exa` with `EXA_API_KEY`. Only the selected
provider’s settings are needed. Missing settings produce a search error.
The plugin never switches providers automatically.

Search shares the [web access policy](workspace-tools.md#web-access),
including IP pinning and approval of private addresses. A local SearXNG
server normally needs approval per query. For a trusted instance you can
exempt its exact address.

```yaml
tool_options:
  search_web:
    provider: searxng
    searxng_url: http://192.168.1.20:8080
  fetch_url:
    allowed_networks: [192.168.1.20/32]
```

Use the instance's exact address (`/32` for IPv4, `/128` for IPv6). This
exemption also applies to `fetch_url` and the browser at that address. For a
loopback instance, use an IP literal such as `http://127.0.0.1:8080` with
`127.0.0.1/32`; `localhost` remains a named-local-host approval.

Redirects are refused so credentials and POST bodies stay at their
intended endpoint. Network errors, invalid JSON, and oversized responses fail
explicitly; they are not reported as empty search results.

## Bundled clock plugin

The `clock` plugin appends the current date and time to each user message.

```text
[clock] Now: Monday 2026-10-19 22:32 Asia/Shanghai (UTC+08:00)
```

```yaml
plugins: [clock]                 # a hooks-only plugin: needs this entry
tool_options:
  clock:
    silent: true                        # Daily's default. Set false to show the notice.
    timezone: ${LINGCORE_TIMEZONE:-}   # IANA name; blank uses the host's zone
```

- The hook adds the line to `user_message`, keeping the cached system
  prefix stable. It is stored with the message
  (`input_text` keeps only what the user typed), which also lets the model see
  when each earlier message was sent.
- Without a configured zone the host's is detected from `TZ`, the
  `/etc/localtime` link or `/etc/timezone`. A host whose zone has no IANA name
  falls back to its current UTC offset, shown without a name and unable to
  follow daylight-saving changes. On Windows, install the `tzdata` package to
  use IANA names.
- Options are validated when the Agent is built: an unknown zone or option key
  fails at launch. `on_hook_error: ignore` keeps a clock failure from blocking
  a message.

## Bundled calendar plugin

The calendar tools share a local iCalendar file (`.ics`, RFC 5545) across
sessions for the same profile or principal. You can import it into another
calendar app. The plugin works offline and needs no hooks. Authorizing its
tools engages it.

```yaml
tools: [calendar_add, calendar_update, calendar_list, calendar_remove]
tool_options:
  calendar:
    path: calendar.ics           # relative to the profile directory, like memory.md
    # allow_absolute_path: true  # required for an absolute path
    # timezone: Europe/Berlin    # default: tool_options.clock.timezone, then the host's
    default_duration_minutes: 60
    list_days: 90                # calendar_list's default window
```

| Tool | Arguments | Result |
| --- | --- | --- |
| `calendar_add` | `events` (1-20) | each event as saved with its id, saved events it overlaps, the timezone |
| `calendar_update` | `id`, `changes`, optional `scope`, `occurrence` | the updated event or occurrence with the same id, plus overlaps and incomplete-coverage warnings |
| `calendar_list` | optional `start`, `end` (dates, inclusive), `query`, or `agenda_day` alone | sorted events or a structured view for one local day |
| `calendar_remove` | `ids` (1-20), `scope`, `occurrence` | removed events, a confirmed series or one cancelled occurrence |

Each event has a `title` and a `start`: `YYYY-MM-DD` for an all-day event, or
a local `YYYY-MM-DDTHH:MM` in the calendar's timezone (an explicit offset is
converted). It may also have
- `end` (for an all-day event, the last day, inclusive) or `duration_minutes`,
- `location` and `description`,
- up to three `reminders` (minutes before the start),
- `repeat`: `frequency` (daily, weekly, monthly or yearly), `interval`, and
  `count` or `until`.

A time skipped by a daylight-saving change, an end before the start, and a mix
of all-day and timed values are refused instead of being guessed.

`calendar_update` takes only the fields to change. For example, moving a
45-minute appointment keeps its duration, notes, location and alarms:

```json
{"id": "3f9a1c2b7d4e@lingcore", "changes": {"start": "2026-10-22T10:00"}}
```

An explicit `end` or `duration_minutes` replaces the length. `location`,
`description` and `repeat` may be set to `null` to clear them, and
`reminders: []` clears alarms; omitted fields retain their saved values.
Imported properties and nested components are kept unless explicitly replaced.
Updates retain `UID`, increment `SEQUENCE` and record `LAST-MODIFIED`.
Changing only the length preserves the original `DTSTART`. A floating
meeting keeps its wall time and occurrence links across timezone changes.

For a repeating event, `scope` is required: `series` updates the whole series;
`occurrence` also needs that instance's **original** start. An individual move
uses a `RECURRENCE-ID` override; listings show its original start so later edits
can select the same instance without creating duplicates:

```json
{"id": "3f9a1c2b7d4e@lingcore", "scope": "occurrence", "occurrence": "2026-10-27T09:00", "changes": {"start": "2026-10-28T11:00"}}
```

Simple series support individual occurrence updates, retaining the series'
all-day or timed form. For unsupported rules,
range overrides, or whole-series timing/recurrence changes when exceptions
already exist, the tool refuses the change and keeps the file intact; use an
individual update where supported or edit the calendar in another app. Metadata
updates such as title and location can still apply to the whole series.

For `calendar_remove`, use `ids` alone for ordinary events. A repeating
event requires `scope: "series"` to remove all instances and exceptions,
or `scope: "occurrence"` with one ID and the original start to cancel a
single meeting. Both require confirmation. When authorized, the preview
includes linked episode summaries and also requests confirmation for
ordinary events with linked episodes. The tool checks for calendar changes
during approval. A cancelled occurrence remains in the file as an override
without alarms. Historical episodes remain searchable.

```json
{"ids": ["3f9a1c2b7d4e@lingcore"], "scope": "occurrence", "occurrence": "2026-10-27T09:00"}
```

### Agenda and calendar storage

Use `calendar_list(agenda_day="2026-10-27")` for a structured view in the
clock timezone. The view retains all-day dates and uses exclusive ends.
It includes timing, conflicts between timed events, saved alarm offsets,
and coverage information for up to 60 events. When coverage is incomplete
and the total is unknown, `omitted` is null. For an ordinary event with an
unknown timezone, `assumed_timezone` identifies the fallback, `timing` is
`unknown` and `conflict` is null. Home skips alarms without a unique
event ID and recurrence identity. Regular list windows still use the
calendar timezone.

- **One file, profile-scoped.** The path resolves against the profile
  directory and is confined like the memory file: a relative path may not
  escape it, an absolute path needs `allow_absolute_path: true`, and a path
  inside the installed package is refused. A symlinked calendar file is
  refused. The Telegram channel gives each allowed user their own
  `calendar.ics` beside their memory file.
- **Safe changes.** Each add, update or remove rereads the whole file under a
  persistent advisory lock (`calendar.ics.lock` beside it) and publishes it
  with an atomic replace, so parallel tool calls and concurrent sessions (a CLI
  and a browser tab on one profile) never lose each other's events. A file that
  is not a single UTF-8 `VCALENDAR` is left unchanged and the tool says so; the
  file is capped at 2 MiB.
- **Hand edits survive.** Components the plugin did not write (a `VTODO`, an
  event added in another app and saved back) and extra calendar properties
  such as `X-WR-CALNAME` are kept as they are.
- **Daylight saving.** Timed events normally carry their IANA `TZID`; an
  explicitly chosen second occurrence of a repeated clock time is saved in
  UTC to preserve its instant. For a recurring event, `EXDATE`/`RDATE` replace
  that first occurrence while the rule keeps its local time. Comparisons and
  timed event lengths use elapsed time, while imported `DURATION` values keep
  their nominal calendar days or weeks. Displayed ambiguous times include
  their UTC offsets. The file's
  `VTIMEZONE` for that zone is regenerated on every change to list the zone's
  offset changes over all of its events (each series at most ten years ahead),
  so a weekly 09:00 meeting stays at 09:00 after the clocks change, even in
  clients that do not know the zone name. `UNTIL` is written in UTC as the RFC
  requires. Without an IANA zone, times are saved as UTC instants and the
  result says so.
- **Listing.** `calendar_list` defaults to `list_days` from today; with a
  `query` (matched case-insensitively against titles, places and notes) and no
  `end` it searches ten years ahead. Repeats using only `FREQ`, `INTERVAL`,
  `COUNT` and `UNTIL` are expanded. Weekly and monthly rules also support
  `BYDAY`, including monthly ordinals like `-1FR`. A new series start must
  match the saved weekday rule. The calendar includes date or date-time
  `RDATE` additions and `EXDATE` exclusions. Invalid dates and nonexistent local times are skipped
  without consuming `COUNT`, as RFC 5545 requires. Individual overrides replace
  their original occurrences without hiding the rest of a simple series.
  Other rules, period-valued `RDATE`s and series with range overrides are listed
  separately, even when their original start is outside the requested range. The result warns
  that coverage is incomplete and unlisted times cannot be assumed free;
  `calendar_add` and `calendar_update` give the same warning when checking for
  overlaps. Cancelled events are omitted. At most 100 entries are shown. Titles and places are
  untrusted file content, and the result says so.
- **Ids.** Events the plugin adds get a short `UID` such as
  `3f9a1c2b7d4e@lingcore`; listings show every event's `UID` as its id, which is
  what `calendar_remove` takes. When `episode_read` is available,
  `calendar_list` also prints an original occurrence selector for supported
  series. Copy the whole `date:`, `floating:` or `instant:` value into
  [episode links](daily-home.md#saved-episodes). Both `calendar_update`
  and `calendar_remove` accept the selector or the original ISO date or
  date-time for an occurrence.
  Skip entries marked `[event unresolved]` or `[occurrence unresolved]`
  when supplying episode targets. Those markers concern only the link.

### Integrating another calendar

A replacement `calendar_list` can opt into episode links with
`@tool(calendar_resolver=Factory)`. The factory takes the current
`ToolContext` and returns a fresh [CalendarLinkResolver](../lingcore/bundled_plugins/calendar/links.py)
for each read and each side of approval. Its `prepare(links)` can batch
lookups. Its `resolve(link)` returns a `Resolution` with the state, display
label and revision used to detect changes during approval. Without that
factory, historical references remain unresolved and the episode tools
never consult the bundled calendar file. Task links use the same resolver.

To support home alarm delivery, register `calendar_alarms=reader` on the
same `calendar_list` tool. The synchronous reader takes `(ctx, since, now,
*, pending)` and returns a mapping from stable `alarm:` keys to pairs of
Unix fire time and message. Include alarms due in `(since, now]` and
revalidate pending keys, which map to their original fire times. Omit
cancelled keys. Raise on a failed scan so pending alarms wait for retry.
Home skips alarm discovery if this capability or startup access is absent.

Daily uses the clock and calendar together. Its `/event` command turns a
plain-language description into a `calendar_add` call, whose result reports any
overlap, and `/plan` checks `calendar_list` before planning. `/today` uses
`agenda_read` to combine the local day's appointments with authorized
task, reminder and episode reads. It distinguishes elapsed from
upcoming appointments, flags conflicts or incomplete coverage, and keeps any
suggested priorities separate from scheduled events. Producing an agenda does
not create events or enable background reminder delivery. Home can also
refresh [read-only subscriptions](daily-home.md#link-ends-and-choose-delivery).
These appear in listings and conflicts without generating alarms.

[Documentation index](README.md)
