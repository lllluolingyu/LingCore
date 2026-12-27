# Frontend development

The [frontend profile](../profiles/frontend/config.yaml) combines a
[Chromium browser](#bundled-browser-plugin) with [background processes](#bundled-process-plugin).
Its workflow includes type checks, lint, tests, a production build and
visual checks at different viewport sizes.

## Run the profile

Frontend shares [Coding's ChatGPT model](model-selection.md#choose-a-starting-model).
If you already signed in under the same account, reuse that login.
For DeepSeek, skip login, set `LINGCORE_FRONTEND_BACKEND=deepseek`
and supply `DEEPSEEK_API_KEY` in the shell or
[`profiles/frontend/.env`](../profiles/frontend/.env.example).
The Coding profile's `.env` applies only to Coding.

```sh
uv sync --locked --extra browser
uv run playwright install chromium
uv run lingcore siwc login  # first ChatGPT setup only
uv run lingcore doctor -p profiles/frontend
uv run lingcore -p profiles/frontend -w /path/to/web-app
```

Check `/status` for the model, then use `/effort` or `/model` between
turns. Both bundled definitions declare image input. For a
[custom model](providers.md#chat-completions), confirm it can read screenshots
or configure a [vision fallback](workspace-tools.md#attachments). A text
snapshot can verify a button's label but cannot show clipped text.

Try “Start the development server, check the home page at mobile and
desktop widths, and report any layout issues.” In Edit mode the profile
asks before starting the server. A declared `port` connects the server
to the agent’s browser through the [port bridge](#port-bridge). If you
already run a server on the host, give the agent its URL. The first
navigation to `localhost` normally asks for approval.

Install dependencies before starting the agent. The profile’s
[Bubblewrap sandbox](sandboxing.md#bubblewrap-linux) disables networking.
Setting `network: true` gives commands unfiltered access to the host
network and disables the port bridge. Tools under `/usr` are visible.
For nvm, fnm or Bun, add `read_only_mounts` and set `path` as shown in
the profile comments.

## Bundled browser plugin

`browser` drives a headless Chromium through Playwright, for pages that need
JavaScript, interaction or a visual check (`fetch_url` remains the cheap path
for plain documents). Install the `lingcore[browser]` extra and run
`playwright install chromium` once. Doctor reports a missing Playwright package;
a missing Chromium build surfaces as the first tool call's error.

```yaml
plugins: [browser]
tools: [browser_navigate, browser_snapshot, browser_flow, browser_click, browser_type,
        browser_select, browser_press, browser_scroll, browser_back, browser_screenshot,
        browser_resize, browser_close]
tool_options:
  browser:
    timeout: 15                 # seconds per browser action (1-120)
    settle_quiet_ms: 500         # DOM quiet before observing; 0 disables settling
    settle_timeout_ms: 3000      # total settling budget, including navigation/popups
    headless: true
  fetch_url:                    # the network policy for fetch_url *and* the browser
    allowed_networks: [198.18.0.0/15, "2001:2::/48"]  # e.g. a fake-IP proxy
```

The tools need the `plugins:` entry: the per-Agent hook instance owns the
browser, launches it on the first tool call and closes it in `Agent.aclose`.
Each Agent gets its own browser
with an ephemeral context, so no cookies or logins persist and none are shared.
Pages are returned as Playwright AI-mode accessibility snapshots whose
`[ref=eN]` handles address elements for `browser_click`, `browser_type` and
`browser_select`; each action returns a fresh snapshot, large ones offloaded
like `fetch_url` output (`offload_over_chars`, default 20,000). Screenshots
attach an image. Tool calls on one browser are serialized. `browser_snapshot`
accepts an optional `ref` (only that element's subtree, e.g. one list or form)
and `depth` (only that many levels below the root), which keeps long pages
cheap to read; refs in a partial snapshot stay valid for the action tools.

Actions, snapshots and screenshots wait for DOM quiet before observing. The
quiet period is configurable from 0–5,000 ms and must not exceed the total
settling budget (1–10,000 ms). Navigation and popup changes share that budget;
the returned snapshot and any accompanying screenshot use the same selected
page. Timeouts, repeated tab changes, and page errors have distinct notes.
Quiet is a heuristic, not a guarantee that an application finished all of its
background work. A successful quiet check adds at least the quiet period (500 ms by
default), including navigate, back and resize. Continuous DOM changes, including
attribute animations, can consume the full budget (3 s by default) on each call.
Lower these settings for latency-sensitive workflows, or set `settle_quiet_ms: 0`
to disable settling.

`browser_type` uses DOM focus without clicking, so covering labels and click
handlers do not block or alter filling. It accepts an iframe/frame ref when
its body is editable. `browser_scroll` scrolls the page by a viewport or
to its top/bottom, independent of keyboard focus; its result reports the actual
offset change and includes a fresh snapshot and viewport screenshot. An inner
scrollable panel is separate: an unchanged page offset is reported explicitly.
Snapshots include offscreen content; screenshots show only the viewport unless
`full_page: true` is requested.

`browser_resize` changes the active tab's viewport during a session (within the
same 320-3840 x 240-2160 bounds as `viewport_width`/`viewport_height`, which set
the startup size), so one session can check mobile and desktop breakpoints. It
changes only the size, not touch or user-agent emulation, and new tabs open at
the configured size. An attached browser refuses it, since its tabs belong to
the owner.

`browser_flow` takes up to 50 ordered steps. Each step can navigate, interact with
a control, or assert page state. Supply a target by exact role/name, label, or
text. A successful call returns one final snapshot with an ID. Pass that ID as
`since_snapshot` on the next flow for a diff when it is shorter. A failed call
reports the completed steps so the model can inspect the page before retrying.

Browser actions can submit forms on the public web. The frontend profile
activates the `browser` skill at startup. To require [activation on
demand](skills.md#tool-permissions), keep `browser` in `plugins`, remove it
from `skills` and put the interaction tools, including `browser_flow`, in
`skill_gated_tools`. Keep `activate_skill` available. To require approval for
activation, include the gated tools in `tool_options.activate_skill.high_risk_tools`.
This list replaces the defaults, so retain `run_shell`, `write_file`,
`apply_patch`, `patch_file` and `edit_file`.

### Browser network policy

The browser shares the [web access policy](workspace-tools.md#web-access).
`allow_private_hosts`, `confirm_private_hosts` and `allowed_networks`
under `tool_options.fetch_url` govern both tools, even in a profile that does
not authorize `fetch_url` itself. Putting them under `tool_options.browser` is
an error naming the shared location. Every request URL is validated
like `fetch_url`'s (scheme, embedded credentials, port) before any approval
applies. Chromium connects only through a per-session loopback SOCKS5 proxy,
which resolves each host itself, refuses a local host or any non-public
answer, and pins the connection to the vetted address. Because every
connection passes the proxy, the check covers subresources, WebSockets and
each redirect hop, which Playwright's routing never reports. Only
explicit navigation via `browser_navigate` or `browser_flow` can ask the user
about such a host, and approval covers that hostname for the rest of the browser session (`browser_close` forgets it).
Blocked requests are listed in the next result. Non-http(s) schemes, downloads
and service workers are refused, and JavaScript dialogs are dismissed and
reported.

Because every connection must pass that proxy, the browser does not use an
upstream proxy: it ignores `HTTP_PROXY`/`HTTPS_PROXY`/`ALL_PROXY` and the
system or PAC proxy settings, whereas `fetch_url` honours the standard proxy
environment variables. Where outbound traffic is only allowed through an HTTP
proxy, the browser therefore cannot reach the web even though `fetch_url` can.
A TUN-mode proxy (Clash/mihomo, Surge) still works, because it captures
connections at the network layer; add its fake-IP ranges to
`tool_options.fetch_url.allowed_networks` as for `fetch_url`.
Chromium's own sandbox is off by default as in Playwright
(`chromium_sandbox: true` enables it where the host supports it), and
`executable_path` selects another Chromium build.

### Attaching to a running browser

`tool_options.browser.cdp_url` makes the session attach to a Chromium that is
already running with a DevTools port (`--remote-debugging-port`) instead of
launching one — for example a browser a test harness prepared and logged in,
or your own Chrome:

```yaml
tool_options:
  browser:
    cdp_url: http://127.0.0.1:9222   # loopback http(s)/ws(s) endpoint only
```

The session adopts the browser's default context and its open tabs (the newest
is active), preserving its cookies, logins, init scripts, media preferences and
download settings. Closing the session (`browser_close`, `Agent.aclose`) only
disconnects: the browser, its context
and its tabs stay open. Tabs created by the session and popups opened by its
tool actions are closed; independently opened owner tabs stay open. The
endpoint must be on loopback and free of credentials, and errors never echo
it, since a `ws://` endpoint's path grants full control of the browser.
`headless`, `executable_path`, `chromium_sandbox` and the viewport size
configure a browser LingCore launches, so combining them with `cdp_url` is an
error.

The network policy still applies, but with weaker guarantees, because the
vetting proxy can only be set when Chromium is launched. An attached session
enforces HTTP requests in Playwright routing and guards new page WebSocket
connections in both loaded and future documents, including frames. Each URL is
validated and its host resolved and refused when non-public (approvals work as
above). Disconnecting restores the original WebSocket constructor, and sockets
remain usable without reloading. It cannot pin the vetted address, so DNS can
change between the check and the
connection; it does not see redirect hops; and it cannot block service workers
or downloads in a context it did not create. Existing connections, cached
WebSocket constructors and worker-created sockets are outside these guards.
Attach only to a browser you trust, and set `allow_private_hosts` or
`allowed_networks` under
`tool_options.fetch_url` when the target app runs locally.

## Bundled process plugin

Use `process` for long-lived commands such as `npm run dev` and
`tsc --watch`. The plugin keeps them running between turns in a configured
sandbox. Ordinary `run_shell` commands finish and clean up their process
trees before returning.

```yaml
plugins: [process]
skills: [process]               # always-on guidance for the tools
tools: [process_start, process_monitor, process_logs, process_stop, process_list]
tool_options:
  run_shell:
    sandbox: {backend: bubblewrap}   # required: Bubblewrap or OCI
  process:
    max_processes: 3
    max_lifetime: 3600          # seconds before a process is stopped
    allow_patterns: []          # auto-approved starts; separate from run_shell's
```

### Tools

| Tool | Arguments | Result |
| --- | --- | --- |
| `process_start` | `command`, optional `name`, `port`, `ready_pattern` (regex), `ready_timeout` (s) | id, runner, state (`ready`/`running`/`exited`), the browser URL for `port`, the first log lines |
| `process_monitor` | `command`, optional `name`, `timeout` (s) | watch id; output lines and one end notice delivered to the Agent |
| `process_logs` | `id`, optional `since` (line cursor), `tail`, `grep` | log lines plus the next cursor; large output is offloaded like `run_shell`'s |
| `process_stop` | `id` | exit status and the last log lines; removes the entry |
| `process_list` | none | id, name, command, state, uptime, time left, exit code, port |

- `process_start` and `process_monitor` are `@tool(high_risk=True)`. With
  confirmation enabled, Edit prompts unless the process tool’s own
  `allow_patterns` match. The [matching rules](sandboxing.md#command-approval-and-timeouts)
  are the same as for `run_shell`. In the [CLI](coding-cli.md#choose-permissions),
  Ask hides process tools, Auto reviews pending starts and Full_access
  skips routine prompts while keeping the process sandbox.
- `ready_pattern` makes the call wait until a log line matches (for example
  `Local:\s+http`) or `ready_timeout` passes, so the model does not poll.
  Without it the call still waits briefly to catch an immediate failure. A
  process that exits early is a normal result with its exit code and output.
- Ids carry a random suffix (`p-3f9a1c`) and are never reused, so an id from a
  resumed or forked transcript cannot reach a new process; an unknown id is an
  error explaining that processes do not survive an Agent restart.
- An exited process stays listed with its log until `process_stop` removes it.
  At most `max_exited` are kept; the oldest are dropped with a note.

Options live under `tool_options.process` and are validated when a tool runs,
like the browser's, so a typo is reported in the first tool result:

| Option | Default | Meaning |
| --- | --- | --- |
| `max_processes` | 3 | concurrently running processes (1-16) |
| `max_exited` | 5 | exited entries kept for a final read |
| `max_log_bytes` | 1 MiB | ring buffer per process |
| `max_line_chars` | 2000 | longest stored line |
| `ready_timeout` | 60 s | default wait, clamped to `max_ready_timeout` (300 s) |
| `max_lifetime` | 3600 s | a process is stopped when it reaches this age |
| `require_confirmation` | `true` | ask before every start not matched by `allow_patterns` |
| `allow_patterns` | `[]` | auto-approved `process_start`/`process_monitor` commands |
| `offload_over_chars` | 8000 | larger `process_logs` output is staged to a workspace file |
| `sandbox` | `run_shell`'s | a separate sandbox configuration for processes |

`max_lifetime` is on by default because Bubblewrap has no CPU, memory or PID
budget: `run_shell`'s timeout was the only bound on a command, and a
background process would otherwise have none.

### Monitor command output

`process_monitor` adds event-driven watches to the process registry. It
starts a sandboxed command, returns immediately, and forwards each normalized
output line to the Agent. A monitor turn starts when the current turn finishes,
or wakes an idle session. No model request is needed while the watch is quiet.
The `frontend` profile enables it; custom profiles need `plugins: [process]`
and `process_monitor`, `process_logs`, `process_list`, and `process_stop` in
their `tools:` ceiling (and in their active skill, if tools are skill-gated).

```json
{"command": "python -u watch_build.py", "name": "build-watch", "timeout": 300}
```

Write the script to print only meaningful changes and flush each line. The
process runner combines stdout and stderr, so redirect noisy diagnostics if
needed. This supports log tails, file changes and scripts polling external
status using the configured sandbox's network permissions. The tool has no
separate WebSocket transport; a script can consume a feed using its installed
libraries. Commands use the same approval, sandbox and process-count limits
as `process_start`.

Watches default to 300 seconds, accept at most 1800 seconds, and are also
capped by `process.max_lifetime`. Normal exit or deadline produces one end
notice. `process_stop` of a running watch, rollback of the starting turn,
Agent replacement, and shutdown cancel the watch and discard its queued events;
stopping a watch that already exited keeps its last lines and end notice
queued. Rollback also discards pending events from watches whose exited records
were already removed or pruned. Web tab closure keeps it running. After the user
stops a turn, the CLI pauses monitor wakeups until the user's next message:
events keep queuing (within the bounds below) but cannot start a turn before
the user can type. Delivery is supported by LingChat, AgentGUI's LingCore
backend, and the interactive CLI; the CLI preserves an unsent draft when an
event arrives. Unsupported frontends (including piped CLI input) refuse the
monitor before approval or launch. Telegram retains its background-process
restriction.

The session inbox holds at most 64 pending events, caps each event at 2000
characters, and delivers up to 16 lines together. Overflow drops oldest lines
and reports the count; full output remains subject to the existing bounded
`process_logs` retention. Web delivery batches short bursts. Monitor turns are
marked `monitor` in stored history, display separately from user messages, and
treat output as untrusted data with no new authorization. Existing confirmations
still apply to any follow-up tool calls. Watches and pending events live only
for the current server/Agent lifetime.

### Logs and environment

Combined stdout and stderr are drained continuously (a chatty server never
blocks on a full pipe) into a byte-bounded ring buffer with a monotonic line
counter; a read from before the retained range says how many lines were
dropped. Lines are normalized before they are stored or matched: ANSI escape
sequences are stripped, a carriage return starts a new line (progress bars
redraw one line many times), and a line longer than `max_line_chars` is cut
with a marker, so `ready_pattern` and `grep` see what a person would read.
Processes start with `NO_COLOR=1` and `FORCE_COLOR=0` to reduce escapes at the
source, and `PYTHONUNBUFFERED=1` so a Python server's ready line is not held
in a pipe buffer. Like every runner, they get `/dev/null` as stdin; an
inherited stdin is the CLI's terminal, which a dev server's keyboard shortcuts
would otherwise switch to raw mode.

### Lifecycle

A configured Bubblewrap or OCI sandbox is required; the legacy host runner is
refused because a host process group can outlive a crashed LingCore. Bubblewrap
runs the command in its own PID namespace with `--die-with-parent`, so a crash
kills the whole tree, including processes that detach themselves; OCI's
watchdog removes the container.

| Event | Behavior |
| --- | --- |
| `process_stop` | kill and reap the tree, return the last log lines, remove the entry |
| Process exits by itself | state becomes `exited`; the log stays until `process_stop` |
| `max_lifetime` reached | killed like `process_stop`; the entry stays as `exited` with a note |
| Stop of the turn that started it | killed, because the `process_start` result is voided from the conversation and the model would lose track of a live process |
| Stop of a later turn | untouched: earlier starts are committed history |
| `Agent.aclose` | every process is killed in reverse start order by an owned task that resumes after cancellation |
| LingCore crash | Bubblewrap's `--die-with-parent` or the OCI watchdog |

The turn-scoped kill uses the synchronous `turn_rolled_back` hook: the plugin
kills exactly the processes it started at or after the event's `started_at`.
Only one turn runs per Agent and processes start only inside its tool calls,
so that set is the voided turn's starts, whichever plugin hooks did or did not
run before the rollback. The doomed processes leave the registry at once and
the next `process_*` call waits for their reaping, so a killed process never
appears as running. A `process_stop` in a turn that is then stopped has the
mirror problem (the process is gone, the conversation forgets the stop);
re-launching is not safe, so `process_list` simply shows the truth.

Every Agent replacement closes the old Agent and so stops all its processes:
CLI `/new`, `/resume` and exit, LingChat **Edit** (which rebuilds the Agent,
so it also stops processes from turns the edit keeps), and Telegram runtime
eviction. LingChat and AgentGUI retain their Agents across tab closes and
session switches; commands keep running until stopped, their lifetime limit,
session deletion, or backend shutdown. Handing a live registry to a
rebuilt Agent would need a cross-Agent ownership model. Processes are not
persisted: logs reach `sessions.db` only through tool results the model read,
and a resumed session's old ids fail with an explanation.

### Port bridge

With `port`, the sandbox's network must be off (`network: false`): either
Bubblewrap, or a Linux OCI container (Docker or Podman) on a Linux host. That
private network namespace guarantees `127.0.0.1:<port>` inside it is the
sandbox's own server and nothing else. `port` is refused under `network: true`,
where the bridge could expose whatever host service holds that loopback port and
bypass the browser's private-host approval. It is also refused for Windows
containers and on non-Linux hosts, where the runtime runs containers in a VM
that cannot receive a host socket. Without `port` the process uses the
sandbox's configured network; under `network: true` its server may be on host
loopback, and `browser_navigate` asks before opening it, as for any local host.

LingCore never connects to a path the sandbox controls:

1. The command runs under `relay.py`, a stdlib-only script shipped with the
   plugin and mounted read-only. The relay is the command's parent and exits
   with its status, so killing the sandbox kills both. It never lets the
   command inherit its control connection. Its interpreter is
   - Bubblewrap: the sandbox's `/usr/bin/python3`, which is the host's,
     through the read-only `/usr` mount;
   - OCI: `python3` from the image's `PATH`. Use an image that has one
     (`node:22` does, `node:22-slim` does not); without it the process exits
     with code 127 and the result says why.

   Either way it needs Python 3.9 or later.
2. The relay gets a control connection back to LingCore:
   - Bubblewrap: LingCore creates a Unix socketpair and passes one end into
     the sandbox as an inherited descriptor.
   - OCI: a container cannot inherit a descriptor. LingCore listens on a Unix
     socket in a fresh `0700` host directory and bind-mounts **only that
     socket file**, read-only, at `/run/lingcore/bridge.sock`. The relay
     connects to it *before* it starts the command (and exits without running
     the command if it cannot). LingCore accepts that first connection, then
     closes the listener and removes the directory, so the command can never
     connect in the relay's place.
3. For each browser connection the plugin sends the relay one end of a fresh
   socketpair over the control connection (`SCM_RIGHTS`). The relay connects it
   to `127.0.0.1:<port>`, then `::1` (Node binds `localhost` to either),
   answers one status byte before any data so a server that is still starting
   gives a clean "connection refused", and copies bytes both ways.

The obvious alternative is LingCore *connecting* to a socket the relay creates
in a mounted directory. That directory would be writable from inside the
sandbox, which could replace the socket with a symlink to a host socket
(Docker's, an ssh-agent's) that the host's `connect` would follow. In the OCI
design the host only listens and accepts, and the container sees one socket
file, not a directory it could write to. A compromised server can kill or
replace the relay, which runs as the same user in the same sandbox, but gains
nothing: the relay only ever carries the server's own traffic to the browser.

The OCI bridge was verified with Docker 29.9.1 (`python:3.13-slim`, run as the
host user). Podman uses the same code path but has not been run end to end.

The browser plugin of the same Agent routes the origin the server prints,
`http://localhost:<port>/` (also `127.0.0.1` and `[::1]`), through the bridge
instead of TCP. HMR WebSockets, absolute redirects, CORS settings, OAuth
callbacks and dev-server host checks are all configured for that origin. It
needs no private-host approval because the bridge reaches only the declared
server port. Every other local host the page requests is vetted as before. The agent's browser is per-Agent and ephemeral,
so this does not affect the user's own browser. A listed process keeps
shadowing its port after it exits (connections are refused), so a stopped dev
server never silently falls through to a host service on the same port. If
the log announces a different `localhost` port than the declared one (Vite
moves to the next free port unless given `--strictPort`), `process_start` says
so. An attached (`cdp_url`) browser has no proxy and never uses a bridge. This
was verified with Vite 6.3.5 in the frontend profile's sandbox, including an
HMR reload over the bridged WebSocket.

### Frontends and limits

- The CLI, LingChat and AgentGUI offer one-time process approvals.
  They keep `run_shell` prefix approvals separate.
- [Telegram](telegram.md) and [Lark](lark.md) refuse profiles with
  `process_start` or `process_monitor`.
- The plugin does not restart a crashed service. Processes end with
  their owning Agent. With isolated networking each process has its own
  namespace. Run a frontend and API server together under a single
  command if they need to communicate.

[Documentation index](README.md)
