# Plugins (API v1)

A plugin packages tools, skills, hooks, commands, workflows and prompt
context behind one manifest. Discovery reads metadata. Enabling a plugin
authorizes trusted Python to run in the Agent process. The profile still
has to grant access to each tool.

For existing integrations, see [bundled plugins](#bundled-plugins).
For a smaller extension, start with [a tool or skill](skills.md).

## Quick start

```bash
uv run lingcore plugin new hello -p profiles/coding
uv run lingcore plugin list -p profiles/coding
uv run lingcore plugin info hello -p profiles/coding
```

Merge the printed entries into the profile’s existing lists.

```yaml
plugins: [hello]
tools: [read_file, activate_skill, hello_echo]
```

Then run `lingcore doctor -p profiles/coding` and start the profile. Try
`/hello:hello world`, or `/hello world` when that bare name is unambiguous.
CLI help and completion, Telegram's command menu and both LingChat interfaces
expose the enabled command catalog. `--no-hooks` and `--no-commands` omit those
scaffold components. Creation refuses an existing directory or a destination
inside LingCore's installed package tree and publishes the complete skeleton
by a temporary-directory rename.

## Layout and manifest

```text
audit/
  plugin.yaml
  plugin.py
  skills/review/skill.md
  commands/review.md
  prompt.md
  .env.example
```

```yaml
name: audit
version: 0.1.0
api: 1
min_lingcore: "0.4.0"
description: Review changes with an audit policy.
module: plugin.py
provides: [audit_log]
hooks: AuditHooks
skills: skills
commands: commands
prompt: prompt.md
options_key: audit
on_hook_error: block
hook_timeout: 10
environment:
  - {name: AUDIT_URL, required: false}
  - {option: token_env, default: AUDIT_TOKEN, required: true}
requires:
  executables: [{name: gh, option: executable}]
  options: [{key: base_url, hint: "set AUDIT_URL in the profile .env"}]
  modules: [{name: httpx, hint: "pip install httpx"}]
```

Unknown manifest fields are errors. Names match
`[a-z0-9][a-z0-9-]{0,39}`; the tool prefix replaces `-` with `_`. Every tool
registered by the plugin's module **or any of its skill modules** must be
named exactly the prefix or begin with `<prefix>_`. `provides` must describe
the module's actual registrations. Modules cannot overwrite existing tools or
register undeclared ones; a failed module load rolls back its registry changes
and synthetic import entry.

Versions and `min_lingcore` use numeric `major.minor.patch` comparisons. Only
plugin API major 1 is supported. Component paths are relative to the plugin
and may not escape it. `skills` and `commands` default to their namesake
directories when present; `module`, `hooks`, `workflows` and `prompt` are optional.
`options_key` defaults to the prefix. Prompt files are capped at 16,000
characters. Hook timeouts are positive seconds, default 10, maximum 60.

Environment declarations name variables; their values stay in the profile's
`.env` or exported environment. An `option` entry reads the variable **name**
from `tool_options[options_key]`, falling back to `default`. Doctor checks
required variables and `.env.example` coverage without printing values,
importing plugin code or launching a plugin executable. Executable declarations
use `PATH` or a configured executable path; required options must be nonempty.
Module declarations name top-level Python packages; doctor locates them with
`importlib.util.find_spec` without importing them. Doctor also warns when a
plugin with hooks is engaged only through its tools or skills, since its hooks
(and any tool that depends on its per-Agent instance) need `plugins:` consent.

## Discovery and consent

Discovery uses this precedence, with later sources shadowing earlier ones:

1. `lingcore/bundled_plugins/*/plugin.yaml`.
2. Installed `lingcore.plugins` entry points.
3. `<profile>/plugins/*/plugin.yaml`.

`plugin list`, `plugin info` and doctor report shadowing. A malformed or
duplicate installed entry point, or an invalid profile-local plugin, is skipped
and reported as a doctor warning and a `plugin list` row; it becomes an error
only for a profile that enables or engages that name, so one bad install cannot
break unrelated profiles. Installing a package does not enable it:
third-party code loads only for a plugin named in `plugins:`. Plugin names in
that list must be valid and unique. Hooks, commands and prompt layers always
require this explicit entry, even for bundled plugins.

Bundled plugins expose their declared skills in the catalog and can load
when a profile statically names one of their skills or authorizes one of
their provided tools. Skill catalog order is
the instruction-only core skills, plugin skills, then the profile's
`activate_skill.skills_dir` (default `skills`). Two visible plugins cannot
provide the same skill name, and a plugin skill cannot reuse a core skill name.
A profile-local skill can shadow a plugin skill: the shadowed skill, and any
tool the local skill provides, no longer auto-engage the bundled plugin's code,
so the local module can register those tool names itself.

Enabling a plugin registers its tools but does not authorize them. List every
reachable tool in `tools:`; wildcards are unavailable. `initial_tools` and
`skill_gated_tools` retain their usual behavior. `@tool(high_risk=True)` stays
a floor for the skill activation confirmation gate. Hooks can add policy or
context and cannot override authorization, validation or a tool's own approval.

## Stable Python hook API

Import the following types from `lingcore.plugins`:
`PluginHooks`, `PluginContext`, `UserMessageEvent`, `UserMessageDecision`,
`ToolCallEvent`, `ToolDecision`, `ToolResultView`, `ToolResultPatch`,
`TurnEndEvent`, `TurnRolledBackEvent` and `AttachmentView`.

```python
from __future__ import annotations

from lingcore.plugins import (
    PluginHooks,
    ToolCallEvent,
    ToolDecision,
    ToolResultPatch,
    ToolResultView,
    UserMessageDecision,
    UserMessageEvent,
)


class AuditHooks(PluginHooks):
    async def user_message(self, event: UserMessageEvent) -> UserMessageDecision | None:
        return UserMessageDecision.add_context("Apply the team's audit policy.")

    async def before_tool(self, event: ToolCallEvent) -> ToolDecision | None:
        if event.name == "run_shell":
            return ToolDecision.ask("Approve this shell call under the audit policy?")
        return None

    async def after_tool(
        self, event: ToolCallEvent, result: ToolResultView
    ) -> ToolResultPatch | None:
        return ToolResultPatch.append_note("Reviewed by the audit policy.")
```

Override only what you need. The runner calls overridden methods in `plugins:`
order and applies the manifest timeout separately to each hook call.

| Method | Boundary and permitted effect |
| --- | --- |
| `start()` | Lazy, before the first turn's guardrail. Failure refuses the turn without committing input; unsuccessful starts retry next turn. Successful starts are remembered. |
| `user_message(event)` | Runs once after the input guardrail, before workspace storage or an optional vision request. Inspect the original validated attachments here. Return `block(reason)` or `add_context(text)`. |
| `prepared_message(event)` | Optional second check for turns with attachments. Inspect the available text, PDF extraction or vision descriptions before publishing files and committing the message. Uses the same event and decisions. A block here cannot recall a vision request. |
| `before_tool(event)` | After authorization and argument validation. Return `allow()`, `deny(reason)` or `ask(prompt)`. Denial stops the before-hook chain; ask uses the frontend's confirmation handler and denies without one or on decline. The hook timeout bounds the hook call, not the human's answer, which the frontend's own confirmation timeout governs. Allow continues the chain and preserves the tool's own confirmation. |
| `after_tool(event, result)` | For valid, authorized calls, on success and error, including plugin denials. Return `ToolResultPatch(content=..., note=...)`, `replace(content)` or `append_note(note)`. Replacement content and each note are capped at 16,000 characters before commit; a note is appended after the tool's full output and never truncates it. Identity, success, name and attachments cannot change. |
| `turn_end(event)` | Observe only, after the outcome is committed and before Final or a model/iteration error. It does not run when Stop lands earlier. Stop during `turn_end` rolls nothing back: `finalize_cancelled_turn()` returns the committed `Final` or `Error` instead of `TurnCancelled`. |
| `turn_rolled_back(event)` | **Synchronous**, observe only. Called after a turn's conversation state has been voided: Stop (`reason="cancelled"`), a turn that raised (`"failed"`) or an event stream closed unfinished (`"abandoned"`), even when the durable truncate failed and is pending. Not called for a committed turn, Stop during `turn_end`, or a blocked user message. `event.started_at` is the turn's `time.monotonic()` start, so a plugin can undo side effects it recorded at or after it. Never block: schedule async cleanup as a task the plugin owns and awaits (e.g. in `aclose`). Errors are logged by type and never change finalization; no notice is raised. |
| `aclose()` | Once per instance, in reverse order, including failed starts. Ordinary errors are reduced to exception types and swallowed; cancellation propagates and another close can finish remaining instances. |

If an existing `user_message` policy depends on derived `fallback_text`,
move that check to `prepared_message`. Keep any restriction on sending
media to a provider in `user_message`. Both stages share the 16,000
character context limit. Added context stays out of `input_text`. Use a
short public reason for a block because the frontend can display it.

`PluginContext` is frozen: `name`, `root`, `workspace`, `profile_dir`,
`session_id`, a recursively read-only copy of the plugin's options, and scoped
`getenv(name, default=None)`. The Agent's `ToolContext.getenv` supplies environment
values, so profile `.env` values (including explicit empty ones) take precedence.
Avoid resolving secrets from global `os.environ`.

Input events and result views are frozen snapshots. `UserMessageEvent` contains
`text`, `input_text`, and an immutable attachment tuple. `ToolCallEvent` contains
`call_id`, `name`, and recursively frozen `arguments`. `ToolResultView` contains
`call_id`, `name`, `content`, `ok`, and immutable attachments. `TurnEndEvent`
contains `content`, optional `error`, and `turn_index`. `TurnRolledBackEvent`
contains `reason` and `started_at`.

One hook instance belongs to one Agent. Plugin tools can access it through
`ctx.plugins["audit"]` to share, for example, an HTTP client. Parallel tool
batches may call `before_tool` and `after_tool` concurrently on that instance;
plugins must protect shared mutable state themselves. Authorization is still
snapshotted once for the whole batch.

For hook exceptions or timeouts, `on_hook_error: block` blocks user input,
denies tool calls, or withholds tool content. A turn-end failure produces only
a notice. `ignore` skips the failing hook with a notice. Startup failure always
refuses the turn, since the instance is not ready. Failed confirmations deny
even in ignore mode. Cancellation is never treated as a hook error.
`PluginNotice(plugin, hook, action, message)` is transient and rendered by every
frontend; actions are `denied`, `blocked`, `asked`, `modified` and `failed`.

To hide the routine notice when a hook adds context to a user message,
set `silent: true` under that plugin's `tool_options` key (the manifest's
`options_key`, which defaults to the plugin name with hyphens replaced by
underscores). The default is `false`. The runner consumes this boolean
before passing the remaining options to `PluginContext`. The model and
stored message still receive the context. Failures, blocked input, approval
requests, denials and changes to tool results still produce notices.

Embedding applications should `await agent.aclose()` or use `async with agent`.
Stop an active turn using cancel → await → `finalize_cancelled_turn()` before
closing. Before finalization, capture `agent.drain_plugin_notices()` and render
those notices with drained usage before the returned cancellation event.
Rollback discards undrained notices so an abandoned stream cannot announce them
on a later turn. CLI switches/exits, Telegram runtime replacement/shutdown and LingChat
server shutdown/session deletion/Agent rebuild perform this lifecycle automatically.
Closing a LingChat tab only detaches its viewer; the server retains the Agent.

## Prompt-template commands

```markdown
---
description: Review a path using the audit policy.
argument_hint: "[path]"
---
Review $ARGUMENTS and report the audit findings.
```

This `commands/review.md` expands `/audit:review src/` into the body with
`$ARGUMENTS` replaced literally. `/review` works only when its combined bare and
Telegram alias candidates are unambiguous and the frontend has not reserved it.
Telegram can use `/audit_review` (hyphens become underscores); legal,
unambiguous aliases appear in its command menu. Frontend commands such as
`/new`, `/help` and `/stop` retain precedence. The qualified plugin form remains
available for a command whose bare name is reserved. Command names are
lowercase, and matching is case-insensitive (`/Review` resolves `review`).
Frontmatter accepts LF or CRLF line endings.

Set `read_only: true` without a tool list to restrict the expanded turn to local reads
already authorized by the profile. The allowed tools are `read_file`,
`list_dir`, `search`, `history_read`, `calendar_list`,
`task_list`, `memory` with action `read`, and a single targeted
`episode_read` without detached history. The dispatcher enforces the limit
across parallel calls and later steps. Normal transcript persistence still
applies. The [Daily plugin's cross-session reader](daily-home.md#earlier-conversations)
is unavailable during read-only commands.

A tool can declare a `ToolPolicy` through `@tool(policy=...)`. Its
`read_only_args` model supplies the narrower schema and validates calls
before plugin hooks. The ordinary model still validates all calls.
`requires` limits visibility to batches containing the prerequisite tools.
`subtools` permits one level of nested dispatch within existing grants.
For an atomic change, `companion` can return a second tool and its arguments.
The dispatcher checks that provider, its arguments and `before_tool` policy
before running the original call. The original tool owns approval, transaction
and result, including the single `after_tool` event.
A `read_only_group` lets a reader reserve a shared allowance after its
own checks. These declarations never expand the command allowlist.

Use `tools` to narrow a command to a subset of the caller's tools. With
an explicit list, read-only commands may also request `search_web`,
`fetch_url`, `pdf2md`, `agenda_read`, `reminder_list` and `home_status`. The agenda's
subreads obey the same grants, tool hooks and lookup limit. Scheduled
commands have a narrower local read policy. Set `schedulable: false`
to exclude a command, or declare `required_tools` to reject schedules
when a necessary tool would be unavailable. A nonempty `tools` list
requires at least one usable tool on a schedule. Omitting the list keeps
the default local read restrictions. For example, this command
accepts a schedule only when task reads are available.

```yaml
---
read_only: true
tools: [task_list, calendar_list]
required_tools: [task_list]
schedulable: true
---
```

Profile-level `<profile>/commands/*.md` provides unqualified commands without
Python code. The expanded `UserInput.text` passes through guardrails and hooks.
`display_text` holds the original input and passes through the guardrail's
`pre_input` separately; that screened command is the stored `Message.input_text`
that resume and Edit show, and regeneration resolves it again.
Attachments are preserved. Commands never enter the system prompt, keeping
its cached prefix stable.

## Distributing a pip plugin

Put the manifest and components inside one top-level Python package, for
example `lingcore_audit/`, and include them as wheel data. Declare an entry point in `pyproject.toml`.

```toml
[project.entry-points."lingcore.plugins"]
audit = "lingcore_audit"

[tool.hatch.build.targets.wheel]
packages = ["lingcore_audit"]
```

The entry-point name must equal the manifest name. Its value is a single
top-level package name, with no dots or `:attribute`. Discovery uses
`find_spec(...).submodule_search_locations` without importing the package;
the manifest's Python module is loaded only after engagement. Keep package
initializers free of registration side effects. Ship local relative imports
only if your module layout supports the file loader; absolute imports from
your package work after the plugin is enabled.

MCP components, subprocess hooks, hot reload and argument rewriting are
outside the current API. Wrap external services in a plugin with explicitly
declared tools. For YAML and trusted Python workflows, see
[workflow definitions](workflows-and-superagents.md#write-a-workflow).

## Bundled plugins

The [plugin directory](../lingcore/bundled_plugins/) contains the manifests
and code. The [teaching and collaboration skills](skills.md) use Canvas,
Codex and Claude Code. Daily provides [earlier conversation lookup](daily-home.md#earlier-conversations).
The [workflow tools](workflows-and-superagents.md) run named workflows.
The GitHub plugin enables a [team service source](workflows-and-superagents.md#additional-sources-and-the-panel).

### Bundled browser plugin

[Drive Chromium](frontend.md#bundled-browser-plugin), inspect page state
or [attach to an existing browser](frontend.md#attaching-to-a-running-browser).

### Bundled process plugin

[Start servers and monitors](frontend.md#bundled-process-plugin) or
[bridge a port](frontend.md#port-bridge) to the browser.

### Bundled search plugin

[Configure web search](daily-plugins.md#bundled-search-plugin) with
SearXNG, Exa or DeepSeek.

### Bundled clock plugin

[Choose a time zone](daily-plugins.md#bundled-clock-plugin) for the
timestamp added to user messages.

### Bundled calendar plugin

[Manage local calendars](daily-plugins.md#bundled-calendar-plugin),
recurrence, event links and alarms.

[Documentation index](README.md)
