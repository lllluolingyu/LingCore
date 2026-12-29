# Working in the coding CLI

Point the CLI at the project you want to work on. Without a workspace
setting each profile gets its own `workspace/` directory.

Coding starts with [Sign in with ChatGPT](getting-started.md#connect-a-model).
For DeepSeek, set `LINGCORE_CODING_BACKEND=deepseek` and supply
`DEEPSEEK_API_KEY` in the shell or [Coding's `.env`](../profiles/coding/.env.example).

```sh
uv run lingcore -p profiles/coding -w . --mode ask
```

To choose a model for one new conversation, add `--model deepseek` or
`--model gpt`. [Check the options](model-selection.md#check-all-choices-before-starting)
before launching. Resumed chats use their saved selection.

Ask for a plan, then enter `/mode edit` and send the next instruction.
Use `/mode` alone for a chooser. The banner and status bar show the mode.

## Commands and editing

Press **Enter** to send. Use **Shift+Enter**, **Alt+Enter**, **Ctrl-J** or
`\` followed by **Enter** for a new line. The arrow keys move between
lines and then through your input history. Type `@path` to [attach a
file](workspace-tools.md#attachments). Quote paths containing spaces, as
in `@"notes for review.txt"`.

Type `/` for suggestions. Select with the arrow keys and **Enter**, click
in a mouse-capable terminal or send a unique prefix such as `/sta`.
Commands with arguments leave the editor open for you to finish.
**Tab** completes a command or path without running it.

| Command | Effect |
|---|---|
| `/new` | start a fresh session |
| `/sessions` | list workspace conversations across profiles |
| `/resume [id]` | choose a conversation or enter a unique id prefix |
| `/rewind` | choose a prompt, then restore chat, file edits or both |
| `/model [name [effort]]` | choose a [profile model](model-selection.md) between turns |
| `/effort [level]` | change reasoning effort for the current model |
| `/mode [name]` | choose Ask, Edit, Auto or Full_access. Use `/mode clear` to forget command approvals |
| `/plan` | enter Ask mode when the profile has no `/plan` command |
| `/usage` | token usage for the current session |
| `/status` | show the model, context headroom, recent and session cache hit rates, and compaction history |
| `/compact` | summarize older messages now, keeping the latest exchange when it fits |
| `/workflows` | list workflow definitions and recent runs |
| `/init [focus]` | inspect the environment and request approval to save a snapshot in the coding profile |
| `/help` | list commands |
| `/exit` | exit the CLI. Ctrl-D waits for the current turn to finish. |

For additional commands, see the [profile templates](plugins.md#prompt-template-commands)
and [workflows guide](workflows-and-superagents.md).

## Choose permissions

| Mode | Tools and approvals |
| --- | --- |
| **Ask** | Inspect and plan. Direct file writers, skill activation and delegation are hidden and blocked at dispatch. Every `run_shell` call needs a fresh yes, even if previously allowed. A shell command you approve can still write files. |
| **Edit** | The default. Use the profile's tools, skill gates, sandbox and command approval rules. The coding profile allows direct edits and prompts for shell commands. `A` approves the exact command for this session when offered. |
| **Auto** | Use Edit permissions and review foreground shell and process commands that would prompt. Routine commands may run once. Clear denials stay blocked. Uncertainty, invalid decisions and review failures go to you. |
| **Full_access** | Run `run_shell` directly on the host without routine confirmation. The process plugin keeps its required sandbox and skips routine command prompts. |

Use `/plan` as a shortcut for Ask. If your profile defines a `/plan` command,
it keeps that command and you can use `/mode ask`.

**Full_access lets commands use your host environment and network and
modify files outside the workspace.** Enable it explicitly with
`--mode full_access` at launch or type `full_access` at the confirmation
after `/mode full_access`. Switching sessions resets that mode to Edit.
Changing back to Edit restores the profile runner. See [shell isolation](sandboxing.md).

All modes respect the profile's tool ceiling and plugin denials. Separate
approvals for actions such as saving a world snapshot, granting a skill
or visiting a private network target still apply. Workers keep their own
execution policies.

A session approval matches the exact shell command, workspace, runner
and network setting. A change to any of them requires the usual policy
check. Commands with shell control syntax, expansions or recognized
credentials only get a one-time choice. The CLI keeps up to 64 approvals
in memory. Switching modes clears them, as does `/mode clear`. These
approvals cannot grant a background process, a skill, a monitor action or
a delegated command. A repeated command can still act on changed files.

### Auto review costs and caching

Review uses the main model and provider by default. Use
`--mode auto --review-model MODEL` to choose another model on that provider.
A review is a separate, tool-free model request. It includes the accepted
user text, command, workspace, tool name and runner/network policy. A
monitor event alone cannot authorize a command through Auto. If the
review input contains a recognized credential, the CLI skips the reviewer
and asks once locally. The prompt includes the runner, network setting
and reason for the fallback. The default in Ask and Auto is denial.

The reviewer has a separate client, fixed policy and an append-only
history of proposals and decisions within one user turn. It clears that
history at the turn boundary, after 32 decisions or at about 32,000
characters. When configured, the session header
and prompt cache key use a separate stable review identifier. Actual cache
hits depend on the provider. Review decisions stay out of the main prompt.
`/usage` includes reported review tokens in the total and breaks them out
separately. The main context gauge follows chat requests only.

## Steer while the agent works

On an interactive terminal, start typing at any time. Press **Enter** to
send the new instruction. If the model is thinking or writing, the CLI
interrupts generation, discards the unfinished answer and submits the
new message with the previous input and completed tool results intact.
If a command is running, it finishes first. A pending automatic review
is cancelled before the proposed command starts.

Unsent text stays in the editor when the turn ends or an approval needs
the keyboard. **Ctrl-C** clears a draft. With an empty editor it stops
the turn, including an active foreground command. If a message is waiting
for that command, Stop returns it to the editor as an unsent draft.
This also applies to `/exit`. Press **Enter** again to exit, or edit the
draft to continue. **Ctrl-D** in an empty editor exits after the current
turn finishes.

Stop preserves the submitted user message and rolls back partial assistant
and tool history. Completed file writes can still be restored with
`/rewind`. Piped input keeps the sequential prompt and approval flow.

## Review and rewind changes

After a turn that changes files, the CLI shows a local summary of added,
modified and deleted paths with net added and removed line counts where
available. If a script loses its execute bits, the summary shows
`0755 → 0644` even when the contents stay the same.
Repeated edits to a path count once.
Pre-existing local edits are the starting point. A temporary file created
and removed in the same turn drops out of both the summary and the rewind
checkpoint. The same applies to a file restored to its original contents
and permissions. The summary makes no model request and runs no verification
commands. The assistant can report tests it ran in its reply.

The CLI records edits by `write_file`, `edit_file`, `patch_file` and
`apply_patch`, including foreground workers sharing the workspace.
A bounded scan around command execution also shows **observed only**
changes. Those may include other users' edits. Large files, build trees,
some hidden or sensitive files and changes outside the scan window
may be absent. A partial scan is labeled.

Run `/rewind`, choose a prompt and review the proposed changes before
confirming. The target is **before** that prompt. In direct commands
`1` means the latest user prompt, `2` means the previous one, and so on.

| Command | Result |
| --- | --- |
| `/rewind 1 both` | Restore tracked files and start a conversation branch before the last prompt. |
| `/rewind 2 chat` | Start a branch before the previous prompt and keep files as they are. |
| `/rewind last code` | Restore tracked edits and keep the current chat, including its descriptions of the old file state. |

The original conversation stays saved. The terminal puts the selected
prompt text back in the editor for you to revise. It remains unsent.
Check any attachment references before sending. Rewinding before the first
prompt starts an empty chat. Branches share the workspace. Reopening the original
chat leaves files as they are. If a file's current contents or permissions
differ from the recorded result, the CLI refuses the file restore. Choose
chat only to keep those changes. A rewind cannot undo arbitrary command
effects, background work, external services, Git operations, memory changes
or other plugin side effects.

Checkpoints contain original file bytes and permissions in the local
session database. New profile databases are created with private permissions
on POSIX. Existing databases retain their permissions. Protect them like
your working files. The CLI
retains up to 100 turns or 128 MiB of checkpoints per session, with limits
of 256 paths, 4 MiB per file and 32 MiB of before/after data per turn.
Incomplete ranges can still be rewound as chat. `--no-session` disables
persistence and rewind while keeping the local summary.

## Resume across profiles

```sh
uv run lingcore -p profiles/coding -w . --list-sessions
uv run lingcore -p profiles/frontend -w . --resume
uv run lingcore -p profiles/frontend -w . -c
```

Use `/sessions` and `/resume` inside the CLI, or pass a unique ID prefix
to `--resume` or `/resume`. The picker and `-c` use the current workspace.
`--list-sessions --all` includes other workspaces and local worker sessions.
An explicit startup ID can reopen its original workspace if you did not set
one. If you supplied a different workspace, restart with the matching `-w`.

Within a profile you resume the stored session under its normal lease.
An older chat without a recorded model destination or a changed
single-model destination needs [confirmation](model-selection.md#session-behavior-and-embedding).

Across profiles, `-c`, `--resume` and `/resume` always ask before copying
the transcript, tool results and attachments. Check the selected profile
and model before agreeing. The next request can send that history to
the selected provider. Piped input cannot approve a transfer. Declining
or failing startup leaves no branch in the target profile.

After approval and successful startup, the **currently selected profile**
gets a new branch. Its own model, tools, permissions and memory apply.
Source approvals, dynamic skills, opaque provider state, usage events and
file checkpoints stay behind.

By default each profile keeps `sessions.db`. The private `cli-stores/`
index under the LingCore state directory contains database locations
only. Override the state directory with `LINGCORE_STATE_HOME` to separate
indexes. Deleting an index leaves the original databases and branches intact.
Older sessions without workspace metadata remain selectable locally. Send a
message after explicitly resuming one to associate it with this workspace.
They cannot silently become the target of `-c`.

Close older frontends before upgrading. Opening a database migrates it to
schema v6. Older versions that only understand earlier schemas will refuse it.

## Inspect and compact context

Send `/status` or `/compact` on its own. Both commands are available in
every profile. Their command text and status output stay out of the
conversation. `/status` runs locally.

The meter marks the automatic compaction threshold and shows how many tokens
or messages remain before reaching it. **Last input** uses the latest measured
chat request. **Session average** divides all cached input tokens by all
reported input tokens for this agent on the current branch, including summary
requests. The compaction count includes both manual and automatic summaries.
The latest entry shows when it ran and the context size before and after.
In an interactive terminal, use **↑** and **↓** to scroll the status panel and
press **Esc** to return to chat. Piped sessions print a plain text snapshot.

`/compact` can make billed, tool-free summary requests even when automatic
compaction is off. It skips histories too short to shrink. With session storage
enabled, the full transcript stays available and resuming restores the summary.
Compacting changes the prompt prefix, so cache hits can drop on the next request.
See [context and sessions](sessions.md) for the configuration and storage
limits.

## Save an environment snapshot

In the coding profile, `/init` inspects the OS, CPU/memory/disk resources,
available toolchains and installed packages through the configured shell.
An optional focus, such as `/init Python and GPU`, guides the inspection.
The usual [command approval policy](#choose-permissions) applies. Use
Edit mode to make the `world` tool available. Before saving, review
the exact proposed text and destination. The snapshot becomes part of
future system prompts. A missing confirmation handler, a denial or a
cancellation prevents saving, even when the tool is always available.

The default file is `<profile>/.lingcore/world.md`. The next model request
sees the timestamped observations. Run `/init` again when the environment
or workspace changes. Chat users and isolated executions get separate
files. Set `tool_options.world.path` to use another location. Absolute paths
require `allow_absolute_path: true`. The path cannot escape explicit
execution state or target the authored `world.md`. Keep the runtime
directory out of version control.

The 64 KiB limit and no-follow reads apply to the mutable snapshot.
Authored layers still support large files and operator-managed symlinks.
Saves hold an advisory lock and reject stale approvals if another session
changed the snapshot. Review and approve the updated text to try again.

Older development versions wrote a managed section into the authored
`world.md`. Check it for host-specific details before committing. New
saves leave that section untouched. For locked evaluations, see the
[profile-change migration](evaluation.md#run-lock-and-resume).

[Documentation index](README.md)
