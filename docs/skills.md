# Tools and skills

A tool is an async Python function with a typed argument schema. A skill
bundles instructions and a list of tools the model can use while the skill
is active. Skills can ship Python tools of their own. Use a [plugin](plugins.md)
to package these with hooks, commands or other components.

## Tool permissions

1. List every permitted tool under `tools` in the [profile](profiles.md).
   Registering a Python function alone grants no access.
2. By default all listed tools start enabled. Use `initial_tools` to list
   only the starting set, or `skill_gated_tools` to list the tools to
   hide initially. Choose one form.
3. A skill enables its `requested_tools` within the profile’s limit.
   Listing a skill under `skills` activates it at startup. For on-demand
   activation, include `activate_skill` in the starting set. A dynamic
   change takes effect on the **next** model request. It cannot change
   the permissions of sibling calls in the current batch.

The model can activate a high-risk skill only with confirmation.
The default high-risk list includes `run_shell`, `write_file`, `edit_file`,
`patch_file` and `apply_patch`. Setting
`tool_options.activate_skill.high_risk_tools` replaces the name-based
list. A tool’s own `high_risk=True` declaration always applies.
Listing a skill at startup counts as operator consent for activation.
Any confirmations within a tool still apply. [CLI permissions](coding-cli.md#choose-permissions)
and [command policies](plugins.md#prompt-template-commands) can further
restrict tools.

For an instruction-only example, see the
[code-review skill](../lingcore/skills/code-review/skill.md). Add
`skills: [code-review]` for always-on guidance, then authorize the tools
you want it to use.

## Write a tool

This example adds a greeting tool to a profile-local skill. Create
`my-agent/skills/greetings/greet.py` next to the skill file shown below.

```python
from __future__ import annotations

from pydantic import BaseModel, Field

from lingcore.tools import ToolContext, tool


class GreetArgs(BaseModel):
    name: str = Field(description="Who to greet.")


@tool(description="Return a friendly greeting.")
async def greet(args: GreetArgs, ctx: ToolContext) -> str:
    return f"Hello, {args.name}!"
```

The decorator registers `greet`. The first parameter’s Pydantic model
defines the schema visible to the model. Use `ctx.workspace`, `ctx.getenv`
and `ctx.confirm` for session-specific paths, environment and approval.
Mark tools that execute code or change files with `high_risk=True`.
If an operation requires consent on each call, check for it inside the
tool and refuse when the handler is unavailable.

Save the following as `my-agent/skills/greetings/skill.md`.

```markdown
---
name: greetings
description: Greet someone by name.
module: greet.py
provides: [greet]
requested_tools: [greet]
---

Use greet for a named greeting and return its text.
```

The `provides` list must match the module’s registrations.
`requested_tools` declares what the skill will use. For an instruction-only
skill omit both `module` and `provides`. Skill modules run trusted Python
during assembly, so inspect them before enabling them.

Merge these entries into the [example profile](profiles.md#create-a-profile).

```yaml
tools: [list_dir, search, read_file, activate_skill, greet]
skill_gated_tools: [greet]
```

Run `lingcore -p my-agent` and ask “Activate greetings and greet Ada.”
The first request can activate the skill. The next request can call
`greet`. See [plugin discovery](plugins.md#discovery-and-consent) for
catalog order, shadowing and plugin naming rules.

## Canvas and the teaching profile

The [teaching profile](../profiles/teaching/) starts with the
[Canvas skill](../lingcore/bundled_plugins/canvas/skills/canvas/skill.md).
Its plugin provides `canvas_courses`, `canvas_assignments`,
`canvas_announcements` and `canvas_sync`. Downloads go into the workspace.

Teaching starts with ChatGPT. Run `uv run lingcore siwc login` once.
To use DeepSeek instead, set `LINGCORE_TEACHING_BACKEND=deepseek`
and supply `DEEPSEEK_API_KEY`. Both choices need the same Canvas settings.
Create `profiles/teaching/.env` from the
[profile template](../profiles/teaching/.env.example) and use your
school's Canvas URL and your own token.

```dotenv
# profiles/teaching/.env
CANVAS_URL=https://your-school.instructure.com
CANVAS_TOKEN
```

The bare `CANVAS_TOKEN` line keeps an exported token. To store it locally,
add `=` and the token in the private `.env`. Keep the YAML setting
`tool_options.canvas.token_env` set to the variable name. The model can
receive assignment details and synced readings. Check the
[selected destination](model-selection.md#try-the-controls) before using
course material.

```sh
uv run lingcore doctor -p profiles/teaching
uv run lingcore -p profiles/teaching
```

Try “Which assignments are due this week?” Then ask for a summary of
one reading with its workspace path. To limit the courses the tools
can access, set `tool_options.canvas.course_ids` in the profile.

## External coding assistants

The [coding profile](../profiles/coding/config.yaml) can consult an
independently installed Codex or Claude Code CLI. Its tool list includes
these entries.

```yaml
tools: [read_file, activate_skill, codex_agent, claude_code_agent]
skill_gated_tools: [codex_agent, claude_code_agent]
```

The [Codex](../lingcore/bundled_plugins/codex/skills/codex/skill.md)
and [Claude Code](../lingcore/bundled_plugins/claude-code/skills/claude-code/skill.md)
skills require activation approval. A call sends a task and workspace
context to the external agent. Consultation is read-only. Implementation
mode asks again before allowing workspace edits. Codex uses non-interactive
approval settings. Claude Code disables inherited customizations and MCP
servers and restricts built-in file tools to the workspace.

Install and authenticate each CLI separately. LingCore looks on `PATH`
or uses `tool_options.codex_agent.executable` or
`tool_options.claude_code_agent.executable`. Paths support `~`. Blank
values count as unset. These same tool sections configure timeouts and
output limits. `lingcore doctor` checks executable resolution.

Reuse a `conversation` name for follow-ups (default `default`).
`restart: true` starts a fresh external session for that name. Names are
scoped by workspace and LingCore session and survive resume. With
`--no-session` the alias scope is the workspace.

[Documentation index](README.md)
