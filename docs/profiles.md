# Profiles

A profile specifies the model, instructions, workspace and tools for one
assistant. Pass its directory or a YAML file to `lingcore -p`. A directory
selects `config.yaml`. The directory containing the YAML owns the profile’s
environment and default state.

## Create a profile

For a small assistant that answers questions about local notes, create
`my-agent/config.yaml` with the following contents. The example uses
[Sign in with ChatGPT](providers.md#sign-in-with-chatgpt-for-open-source-use).
Use a model listed by `lingcore siwc models` or replace the entire `llm`
block with another [provider configuration](providers.md).

```yaml
name: notes
llm:
  backend: openai-siwc
  model: gpt-6.2-sol
persona:
  system_prompt: Answer from the workspace notes. Cite file paths and line numbers.
tools: [list_dir, search, read_file]
```

```sh
lingcore doctor -p my-agent
lingcore -p my-agent -w /path/to/notes
```

Ask “What did we decide about the release date?” This profile can search
and read the notes. Its tool list excludes shell commands and direct edits.
A model can still receive the content of files it reads. Choose a workspace
and provider appropriate for the data.

For more complete examples, inspect the templates for
[coding](../profiles/coding/), [frontend development](frontend.md),
[Daily](daily-home.md), [emotional support](psycho.md),
[teaching](skills.md#canvas-and-the-teaching-profile)
and the [team service](workflows-and-superagents.md#run-a-team-service).

## Files and paths

```text
my-agent/
  config.yaml     # profile settings
  .env.example    # variable names and safe examples
  .env            # private values for this profile
  world.md        # environment or setting
  role.md         # persona
  workflow.md     # operating instructions
  models/         # optional profile-local model definitions
  commands/       # optional slash-command templates
  skills/         # optional local skills
  plugins/        # optional trusted extensions
  workflows/      # optional named workflows
  roles/          # optional worker roles
  memory.md       # lasting entries when memory is enabled
  sessions.db     # local history by default
  workspace/      # default working directory
  .lingcore/      # private runtime state
```

Only the configuration file is required. Keep secrets and mutable state
out of version control. For an installed wheel,
[initialize a writable copy](getting-started.md#from-an-installed-wheel)
before changing a template.

An unset `workspace` creates `<profile>/workspace/` during assembly.
A relative `workspace` resolves from the directory where you launched
LingCore. The bundled coding profiles use `workspace: ${LINGCORE_WORKSPACE:-}`,
so an empty setting takes the profile default. The CLI’s `--workspace`
overrides the profile. Memory, history and authored prompts keep their
profile-relative paths when you switch workspaces.

## Environment variables

LingCore reads only the `.env` beside the selected YAML. It parses values
literally, without interpolating references inside secrets. Values stay
local to that profile. The process environment supplies any missing names.
An explicit empty value in `.env` masks an exported value of the same name.

Use `${VAR}` in YAML for required settings or `${VAR:-default}` for a
fallback. Expansion produces strings. Use actual YAML booleans for options
that require strict booleans. To select between complete model configurations,
set `llm.select` to a key in `llm.options`. Only that option’s variables
are expanded. [Daily’s configuration](../profiles/daily/config.yaml)
shows this pattern. See [model selection](model-selection.md) to share a
model definition across profiles, choose reasoning levels and switch models
in an open conversation.

Settings such as `llm.api_key_env` and `tool_options.canvas.token_env`
contain variable **names**. Store the actual values in `.env` or the
launching environment. Commit a secret-free `.env.example` and run
`lingcore doctor -p my-agent` after changing the profile.

## Instructions and permissions

LingCore loads `world.md`, `role.md` and `workflow.md` in that order when
present. `persona.system_prompt` provides an inline fallback and
`persona.include` adds extra files. The coding profiles set
`persona.project_instructions: [AGENTS.md, CLAUDE.md]`. Each model request
reads the first usable file from the workspace, using bounded reads that
refuse symlinks. [Approved environment snapshots](coding-cli.md#save-an-environment-snapshot)
are separate from the authored files.

Instructions provide context. Only `tools` authorizes tools. Choose
[skills and tool gates](skills.md) to control initial availability,
[plugins](plugins.md) to add hooks or commands, and a
[shell runner](sandboxing.md) if the profile includes `run_shell`.
`loop.max_iters` caps the number of model iterations per turn (default 25).
`loop.parallel_tools` defaults to true. Configure the [context window and
session store](sessions.md) separately.

## Guardrails

`guardrail.policy` defaults to `noop`. Select an installed
`lingcore.guardrails` entry point or a Python target to load a custom
policy. LingCore passes `options` to its class or factory as keyword arguments.

```yaml
guardrail:
  policy: my_package.guardrails:EditorialPolicy
  options:
    language: en
```

The object must implement async `pre_input(text)` and `post_output(text)`.
The built-in policy passes text through. Attachment bytes use separate
[validation](workspace-tools.md#attachments). Streaming frontends may show
text before `post_output` checks the final reply. A CLI can flag text
already in scrollback as superseded but cannot retract it.

## Optional output rewriting

The experimental `output_rewrite` stage sends a completed draft to a
second model for wording changes. Configure its provider independently.

```yaml
output_rewrite:
  enabled: true
  llm:
    model: your-rewrite-model
    backend: openai  # also openai-responses or anthropic
    base_url: https://your-rewrite-provider.example/v1
    api_key_env: REWRITE_API_KEY
    max_retries: 1
    stream_retries: 1
  timeout_seconds: 30
```

Set the named key in the profile's `.env`. For `daily`, use
`LINGCORE_REWRITE_MODEL`, `LINGCORE_REWRITE_BASE_URL`, and
`LINGCORE_REWRITE_API_KEY_ENV` (plus `LINGCORE_REWRITE_BACKEND` when needed).
Its defaults use a separate DeepSeek request with the existing `DEEPSEEK_API_KEY`.
Set `LINGCORE_REWRITE_ENABLED=true` to enable it in `daily`.

The rewriting model receives only the draft, without tools, history or
attachments. LingCore buffers the result and runs the output guardrail
before display and persistence. Tool calls and incomplete replies skip
rewriting. Failed, empty, incomplete or oversized rewrites fall back to
the draft.

`timeout_seconds` defaults to 30. `max_input_chars` and `max_output_chars`
both default to 32,000. The first skips long drafts and the second rejects
long results. Set `prompt` to customize the editing style. This adds latency
and usage. Traces and session statistics label the extra requests
`output_rewrite` so they count toward spend without changing the main
context gauge.

[Documentation index](README.md)
