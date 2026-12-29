# Share models and switch during a chat

A profile chooses which models to offer and which one opens a new chat.
LingCore resolves the settings, checks the selection and keeps it with the
session. Terminal, browser and mobile clients use the same API. Changing a selection
leaves the profile file and other conversations alone.

## Choose a starting model

Set the selector in the `.env` next to the profile's `config.yaml`.
Choose one of the aliases in that row. **Bold** marks the default.
Each profile links to its environment template.

This table describes **v0.8.2 through v0.8.4**. The **v0.8.1** templates
for Frontend, Teaching and Team still use a single model. To add the
picker to a copy of those templates, see [updating a profile](profiles.md#update-a-profile-copy).

| Profile | Selector | ChatGPT | DeepSeek |
| --- | --- | --- | --- |
| [Coding](../profiles/coding/.env.example) | `LINGCORE_CODING_BACKEND` | **`gpt`** | `deepseek` |
| [Frontend](../profiles/frontend/.env.example) | `LINGCORE_FRONTEND_BACKEND` | **`gpt`** | `deepseek` |
| [Daily](../profiles/daily/.env.example) | `LINGCORE_DAILY_BACKEND` | `openai-siwc` | **`openai`** |
| [Emotional support](../profiles/psycho/.env.example) | `LINGCORE_PSYCHO_BACKEND` | **`gpt`** | `deepseek` |
| [Teaching](../profiles/teaching/.env.example) | `LINGCORE_TEACHING_BACKEND` | **`gpt`** | `deepseek` |
| [Team](../profiles/team/.env.example) | `LINGCORE_TEAM_BACKEND` | `gpt` | **`deepseek`** |

The selector sets `llm.select`, a key in `llm.options`. The referenced
definition supplies the model ID, protocol and credential source. Daily retains
its original aliases. Its `openai` choice uses the Chat Completions
protocol to talk to DeepSeek by default.

- **ChatGPT** uses [Sign in with ChatGPT](providers.md#sign-in-with-chatgpt-for-open-source-use).
  Run `lingcore siwc login` and `lingcore siwc models` under the account
  running LingCore. Coding and Frontend reference `builtin/chatgpt-coding`
  (`gpt-6.2-sol`, session header enabled). The other profiles reference
  `builtin/chatgpt` (`gpt-6.3-astra`). Set `LINGCORE_SIWC_MODEL` if needed.
- **DeepSeek** uses `builtin/deepseek` (`deepseek-flash`). Supply
  `DEEPSEEK_API_KEY` in the process environment or private `.env`.
  `LINGCORE_MODEL`, `LINGCORE_BASE_URL` and `LINGCORE_API_KEY_ENV` override
  this definition. Review the URL and key name together. For a different
  protocol or a server with different sampling or media support, define
  a [separate option](providers.md).

For example, to start Frontend with an exported DeepSeek key, add this
line to `profiles/frontend/.env` and leave Coding's settings alone.

```dotenv
LINGCORE_FRONTEND_BACKEND=deepseek
```

Run `uv run lingcore doctor -p profiles/frontend` from the checkout.
Look for `Default model deepseek (high effort)`. Doctor checks the selected
chat option and the profile's other requirements. Restart your frontend
after changing `.env`. For [Team](workflows-and-superagents.md#run-a-team-service),
choose the model under the service account before starting the router.

## Check all choices before starting

In LingCore 0.8.2 or later, you can try a model without editing the profile.
For example, with a DeepSeek key available to Frontend, run

```sh
uv run lingcore doctor -p profiles/frontend --all-models
uv run lingcore -p profiles/frontend --model deepseek -w . --mode ask
```

The first command checks every enabled alias, including its definition,
credentials and any image fallback or output editor it needs. It reports
each problem independently and exits with status 1 if any check fails.
An unconfigured optional alias can fail this check while plain `doctor`
passes. Both checks run locally. They cannot verify server reachability,
billing or access to a particular model.

The second command starts a **new** conversation using that alias. Omit
`--model` to use the profile default. For a saved chat, resume normally.
If the selected model lacks credentials, the interactive CLI can offer
another configured alias. Check the model ID and confirm the switch.
With piped input, startup stops with a diagnostic and leaves stdin alone.
`--model` cannot override a saved selection during resume.

## Try the controls

1. In the interactive `lingcore -p path/to/profile` CLI, run `/status` to
   check the current model. Use `/effort low` to change its reasoning level.
2. With both providers configured, use `/model` between turns. Try
   `/model gpt high` in Frontend, or `/model openai-siwc high` in Daily.
   Confirm the switch and check `/status` again.
3. Open a new chat with `/new` to return to the profile default.

In LingChat and AgentGUI, use the selectors above the composer. On a
paired phone, tap the model name or effort above the message field.
Finish or stop the current turn before changing either setting. With
LingCore and LingChat 0.8.2 or later, the picker shows local availability.
If setup blocks a chat, choose a configured alternative or sign in on the
computer and select **Try again**. Restart the server for file changes.

**Review the destination before switching.** A different model can receive
retained messages, tool results, attachments and profile memory on the next
request. The UI asks before changing aliases. Declining leaves everything in
place. A separate chat still uses the same profile memory. Use a separate
profile if you need separate memory. The prompt distinguishes an unknown
previous destination from a changed one. The model and provider labels
omit credentials and private URLs. For a custom endpoint, check the profile
on the computer before confirming.

## Define one model for multiple profiles

Save a single [provider definition](providers.md) in
`~/.config/lingcore/models/review.yaml`. If you set `XDG_CONFIG_HOME` in
the launch environment, use `$XDG_CONFIG_HOME/lingcore/models/` instead.
The file contains the fields that normally go under `llm`. Use a model
and effort values supported by your endpoint.

```yaml
backend: openai-responses
model: ${REVIEW_MODEL}
api_key_env: REVIEW_API_KEY
modalities: [image, file]
timeout: 150
effort:
  select: medium
  options: [low, medium, high]
```

Use the following block in a custom profile. In an existing template,
add just the `review` line under `llm.options` to keep its other choices.
Each profile can choose its own default effort for the same file.

```yaml
llm:
  select: chat
  options:
    chat: {ref: builtin/chatgpt}
    review: {ref: shared/review, effort: high}
```

| Reference | Source |
| --- | --- |
| `shared/review` | Per-user `lingcore/models/review.yaml` above |
| `local/rewrite` | `models/rewrite.yaml` beside the profile configuration, as in [Daily](../profiles/daily/models/rewrite.yaml) |
| `builtin/chatgpt`, `builtin/chatgpt-coding`, `builtin/deepseek` | [Definitions distributed with LingCore](../lingcore/bundled_models/) |

Only the specific aliases in the profile appear in its picker. Choose short
names using letters, digits, dots, hyphens and underscores, starting with a
letter or digit. References name one regular YAML file up to 64 KiB. Nested
references, arbitrary paths, symlinks and extra overrides are rejected.

Put `REVIEW_MODEL` and `REVIEW_API_KEY` in each profile's private `.env`
or in the process environment. The profile's values take precedence.
LingCore reads no `.env` beside a shared definition. Profile loading
expands only the selected primary option. A missing optional model file
or key can be configured later. Keep definitions in trusted directories because they
specify the endpoint that receives requests and credentials.

Run `lingcore doctor -p path/to/copy --all-models` to check `review`
alongside the default. Start a fresh CLI chat with `--model review`
and check the selected effort with `/status`.

For a single shared model use `llm: {ref: shared/review}`. For a collection
of local files use `llm: {select: quick, options: [quick, careful]}`.
You can still write complete inline options or a plain `llm` block.
The auxiliary fields `media_fallback.image`, `output_rewrite.llm` and
`delegation.models.<name>` also accept a single reference. They have their
own settings and remain configured independently of the primary picker.
LingCore loads these definitions when reading the profile. Keep the
referenced files alongside the configuration even for disabled rewriting.

## Reasoning effort

DeepSeek Flash offers `low`, `high` and `max`, starting at `high`.
Both ChatGPT definitions offer `low`, `medium`, `high` and `xhigh`.
ChatGPT starts at `medium` except in Emotional support, which starts at
`xhigh`. Set `LINGCORE_REASONING_EFFORT` in a profile's private `.env`
to change its ChatGPT default. Each saved chat keeps its own choices.

For a definition with an environment-controlled model name, the optional
`effort.when_model` field limits the menu and request parameter to one exact
model name. The bundled DeepSeek definition uses `when_model: deepseek-flash`
so overriding `LINGCORE_MODEL` with another model leaves its effort unset.

Place `effort` alongside `sampling` and omit the corresponding fixed effort
from `sampling`. The selected value must belong to the declared options.
Leave out `effort` for models with a fixed setting or no reasoning control.

| Backend | Effect of a list of effort names |
| --- | --- |
| `openai` | `sampling.reasoning_effort` |
| `openai-responses`, `openai-siwc` | `sampling.reasoning.effort` |
| `anthropic` | `sampling.output_config.effort` |

For an Anthropic model with manual thinking budgets, provide a mapping.
This sets `thinking.type` to `enabled` and uses the selected token budget.
Every budget must be at least 1,024 and less than `max_tokens`.

```yaml
sampling: {max_tokens: 8192}
effort:
  select: short
  options: {short: 1024, long: 4096}
```

## Session behavior and embedding

The first saved message records a fingerprint of the configured model
destination, even for a profile with just one model. Same-profile forks
inherit it. Older chats without a recorded destination and chats whose
single-model destination changed require confirmation before resume.
Check the profile's model and endpoint before approving. LingCore remembers
the approved destination after successful startup. Starting a new chat
leaves the old one untouched.

For profiles with a model picker, the session also remembers its active
alias and the last effort for each model. If a saved alias disappears or
points to a different destination, restore its definition, explicitly
choose another enabled alias or open a new chat. LingCore refuses to
reuse a saved alias for a changed destination.

Switching keeps the conversation, active tools, permissions, session lease
and usage totals. Provider-specific reasoning and signed or encrypted
blocks stay in the original transcript. Requests to a different model omit
those blocks and keep the visible messages and tool-call groups together.
Approving an older chat does not authorize replay of private reasoning
whose origin is unknown. Changing only effort reuses the connection.

Before constructing an agent, a frontend can call
`model_readiness(profile)` from `lingcore.model_readiness`. Use
`asyncio.to_thread` on an event loop. Each result includes an alias, the
backend and a local status (`ready`, `missing_key`, `sign_in` or `invalid`).
Keep the diagnostic hint on the host. Plain model IDs are available for
display when the definition resolves.

Pass `model_start=ModelStart()` to `Agent.from_profile` to check local
readiness at startup. The history check applies even if you omit this
argument. Catch `ModelUnavailable` and use
`await asyncio.to_thread(error.choices, profile)` to find ready options.
When `error.requires_consent` is true, the requested model itself may be
eligible. Otherwise exclude `error.name` from the alternatives.

After the user explicitly approves a ready option, retry with
`model_start=choice.confirmed_start()`. LingCore rechecks the approved
destination under the session lease. Ask again if the destination changed
during setup. Cancelling or failing startup leaves the previous selection
and history intact. Hosts without a confirmation prompt should keep the
saved conversation closed.

A running frontend can read `agent.available_models()`,
`agent.model_readiness()` and `agent.current_model`.
Use the latter's `efforts` to build the active model's picker. Await
`agent.switch_model(name, effort, confirm_history=approved)` between turns.
Pass `True` only after the user agrees to a change of alias. Handle
`ConfigError` by showing the error and retaining the current choice.
A host-supplied `llm=` client is fixed for its lifetime. The host must
ensure its destination matches the profile used for the fingerprint. Use
`async with Agent.from_profile(...)` or call `await agent.aclose()` as usual.
