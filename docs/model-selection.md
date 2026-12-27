# Share models and switch during a chat

A profile chooses which models to offer and which one opens a new chat.
LingCore resolves the settings, checks the selection and keeps it with the
session. Terminal, browser and mobile clients use the same API. Changing a selection
leaves the profile file and other conversations alone.

## Try the controls

In [Coding](../profiles/coding/config.yaml) or
[Emotional support](psycho.md), use `/model` to choose a model and
`/effort` to choose a reasoning level. You can also type
`/model gpt high` or `/effort medium` directly. Use `/status` to inspect
the active configuration. In LingChat and AgentGUI, use the selectors above
the composer. On a paired phone, tap the model name or the effort level
above the message field. The phone shows only the choices offered by the
connected profile. Finish or stop the current turn before changing either setting.

| Profile | New chat by default | Other choice | Environment override for new chats |
| --- | --- | --- | --- |
| Coding | `gpt` | `deepseek` | `LINGCORE_CODING_BACKEND` |
| Daily | `openai` (DeepSeek by default) | `openai-siwc` | `LINGCORE_DAILY_BACKEND` |
| Emotional support | `gpt` | `deepseek` | `LINGCORE_PSYCHO_BACKEND` |

The ChatGPT entries use [Sign in with ChatGPT](providers.md#sign-in-with-chatgpt-for-open-source-use).
The DeepSeek chat entry expects `DEEPSEEK_API_KEY` by default. Each profile
reads its own environment. A listed alternative can require additional setup.
Run `lingcore doctor -p path/to/profile` to check the startup configuration
without making a request.

**Review the destination before switching.** A different model can receive
retained messages, tool results, attachments and profile memory on the next
request. The UI asks before changing aliases. Declining leaves everything in
place. A separate chat still uses the same profile memory. Use a separate
profile if you need separate memory.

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

Use this section in as many profiles as needed. Each profile can choose
its own default effort for the same file.

```yaml
llm:
  select: chat
  options:
    chat: {ref: builtin/chatgpt}
    review: {ref: shared/review, effort: high}
    private: {ref: local/private}
```

| Reference | Source |
| --- | --- |
| `shared/review` | Per-user `lingcore/models/review.yaml` above |
| `local/private` | `models/private.yaml` beside the profile configuration |
| `builtin/chatgpt`, `builtin/chatgpt-coding`, `builtin/deepseek` | [Definitions distributed with LingCore](../lingcore/bundled_models/) |

Only the specific aliases in the profile appear in its picker. Choose short
names using letters, digits, dots, hyphens and underscores, starting with a
letter or digit. References name one regular YAML file up to 64 KiB. Nested
references, arbitrary paths, symlinks and extra overrides are rejected.

Put `REVIEW_MODEL` and `REVIEW_API_KEY` in each profile's private `.env`
or in the process environment. The profile's values take precedence.
LingCore reads no `.env` beside a shared definition. Only the selected
primary option is expanded. A missing optional model file or key can be
configured later. Keep definitions in trusted directories because they
specify the endpoint that receives requests and credentials.

For a single shared model use `llm: {ref: shared/review}`. For a collection
of local files use `llm: {select: quick, options: [quick, careful]}`.
You can still write complete inline options or a plain `llm` block.
The auxiliary fields `media_fallback.image`, `output_rewrite.llm` and
`delegation.models.<name>` also accept a single reference. They have their
own settings and remain configured independently of the primary picker.

## Reasoning effort

The shared DeepSeek Flash definition offers `low`, `high` and `max`, starting
at `high`. Daily's Astra option starts at `medium`. Emotional support starts
at `xhigh`. Set `LINGCORE_REASONING_EFFORT` in a profile's private `.env`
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

The first saved message records the selection. A saved session remembers
its active alias and last effort for each model, including on resume and
same-profile forks. A new session starts from the profile default. If the
saved alias disappears or its configured destination changes, restore the
definition or open a new chat. There is no automatic rerouting on failure.

Switching keeps the conversation, active tools, permissions, session lease
and usage totals. Provider-specific reasoning and signed or encrypted
blocks stay in the original transcript. Requests to a different model omit
those blocks and keep the visible messages and tool-call groups together.
Changing only effort reuses the connection.

A frontend can read `agent.available_models()` and `agent.current_model`.
Use the latter's `efforts` to build the active model's picker. Await
`agent.switch_model(name, effort, confirm_history=approved)` between turns.
Pass `True` only after the user agrees to a change of alias. Handle
`ConfigError` by showing the error and retaining the current choice.
A host-supplied `llm=` client is fixed for its lifetime. Use
`async with Agent.from_profile(...)` or call `await agent.aclose()` as usual.
