# Model providers

Choose a backend in the [profile](profiles.md) with `llm.backend`. The
model name alone does not select a protocol. Each YAML example below is
a replacement for the `llm` section. Substitute a model your account or
server supports. To offer several models, see [shared model definitions
and in-session selection](model-selection.md).

| Backend | API and authentication |
| --- | --- |
| [`openai-siwc`](#sign-in-with-chatgpt-for-open-source-use) | Responses with Sign in with ChatGPT, used by the coding profile |
| [`openai`](#chat-completions) | Chat Completions with an API key or a [local endpoint](#local-servers), the default backend |
| [`openai-responses`](#native-openai-responses) | Responses with an API key |
| [`anthropic`](#native-anthropic-caching-and-thinking) | Native Messages with an API key |

## Sign in with ChatGPT for open-source use

LingCore supports OpenAI's Sign in with ChatGPT flow for locally run
open-source applications. It uses dynamic client registration, PKCE, and a
loopback callback. Credentials are stored under
`~/.config/lingcore/siwc/credentials.json` with owner-only file and directory
permissions. Each installation keeps a stable host ID and saves separate
records for issued account registrations.

Run these commands to connect an account and list its available model slugs.

```bash
lingcore siwc login
lingcore siwc models
```

For the Daily template, set the following in its local `.env` after checking
the model catalog. Adjust the model and effort to suit your account.

```dotenv
LINGCORE_DAILY_BACKEND=openai-siwc
LINGCORE_SIWC_MODEL=gpt-6.3-astra
LINGCORE_REASONING_EFFORT=medium
```

Daily's `llm.select` chooses one complete block from `llm.options` before
expanding that block's variables. The default `openai` option uses the
API-key settings. The `openai-siwc` option uses the selected ChatGPT
account and reuses a [WebSocket connection](#websockets-and-session-routing)
to the OpenAI Responses endpoint, with HTTP fallback. Web search and
optional output rewriting have separate provider settings.

For a profile with a single `llm` block, set the backend and a model from
your account's catalog directly in the YAML.

```yaml
llm:
  backend: openai-siwc
  model: gpt-6.2-sol
```

The SIWC backend streams non-stored requests over HTTPS or WSS at
`api.openai.com/v1/responses`. LingCore continues to execute registered
tools locally. SIWC's documented Responses restrictions are validated in the
profile, and local credentials refresh automatically before expiry. Use
`lingcore doctor` to check the saved account and plan-use consent locally. It
does not refresh tokens or contact OpenAI. Use
`lingcore siwc accounts` to view saved registrations, `lingcore siwc accounts
--select <client-id>` to switch the active registration, and
`lingcore siwc login --account <client-id> --consent` to request plan-use
consent again. `lingcore siwc logout` revokes the selected renewable session
when the revocation endpoint is available and clears its local tokens.

## Chat Completions

For an OpenAI-compatible endpoint, set the model and name the variable
holding your key. Put the actual key in the profile’s private `.env` or
the process environment.

```yaml
llm:
  backend: openai
  base_url: https://api.openai.com/v1
  model: gpt-4o
  api_key_env: OPENAI_API_KEY
```

The [frontend profile](../profiles/frontend/config.yaml) already exposes
these settings as variables. You can put the following in
`profiles/frontend/.env` and follow the [frontend setup](frontend.md).

```dotenv
# profiles/frontend/.env
LINGCORE_BASE_URL=https://api.openai.com/v1
LINGCORE_MODEL=gpt-4o
LINGCORE_API_KEY_ENV=OPENAI_API_KEY   # names the var holding your key
OPENAI_API_KEY=sk-...
```

Set `llm.preserve_reasoning: true` for providers that require
`reasoning_content` on earlier assistant messages during tool use. LingCore
stores the reasoning separately from visible replies and replays an empty
string for messages without it. Leave this off for servers that reject
the field. `llm.stream_usage` requests provider usage on streamed replies.
Disable it if the server rejects `stream_options`.

## Local servers

For a local Chat Completions server such as Ollama or vLLM, use the
server’s URL and a model it serves. This example assumes a server that
requires no authentication and a text-only model.

```yaml
llm:
  backend: openai
  base_url: http://localhost:11434/v1
  model: qwen2.5-coder:7b
  modalities: []
  send_prompt_cache_key: false
```

If adapting the bundled frontend profile through its environment instead,
the profile still requires a value for the variable named by `api_key_env`.

```dotenv
# profiles/frontend/.env
LINGCORE_BASE_URL=http://localhost:11434/v1
LINGCORE_MODEL=qwen2.5-coder:7b
LLY_API_KEY=local
```

Set `llm.modalities: []` in the profile copy to use [text fallbacks](workspace-tools.md#attachments)
for images and PDFs. Set `llm.send_prompt_cache_key: false` if the server
rejects that field.

## Native OpenAI Responses

This configuration selects the native `/v1/responses` API.

```yaml
llm:
  backend: openai-responses
  model: gpt-6.1-sol
  api_key_env: OPENAI_API_KEY
  sampling:
    reasoning:
      effort: high
    max_output_tokens: 32000
```

The default endpoint is `https://api.openai.com/v1`. A custom `base_url` must
support Responses. Existing `backend: openai` profiles keep Chat Completions.
The common `sampling.reasoning_effort` and `sampling.max_tokens` (or
`max_completion_tokens`) aliases are translated. Conflicting native values
are rejected. Other sampling options use the Responses API's names.

LingCore sends `store: false` and replays completed output items from local
conversation history, including encrypted reasoning and function calls in
their original order. This state survives session resume, follows local
rollback/compaction, and is excluded from trace content. `preserve_reasoning`
is not required for this native replay. API-side continuation through
`previous_response_id` or `conversation` is not used. Registered tools retain
their optional arguments (`strict: false` unless explicitly specified).

The stream assembles text in output-item and content-part order. A gateway that
finishes with an empty output list can supply the completed items through
`response.output_item.done`. LingCore verifies the sequence before running tools.

Streaming supports text/refusals, function tools, images/PDFs, and reported
input/output/cache/reasoning usage. Output limits discard the entire tool
batch and preserve the incomplete-response diagnostic. Hosted OpenAI tools
are not registered by this backend. `stream_usage` controls Chat Completions'
usage request. Responses usage is read from its terminal response.
See the official [reasoning-state guidance](https://developers.openai.com/api/docs/guides/reasoning)
and [function-calling guide](https://developers.openai.com/api/docs/guides/function-calling).

## WebSockets and session routing

The bundled `coding` profile enables both settings below. To enable them in an
existing `openai-responses` or `openai-siwc` profile, add the two settings to
its `llm` block and keep the current model and credentials.

```yaml
llm:
  backend: openai-siwc
  model: gpt-6.2-sol
  transport: websocket
  send_session_id: true
```

`transport` defaults to `http`. In [WebSocket mode](https://developers.openai.com/api/docs/guides/websocket-mode),
each Responses client reuses one connection across tool calls and turns.
Keep the usual `https://` or `http://` base URL. LingCore derives the
`wss://` or `ws://` address and checks credentials before each connection
attempt. Each request includes the full retained history with `store: false`.

If the endpoint doesn't support the upgrade, the WebSocket proxy is invalid,
or SOCKS support is unavailable, the client falls back to HTTP before
sending the request. Subsequent requests use the HTTP client's proxy settings.
A dropped or stalled stream runs through the usual `stream_retries` policy
on a fresh connection. Stop discards the interrupted socket.

`send_session_id` defaults to `false` and works independently on all backends.
Enabling it sends the LingCore session ID in the `x-session-id` HTTP header or
WebSocket handshake. Resuming a saved session reuses the ID. Without a saved
session or an explicit ID, LingCore generates one per agent. Vision and
output rewriting clients opt in separately. Enable this only for endpoints
you want to receive the ID.

Gateways can use the header for routing. Cache hits still depend on the
provider and a [matching prompt prefix](https://developers.openai.com/api/docs/guides/prompt-caching).
`send_prompt_cache_key` separately controls the JSON field for Chat Completions
and API-key Responses. When both settings are enabled, they use the same
session ID. Leave `send_prompt_cache_key` off for SIWC.

If you construct a client directly, pass `session_id="..."` to set the header
and call `await client.aclose()` when finished. An agent closes clients that
it builds from a profile. Callers retain ownership of injected clients.

## Native Anthropic, caching, and thinking

Select `backend: anthropic` to use the native Messages API. Its default endpoint
is `https://api.anthropic.com`. Set `base_url` explicitly for a compatible proxy.

Prompt caching is enabled by default (`llm.prompt_caching: true`). The adapter
places explicit five-minute `cache_control` breakpoints on the last tool
definition, the system prompt, and the last two user/tool-result turns. Keeping
the previous turn's breakpoint lets large parallel tool batches reuse the
previous cache entry beyond the normal 20-block lookup window. This uses at
most four breakpoints and leaves signed thinking blocks unchanged.

Set `llm.prompt_caching: false` to disable these default markers for a proxy
that rejects them. Native `sampling.cache_control` (or its `extra_body`
equivalent), explicit block-level markers, and `extra_body` overrides of tools,
system, or messages take precedence over the default policy. For example,
`sampling.cache_control: {type: ephemeral, ttl: 1h}` selects Anthropic's automatic
one-hour caching on endpoints that support it. `llm.send_prompt_cache_key`
applies only to OpenAI.

A first request writes the cache. Subsequent requests can read it while the
prefix remains identical. Cache hits still depend on the provider/proxy
honoring the markers, the model's minimum cacheable length, and the cache TTL.
Changing tools or the system prompt, or compacting history, invalidates affected
prefixes. Check `UsageReported.usage.cached_input_tokens` for reported cache
reads. See [Anthropic's prompt-caching documentation](https://platform.claude.com/docs/en/build-with-claude/prompt-caching).

Use the following settings for a model that supports adaptive thinking.

```yaml
llm:
  backend: anthropic
  model: claude-sonnet-4-6
  api_key_env: ANTHROPIC_API_KEY
  preserve_reasoning: true
  sampling:
    max_tokens: 16000
    thinking:
      type: adaptive
      display: summarized
      block_binding:
        prefix_mismatch_behavior: drop_block
    extra_headers:
      anthropic-beta: thinking-binding-controls-2026-08-01
```

The binding control and matching beta header let Anthropic drop stale thinking
after prompt/tool changes or history trimming. Keep both settings for models
with prefix-bound thinking: LingCore's skill activation and context compaction
can change earlier context, and omitting these controls can then cause a 400.
See [Anthropic's preserved-thinking guidance](https://platform.claude.com/docs/en/build-with-claude/preserved-thinking).

For models that support manual extended thinking, use
`thinking: {type: enabled, budget_tokens: 10000}` instead. Set `max_tokens` high
enough for both thinking and the answer. Mode availability and budget rules
depend on the model. See [Anthropic's thinking documentation](https://platform.claude.com/docs/en/build-with-claude/thinking).

Returned thinking signatures and redacted blocks are always preserved in order
through tool calls and saved sessions, including when a model thinks by default.
`preserve_reasoning: true` additionally stores readable thinking in
`Message.reasoning_content` and streams it as `LLMChunk.reasoning_delta` to direct
client callers. The agent keeps this separate from reply text. Use
`sampling.thinking` to enable thinking.
Provider-reported thinking tokens appear in `UsageReported.usage.reasoning_tokens`.

## Retries and incomplete replies

`llm.max_retries` (default 10) covers transient failures while opening
a request. `llm.timeout` (default 120 seconds) limits inactivity during
an attempt. A long response can keep streaming as long as data arrives.
`llm.stream_retries` (default 3) covers interruptions after streaming
starts. The loop discards the unfinished attempt, emits `StreamRetry`
and backs off before requesting a new response.

A provider output or context limit ends the turn. LingCore runs the
output guardrail on the partial text, saves the guarded result with
`finish_reason` and discards the entire incomplete tool batch. The CLI
and web history show the warning, provider hints and the number of calls
dropped. Review the partial reply before continuing or adjusting the
[context budget](sessions.md). Transport retries do not apply to these limits.

[Documentation index](README.md)
