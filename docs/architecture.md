# Architecture

LingCore assembles one async `Agent` from a profile and exposes a stream
of events. The same loop serves the CLI, chat channels, web frontends,
workers and evaluations. The [numbered invariants](invariants.md) describe
the contracts between those components.

## Run a turn from Python

This example uses the [notes profile](profiles.md#create-a-profile).
It returns the final answer or raises an exception on a turn error.
After configuring the provider, call `await ask(question)` from an async
function in your application.

```python
from __future__ import annotations

from contextlib import aclosing

from lingcore.agent import Agent
from lingcore.config import AgentProfile
from lingcore.events import Error, Final


async def ask(question: str) -> str:
    profile = AgentProfile.load("my-agent")
    async with (
        Agent.from_profile(profile) as agent,
        aclosing(agent.run(question)) as turn,
    ):
        async for event in turn:
            if isinstance(event, Final):
                return event.content
            if isinstance(event, Error):
                raise RuntimeError(event.message)
    raise RuntimeError("Turn ended without an answer")
```

`aclosing` closes the turn before the agent even when the loop returns
early. The [session driver](../lingcore/io/base.py) uses the same pattern.
An embedding application can inject a client, confirmation callback,
session store, execution budget or trace recorder. The application owns
injected clients and any store it opens. Use `open_store` and pass
`session_store` and optional `session_id` for [persistent history](sessions.md).
For interactive frontends, `run_session` handles event delivery and the
[Stop handshake](invariants.md#3-frontend-events-and-cancellation).

## Follow a request

1. **Choose a profile.** [`__main__.py`](../lingcore/__main__.py) selects
   a command. [`config.py`](../lingcore/config.py) and
   [`_profile_env.py`](../lingcore/_profile_env.py) load the YAML and scoped
   environment. [`model_catalog.py`](../lingcore/model_catalog.py) resolves
   the selected model definition and effort.
   [`model_readiness.py`](../lingcore/model_readiness.py) checks local access
   for the CLI, browser and mobile hosts. [`doctor.py`](../lingcore/doctor.py)
   can inspect all choices without constructing an agent. [`profiles.py`](../lingcore/profiles.py) owns
   template initialization and state paths.
2. **Assemble the agent.** [`agent.py`](../lingcore/agent.py) exposes
   `Agent.from_profile`. [`_agent/profile.py`](../lingcore/_agent/profile.py)
   selects clients, loads extensions, derives the tool registry, constructs
   context and attaches the optional session. [`io/_cli/launch.py`](../lingcore/io/_cli/launch.py)
   owns CLI session selection and replacement.
   [`_agent/models.py`](../lingcore/_agent/models.py) restores and switches
   the active model within a session. [`_agent/clients.py`](../lingcore/_agent/clients.py)
   constructs and tracks the model clients.
3. **Accept input.** [`_agent/run.py`](../lingcore/_agent/run.py) opens a
   checkpoint, usage tally and trace. [`_agent/iteration.py`](../lingcore/_agent/iteration.py)
   handles local [session controls](../lingcore/_agent/controls.py) or
   screens input through [guardrails](../lingcore/guardrails.py), runs
   admission hooks and prepares attachments. An optional post-conversion
   hook checks derived text before publication. [Upload tracking](../lingcore/_sessions/uploads.py)
   binds workspace copies to committed message sequences.
4. **Build a request.** [`composer.py`](../lingcore/composer.py) assembles
   prompt layers for each iteration. [`context.py`](../lingcore/context.py)
   and [`compaction.py`](../lingcore/compaction.py) budget history and tool
   schemas. [`permissions.py`](../lingcore/permissions.py) supplies
   host-selected CLI policy and a separate Auto reviewer.
5. **Stream and dispatch.** The provider client yields `LLMChunk` values.
   [`_agent/dispatch.py`](../lingcore/_agent/dispatch.py) checks each tool
   against the batch’s permissions. [`_agent/batch.py`](../lingcore/_agent/batch.py)
   owns running tasks and progress events. Completed results enter context
   together before the next iteration.
6. **Finish or stop.** A complete tool-free draft can pass through
   [`output_rewrite.py`](../lingcore/output_rewrite.py) before the output
   guardrail. Custom policies also check tool preambles and partial replies
   before releasing text or storing it for replay. [`_agent/lifecycle.py`](../lingcore/_agent/lifecycle.py)
   handles commit, rollback, steering, statistics and cleanup.
   [`events.py`](../lingcore/events.py) defines what frontends receive.

## Messages, providers and state

| Area | Source and responsibilities |
| --- | --- |
| Messages | [`message.py`](../lingcore/message.py) defines `Message`, `ToolCall`, `ToolResult`, `Attachment`, `UserInput` and wire rendering. [`media_types.py`](../lingcore/media_types.py) contains stdlib-only validation rules. |
| Attachments | [`media.py`](../lingcore/media.py) classifies and constructs payloads. [`ingest.py`](../lingcore/ingest.py) stages copies. [`modality.py`](../lingcore/modality.py) prepares PDF or vision fallbacks once. |
| Model clients | [Chat Completions](../lingcore/llm.py), [Responses](../lingcore/llm_responses.py) and [Anthropic](../lingcore/llm_anthropic.py) own SDK behavior. [`siwc.py`](../lingcore/siwc.py) handles account credentials. [`llm_payload.py`](../lingcore/llm_payload.py) bounds requests. |
| Usage | [`usage.py`](../lingcore/usage.py) tracks reported tokens and timing. [`_agent/metrics.py`](../lingcore/_agent/metrics.py) aggregates branch-local usage and compaction data. |
| History | [`sessions.py`](../lingcore/sessions.py) exposes `SessionStore` and `SessionContext`. [`_sessions/`](../lingcore/_sessions/) handles SQLite, events, snapshots, forks, cross-profile discovery and file checkpoints. [`session_leases.py`](../lingcore/session_leases.py) fences stale owners. |
| Prompt state | [`world.py`](../lingcore/world.py) stores approved runtime observations. [`core_memory.py`](../lingcore/core_memory.py) selects memory entries. [`todos.py`](../lingcore/todos.py) validates and renders the live checklist. |

## Tools and extensions

[`tools/__init__.py`](../lingcore/tools/__init__.py) defines `@tool`,
`ToolRegistry`, `ToolPolicy` and `ToolContext`. [`skills.py`](../lingcore/skills.py)
and [`plugins/`](../lingcore/plugins/) discover contributions, validate
registrations and construct per-agent hooks. See [tools and skills](skills.md)
and [the plugin API](plugins.md).

- [Builtins](../lingcore/tools/builtin/) use [path helpers](../lingcore/paths.py)
  for confinement and [tool options](../lingcore/tool_options.py) for
  shared policies. [`changes.py`](../lingcore/changes.py) reconciles
  completed writes with [bounded observations](../lingcore/_workspace_scan.py).
  [`rewind.py`](../lingcore/rewind.py) checks the workspace before restoring.
- [`sandbox_config.py`](../lingcore/sandbox_config.py) validates policy.
  [`sandbox.py`](../lingcore/sandbox.py) owns process supervision with
  [Bubblewrap](../lingcore/_sandbox_bubblewrap.py),
  [OCI](../lingcore/_sandbox_oci.py) and a [cleanup watchdog](../lingcore/_sandbox_watchdog.py).
  [`outer_agents.py`](../lingcore/outer_agents.py) shares CLI supervision
  and persistent aliases between external coding skills.
- [`knowledge.py`](../lingcore/knowledge.py) defines embedding and reranking
  providers. The [knowledge tool](../lingcore/tools/builtin/knowledge.py)
  delegates corpus traversal, indexing and retrieval to
  [`_knowledge/`](../lingcore/tools/builtin/_knowledge/).
- [Bundled plugins](../lingcore/bundled_plugins/) own feature-specific
  hooks and tools. [`timezones.py`](../lingcore/timezones.py) supports the
  [clock and calendar](daily-plugins.md). [`background.py`](../lingcore/background.py)
  queues bounded events for frontends that opt into automatic turns.

## Frontends and services

- [`io/base.py`](../lingcore/io/base.py) defines the `Frontend` protocol
  with `read_input`, `render` and `confirm`. [`io/cli.py`](../lingcore/io/cli.py)
  and [`io/_cli/`](../lingcore/io/_cli/) provide the editor, streaming
  rendering, approvals, steering, commands and history.
- [Telegram](../lingcore/integrations/telegram/) and
  [Lark](../lingcore/integrations/lark/) isolate chat SDKs, conversation
  state and delivery from the agent. [`home/`](../lingcore/home/)
  coordinates Daily principals, the console, tasks, episodes and scheduling.
  [Home status](../lingcore/home/status.py) reads scheduler progress and
  queue counts. [Home activity](../lingcore/home/activity.py) lets a host
  wait for console turns and deliveries before shutdown. LingChat owns
  desktop service management and combines those checks with its live
  connections and local model settings.
- [`delegation/`](../lingcore/delegation/) handles roles, worker permissions,
  isolated workspaces, approval routing and retention.
  [`workflows/`](../lingcore/workflows/) validates definitions and manages
  replay. [`superagent/`](../lingcore/superagent/) owns ticket state,
  policy, delivery and approval sources. See [operator and workflow guidance](workflows-and-superagents.md).

## Execution and evaluation

[`execution.py`](../lingcore/execution.py) drives scripted or injected
frontends through the usual session loop. Each admission checks every
ancestor budget. Reported usage charges each request ID once per level,
including late usage. In-flight requests can exceed a token threshold.
The earliest inherited deadline wins. Timer expiry and deadline admission
both produce `timed_out`. External cancellation propagates after cleanup.
Only the CLI translates cancellation into exit code 130.

[`tracing/`](../lingcore/tracing/) creates local JSONL journals, records
spans once and instruments requests across model roles. Metadata is the
default. Opt-in redacted content uses a byte-bounded buffer with truncation
markers. Prompt and tool schemas are captured when sanitized content changes.
Keep raw secrets and opaque provider state out of traces.

The [evaluation package](../lingcore/evaluation/) separates plan identity,
execution and grading. [`identity.py`](../lingcore/evaluation/identity.py)
measures prompt and tool schemas with offline clients.
[`lock.py`](../lingcore/evaluation/lock.py) detects plan drift before a job
starts. [`jobs.py`](../lingcore/evaluation/jobs.py) owns immutable attempts
and recovery. [`regrade.py`](../lingcore/evaluation/regrade.py) and
[`compare.py`](../lingcore/evaluation/compare.py) work from saved evidence
and ledgers. See [tracing and evaluation](evaluation.md) for commands.

[Harbor support](../lingcore/evaluation/harbor/) uses a bounded JSON
protocol over a private Unix socket to the [separate bridge](../adapters/harbor-bridge/README.md).
The two packages check protocol fixtures independently. Keep model
credentials, the trial ledger and tool registration on the LingCore side.
`ProtocolFailure` is a runner control signal and must propagate through
tool error handling.

[Documentation index](README.md)
