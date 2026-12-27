# Workflows and superagents

The coding profile supports ad hoc subagents and named workflows. Workers use
ordinary Agents with inherited guardrails, sandbox settings, profile environment, enabled
hooks, and shared ancestor budgets. Role definitions only narrow authority.

## Run and inspect work

```sh
lingcore -p profiles/coding --workspace /path/to/project
# In the interactive frontend: /workflows lists definitions and recent runs.
lingcore run start review-changes -p profiles/coding --args '{"focus":"concurrency"}'
lingcore run list -p profiles/coding
lingcore run show r-... -p profiles/coding
lingcore run resume r-... -p profiles/coding
lingcore run continue w-... -p profiles/coding
lingcore run continue w-... -p profiles/coding --prompt 'Inspect the remaining case'
lingcore run prune -p profiles/coding
lingcore --list-sessions --all -p profiles/coding
```

For direct CLI workflow runs, set the profile's workspace or `LINGCORE_WORKSPACE`
first. `run start` accepts `--session` to attach an existing parent. Resume and
continuation attach the recorded parent and respect its session lease.

The bundled `review-changes` workflow admits at most 40 workers: three reviewers,
up to four findings each, three independent skeptics per finding, and one writer.
Reviews and verification form a pipeline. The writer receives only findings that
survive the vote. Failed and dropped results are counted in the run result.

Roles live in `roles/*.yaml`, with an optional matching Markdown persona. The
coding profile ships `explorer`, `reviewer`, `skeptic`, and `writer`. The `general`
role is always available. Roles select tools, workspace, model alias, static skills, context
layers and tighter limits. Workers inherit the parent model at launch unless
the role or workflow selects an alias from `delegation.models`. That list
is separate from the interactive `llm.options`. Roles cannot specify
endpoints or remove inherited policy.
The effective tool set is the intersection of the role, the delegating batch's
current authorization, and any requested narrowing. Skills cannot enlarge it.

For example, merge this into your profile and set `model: review` in
`roles/reviewer.yaml` to use the same [bundled model](model-selection.md)
for every reviewer. This role will send its context to DeepSeek even
when the parent uses ChatGPT. Supply `DEEPSEEK_API_KEY` to the profile
and run `lingcore doctor` with the profile path before starting the workflow.

```yaml
delegation:
  models:
    review: {ref: builtin/deepseek}
```

### Delegate independent tasks

`spawn_agent` starts a worker and returns an `agent_id` after admission. Give
it a self-contained `message`. Optionally select a role with `agent_type`, label
the assignment with `task_name`, or narrow the role with `tools`. For example,
these arguments start a read-only worker in the shared workspace.

```json
{
  "agent_type": "explorer",
  "message": "Trace how a stopped turn is rolled back. Return file references."
}
```

Continue working, then pass outstanding IDs to `wait_agent` in `agent_ids`.
It returns all finished reports as soon as any is ready. A timeout leaves
workers running. Remove finished IDs before waiting again. Use `interrupt_agent`
to stop one worker early. The parent cancels unfinished workers when its turn
ends, including in headless sessions. The agent ID identifies the run. Its
report includes the `worker_id` for a saved-session follow-up.

`delegate` accepts `prompt`, optional `role`, `label`, `output` (a bounded JSON
schema or configured schema name), `tools`, `workspace`, and `background`.
`delegate(continue_worker="w-...", prompt="...")` resumes the retained worker session under the intersection of
its recorded and current authority. Workers can finish with a plain reply.
Structured results use `submit_result`, and blocked results require one concrete
question. Workers can list relative paths in `submit_result.artifacts` for the
host to retain and hash bounded copies.

## Isolation, limits and recovery

- `shared`: parent workspace; write-capable workers serialize.
- `frozen`: one read-only input capture per run. Network and write tools are refused.
- `snapshot`: independent Git clone with no hardlinks or alternates, including
  bounded parent dirty/untracked state. The retained patch contains only worker
  edits. Host-owned metadata outside the worker directory builds the patch; worker
  Git configuration is never executed by the host. The builtin `git` tool also
  uses a bounded metadata copy without repository configuration or helpers.
  Tracked symlinks are skipped and reported at capture. Symlinks created by a worker
  explicitly fail patch finalization. Unborn Git repositories are supported.
  On Linux, Git opens snapshot directories through procfs. On macOS, a child
  process enters the opened directory by file descriptor before starting Git.
  Unsupported platforms fail closed. Non-Git workspaces use a confined
  copy. Patches are never auto-applied.
- `scratch`: an empty retained worker directory.
- `ticket`: host-only persistent superagent workspace.

Defaults are depth 1, eight direct delegates per turn, 50 workers per run,
four concurrent workers, 2,000 model requests, 3,600 seconds, and a stopping
threshold of one million reported tokens. Provider usage arrives after requests,
so in-flight requests can overshoot the token threshold. `usage_missing: stop`
stops further admission when usage is unavailable. Own-agent context and worker
spend are displayed separately. Larger or high-risk runs ask for confirmation.
The risk floor includes core mutation tools, scoped tool metadata, and configured
skill risk declarations, even for a single worker.
Worker confirmations are labelled and serialized; they never offer a new
session-wide allow rule. Background confirmation requires a frontend that opts in.
Lark, Telegram and LingChat support idle confirmations and run completion delivery;
the CLI declines worker confirmations while a run is in the background.

The [session store](sessions.md) records runs, node attempts, worker lineage
and usage in tables introduced in schema v4. Stop/Edit
cancels affected work and detaches its run without deleting it. Forks do not copy
runs; an inherited run reference is readable but cannot be resumed from the fork.
Worker sessions are hidden from the ordinary session list. Startup marks orphaned
work interrupted. Retention defaults to 30 days and 500 runs; live and interrupted
runs are protected. Shared continuation artifacts remain until their referencing
runs can be removed.
Pruning is scoped to the recorded workspace. Legacy records without a recorded
workspace are retained rather than deleting journals whose artifacts cannot be located.

Workflow resume requires confirmation. Node keys include local semantics,
rendered prompts, dependency **values**, role/model/schema/context and frozen
input revision. Pure/frozen results with intact artifacts can be reused; live
readers rerun. A started effecting node never executes again in the same run:
unchanged completed results are recorded, while changed/incomplete nodes block
their consumers. Independent branches can proceed. Prior usage and admission
counts remain charged. Altered frozen input requires a new run.
Declining resume leaves the prior status intact. The confirmation shows previous
live readers, cache candidates, and a conservative upper bound on live work;
dependency changes are resolved during execution. Results include
`parent_workspace_changed` (`null` when the comparison is unavailable). Frozen
input verification runs off the event loop and is shared by all workers in a run.
Cache context follows worker persona, configured memory, static skills and plugin
prompts. Plugins without hooks do not globally disable reuse; hooks with undeclared
dependencies remain conservatively non-reusable. Artifact retention and verification
stream bounded chunks off the event loop.

## Write a workflow

Save named YAML workflows under `<profile>/workflows/` or set `workflows.dir`
to another profile-relative directory. The following example uses the
[explorer role](../profiles/coding/roles/explorer.yaml) from the coding
profile. Save it as `workflows/trace.yaml` inside a copy of that profile.

```yaml
name: trace
description: Trace one feature through source files and tests.
inputs:
  type: object
  required: [topic]
  properties:
    topic: {type: string, maxLength: 200}
limits:
  max_agents: 2
steps:
  - id: traces
    map:
      over: [implementation, tests]
      as: area
      stages:
        - agent:
            role: explorer
            prompt: "Trace ${inputs.topic} in the ${area}. Cite file paths."
result: ${traces}
```

After setting the workspace, check the profile and run the workflow.

```sh
lingcore doctor -p ./my-coding
lingcore run start trace -p ./my-coding --args '{"topic":"steering"}'
```

### Steps and data

Each step has one operation and optional `id`, `phase` and `when` fields.
Give steps unique IDs to refer to earlier results. Declare phase titles
under `phases`. A false `when` returns null. The final `result` defaults
to the last step’s value.

`${path}` looks up a value by name, field or list index. Use `${inputs.topic}`,
`${request}`, `${prev}` or `${traces[0]}`. A standalone reference preserves
the value’s type. Embedded references substitute text, encoding non-string
values as JSON. There is no expression evaluation. The budget exposes
`remaining_tokens` and `agents_left`.

| Operation | Behavior |
| --- | --- |
| `agent` | Give a worker a `prompt` and optional `role`, `label`, `model` alias, `tools`, `workspace` and `output` schema. `repeat` runs 1–5 copies. |
| `map` | Run `stages` for each item in `over`. `as` names the item and `index` is zero-based. A null stage drops the item. The output keeps input order. |
| `parallel` | Run independent steps with distinct IDs and return an object keyed by those IDs. |
| `loop` | Run `steps` for up to `max_rounds`, collecting `collect.from` into `acc`. Optional controls include `dedupe_by` and stopping rules for dry rounds, count or remaining budget. |
| `keep` | Return `value` when the `if` predicate holds, otherwise null. |
| `transform` | Apply one of `flatten`, `count`, `take`, `filter`, `pick` or `dedupe`. |
| `log` | Emit progress and retain the previous result. |
| `workflow` | Invoke a named child with optional `args`. Only one level of child workflows is allowed. |

Predicates support `nonempty`, `equals`, `count_at_least`, `votes` and
`not`. Use `schemas` to name bounded [result schemas](../lingcore/delegation/schema.py)
or specify one inline in `agent.output`. The
[review example](../profiles/coding/workflows/review-changes.yaml) shows
structured findings, voting and conditional reporting.

### Validation and limits

The [validator](../lingcore/workflows/spec.py) checks references, schemas,
roles, model aliases and the maximum worker count before execution.
A workflow can only tighten the profile’s limits. The expanded workflow
allows at most 64 steps with up to four levels of step nesting. A map
defaults to 100 items. Use `max_items` or a bounded input schema to make
the worker count predictable. Repeated calls and every possible retry
count toward the bound. Only `retry_on: [provider_transient]` is supported,
with up to two retries. Workers that can cause side effects cannot retry.

### Plugin workflows

Plugins may declare a `workflows` directory containing YAML or trusted Python
workflows. Python modules execute only for explicitly enabled plugins. Import
`workflow` and `WorkflowAPI` from `lingcore.workflows`; use `agent`, `parallel`,
`pipeline`, `phase`, `log`, and `workflow`. Runtime admission still enforces the
caps. Python resume restarts orchestration with prior spend charged and is refused
once any effecting worker has started.

## Run a team service

Initialize a writable [Team profile](../profiles/team/config.yaml).
For a wheel installation, include the `lingcore[lark]` extra.

```sh
lingcore profile init team --destination ./my-team
```

Use [the template](../profiles/team/.env.example) to configure
`my-team/.env` or export these settings under the service account.

1. Supply `DEEPSEEK_API_KEY` for the default `deepseek` choice. To use
   ChatGPT, set `LINGCORE_TEAM_BACKEND=gpt` and run `lingcore siwc login`
   as that account. The router and bundled worker roles use the selected
   model. Choose a provider approved for incoming requests and ticket files.
2. Set `LARK_APP_ID`, `LARK_APP_SECRET`, `TEAM_REQUESTER` and `TEAM_APPROVER`.
   The last two are app-scoped user IDs. Review `my-team/lark.yaml`,
   including the [domain](lark.md#install-and-run) and allowlists.
   The default domain is Feishu. Set `domain: lark` for international Lark.
3. Review the ticket workspace and sandbox, then run the offline check.
   Start the service only when the settings are ready.

```sh
lingcore doctor -p ./my-team
lingcore superagent start -p ./my-team
```

Check `lingcore superagent status -p ./my-team` in another terminal.
The service requires a fail-closed Bubblewrap or OCI shell sandbox. Host shell execution
is refused at startup and by doctor. The optional `executor.prepare` command runs
inside that sandbox before the executor; an interrupted/failed preparation is
retained for inspection and is not blindly repeated.

The pure domain engine is the only writer of tickets, immutable mandates,
assignments, approvals and effect decisions. SQLite commits decisions and their
outbox effects together. Delivery retries use backoff and preserve per-ticket
order for each recipient. Unreachable approvers do not block delivery to other
approvers. Idle checks do not rewrite state; changed commands update only changed
projection rows. Status exposes repeated failures. A service lock prevents two routers from
owning the same store. Restart ends interrupted assignments, waits for worker
session leases, and resumes their retained conversation with a recovery note.
Router turn rollback cannot cancel ticket runs. Follow-ups reach the executor at
its next turn boundary, or queue a follow-up assignment if it has just finished.
Progress reports never replace a final result. The default router has no file tools.
The router session ID survives restarts, including recovery of older ticket-run
records. Terminal or superseded launch effects settle without retries; intentional
stops remain distinct from host interruption. Final reports produce one delivery.

Service retention defaults to 30 days, 1,000 closed tickets, and 10,000 history
entries (`retention_days`, `max_closed_tickets`, and `max_history` under
`superagent`). Active work, pending effects and unanswered questions remain
protected. Rejected message bodies are not stored; event IDs use a bounded
deduplication window. Completed effects, evaluations and unreferenced triggers
are pruned along with their database projections.

Sources normalize transport-authenticated actor IDs and external event IDs.
Allowlisted actors, bot exclusion, and `off`/`observe`/`auto` policy are checked
before routing. `observe` admits addressed requests. `auto` can admit unaddressed
messages only through configured rules, using the observer role or a matching
rule's role. Rule changes invalidate inferred mandates.

The executor's requested tools must fit the profile. Tools outside the router's
dispatch snapshot require an exact per-ticket approval from a configured human
approver. A chat message saying “approved” cannot grant them. Approval cards bind
a nonce, source conversation, tool set, and mandate digest. Pending approvals hold
no executor slot; denial and expiry end blocked. Three ordinary slots and one
human-follow-up slot are the defaults. Background processes retain their slot for
up to 1,800 seconds, then hand back a concrete question and are reaped.
Cards are sent directly to `policy.approvers`, with a distinct nonce for each
recipient. `policy.approval_source` can select an enabled Lark or Telegram source
for approvals from another source. Telegram approvers must have opened a chat with
the bot. Shell policy approval covers the sandboxed tool's own confirmation;
plugin requests for additional consent remain denied in unattended execution.
Host approval APIs can narrow a requested extra-tool set; subsequent execution stays
within that selection and current role/policy limits. A successfully delivered card
without a conversation receipt is retained for panel action and never resent merely
to obtain the receipt. Its unbound transport buttons cannot grant authority.

## Additional sources and the panel

Configure sources under `superagent.sources`. Each has `enabled`, `allowlist`,
`bots`, optional `config`, `interval_seconds`, and source-specific `options`.

- **Lark:** reuses `lark.yaml` and the existing SDK transport. The actor is an
  app-scoped open ID. Group admission still follows the channel's chat allowlist;
  the service applies its own addressed/automatic routing gate.
- **Telegram:** reuses `telegram.yaml` credentials with polling transport. Actor
  IDs are numeric strings. Inline-button approvals use the authenticated callback
  sender. The ordinary per-user Telegram bridge remains a separate mode.
- **Schedule:** interval ticks are checkpointed. Options include `name`, `prompt`,
  `requester`, `channel`, and `chat_id`. The configured requester must be allowlisted.
- **GitHub:** explicitly enable `plugins: [github]`. Set `options.repository` to
  `owner/repo`, `bot_login`, and optionally `token_env` (default `GITHUB_TOKEN`).
  The first poll establishes a cursor without routing historical comments.
  Issue/PR comments are then polled with durable, paginated recovery;
  oversized backlogs fail without advancing the cursor. Replies use effect markers
  for retry deduplication. Configure `policy.approval_source` to deliver requests
  to approvers through Lark or Telegram; the panel also supports approvals. The adapter uses
  the documented [GitHub issue-comment API](https://docs.github.com/en/rest/issues/comments).

Run LingChat against the same team profile to see “Needs a person”. Its existing
per-launch authentication token protects the panel. `superagent.panel_actor`
binds that authenticated operator to a configured approver; request bodies cannot
choose an actor. The panel shows pending tools and original questions, supports
exact approval/denial and replies, and displays repeated delivery failures.
A panel transaction validates against the service's latest published authority,
including environment binding, rather than the ticket's old authority snapshot.
Launch always revalidates current authority again.
A server started with authentication disabled cannot use these endpoints.

Tests use scripted models, SDK event doubles, and mocked HTTP responses. Real
provider credentials, channel credentials and a functioning sandbox are needed
for deployment; the test suite does not send messages to live services.

[Documentation index](README.md)
