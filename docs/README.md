# LingCore documentation

Start with [installation and your first session](getting-started.md).
For an overview of the project, see the [repository README](../README.md).

## Run an assistant

| I want to… | Guide |
| --- | --- |
| Choose a starting model or switch providers | [Profile defaults and setup](model-selection.md#choose-a-starting-model) |
| Work on a repository, steer a turn or undo edits | [Coding CLI](coding-cli.md) |
| Choose what commands can run and where | [CLI permissions](coding-cli.md#choose-permissions) and [shell sandboxes](sandboxing.md) |
| Test a web app with a browser and development server | [Frontend development](frontend.md) |
| Manage a calendar, tasks, memories and reminders | [Daily home](daily-home.md) |
| Talk things through and keep personal notes across sessions | [Emotional support](psycho.md) |
| Connect a bot | [Telegram](telegram.md) or [Lark and Feishu](lark.md) |
| Look up Canvas coursework | [Teaching profile](skills.md#canvas-and-the-teaching-profile) |
| Delegate tasks, run a workflow or operate a team service | [Workflows and superagents](workflows-and-superagents.md) |

## Configure and extend

- [Build a notes assistant](profiles.md#create-a-profile) or
  [update an existing profile](profiles.md#update-a-profile-copy). The guide
  covers YAML, environment variables, permissions and optional output rewriting.
- [Model selection](model-selection.md) covers shared model files, reasoning
  effort and switching during a conversation.
- [Model providers](providers.md) covers Chat Completions, Responses, Sign
  in with ChatGPT, Anthropic, local servers and request routing.
- [Context and sessions](sessions.md) explains context limits, compaction,
  SQLite history, forks and ownership.
- [Workspace tools](workspace-tools.md) covers files, attachments, search,
  Git and web access. [Knowledge retrieval](knowledge.md) covers local
  corpora, indexing and optional semantic search.
- [Tools and skills](skills.md) explains authorization, custom tools and
  external coding assistants.
- [Plugins](plugins.md) covers discovery, manifests, hooks, slash commands
  and packaging. See also the [browser and process plugins](frontend.md)
  and [search, clock and calendar plugins](daily-plugins.md).
- [Tracing and evaluation](evaluation.md) covers native suites, evidence,
  replaying grades, comparison and Harbor terminal tasks.

## Contribute

- [Development](development.md) covers setup, tests, checks and packaging.
- [Architecture](architecture.md) follows a turn through the source tree.
- [Runtime invariants](invariants.md) lists the numbered contracts cited by
  the code and tests.
- [Changelog](../CHANGELOG.md) records releases and upgrade notes.
