# LingCore

LingCore is a Python framework for running AI assistants from a terminal,
a chat service or a web app. A **profile** combines a model, instructions,
tools and permissions. You can change what the assistant does by switching
profiles, or build your own with YAML and Markdown.

For example, the coding assistant can trace a bug through a repository,
edit files and run tests. The Daily assistant uses the same runtime to
check your calendar, manage tasks and recall decisions. Its profile leaves
out the shell.

## Try the coding assistant

You’ll need Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).
The default profile uses Sign in with ChatGPT and runs shell commands in
[Bubblewrap on Linux](docs/sandboxing.md). For other setups, see the
[installation guide](docs/getting-started.md) and [model providers](docs/providers.md).

```sh
git clone https://github.com/lllluolingyu/LingCore.git
cd LingCore
uv sync --locked
uv run lingcore siwc login
uv run lingcore doctor -p profiles/coding
uv run lingcore -w . --mode ask
```

To use DeepSeek instead, set `LINGCORE_CODING_BACKEND=deepseek` and supply
`DEEPSEEK_API_KEY` in the shell or `profiles/coding/.env`. Skip the login
step. [Check the model choices](docs/model-selection.md#choose-a-starting-model)
before opening a project. Run `uv run lingcore doctor -p profiles/coding --all-models`
to check both choices locally. To use DeepSeek for one new chat, pass
`--model deepseek` to the CLI with the key available.

Try asking **“How does a user message get from the terminal to the model?
Show me the files involved.”** Here `-w .` selects the LingCore checkout.
Use `-w /path/to/project` for your own project.

Ask mode lets the assistant inspect files and asks you before every shell
command. An approved command can still change files. Use `/mode edit` to
allow direct edits, `/help` to see commands and `/exit` to leave. The
[coding CLI guide](docs/coding-cli.md) covers steering, reviewing changes,
rewinding edits and resuming a conversation.

## Choose a profile

All six templates use [shared model definitions](docs/model-selection.md).
Each profile chooses its own starting model and keeps its own private
settings. In an interactive CLI session, try `/model` and `/effort`.

| Profile | What you can do |
| --- | --- |
| [Coding](profiles/coding/) | Explore a codebase, apply patches and [delegate reviews](docs/workflows-and-superagents.md). |
| [Frontend](docs/frontend.md) | Run a development server and inspect the result in Chromium. |
| [Daily](docs/daily-home.md) | Plan your day, search the web and schedule reminders. |
| [Emotional support](docs/psycho.md) | Talk things through, keep approved notes across chats and verify current facts. |
| [Teaching](docs/skills.md#canvas-and-the-teaching-profile) | Check Canvas courses, assignments and announcements. |
| [Team](docs/workflows-and-superagents.md#run-a-team-service) | Route requests to workers and collect human approvals. |

## Explore further

- [Create a profile](docs/profiles.md) using OpenAI, Anthropic or a local
  OpenAI-compatible server.
- [Add a model to multiple profiles](docs/model-selection.md#define-one-model-for-multiple-profiles)
  and switch models between turns in the terminal, browser or mobile app.
- Connect [Telegram](docs/telegram.md), [Lark or Feishu](docs/lark.md) or
  the [LingChat web app](https://github.com/lllluolingyu/LingChat).
- [Write a tool](docs/skills.md#write-a-tool), [package a plugin](docs/plugins.md)
  or [evaluate an assistant](docs/evaluation.md).
- Browse the [documentation](docs/README.md), [contributor guide](docs/development.md)
  and [changelog](CHANGELOG.md).

## License

LingCore uses the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE).
See Section 2 for exclusions and [NOTICE](NOTICE) for prior licensing terms.
