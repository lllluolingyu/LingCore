# Getting started

LingCore requires Python 3.11 or later. Choose a checkout to work on
LingCore itself or an installed wheel to keep your profiles in user state.
Both use the same [profile format](profiles.md).

## From a checkout

Install [uv](https://docs.astral.sh/uv/) and run these commands.

```sh
git clone https://github.com/lllluolingyu/LingCore.git
cd LingCore
uv sync --locked
uv run lingcore profile list
```

You can use the profiles in [profiles/](../profiles/) directly. Throughout
the guides, prefix `lingcore` with `uv run` when working from a checkout.

## From an installed wheel

Install the wheel in your Python environment. Then initialize the default
profile once.

```sh
lingcore profile list
lingcore profile init coding
```

The wheel contains immutable templates. Initialization copies the selected
template into a writable directory and refuses to overwrite an existing
destination. The CLI prints the new path. The installed default is
`profiles/coding` under the LingCore state directory.

| Platform | Default state directory |
| --- | --- |
| Linux | `$XDG_STATE_HOME/lingcore` or `~/.local/state/lingcore` |
| macOS | `~/Library/Application Support/LingCore` |
| Windows | `%LOCALAPPDATA%\LingCore` |

Set `LINGCORE_STATE_HOME` in the launching environment to override the
state directory. This also changes which [CLI session index](coding-cli.md#resume-across-profiles)
you see. Use `profile init daily --name personal` for a named copy or
`profile init daily --destination ./my-daily` for an explicit directory.
Select that directory with `-p`. See [upgrading Daily](daily-home.md#upgrade-a-daily-copy)
to update an existing copy.

## Connect a model

The [coding profile](../profiles/coding/config.yaml) uses Sign in with
ChatGPT. Sign in and check that your account lists the configured model.

```sh
lingcore siwc login
lingcore siwc models
lingcore doctor
```

If you prefer an API key or a local server, use the
[provider examples](providers.md) in a [custom profile](profiles.md#create-a-profile)
and run `lingcore doctor -p /path/to/profile`. Only settings referenced in
the selected YAML affect its model.

`doctor` checks configuration, variable names and sources, example coverage,
plugin requirements and [local sandbox capabilities](sandboxing.md#diagnostics).
It returns a nonzero status for errors. It never prints credential values,
opens a session, creates a workspace or contacts a model provider. A passing
check cannot verify a remote account’s access to a particular model.

## Start a session

The coding and frontend profiles expect Linux with `/usr/bin/bwrap` and
user namespaces for shell commands. If you use another platform or need
resource limits, configure [Docker or Podman](sandboxing.md#docker-or-podman)
in your profile first. Removing the sandbox block enables host execution.

```sh
lingcore -w /path/to/project --mode ask
```

Try “Where are the tests for this project? Summarize how to run them.”
In Ask mode you approve each shell command. Review its effects before
accepting. Use `/mode edit` when you want the assistant to change files,
then `/exit` to leave. Use the same project path to return.

```sh
lingcore -w /path/to/project -c
```

Without `-w` or a workspace setting, the agent starts in a new or existing
`workspace/` under its profile directory. To learn about live input,
approvals, saved conversations and file restoration, see the
[coding CLI guide](coding-cli.md).

## Optional dependencies

The checkout’s development group already includes these Python
dependencies. For an installed package, select the extras you need.

| Feature | Installation |
| --- | --- |
| [PDF extraction](workspace-tools.md#attachments) with PyMuPDF (AGPL-3.0) | `pip install 'lingcore[pdf]'` |
| [Telegram](telegram.md) | `pip install 'lingcore[telegram]'` |
| [Lark or Feishu](lark.md) | `pip install 'lingcore[lark]'` or `pip install 'lingcore[feishu]'` |
| [Browser tools](frontend.md) | `pip install 'lingcore[browser]'` |

Playwright also needs a browser build. Run `playwright install chromium`
once, or `uv run playwright install chromium` in a checkout.

[Documentation index](README.md)
