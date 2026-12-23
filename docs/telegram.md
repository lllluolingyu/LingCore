# Telegram channel

Run a conversational Bot API frontend for allowlisted users in private
chats. For shared tasks, reminders and linked chat accounts, see
[Daily home](daily-home.md). To route tickets to a team instead, see
[team sources](workflows-and-superagents.md#additional-sources-and-the-panel).

## Configure the bot

In a checkout, run `uv sync --extra telegram`. For a packaged installation,
run `pip install 'lingcore[telegram]'`. The extra provides
`python-telegram-bot` with rate limiting and webhook support.

Start with a [working profile](getting-started.md). Copy
[telegram.yaml.example](../telegram.yaml.example) to `<profile>/telegram.yaml`
and replace the sample `allowed_user_ids` entry with your numeric user
ID. Keep token values in that profile’s private `.env` or the launching
environment. The YAML only names variables.

```dotenv
# profiles/coding/.env
TELEGRAM_BOT_TOKEN=<token from BotFather>
TELEGRAM_WEBHOOK_SECRET=<long random value>  # webhook mode only
```

From the checkout, check the configuration and launch the channel.

```sh
uv run lingcore doctor -p profiles/coding --telegram-config profiles/coding/telegram.yaml
uv run lingcore telegram -p profiles/coding
```

Use `--telegram-config <path>` to select another file. The channel owns
each user’s workspace and session selection, so CLI workspace, mode and
session flags are unavailable.

## Chat and approvals

| Input | Behavior |
| --- | --- |
| `/help` | List available commands, including profile and plugin templates. |
| `/new` | Start a new session. |
| `/sessions` | List recent sessions. |
| `/resume <id-prefix>` | Switch to a stored conversation. |
| `/stop` | Cancel the turn and deny pending approvals. |

Where reactions are available, the bot marks the original message with 👀
once it has accepted the turn and validated any attachment. The reply or
command result follows separately. Missing reactions never trigger a resend.

Telegram accepts text/captions with one photo or document (5 MiB image and
10 MiB file limits). Albums, voice, video, stickers, and other media are
rejected. Streaming replies use plain text. Tool activity shows names
and outcomes without full result bodies. The adapter rate-limits requests
and retries one `RetryAfter`. If delivery still fails, the bridge keeps
the completed turn and attempts a final plain message.

The channel refuses profiles that enable `process_start` or
`process_monitor`. If `run_shell` is enabled, it requires
`require_confirmation: true` and `allow_patterns: []`. Each command
needs an inline approval from the requesting user in the same chat.
Approvals expire after `confirmation_timeout` seconds and are denied
on Stop or shutdown. Keep the [sandbox](sandboxing.md) configured.
A custom profile without one executes approved commands on the host.

## Polling and webhooks

Polling is the default and retains pending updates. Choose the deployment
mode in YAML or override it for one run.

```sh
lingcore telegram -p /path/to/profile --telegram-mode polling
lingcore telegram -p /path/to/profile --telegram-mode webhook
```

For webhooks, set `mode: webhook`, an externally reachable HTTPS
`webhook.public_url` and `webhook.secret_token_env`. The listener path
comes from that URL. The Telegram library validates the secret header.
Terminate TLS at a trusted reverse proxy and forward to the plain HTTP
listener at `webhook.listen` and `webhook.port`.

## State and restarts

Run one process per bot. In standalone mode, each user has a separate
agent, mutable profile options, workspace, memory, calendar and history.
By default `state_dir` is `<profile>/.lingcore/telegram`.

```text
<state_dir>/
  bridge.sqlite3
  users/<telegram-user-id>/
    workspace/
    memory.md
    sessions.db
```

`bridge.sqlite3` records the selected session, including a `/resume` with
no subsequent messages. If the selection is invalid, the bridge replaces
it only after a fresh runtime starts. Deduplication for updates and albums
is bounded and in memory. It ends when the process exits.

[Documentation index](README.md)
