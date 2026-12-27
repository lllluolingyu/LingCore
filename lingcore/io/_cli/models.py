"""Host-only model and effort pickers. Never submit selections as chat text."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich.text import Text

from lingcore.errors import ConfigError
from lingcore.io._cli.history import choose

if TYPE_CHECKING:
    from lingcore.io.cli import CLIFrontend
    from lingcore.model_catalog import ModelChoice


def label(choice: ModelChoice) -> str:
    return " · ".join(filter(None, (choice.model, choice.effort)))


async def select(cli: CLIFrontend, command: str, args: list[str]) -> None:
    agent = cli._model_agent
    if agent is None:
        cli.console.print("Model selection is unavailable in this host.")
        return
    current = agent.current_model
    if not agent.supports_model_selection:
        cli.console.print(Text(f"Fixed model · {label(current)}"))
        return
    name = current.name
    effort = None
    try:
        if command == "/effort":
            if not current.efforts:
                cli.console.print("This model has no selectable effort levels.")
                return
            if len(args) > 1:
                raise ConfigError("Usage: /effort [level]")
            effort = (
                args[0]
                if args
                else await choose(
                    cli,
                    f"Reasoning effort · {current.model}",
                    [(key, key) for key in current.efforts],
                    default=current.effort,
                )
            )
            if not effort:
                return
        else:
            if len(args) > 2:
                raise ConfigError("Usage: /model [name [effort]]")
            names = agent.available_models()
            if not args and len(names) == 1:
                cli.console.print(Text(f"{name} · {label(current)}"))
                if current.efforts:
                    cli.console.print("Use /effort to change reasoning effort.")
                return
            name = (
                args[0]
                if args
                else await choose(
                    cli,
                    f"Model · {label(current)}",
                    [
                        (key, key + (" · current" if key == current.name else ""))
                        for key in names
                    ],
                    default=current.name,
                )
            )
            if not name:
                return
            if name not in names:
                raise ConfigError("Available models: " + ", ".join(names))
            if len(args) == 2:
                effort = args[1]
        changed = name != current.name
        if changed:
            cli.console.print(
                Text(
                    f"Switching to {name} may send retained messages, tool results, "
                    "attachments and profile memory to another provider.",
                    style="yellow",
                )
            )
            if (await cli._ask("Switch model? (y/N) ") or "").lower() not in {
                "yes",
                "y",
            }:
                cli.console.print("Model unchanged.")
                return
        if changed or (effort is not None and effort != current.effort):
            current = await agent.switch_model(name, effort, confirm_history=changed)
            if changed:
                cli._context_tokens = 0
        cli._model = label(current)
        cli.console.print(Text(f"{current.name} · {cli._model}", style="cyan"))
    except ConfigError as exc:
        cli.console.print(Text(str(exc), style="yellow"))
    except (KeyboardInterrupt, EOFError):
        return
