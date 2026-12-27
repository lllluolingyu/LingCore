"""Host-only model and effort pickers. Never submit selections as chat text."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from rich.text import Text

from lingcore.errors import ConfigError
from lingcore.io._cli.history import choose
from lingcore.model_readiness import (
    ModelReadiness,
    ModelStart,
    ModelUnavailable,
    model_readiness,
)

if TYPE_CHECKING:
    from lingcore.config import AgentProfile
    from lingcore.io.cli import CLIFrontend
    from lingcore.model_catalog import ModelChoice


def label(choice: ModelChoice) -> str:
    return " · ".join(filter(None, (choice.model, choice.effort)))


def _destination(item: ModelReadiness) -> str:
    return " · ".join(
        dict.fromkeys(filter(None, (item.name, item.model, item.backend)))
    )


async def recover(
    cli: CLIFrontend, profile: AgentProfile, error: ModelUnavailable
) -> ModelStart | None:
    """Offer only usable alternatives. Never consume piped conversation input."""
    if not cli._tty:
        return None
    choices = await asyncio.to_thread(model_readiness, profile)
    cli.console.print(Text(str(error), style="yellow"))
    options = [
        (entry.name, _destination(entry))
        for entry in choices
        if entry.ready and entry.name != error.name
    ]
    if not options:
        return None
    try:
        name = await choose(cli, "Choose another configured model", options)
        if name and await _confirm(cli, dict(options)[name]):
            return ModelStart(name, confirm_history=True)
    except (KeyboardInterrupt, EOFError):
        pass
    return None


async def _confirm(cli: CLIFrontend, name: str) -> bool:
    cli.console.print(
        Text(
            f"Switching to {name} may send retained messages, tool results, "
            "attachments and profile memory to another provider.",
            style="yellow",
        )
    )
    return (await cli._ask("Switch model? (y/N) ") or "").lower() in {"yes", "y"}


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
            choices = await asyncio.to_thread(agent.model_readiness)
            name = (
                args[0]
                if args
                else await choose(
                    cli,
                    f"Model · {label(current)}",
                    [
                        (
                            item.name,
                            f"{_destination(item)} · {item.hint}"
                            + (" · current" if item.name == current.name else ""),
                        )
                        for item in choices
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
            target = next(item for item in choices if item.name == name)
            if not target.ready:
                raise ConfigError(target.hint)
            if not await _confirm(cli, _destination(target)):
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
