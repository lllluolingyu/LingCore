"""Host-only model and effort pickers. Never submit selections as chat text."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from rich.text import Text

from lingcore.errors import ConfigError
from lingcore.io._cli.history import _safe, choose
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
    from lingcore.sessions import SessionMeta


def label(choice: ModelChoice) -> str:
    return " · ".join(filter(None, (choice.model, choice.effort)))


def _destination(item: ModelReadiness) -> str:
    return " · ".join(
        dict.fromkeys(
            filter(None, (item.name, item.model, item.provider or item.backend))
        )
    )


async def recover(
    cli: CLIFrontend, profile: AgentProfile, error: ModelUnavailable
) -> ModelStart | None:
    """Offer only usable alternatives. Never consume piped conversation input."""
    if not cli._tty:
        return None
    choices = await asyncio.to_thread(error.choices, profile)
    cli.console.print(Text(str(error), style="yellow"))
    if not error.requires_consent:
        choices = tuple(item for item in choices if item.name != error.name)
    return await _choose_start(
        cli,
        choices,
        history=error.history,
        preferred=error.name if error.requires_consent else None,
    )


async def confirm_branch(
    cli: CLIFrontend, profile: AgentProfile, source: SessionMeta
) -> ModelStart:
    """Never treat a resume command or a piped chat message as permission."""
    if cli._tty:
        choices = await asyncio.to_thread(model_readiness, profile)
        if not any(item.ready for item in choices):
            raise ConfigError(
                "No configured model is available. Check `lingcore doctor --all-models`. "
                "No conversation was copied."
            )
        catalog = profile._model_catalog
        origin = _safe(source.profile_name) or "another profile"
        cli.console.print(
            Text(
                f"Copy conversation {source.id[:8]} from {origin} to {_safe(profile.name)}? "
                "This includes saved messages, tool results and attachments.",
                style="yellow",
            )
        )
        start = await _choose_start(
            cli,
            choices,
            history=True,
            preferred=catalog.default if catalog else "default",
        )
        if start is not None:
            return start
    raise ConfigError(
        "Cross-profile resume requires interactive confirmation. No conversation was copied."
    )


async def _choose_start(
    cli: CLIFrontend,
    choices: tuple[ModelReadiness, ...],
    *,
    history: bool,
    preferred: str | None,
) -> ModelStart | None:
    ready = {item.name: item for item in choices if item.ready}
    if not ready:
        return None
    try:
        name = preferred
        if name not in ready:
            options = [(key, _destination(item)) for key, item in ready.items()]
            name = await choose(cli, "Choose a configured model", options)
        if name and await _confirm(cli, _destination(ready[name]), resume=history):
            return ready[name].confirmed_start()
    except (KeyboardInterrupt, EOFError):
        pass
    return None


async def _confirm(cli: CLIFrontend, name: str, *, resume: bool = False) -> bool:
    cli.console.print(
        Text(
            f"Using {name} may send retained messages, tool results, "
            "attachments and profile memory to another provider.",
            style="yellow",
        )
    )
    prompt = "Share saved conversation? (y/N) " if resume else "Switch model? (y/N) "
    return (await cli._ask(prompt) or "").lower() in {"yes", "y"}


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
