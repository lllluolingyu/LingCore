"""Local-only permission selection. No model command can change the mode."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich.text import Text

from lingcore.io._cli.history import choose
from lingcore.permissions import AccessMode

if TYPE_CHECKING:
    from lingcore.io.cli import CLIFrontend

DESCRIPTIONS = {
    AccessMode.ASK: "Inspect and plan · ask for every shell command · no direct writes or workers",
    AccessMode.EDIT: "Edit files · follow the profile's command approvals",
    AccessMode.AUTO: "Edit files · review prompted commands with a model · ask if uncertain",
    AccessMode.FULL_ACCESS: "Run shell commands directly on the host without approval or isolation",
}


def describe(cli: CLIFrontend) -> None:
    mode = cli.mode
    label = f"{mode.label} · {DESCRIPTIONS[mode]}"
    if mode == AccessMode.AUTO:
        label += f" ({cli.review_model or cli._model or 'main model'})"
    cli.console.print(
        Text(label, style="bold red" if mode == AccessMode.FULL_ACCESS else "cyan")
    )


async def select(cli: CLIFrontend, args: list[str]) -> None:
    try:
        if args == ["clear"]:
            if cli._history is not None:
                cli._history.ctx.command_grants.clear()
            cli.console.print("Cleared session command approvals.")
            return
        raw = (
            args[0]
            if args
            else await choose(
                cli,
                f"Permissions · current mode {cli.mode.label}",
                [(m.value, f"{m.label} · {hint}") for m, hint in DESCRIPTIONS.items()],
                default=cli.mode.value,
            )
        )
        if not raw:
            return
        mode = AccessMode.parse(raw)
        if len(args) > 1:
            raise ValueError
        if mode == AccessMode.FULL_ACCESS and cli.mode != mode:
            cli.console.print(
                "[bold red]Host commands can modify files outside this workspace, use your environment and access the network.[/]"
            )
            if (
                await cli._ask(
                    "Type [bold]full_access[/] to enable for this session ❯ "
                )
                != "full_access"
            ):
                cli.console.print("Mode unchanged.")
                return
        if cli._history is not None and mode != cli.mode:
            cli._history.ctx.command_grants.clear()
        cli.mode = mode
        describe(cli)
    except (KeyboardInterrupt, EOFError):
        return
    except ValueError:
        cli.console.print("Usage: /mode ask | edit | auto | full_access | clear")
