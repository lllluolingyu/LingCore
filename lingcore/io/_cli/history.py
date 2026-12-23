"""Terminal-only workspace summaries and interactive rewind."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING

from prompt_toolkit.key_binding import KeyBindings, KeyPressEvent
from prompt_toolkit.shortcuts.choice_input import ChoiceInput
from rich.console import Console
from rich.table import Table
from rich.text import Text

from lingcore._sessions.checkpoints import Checkpoints
from lingcore.changes import FileChanges, RestoreFile, Summary
from lingcore.errors import SessionError, ToolError
from lingcore.io._cli.presentation import SessionSwitch, rel_time
from lingcore.paths import PathEscapeError
from lingcore.rewind import restore_files, restore_plan
from lingcore.sessions import SessionContext, SessionMeta, SessionStore
from lingcore.tools import ToolContext

if TYPE_CHECKING:
    from lingcore.io.cli import CLIFrontend


def _safe(value: str) -> str:
    return "".join(ch if ch.isprintable() else "�" for ch in value)


def show_changes(console: Console, rows: list[Summary], changes: FileChanges) -> None:
    if rows:
        counts = [row.counts for row in rows if row.counts is not None]
        totals = ""
        if counts:
            totals = f"   +{sum(n for n, _ in counts)} −{sum(n for _, n in counts)}"
            if len(counts) != len(rows):
                totals += " (counted files)"
        console.print(
            Text(
                f"Changes · {len(rows)} file{'s' if len(rows) != 1 else ''}{totals}",
                style="bold",
            )
        )
        table = Table.grid(padding=(0, 2))
        for row in rows[:30]:
            label = (
                f"+{row.counts[0]} −{row.counts[1]}"
                if row.counts is not None
                else "binary / large"
            )
            if row.mode_change:
                before, after = row.mode_change
                label += f" · {before:04o} → {after:04o}"
            table.add_row(
                Text(
                    row.kind, style={"A": "green", "D": "red", "M": "yellow"}[row.kind]
                ),
                Text(_safe(row.path)),
                Text(label),
                Text("observed only" if row.external else "", style="dim"),
            )
        console.print(table)
        if len(rows) > 30:
            console.print(f"  … {len(rows) - 30} more files")
        if any(row.external for row in rows):
            console.print(
                "[dim]Observed during commands · may include other edits · excluded from rewind[/]"
            )
    if changes.incomplete:
        console.print(
            "[yellow]Some edits could not be tracked. File rewind unavailable for this turn.[/]"
        )
    if changes.partial_scan:
        console.print("[dim]Command change scan incomplete.[/]")


async def choose(
    cli: CLIFrontend,
    title: str,
    options: list[tuple[str, str]],
    *,
    default: str | None = None,
) -> str:
    """A keyboard selector with a plain stdin fallback and explicit cancel."""
    if cli._rich_prompt:
        keys = KeyBindings()

        @keys.add("escape")
        @keys.add("c-d")
        def cancel(event: KeyPressEvent) -> None:
            event.app.exit(result="")

        selector = ChoiceInput[str](
            message=title,
            options=[*options, ("", "Cancel")],
            default=default,
            bottom_toolbar="↑/↓ select · Enter choose · Esc cancel",
            key_bindings=keys,
        )
        return await selector.prompt_async()
    cli.console.print(Text(title))
    for key, value in options:
        cli.console.print(Text(f"  {key}  {value}"))
    answer = (await cli._input("Choice (Enter to cancel) ❯ ")).strip()
    return answer if answer in dict(options) else ""


async def pick_session(cli: CLIFrontend, sessions: list[SessionMeta]) -> str | None:
    if not sessions:
        cli.console.print(
            "No sessions found in this workspace. Use --list-sessions --all to see other projects."
        )
        return None
    options = []
    for i, session in enumerate(sessions, 1):
        title = _safe(session.title or "(untitled)")[:80]
        origin = session.profile_name or "local"
        if session.workspace is None:
            origin += " · legacy"
        options.append(
            (
                str(i),
                f"{title}  ·  {_safe(origin)}  ·  {rel_time(session.updated_at)}  ·  {session.id[:8]}",
            )
        )
    try:
        selected = await choose(
            cli, "Resume conversation · other profiles open as a new branch", options
        )
    except (KeyboardInterrupt, EOFError):
        return None
    return sessions[int(selected) - 1].id if selected else None


class WorkspaceHistory:
    def __init__(
        self, ctx: ToolContext, context: object, store: SessionStore | None
    ) -> None:
        self.ctx = ctx
        self.context = context if isinstance(context, SessionContext) else None
        self.snapshots = (
            Checkpoints(store, self.context.lease) if store and self.context else None
        )
        self.start_seq: int | None = None

    def begin(self) -> None:
        self.start_seq = self.context.last_user_sequence if self.context else None
        self.ctx.changes = FileChanges(self.ctx.workspace)

    async def finish(self, cli: CLIFrontend) -> None:
        tracker, self.ctx.changes = self.ctx.changes, None
        if tracker is None:
            return
        seq = self.context.last_user_sequence if self.context else None
        try:
            checkpoint, rows = await asyncio.to_thread(tracker.finish)
            show_changes(cli.console, rows, tracker)
            if self.snapshots and seq is not None and seq != self.start_seq:
                if cli._catalog and not cli._catalog.registered:
                    await asyncio.to_thread(cli._catalog.register)
                    if cli._catalog.warning:
                        cli.console.print(Text(cli._catalog.warning, style="yellow"))
                await asyncio.to_thread(self.snapshots.save, seq, checkpoint)
                if checkpoint.files and not checkpoint.incomplete:
                    cli.console.print(
                        "[dim]/rewind to restore file edits or conversation[/]"
                    )
        except (OSError, sqlite3.Error, SessionError, ValueError) as exc:
            cli.console.print(
                f"[yellow]Could not save file history ({type(exc).__name__}).[/]"
            )

    async def rewind(self, cli: CLIFrontend, args: list[str]) -> SessionSwitch | None:
        try:
            return await self._select(cli, args)
        except (KeyboardInterrupt, EOFError):
            return None
        except (SessionError, ToolError, PathEscapeError) as exc:
            cli.console.print(Text(str(exc), style="yellow"))
        except (OSError, sqlite3.Error, ValueError) as exc:
            cli.console.print(f"[yellow]Rewind failed ({type(exc).__name__}).[/]")
        return None

    async def _select(self, cli: CLIFrontend, args: list[str]) -> SessionSwitch | None:
        history = self.snapshots
        if history is None:
            raise SessionError("Rewind requires a saved session.")
        prompts = await asyncio.to_thread(history.prompts)
        if not prompts:
            raise SessionError("No user prompts to rewind.")
        target = (
            args[0]
            if args
            else await choose(
                cli,
                "Rewind to before a prompt",
                [
                    (
                        str(i),
                        _safe(p.text) + ("" if p.saved else " · conversation only"),
                    )
                    for i, p in enumerate(prompts, 1)
                ],
            )
        )
        if not target:
            return None
        if target == "last":
            target = "1"
        if len(args) > 2 or target not in {str(i) for i in range(1, len(prompts) + 1)}:
            raise SessionError(
                "Usage: /rewind [N] [both|code|chat] (1 = most recent prompt)"
            )
        prompt = prompts[int(target) - 1]
        base = self.ctx.workspace
        files: dict[Path, RestoreFile] = {}
        external = False
        requested = args[1] if len(args) == 2 else None
        actions = [("chat", "Conversation only · keep files")]
        if prompt.saved and requested != "chat":
            try:
                states = await asyncio.to_thread(history.load, prompt.seq)
                files = await asyncio.to_thread(restore_plan, base, states)
                external = any(state.external for state in states)
            except (SessionError, ToolError) as exc:
                if requested:
                    raise
                cli.console.print(Text(str(exc), style="yellow"))
            else:
                if files:
                    count = f"{len(files)} file{'s' if len(files) != 1 else ''}"
                    actions = [
                        ("both", f"Conversation and {count}"),
                        ("code", f"Restore {count} · keep conversation"),
                        *actions,
                    ]
                elif requested == "code":
                    raise SessionError("No restorable file changes in this range.")
                elif requested == "both":
                    requested = "chat"
        action = requested or await choose(cli, "What should be restored?", actions)
        if not action:
            return None
        if action not in dict(actions):
            raise SessionError(
                "Choose an available rewind action: " + ", ".join(dict(actions))
            )
        if action == "chat":
            files = {}
        elif external:
            cli.console.print("[yellow]Shell and external effects will remain.[/]")
        cli.console.print(Text("Before: " + _safe(prompt.text), style="bold"))
        if action != "code":
            cli.console.print(
                "Start a new conversation branch. The current chat stays saved."
            )
        else:
            cli.console.print(
                "The conversation will still describe the previous file state."
            )
        for path, change in sorted(files.items()):
            verb = "Remove" if change.original is None else "Restore"
            cli.console.print(Text(f"  {verb}  {_safe(str(path))}"))
        if (await cli._ask("[yellow]Rewind?[/] [dim](y/N)[/] ")) not in {
            "y",
            "Y",
            "yes",
        }:
            return None
        job = asyncio.create_task(
            asyncio.to_thread(self._apply, history, prompt.seq, action, base, files)
        )
        try:
            switch = await asyncio.shield(job)
        except asyncio.CancelledError:
            await job
            raise
        if files:
            cli.console.print(f"Restored {len(files)} file(s).")
        return switch

    @staticmethod
    def _apply(
        history: Checkpoints,
        seq: int,
        action: str,
        base: Path,
        files: dict[Path, RestoreFile],
    ) -> SessionSwitch | None:
        history.store.heartbeat_session(history.lease)
        fork = None
        draft = history.draft(seq) if action != "code" else ""
        if action != "code" and seq:
            fork = history.store.fork_session(history.sid, through_seq=seq - 1)
        try:
            restore_files(base, files)
        except Exception:
            if fork is not None:
                history.store.delete(fork.id)
            raise
        if action == "code":
            try:
                history.mark_restored(seq, str(base.resolve()))
            except (OSError, sqlite3.Error, SessionError):
                raise SessionError(
                    "Files restored, but the saved checkpoints could not be updated."
                ) from None
            return None
        return SessionSwitch(fork.id if fork else None, draft=draft)
