"""Terminal frontend confirm behavior."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich.panel import Panel
from rich.text import Text

from lingcore.errors import ToolError
from lingcore.permissions import AccessMode, command_request

if TYPE_CHECKING:
    from lingcore.io.cli import CLIFrontend


async def confirm(self: CLIFrontend, command: str) -> bool:
    # One prompt at a time: parallel tool calls must not race on stdin.
    async with self._confirm_lock:
        request = command_request.get()
        if request is not None and (
            request.command != command
            or self._history is None
            or request.context is not self._history.ctx
        ):
            request = None
        if request and request.context.steering.is_set():
            raise ToolError("command superseded by new user input")
        if (
            request
            and request.context.access_mode == AccessMode.AUTO
            and self.mode == AccessMode.AUTO
            and request.context.reviewer
        ):
            boundary = (
                f"{request.runner} · network {'on' if request.network else 'off'}"
            )
            self._show_working(f"reviewing command · {boundary}")
            verdict = await request.context.reviewer.review(request, self.review_model)
            if verdict in {"ALLOW", "DENY"}:
                allowed = verdict == "ALLOW"
                self.console.print(
                    "[dim]Auto · allowed once[/]"
                    if allowed
                    else "[yellow]Auto · command denied[/]"
                )
                self._show_working("running tools")
                if not allowed:
                    raise ToolError("automatic review declined this command")
                return True
            self.console.print(
                Text(
                    f"Auto · needs your decision · {request.context.reviewer.reason}",
                    style="yellow",
                )
            )
        editor = self._steering
        if editor is not None:
            await editor.pause()
        try:
            if self._history is not None and self._history.ctx.steering.is_set():
                raise ToolError("approval superseded by new user input")
            self._flush()
            if (
                request.tool != "run_shell"
                if request
                else command in self._process_commands
            ):
                # Checked first: "always allow" would land in run_shell's list.
                allowed = await self._confirm_process(command)
                label = "process_start" if allowed else "tools"
            elif request or command in self._shell_commands:
                allowed = await self._confirm_shell(command)
                label = "run_shell" if allowed else "tools"
            else:
                allowed = await self._confirm_action(command)
                label = "tools"
            self._show_working(f"running {label}")
            return allowed
        finally:
            if editor is not None:
                editor.start()


async def _ask(self: CLIFrontend, prompt: str) -> str | None:
    """Read one confirmation answer; ``None`` when Ctrl-C/Ctrl-D denied it."""
    if not self._rich_prompt:
        return (await self._input(prompt)).strip()
    self._stop_live()
    _, confirm_prompt = self._sessions()
    try:
        answer = await confirm_prompt.prompt_async(
            self._ansi(prompt), handle_sigint=False
        )
    except (EOFError, KeyboardInterrupt):
        # Raw-mode Ctrl-C is a key, not SIGINT: deny, stop the turn.
        self.console.print("[red]  denied[/]")
        if self._request_stop is not None:
            self._request_stop()
        return None
    return answer.strip()


async def _confirm_action(self: CLIFrontend, request: str) -> bool:
    self.console.print(
        Panel(
            Text(request),
            title="[yellow]approve?[/]",
            title_align="left",
            border_style="yellow",
            expand=False,
        )
    )
    answer = await self._ask(
        "  [yellow]y[/] allow once [dim](Enter)[/] · [yellow]n[/] deny\n[yellow]❯[/] "
    )
    if answer is None:
        return False
    allowed = answer.lower() in {"", "a", "y", "yes"}
    self.console.print("[dim]  allowed once[/]" if allowed else "[red]  denied[/]")
    return allowed


async def _confirm_process(self: CLIFrontend, command: str) -> bool:
    self.console.print(
        Panel(
            Text(f"$ {command}", style="bold"),
            title="[yellow]start background process?[/]",
            subtitle="[dim]keeps running until stopped[/]",
            title_align="left",
            subtitle_align="left",
            border_style="yellow",
            expand=False,
        )
    )
    if self.mode in {AccessMode.ASK, AccessMode.AUTO}:
        return await _confirm_once(self)
    answer = await self._ask(
        "  [yellow]y[/] allow once [dim](Enter)[/] · [yellow]n[/] deny\n[yellow]❯[/] "
    )
    if answer is None:
        return False
    allowed = answer.lower() in {"", "a", "y", "yes"}
    self.console.print("[dim]  allowed once[/]" if allowed else "[red]  denied[/]")
    return allowed


async def _confirm_once(self: CLIFrontend) -> bool:
    answer = await self._ask("[yellow]Run once?[/] [dim](y/N)[/] ")
    allowed = answer is not None and answer.lower() in {"y", "yes"}
    self.console.print("[dim]  allowed once[/]" if allowed else "[red]  denied[/]")
    return allowed


async def _confirm_shell(self: CLIFrontend, command: str) -> bool:
    request = command_request.get()
    repeatable = bool(
        request
        and self._history
        and request.context is self._history.ctx
        and request.command == command
        and request.session_key is not None
    )
    self.console.print(
        Panel(
            Text(f"$ {command}", style="bold"),
            title="[yellow]run shell command?[/]",
            subtitle=Text(
                f"{request.runner} · network {'on' if request.network else 'off'}"
            )
            if request
            else None,
            subtitle_align="left",
            title_align="left",
            border_style="yellow",
            expand=False,
        )
    )
    if self.mode in {AccessMode.ASK, AccessMode.AUTO}:
        return await _confirm_once(self)
    session_choice = (
        "[yellow]A[/] allow this exact command this session"
        if repeatable
        else "[dim]one-time approval only[/]"
    )
    answer = await self._ask(
        f"  [yellow]y[/] allow once [dim](Enter)[/] · {session_choice} · "
        "[yellow]n[/] deny\n[yellow]❯[/] "
    )
    if answer is None:
        return False
    if answer == "A" and repeatable and request is not None:
        if not request.remember():
            return False
        self.console.print("[dim]  allowed for this session · /mode clear to revoke[/]")
        return True
    # A session choice that was never offered cannot authorize a run.
    allowed = answer != "A" and answer.lower() in {"", "a", "y", "yes"}
    self.console.print("[dim]  allowed once[/]" if allowed else "[red]  denied[/]")
    return allowed
