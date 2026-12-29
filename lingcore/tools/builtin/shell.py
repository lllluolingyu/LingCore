"""The run_shell tool — confirmation, supervision, and bounded output.

Profiles may select a fail-closed sandbox backend through
``tool_options.run_shell.sandbox``.  Omitting that block preserves the legacy
host runner for compatibility; the result header always says which runner was
used so the distinction cannot be mistaken.
"""

from __future__ import annotations

import asyncio
import shlex

from pydantic import BaseModel, Field, ValidationError

from lingcore.errors import ToolError, diagnostic
from lingcore.permissions import AccessMode, confirm_command
from lingcore.sandbox import ShellExecution, launch_shell, parse_shell_options
from lingcore.tools import ToolContext, tool
from lingcore.tools.builtin._offload import offload_text

_SHELL_CONTROL_TOKENS = (
    ";",
    "&&",
    "&",
    "||",
    "|",
    "<",
    ">",
    "\n",
    "\r",
    "`",
    "$(",
    "${",
    "(",
    ")",
)


class ShellArgs(BaseModel):
    command: str = Field(description="The shell command to execute in the workspace.")
    timeout: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Optional timeout in seconds for a slow build or test run; clamped "
            "to the profile's run_shell.max_timeout. Omit for the default."
        ),
    )


def _has_shell_control(command: str) -> bool:
    return any(token in command for token in _SHELL_CONTROL_TOKENS)


def _split_command(text: str) -> list[str] | None:
    try:
        return shlex.split(text, posix=True)
    except ValueError:
        return None


def allowlist_pattern_for(command: str) -> str:
    """Return the safest reusable allowlist pattern for a confirmed command."""
    stripped = command.strip()
    if _has_shell_control(stripped):
        return ""
    parts = _split_command(stripped)
    if not parts:
        return ""
    return " ".join(shlex.quote(p) for p in parts)


def matches_allowlist(command: str, patterns: list[str]) -> bool:
    """Return True only for simple commands matching an allowlisted pattern.

    A *multi-token* pattern (e.g. ``git status``) matches that command plus any
    trailing arguments (prefix match), so the operator can allow a specific
    argument-bearing form. A *single-token* pattern (a bare program name like
    ``cat`` or ``ls``) matches ONLY the exact bare command with no arguments:
    a bare program name must never silently authorize arbitrary arguments
    (``cat`` in the allowlist must not green-light ``cat ~/.ssh/id_rsa``). To
    allow an argument-bearing invocation, the operator lists that specific form.
    """
    stripped = command.strip()
    if _has_shell_control(stripped):
        return False
    command_parts = _split_command(stripped)
    if not command_parts:
        return False
    for pattern in patterns:
        pattern_parts = _split_command(pattern.strip())
        if not pattern_parts:
            continue
        if len(pattern_parts) == 1:
            if command_parts == pattern_parts:  # exact: no trailing arguments
                return True
        elif command_parts[: len(pattern_parts)] == pattern_parts:
            return True
    return False


@tool(
    description=(
        "Run a shell command in the workspace directory and return its combined "
        "stdout/stderr and exit code. Use for builds, tests, git, and inspection. "
        "Commands run with a timeout and may require user confirmation."
    )
)
async def run_shell(args: ShellArgs, ctx: ToolContext) -> str:
    raw_options = ctx.options.get("run_shell", {}) if ctx.options else {}
    try:
        options = parse_shell_options(raw_options)
    except (ValidationError, ValueError) as exc:
        raise ToolError(f"invalid run_shell options: {diagnostic(exc)}") from None

    # Explicit local opt-in applies only to this interactive shell. Keep the
    # profile options intact for workers, process bridges and later modes.
    if ctx.access_mode is AccessMode.FULL_ACCESS:
        options = options.model_copy(
            update={"sandbox": None, "require_confirmation": False}
        )
    needs_confirm = ctx.access_mode is AccessMode.ASK or (
        options.require_confirmation
        and not matches_allowlist(args.command, options.allow_patterns)
    )

    if needs_confirm:
        if ctx.confirm is None:
            raise ToolError(
                "run_shell requires confirmation but no confirmation handler is "
                "available on this frontend; command refused"
            )
        sandbox = options.sandbox
        approved = await confirm_command(
            ctx,
            "run_shell",
            args.command,
            sandbox.backend if sandbox else "host",
            sandbox.network if sandbox else True,
        )
        if not approved:
            raise ToolError(f"user declined to run command: {args.command!r}")

    await ctx.before_command()
    execution = await launch_shell(
        args.command,
        workspace=ctx.workspace,
        options=options,
        getenv=ctx.getenv,
    )

    timeout = options.effective_timeout(args.timeout)
    try:
        stdout, truncated = await asyncio.wait_for(
            _read_capped(execution.process, options.max_capture_bytes),
            timeout=timeout,
        )
    except asyncio.TimeoutError:
        await _abort_best_effort(execution)
        raise ToolError(
            f"command timed out after {timeout:g}s and was killed "
            f"by the {execution.runner} runner: {args.command!r}"
        ) from None
    except asyncio.CancelledError:
        # The turn was cancelled (e.g. the frontend disconnected mid-command).
        # Kill and reap the process tree/container, then propagate cancellation.
        await _abort_best_effort(execution)
        raise
    except BaseException:
        await _abort_best_effort(execution)
        raise

    code = await execution.finish()
    header = f"$ {args.command}\n(runner: {execution.runner})\n(exit code: {code})\n"
    raw = stdout.decode("utf-8", errors="replace") if stdout else ""
    if truncated:
        raw += (
            f"\n... (output exceeded {options.max_capture_bytes} bytes "
            "and was truncated)"
        )
    if not raw:
        return header + "(no output)"
    # Heavy logs are staged to a workspace file (read the rest with read_file)
    # so they don't bloat the conversation; small output stays inline.
    body = offload_text(
        ctx,
        source="shell",
        text=raw,
        threshold=options.offload_over_chars,
        fallback_max_chars=options.max_output_chars,
    )
    return header + body


async def _abort_best_effort(execution: ShellExecution) -> None:
    """Abort without letting a cleanup failure replace the primary failure."""
    try:
        await asyncio.shield(execution.abort())
    except ToolError:
        # OCI cleanup leaves its watchdog armed when synchronous removal fails.
        # Other backends may also report a cleanup failure, but cancellation,
        # timeout, or the original read error must remain the caller-visible one.
        pass


async def _read_capped(
    proc: asyncio.subprocess.Process, cap: int
) -> tuple[bytes, bool]:
    """Read the command's combined output, retaining at most ``cap`` bytes.

    Keeps draining the pipe past the cap (so the child never blocks on a full
    pipe) but stops storing the overflow, so a command that spews output can't
    exhaust memory before the wall-clock timeout fires. Returns
    ``(retained_bytes, truncated)`` and waits for the process to exit.
    """
    assert proc.stdout is not None
    buf = bytearray()
    truncated = False
    while True:
        chunk = await proc.stdout.read(65536)
        if not chunk:
            break
        remaining = cap - len(buf)
        if remaining > 0:
            buf.extend(chunk[:remaining])
            # Reaching the cap exactly is not truncation. Mark it only when
            # this chunk actually contains bytes that were not retained.
            if len(chunk) > remaining:
                truncated = True
        else:
            truncated = True
    await proc.wait()
    return bytes(buf), truncated
