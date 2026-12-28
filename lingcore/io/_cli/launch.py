"""Interactive terminal composition and session switching."""

from __future__ import annotations

import argparse
import asyncio
import copy
import sys
from collections.abc import Awaitable, Callable
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from lingcore._sessions.catalog import LocatedSession, SessionCatalog
from lingcore.agent import Agent
from lingcore.config import AgentProfile
from lingcore.errors import ConfigError, LingCoreError, SessionError
from lingcore.io._cli.models import confirm_branch, recover
from lingcore.io.cli import CLIFrontend
from lingcore.model_readiness import ModelStart, ModelUnavailable
from lingcore.permissions import AccessMode
from lingcore.sessions import SessionStore


def _print_sessions(
    store: SessionCatalog | None, notice: str | None, *, include_delegated: bool = False
) -> int:
    """``--list-sessions``: print a table and exit (never builds an Agent)."""
    from rich.console import Console

    from lingcore.io._cli.presentation import session_table

    console = Console()
    if store is None:
        console.print(f"[dim]{notice or 'sessions are disabled for this profile'}[/]")
        return 0
    try:
        sessions = store.list(include_delegated=include_delegated)
    except SessionError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if store.warning:
        console.print(store.warning, style="yellow")
    if not sessions:
        console.print("[dim]no stored sessions[/]")
        return 0
    console.print(session_table(sessions, show_workspace=include_delegated))
    return 0


def _print_saved_session(
    frontend: CLIFrontend, store: SessionStore | None, agent: Agent
) -> None:
    if store is None:
        return
    sid = getattr(agent.context, "session_id", None)
    if not isinstance(sid, str):
        raise RuntimeError("session-backed context did not expose its id")
    if store.get(sid) is not None:  # row exists only if something was said
        frontend.console.print(
            f"\n[dim]session [/][cyan]{sid[:8]}[/][dim] saved · resume with[/] "
            f"[bold]lingcore --resume {sid[:8]}[/]"
        )


async def _build(
    frontend: CLIFrontend,
    profile: AgentProfile,
    store: SessionStore | None,
    session_id: str | None,
    start: ModelStart,
    source: LocatedSession | None,
) -> tuple[Agent, dict[str, Any]]:
    catalog = frontend._catalog
    branch = None
    if source is not None:
        assert catalog is not None
        start = await confirm_branch(frontend, profile, source.meta)
        branch = await asyncio.to_thread(
            catalog.prepare_branch, source, confirm_history=start.confirm_history
        )
    while True:
        options = copy.deepcopy(profile.tool_options)
        candidate = None
        try:
            # All input, including any retry, happens outside the transaction.
            with (
                catalog.stage_branch(branch)
                if catalog is not None and branch is not None
                else nullcontext(session_id)
            ) as sid:
                candidate = Agent.from_profile(
                    profile,
                    confirm=frontend.confirm,
                    base_dir=Path.cwd(),
                    tool_options=options,
                    session_store=store,
                    session_id=sid,
                    model_start=start,
                )
            return candidate, options
        except ModelUnavailable as exc:
            alternative = await recover(frontend, profile, exc)
            if alternative is None:
                if exc.requires_consent:
                    raise ConfigError(
                        "Resume requires interactive confirmation. History is unchanged."
                    ) from None
                raise ConfigError(
                    f"{exc} Check `lingcore doctor --all-models` "
                    "or start a new chat with --model ALIAS."
                ) from None
            start = alternative
        except BaseException:
            # A failed outer COMMIT rolls back both the copy and its lease.
            if candidate is not None:
                await candidate.aclose()
            raise


async def interactive(
    args: argparse.Namespace,
    profile: AgentProfile,
    run_session: Callable[[Agent, CLIFrontend], Awaitable[None]],
) -> int:
    from lingcore.sessions import open_store

    try:
        store, notice = (None, None) if args.no_session else open_store(profile)
    except (ConfigError, SessionError) as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2

    try:
        catalog = (
            SessionCatalog(
                store, Path(args.profile), profile.workspace_path(Path.cwd())
            )
            if store
            else None
        )
        if args.list_sessions:
            return _print_sessions(catalog, notice, include_delegated=args.all)

        session_id = None
        branch = None
        if args.continue_ or args.resume is not None:
            if catalog is None:
                reason = notice or "sessions are disabled for this profile"
                print(f"cannot resume: {reason}", file=sys.stderr)
                return 2
            try:
                if args.resume == "":
                    from lingcore.io._cli.history import pick_session

                    sessions = await asyncio.to_thread(catalog.list)
                    if catalog.warning:
                        print(catalog.warning, file=sys.stderr)
                    selection = await pick_session(CLIFrontend(), sessions)
                    if not selection:
                        return 0
                    args.resume = selection
                selected = await asyncio.to_thread(catalog.select, args.resume)
                if (
                    args.resume
                    and profile.workspace is None
                    and selected.meta.workspace
                    and selected.meta.workspace != catalog.workspace
                    and store is not None
                ):
                    # An explicit id without a configured workspace reopens
                    # its original workspace. Never silently re-create it.
                    workspace = Path(selected.meta.workspace)
                    if (
                        not workspace.is_absolute()
                        or not workspace.is_dir()
                        or workspace.resolve() != workspace
                    ):
                        raise SessionError("Stored workspace is no longer available.")
                    if profile.home is not None:
                        profile.tool_options["_home_workspace"] = catalog.workspace
                    profile.workspace = str(workspace)
                    catalog = SessionCatalog(store, Path(args.profile), workspace)
                if catalog.needs_branch(selected):
                    branch = selected
                session_id = selected.meta.id
                if catalog.warning:
                    print(catalog.warning, file=sys.stderr)
            except SessionError as exc:
                print(str(exc), file=sys.stderr)
                return 2

        frontend = CLIFrontend(
            agent_name=profile.name,
            store=store,
            model=profile.llm.model,
            mode=args.mode or AccessMode.EDIT,
            review_model=args.review_model,
            catalog=catalog,
        )
        draft = ""
        agent: Agent | None = None
        first = True
        try:
            while True:
                if (
                    agent is None
                    or branch is not None
                    or session_id is None
                    or session_id != getattr(agent.context, "session_id", None)
                ):
                    # Build and acquire the target before retiring the current
                    # agent. Failed switches preserve its lease and frontend state.
                    try:
                        replacement, tool_options = await _build(
                            frontend,
                            profile,
                            store,
                            session_id,
                            ModelStart(args.model if first else None),
                            branch,
                        )
                    except LingCoreError as e:
                        if agent is None:
                            print(f"failed to build agent: {e}", file=sys.stderr)
                            return 2
                        frontend.console.print(
                            f"Could not switch sessions: {e}",
                            style="yellow",
                            markup=False,
                        )
                    else:
                        previous, agent = agent, replacement
                        if branch is not None:
                            session_id = agent.tool_ctx.session_id
                            assert session_id is not None
                            frontend.console.print(
                                f"Branched {branch.meta.id[:8]} into {session_id[:8]} using the selected profile."
                            )
                        if previous is not None:
                            _print_saved_session(frontend, store, previous)
                            await previous.aclose()
                            if frontend.mode == AccessMode.FULL_ACCESS:
                                frontend.mode = AccessMode.EDIT
                                frontend.console.print(
                                    "Host access ended · switched to Edit."
                                )
                        frontend.attach(tool_options, agent.commands, draft=draft)
                        if store is not None:
                            frontend.set_session(
                                getattr(agent.context, "session_id", None)
                            )
                        if first:
                            frontend.show_banner(
                                model=agent.current_model.model,
                                workspace=agent.tool_ctx.workspace,
                                notice=notice,
                            )
                        if session_id is not None and store is not None:
                            meta = store.get(session_id)
                            if meta is not None:
                                frontend.show_resume(meta, agent.context.messages)
                        elif not first:
                            frontend.console.rule("[dim]new session[/]", style="dim")
                        first = False
                else:
                    frontend.console.print("Session is already active.", style="dim")

                assert agent is not None
                try:
                    await run_session(agent, frontend)
                except asyncio.CancelledError:
                    # asyncio.Runner implements Ctrl-C by cancelling the main task.
                    # Agent.run deliberately retains its checkpoint on cancellation;
                    # repair it before the store closes, then let Runner translate
                    # the cancellation to KeyboardInterrupt (exit status 130).
                    if agent.turn_pending_finalization:
                        try:
                            for plugin_notice in agent.drain_plugin_notices():
                                frontend.render(plugin_notice)
                            frontend.render(
                                agent.finalize_cancelled_turn(reason="interrupted")
                            )
                        except Exception as exc:
                            frontend.console.print(
                                f"failed to clean up interrupted turn: {exc}",
                                style="red",
                                markup=False,
                            )
                    raise
                except KeyboardInterrupt:
                    frontend.console.print("\n[dim]interrupted[/]")

                switch = frontend.take_session_switch()
                if switch is None:
                    _print_saved_session(frontend, store, agent)
                    break
                session_id = switch.session_id
                branch = switch.branch
                draft = switch.draft
        finally:
            if agent is not None:
                await agent.aclose()
        return 0
    finally:
        if store is not None:
            store.close()
