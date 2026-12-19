"""Launch a profile over the CLI or inspect it with ``lingcore doctor``.

This is the composition root: it parses args, loads the profile, opens the
profile's session store (history + resume), builds the CLI frontend, wires the
frontend's confirmation handler into the agent's tool context, and runs the
session loop. Everything below ``Agent`` and ``Frontend`` stays untouched when
a different frontend is added.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import sys
from io import TextIOWrapper
from pathlib import Path
from typing import TYPE_CHECKING

from lingcore.errors import ConfigError, LingCoreError, SessionError
from lingcore.io.base import run_session
from lingcore.profiles import (
    PROFILE_TEMPLATE_FILES,
    default_profile_path,
    initialize_profile,
    user_profiles_dir,
    validate_profile_name,
)

if TYPE_CHECKING:
    from lingcore.agent import Agent
    from lingcore.io.cli import CLIFrontend
    from lingcore.sessions import SessionMeta, SessionStore

# Source checkouts use their repository example; installed wheels use the
# writable copy created by ``lingcore profile init`` in the user state dir.
_DEFAULT_PROFILE = default_profile_path()


def _telegram_dependency_missing(exc: ModuleNotFoundError) -> bool:
    name = exc.name or ""
    return name == "telegram" or name.startswith("telegram.") or name == "tornado"


def _print_telegram_install_hint() -> None:
    print(
        "Telegram support is not installed. Install it with:\n"
        'pip install "lingcore[telegram]"',
        file=sys.stderr,
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="lingcore",
        description="Run, diagnose, or initialize a LingCore agent profile.",
    )
    parser.add_argument(
        "--profile",
        "-p",
        default=str(_DEFAULT_PROFILE),
        help="Path to an agent profile YAML (default: repository coding "
        "profile, or the user copy created by `lingcore profile init`).",
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=(
            "doctor",
            "telegram",
            "lark",
            "feishu",
            "profile",
            "plugin",
            "siwc",
            "trace",
            "eval",
        ),
        help="Run diagnostics, a chat channel, traces, evaluations, or profile management.",
    )
    parser.add_argument(
        "--workspace",
        "-w",
        default=None,
        help="Override the profile's workspace directory.",
    )
    g = parser.add_mutually_exclusive_group()
    g.add_argument(
        "--continue",
        "-c",
        dest="continue_",
        action="store_true",
        help="Resume the most recent session for this profile.",
    )
    g.add_argument(
        "--resume",
        metavar="ID",
        help="Resume a stored session by unique id prefix.",
    )
    g.add_argument(
        "--no-session",
        action="store_true",
        help="Run without persisting this session.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Include delegated worker sessions in --list-sessions",
    )
    g.add_argument(
        "--list-sessions",
        action="store_true",
        help="List stored sessions for this profile and exit.",
    )
    parser.add_argument(
        "--lark-config",
        "--feishu-config",
        default=None,
        help="Lark/Feishu YAML path (default: <profile>/lark.yaml).",
    )
    parser.add_argument(
        "--telegram-config",
        default=None,
        help="Telegram YAML path (default: <profile>/telegram.yaml).",
    )
    parser.add_argument(
        "--telegram-mode",
        choices=("polling", "webhook"),
        default=None,
        help="Override the Telegram config's polling/webhook mode.",
    )
    args = parser.parse_args(argv)
    if args.command == "profile":
        parser.error(
            "use profile management as `lingcore profile init|list|diff|upgrade`"
        )
    if args.command == "plugin":
        parser.error("use plugin management as `lingcore plugin list|info|new`")
    if args.command == "siwc":
        parser.error(
            "use SIWC authentication as `lingcore siwc login|accounts|models|logout`"
        )
    if args.command == "trace":
        parser.error("use trace inspection as `lingcore trace show <directory>`")
    if args.command == "eval":
        parser.error(
            "use evaluation as `lingcore eval run <suite> --output <directory>`"
        )
    if args.command in {"telegram", "lark", "feishu"}:
        conflicts = []
        if args.continue_:
            conflicts.append("--continue")
        if args.resume:
            conflicts.append("--resume")
        if args.no_session:
            conflicts.append("--no-session")
        if args.list_sessions:
            conflicts.append("--list-sessions")
        if args.workspace is not None:
            conflicts.append("--workspace")
        if conflicts:
            channel_name = "Telegram" if args.command == "telegram" else "Lark/Feishu"
            parser.error(channel_name + " mode does not accept " + ", ".join(conflicts))
    if args.telegram_config is not None and args.command not in {"doctor", "telegram"}:
        parser.error("--telegram-config is only valid with doctor or telegram")
    if args.lark_config is not None and args.command not in {
        "doctor",
        "lark",
        "feishu",
    }:
        parser.error("--lark-config is only valid with doctor, lark or feishu")
    if args.telegram_mode is not None and args.command != "telegram":
        parser.error("--telegram-mode is only valid with telegram")
    return args


def _profile_command(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="lingcore profile",
        description="List templates, initialize a writable profile or update a Daily copy.",
    )
    commands = parser.add_subparsers(dest="profile_command", required=True)
    init = commands.add_parser(
        "init", help="Copy an immutable template into writable user state."
    )
    init.add_argument(
        "template",
        nargs="?",
        choices=tuple(PROFILE_TEMPLATE_FILES),
        default="coding",
        help="Template to copy (default: coding).",
    )
    target = init.add_mutually_exclusive_group()
    target.add_argument(
        "--name",
        help="Name under the user profiles directory (default: template name).",
    )
    target.add_argument(
        "--destination",
        "-d",
        help="Explicit destination directory instead of the user state dir.",
    )
    commands.add_parser("list", help="List the immutable templates in this wheel.")
    for action in ("diff", "upgrade"):
        sub = commands.add_parser(
            action, help="Check or update unmodified Daily template files."
        )
        sub.add_argument("template", choices=["daily"])
        dest = sub.add_mutually_exclusive_group()
        dest.add_argument("--name", help="Profile name under user profiles.")
        dest.add_argument(
            "-d", "--destination", help="Path to a writable profile copy."
        )
        if action == "upgrade":
            sub.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.profile_command == "list":
        print("Available profile templates:")
        for name in PROFILE_TEMPLATE_FILES:
            print(f"  {name}")
        print(f"Writable profiles directory: {user_profiles_dir()}")
        return 0
    try:
        if args.profile_command in {"diff", "upgrade"}:
            from lingcore.profile_upgrade import update_profile

            name = args.template if args.name is None else args.name
            validate_profile_name(name)
            root = (
                Path(args.destination).expanduser()
                if args.destination
                else user_profiles_dir() / name
            )
            apply = args.profile_command == "upgrade" and not args.dry_run
            plan = update_profile(root, args.template, apply=apply)
            print(f"{'Applied' if apply else 'Preview'} for {root}")
            for relative, status in plan.items():
                print(f"  {status}  {relative}")
            return 0
        destination = initialize_profile(
            args.template,
            name=args.name,
            destination=args.destination,
        )
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    print(f"Initialized {args.template!r} profile at {destination}")
    if args.template == "coding":
        print(
            "Next: connect your ChatGPT account with `lingcore siwc login`, then run:"
        )
    elif (destination / ".env.example").is_file():
        print("Next: copy .env.example to .env, fill the required values, and run:")
    else:
        print("Run it with:")
    if destination == _DEFAULT_PROFILE:
        print("  lingcore doctor")
        print("  lingcore")
    else:
        print(f"  lingcore doctor --profile {destination}")
        print(f"  lingcore --profile {destination}")
    return 0


def _print_sessions(
    store: SessionStore | None, notice: str | None, *, include_delegated: bool = False
) -> int:
    """``--list-sessions``: print a table and exit (never builds an Agent)."""
    from rich.console import Console

    from lingcore.io._cli.presentation import session_table

    console = Console()
    if store is None:
        console.print(f"[dim]{notice or 'sessions are disabled for this profile'}[/]")
        return 0
    sessions = store.list(include_delegated=include_delegated)
    if not sessions:
        console.print("[dim]no stored sessions[/]")
        return 0
    console.print(session_table(sessions))
    return 0


def _plugin_command(argv: list[str]) -> int:
    """Inspect plugin data or create a local skeleton without executing code."""
    import re

    from lingcore.config import AgentProfile
    from lingcore.plugins.discovery import (
        discover_plugins,
        engaged_plugins,
        plugin_skills,
    )
    from lingcore.plugins.manifest import EnvironmentName, component_path
    from lingcore.plugins.scaffold import scaffold_plugin

    parser = argparse.ArgumentParser(
        prog="lingcore plugin",
        description="Discover, inspect, or scaffold profile plugins.",
    )
    subcommands = parser.add_subparsers(dest="plugin_command", required=True)
    for action in ("list", "info", "new"):
        command = subcommands.add_parser(action)
        command.add_argument("--profile", "-p", default=str(_DEFAULT_PROFILE))
        if action != "list":
            command.add_argument("name")
        if action == "new":
            command.add_argument("--no-hooks", action="store_true")
            command.add_argument("--no-commands", action="store_true")
    args = parser.parse_args(argv)
    try:
        profile = AgentProfile.load(Path(args.profile))
        profile_dir = getattr(profile, "_source_dir", None)
        if args.plugin_command == "new":
            if profile_dir is None:
                raise ConfigError("plugin scaffolding requires a profile directory")
            destination = scaffold_plugin(
                profile_dir,
                args.name,
                hooks=not args.no_hooks,
                commands=not args.no_commands,
            )
            prefix = args.name.replace("-", "_")
            print(
                f"Created plugin at {destination}\nAdd to your profile (merge with existing lists):"
            )
            print(f"  plugins: [{args.name}]\n  tools: [{prefix}_echo]")
            return 0
        problems: dict[str, str] = {}
        discovered = discover_plugins(profile_dir, problems=problems)
        engagement = engaged_plugins(profile, discovered)

        def components(name: str) -> str:
            plugin = discovered[name]
            manifest = plugin.manifest
            items = ["tools"] if manifest.provides else []
            for label, path in (
                ("skills", manifest.skills),
                ("commands", manifest.commands),
                ("prompt", manifest.prompt),
            ):
                if path is not None and component_path(plugin.root, path).exists():
                    items.append(label)
            if manifest.hooks:
                items.append("hooks")
            return ", ".join(items) or "none"

        if args.plugin_command == "list":
            print("NAME  VERSION  SOURCE  ENGAGEMENT  COMPONENTS")
            for name, plugin in sorted(discovered.items()):
                reason = engagement.get(name, "not engaged")
                print(
                    f"{name}  {plugin.manifest.version}  {plugin.source}  {reason}  {components(name)}"
                )
                for shadowed in plugin.shadowed:
                    print(f"  shadows {shadowed.source}: {shadowed.root}")
            for name, problem in sorted(problems.items()):
                print(f"{name}  -  skipped  {problem}")
            return 0
        if args.name in problems:
            raise ConfigError(problems[args.name])
        if args.name not in discovered:
            raise ConfigError(f"unknown plugin {args.name!r}")
        plugin = discovered[args.name]
        manifest = plugin.manifest
        print(f"{manifest.name} {manifest.version}\n{manifest.description}")
        print(f"Source: {plugin.source}\nRoot: {plugin.root}\nAPI: {manifest.api}")
        if manifest.min_lingcore:
            print(f"Minimum LingCore: {manifest.min_lingcore}")
        print(
            f"Engagement: {engagement.get(args.name, 'not engaged')}\nComponents: {components(args.name)}"
        )
        print(
            f"Options key: {manifest.options_key}\nHook errors: {manifest.on_hook_error}\nHook timeout: {manifest.hook_timeout:g}s"
        )
        for label, value in (
            ("Module", manifest.module),
            ("Hooks class", manifest.hooks),
            ("Skills", manifest.skills),
            ("Commands", manifest.commands),
            ("Prompt", manifest.prompt),
        ):
            if value is not None:
                print(f"{label}: {value}")
        options = profile.tool_options.get(manifest.options_key or manifest.prefix, {})
        print("Environment names:")
        for declaration in manifest.environment:
            env_name = (
                declaration.name
                if isinstance(declaration, EnvironmentName)
                else options.get(declaration.option, declaration.default)
            )
            display = (
                env_name
                if isinstance(env_name, str)
                and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", env_name)
                else "<unset or invalid variable name>"
            )
            print(f"  {display} ({'required' if declaration.required else 'optional'})")
        names = set(manifest.provides)
        for skill in plugin_skills(plugin).values():
            names.update(skill.provides)
        print("Tools:")
        for name in sorted(names):
            print(
                f"  {name}: {'authorized' if name in profile.tools else 'unauthorized'}"
            )
        for requirement in manifest.requires.executables:
            print(
                f"Executable: {requirement.name}"
                + (f" (option {requirement.option})" if requirement.option else "")
            )
        for option_requirement in manifest.requires.options:
            print(
                f"Required option: {option_requirement.key}"
                + (f" — {option_requirement.hint}" if option_requirement.hint else "")
            )
        for shadowed in plugin.shadowed:
            print(f"Shadows {shadowed.source}: {shadowed.root}")
        return 0
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2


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


async def _main_async(args: argparse.Namespace) -> int:
    from lingcore.config import AgentProfile

    profile_path = Path(args.profile)
    try:
        profile = AgentProfile.load(profile_path)
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        if args.profile == str(_DEFAULT_PROFILE) and not _DEFAULT_PROFILE.exists():
            print(
                "note: initialize the wheel's default writable profile with "
                "`lingcore profile init`, or pass --profile pointing at an "
                "existing profile directory.",
                file=sys.stderr,
            )
        return 2

    if args.workspace:
        if profile.home is not None:
            profile.tool_options["_home_workspace"] = str(profile.workspace_path())
        profile.workspace = args.workspace

    if args.command == "doctor":
        from lingcore.doctor import diagnose_profile, print_doctor_report

        additional_requirements = {}
        if args.telegram_config is not None:
            from lingcore.integrations.telegram import load_telegram_config

            try:
                telegram = load_telegram_config(
                    profile,
                    args.telegram_config,
                    require_secrets=False,
                )
            except ConfigError as e:
                print(f"config error: {e}", file=sys.stderr)
                return 2
            additional_requirements = {
                telegram.token_env: "telegram.token_env",
            }
            if (
                telegram.mode == "webhook"
                and telegram.webhook.secret_token_env is not None
            ):
                additional_requirements[telegram.webhook.secret_token_env] = (
                    "telegram.webhook.secret_token_env"
                )
        if args.lark_config is not None:
            from lingcore.integrations.lark import load_lark_config

            try:
                lark = load_lark_config(
                    profile, args.lark_config, require_secrets=False
                )
            except ConfigError as e:
                print(f"config error: {e}", file=sys.stderr)
                return 2
            additional_requirements.update(
                {
                    lark.app_id_env: "lark.app_id_env",
                    lark.app_secret_env: "lark.app_secret_env",
                }
            )
        report = diagnose_profile(
            profile,
            additional_environment_requirements=additional_requirements,
        )
        print_doctor_report(report)
        return report.exit_code

    from lingcore.sessions import open_store

    try:
        store, notice = (None, None) if args.no_session else open_store(profile)
    except (ConfigError, SessionError) as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2

    try:
        if args.list_sessions:
            return _print_sessions(store, notice, include_delegated=args.all)

        resume_meta: SessionMeta | None = None
        if args.continue_ or args.resume:
            if store is None:
                reason = notice or "sessions are disabled for this profile"
                print(f"cannot resume: {reason}", file=sys.stderr)
                return 2
            if args.resume:
                try:
                    resume_meta = store.resolve_prefix(args.resume)
                except SessionError as e:
                    print(str(e), file=sys.stderr)
                    return 2
            else:
                resume_meta = store.latest()
                if resume_meta is None:
                    print(
                        f"no sessions to continue for profile {profile.name!r}",
                        file=sys.stderr,
                    )
                    return 2

        from lingcore.agent import Agent
        from lingcore.io.cli import CLIFrontend

        frontend = CLIFrontend(
            agent_name=profile.name, store=store, model=profile.llm.model
        )
        session_id = resume_meta.id if resume_meta else None
        agent: Agent | None = None
        first = True
        try:
            while True:
                if (
                    agent is None
                    or session_id is None
                    or session_id != getattr(agent.context, "session_id", None)
                ):
                    # Build and acquire the target before retiring the current
                    # agent. Failed switches preserve its lease and frontend state.
                    tool_options = copy.deepcopy(profile.tool_options)
                    try:
                        replacement = Agent.from_profile(
                            profile,
                            confirm=frontend.confirm,
                            base_dir=Path.cwd(),
                            tool_options=tool_options,
                            session_store=store,
                            session_id=session_id,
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
                        if previous is not None:
                            _print_saved_session(frontend, store, previous)
                            await previous.aclose()
                        frontend.attach(tool_options, agent.commands)
                        if store is not None:
                            frontend.set_session(
                                getattr(agent.context, "session_id", None)
                            )
                        if first:
                            frontend.show_banner(
                                model=profile.llm.model,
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
        finally:
            if agent is not None:
                await agent.aclose()
        return 0
    finally:
        if store is not None:
            store.close()


def main(argv: list[str] | None = None) -> int:
    # Legacy consoles and redirected output may use an encoding that cannot
    # represent even the prompt. Respect explicit error handlers and hosts.
    if (
        argv is None
        and isinstance(sys.stdout, TextIOWrapper)
        and sys.stdout.encoding.lower() != "utf-8"
        and sys.stdout.errors in {"strict", "surrogateescape"}
    ):
        sys.stdout.reconfigure(errors="backslashreplace")
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "home":
        from lingcore.home.service import home_command

        return home_command(raw_argv[1:])
    if raw_argv and raw_argv[0] == "superagent":
        from lingcore.superagent.service import service_command

        return service_command(raw_argv[1:])
    if raw_argv and raw_argv[0] == "run":
        from lingcore.delegation.cli import run_command

        return run_command(raw_argv[1:])
    if raw_argv and raw_argv[0] == "eval":
        from lingcore.evaluation.runner import evaluation_command

        return evaluation_command(raw_argv[1:])
    if raw_argv and raw_argv[0] == "trace":
        from lingcore.tracing.inspect import trace_command

        return trace_command(raw_argv[1:])
    if raw_argv and raw_argv[0] == "profile":
        return _profile_command(raw_argv[1:])
    if raw_argv and raw_argv[0] == "plugin":
        return _plugin_command(raw_argv[1:])
    if raw_argv and raw_argv[0] == "siwc":
        from lingcore.siwc import login_command

        return login_command(raw_argv[1:])
    args = _parse_args(raw_argv)
    if args.command in {"lark", "feishu"}:
        from lingcore.integrations.lark.application import run_lark

        try:
            return run_lark(args.profile, lark_config_path=args.lark_config)
        except ModuleNotFoundError as exc:
            if exc.name != "lark_channel" and not (exc.name or "").startswith(
                "lark_channel."
            ):
                raise
            print(
                'Lark/Feishu support is not installed. Install it with:\npip install "lingcore[lark]"',
                file=sys.stderr,
            )
            return 2
        except ConfigError as e:
            print(f"config error: {e}", file=sys.stderr)
            return 2
        except KeyboardInterrupt:
            return 130
    if args.command == "telegram":
        try:
            # This import is deliberately after command selection. Ordinary
            # LingCore and PTB-free doctor runs never import python-telegram-bot.
            from lingcore.integrations.telegram.application import run_telegram
        except ModuleNotFoundError as exc:
            if _telegram_dependency_missing(exc):
                _print_telegram_install_hint()
                return 2
            raise
        try:
            return run_telegram(
                args.profile,
                telegram_config_path=args.telegram_config,
                mode=args.telegram_mode,
            )
        except ConfigError as e:
            print(f"config error: {e}", file=sys.stderr)
            return 2
        except ModuleNotFoundError as exc:
            if _telegram_dependency_missing(exc):
                _print_telegram_install_hint()
                return 2
            raise
        except KeyboardInterrupt:
            return 130
    try:
        return asyncio.run(_main_async(args))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
