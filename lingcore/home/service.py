"""One local home process per profile with optional chat transports."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import stat
import sys
from collections.abc import AsyncIterator, Iterator
from contextlib import (
    AbstractAsyncContextManager,
    AsyncExitStack,
    asynccontextmanager,
    contextmanager,
)
from pathlib import Path
from typing import TYPE_CHECKING

from lingcore.errors import ConfigError, LingCoreError
from lingcore.home.activity import HomeActivity
from lingcore.home.console import chat, connection
from lingcore.paths import confined_directory
from lingcore.profiles import initialize_state_directory

if TYPE_CHECKING:
    from lingcore.config import AgentProfile


def home_socket_path(directory: Path, *, create: bool = False) -> Path:
    """Choose the same address on both ends, within the BSD sun_path limit."""
    canonical = directory.resolve()
    path = canonical / "home.sock"
    if len(os.fsencode(path)) <= 103:
        return path
    runtime = Path("/tmp") / f"lingcore-{os.getuid()}"
    if create:
        runtime.mkdir(mode=0o700, exist_ok=True)
    info = runtime.lstat()
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.getuid()
        or info.st_mode & 0o077
    ):
        raise ConfigError(
            "home socket runtime directory must be private to this account"
        )
    return runtime / (hashlib.sha256(os.fsencode(canonical)).hexdigest()[:32] + ".sock")


@asynccontextmanager
async def running_home(
    profile: AgentProfile,
    directory: Path | None = None,
    *,
    lark: str | None = None,
    telegram: str | None = None,
) -> AsyncIterator[HomeActivity]:
    """Own the profile socket, scheduler and channel lifetimes as one service."""
    with reserve_home(profile, directory, lark=lark, telegram=telegram) as service:
        async with service as activity:
            yield activity


@contextmanager
def reserve_home(
    profile: AgentProfile,
    directory: Path | None = None,
    *,
    lark: str | None = None,
    telegram: str | None = None,
) -> Iterator[AbstractAsyncContextManager[HomeActivity]]:
    """Claim the profile now and let its host run the service in its event loop."""
    from lingcore.home.config import validate_scheduled_commands

    if profile.home is None:
        raise ConfigError("profile has no home configuration")
    validate_scheduled_commands(profile)
    if directory is None:
        root = Path(getattr(profile, "_source_dir")).resolve()
        directory = initialize_state_directory(root / ".lingcore", root=root) / "home"
    with confined_directory(
        directory.parent, directory.name, create=True, permissions=0o700
    ) as d:
        if directory.stat().st_mode & 0o077 or directory.stat().st_uid != os.getuid():
            raise ConfigError(
                "home directory must be private to the service account (0700)"
            )
        with d.open_lock_file("service.lock") as lock:
            if not lock.try_acquire():
                raise ConfigError("a home process already owns this profile")
            yield _run_reserved_home(profile, directory, lark, telegram)


@asynccontextmanager
async def _run_reserved_home(
    profile: AgentProfile, directory: Path, lark: str | None, telegram: str | None
) -> AsyncIterator[HomeActivity]:
    from lingcore.home.scheduler import Scheduler, Send

    assert profile.home is not None
    activity = HomeActivity()
    clients: set[asyncio.Task[None]] = set()

    def accept(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.create_task(
            connection(profile, reader, writer, activity=activity)
        )
        clients.add(task)
        task.add_done_callback(clients.discard)

    async def stop_clients() -> None:
        for task in clients:
            task.cancel()
        await asyncio.gather(*clients, return_exceptions=True)

    routes: dict[str, Send] = {}

    async def send(route: str, body: str, key: str) -> None:
        transport, identity = route.split(":", 1)
        if transport not in routes:
            raise ConfigError(f"home transport {transport} is offline")
        await routes[transport](identity, body, key)

    async with AsyncExitStack() as stack:
        path = home_socket_path(directory, create=True)
        if os.path.lexists(path):
            if not stat.S_ISSOCK(path.lstat().st_mode):
                raise ConfigError("home.sock is occupied by another file")
            path.unlink()
        server = await asyncio.start_unix_server(
            accept, path=path, limit=32 * 1024 * 1024
        )
        stack.callback(path.unlink, missing_ok=True)
        await stack.enter_async_context(server)
        stack.push_async_callback(stop_clients)
        stack.callback(server.close)
        if telegram:
            from lingcore.integrations.telegram.application import (
                create_telegram_application,
            )
            from lingcore.integrations.telegram.config import load_telegram_config

            config = load_telegram_config(profile, telegram, mode="polling")
            app = create_telegram_application(profile, config)
            await stack.enter_async_context(app)
            if app.post_init:
                await app.post_init(app)
            await app.start()
            if app.post_stop:
                stack.push_async_callback(app.post_stop, app)
            stack.push_async_callback(app.stop)
            assert app.updater is not None
            await app.updater.start_polling(drop_pending_updates=False)
            stack.push_async_callback(app.updater.stop)

            async def telegram_send(identity: str, body: str, key: str) -> None:
                if int(identity) not in config.allowed_user_ids:
                    raise ConfigError("recipient is outside Telegram allowlist")
                await app.bot.send_message(chat_id=int(identity), text=body)

            routes["telegram"] = telegram_send
        async with asyncio.TaskGroup() as group:
            tasks: list[asyncio.Task[None]] = []
            if lark:
                from lingcore.integrations.lark.application import (
                    create_lark_channel,
                    serve_lark,
                )
                from lingcore.integrations.lark.config import load_lark_config

                lc = load_lark_config(profile, lark)
                channel = create_lark_channel(lc)

                async def lark_send(identity: str, body: str, key: str) -> None:
                    if identity not in lc.allowed_user_ids:
                        raise ConfigError("recipient is outside Lark allowlist")
                    result = await channel.send(
                        identity,
                        {"text": body},
                        {
                            "receive_id_type": "open_id",
                            "uuid": hashlib.sha256(
                                f"{identity}:{key}".encode()
                            ).hexdigest()[:32],
                        },
                    )
                    if not result.success:
                        raise OSError("Lark delivery failed")

                routes[lc.domain] = lark_send
                tasks.append(
                    group.create_task(serve_lark(profile, lc, channel=channel))
                )
            for principal in profile.home.principals.values():
                if (
                    principal.notify != "local"
                    and principal.notify.split(":")[0] not in routes
                ):
                    raise ConfigError("enable the transport selected by home notify")
            tasks.append(
                group.create_task(Scheduler(profile, send, activity=activity).run())
            )
            try:
                yield activity
            finally:
                for task in tasks:
                    task.cancel()


async def serve(
    profile: AgentProfile,
    directory: Path,
    *,
    lark: str | None = None,
    telegram: str | None = None,
) -> None:
    async with running_home(profile, directory, lark=lark, telegram=telegram):
        await asyncio.Event().wait()


def home_command(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="lingcore home")
    parser.add_argument("action", choices=["serve", "chat", "inbox", "retry", "status"])
    parser.add_argument(
        "--json", action="store_true", help="Print machine-readable Home status"
    )
    parser.add_argument("-p", "--profile", default="profiles/daily")
    parser.add_argument("--lark-config")
    parser.add_argument("--telegram-config")
    parser.add_argument(
        "--principal", help="select a principal for chat, inbox or retry"
    )
    args = parser.parse_args(argv)
    if args.json and args.action != "status":
        parser.error("--json applies only to status")
    from lingcore.config import AgentProfile

    try:
        profile = AgentProfile.load(args.profile)
        if profile.home is None:
            raise ConfigError("profile has no home configuration")
        if args.principal and args.action not in {"chat", "inbox", "retry"}:
            raise ConfigError("--principal applies only to chat, inbox or retry")
        if args.action == "status":
            from lingcore.home.status import owner_health

            report = owner_health(profile)
            if args.json:
                print(json.dumps(report))
            else:
                for key, value in report.items():
                    label = key.replace("_", " ").capitalize()
                    print(f"{label:<24} {value if value is not None else 'unknown'}")
            return int(
                report["scheduler"] != "healthy"
                or bool(report["pending_after_failure"])
            )
        root = Path(getattr(profile, "_source_dir"))
        with confined_directory(
            root, ".lingcore", create=True, permissions=0o700
        ) as parent:
            directory = parent.path / "home"
            if args.action == "serve":
                asyncio.run(
                    serve(
                        profile,
                        directory,
                        lark=args.lark_config,
                        telegram=args.telegram_config,
                    )
                )
            elif args.action == "chat":
                info = directory.lstat()
                if (
                    not stat.S_ISDIR(info.st_mode)
                    or info.st_mode & 0o077
                    or info.st_uid != os.getuid()
                ):
                    raise ConfigError(
                        "home socket directory must be private to this account"
                    )
                principal = args.principal or "owner"
                if principal not in profile.home.principals:
                    raise ConfigError("unknown home principal")
                asyncio.run(
                    chat(
                        home_socket_path(directory),
                        profile=profile,
                        principal=principal,
                    )
                )
            else:
                from lingcore.home.state import context, database, local_inbox
                from lingcore.integrations._profiles import principal_profile

                ctx = context(principal_profile(profile, args.principal or "owner"))
                if args.action == "retry":
                    with database(ctx) as db:
                        count = db.execute("DELETE FROM delivery_failures").rowcount
                    print(f"Queued {count} deliveries for retry.")
                else:
                    for row in local_inbox(ctx):
                        print(row["body"])
        return 0
    except KeyboardInterrupt:
        return 130
    except (OSError, LingCoreError, ImportError, ExceptionGroup) as exc:
        print(f"home: {exc}", file=sys.stderr)
        return 2
