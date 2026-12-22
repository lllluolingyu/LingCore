"""Data-only slash command loading and ambiguity-safe resolution."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import yaml

from lingcore.errors import ConfigError
from lingcore.message import UserInput
from lingcore.paths import PathEscapeError, confined_directory
from lingcore.session_commands import SESSION_COMMANDS, session_command

_NAME = re.compile(r"[a-z0-9][a-z0-9_-]*\Z")
_NAMESPACE = re.compile(r"[a-z0-9][a-z0-9-]{0,39}\Z")
_TELEGRAM = re.compile(r"[a-z0-9_]{1,32}\Z")
_MAX_BYTES = 128_000


def read_only_tools(scope: frozenset[str] | None) -> frozenset[str]:
    """Extra reads require an explicit command tool list, even on a schedule."""
    local = frozenset(
        {
            "calendar_list",
            "task_list",
            "episode_read",
            "memory",
            "read_file",
            "list_dir",
            "search",
            "history_read",
        }
    )
    if scope is None:
        return local
    return scope & (
        local
        | {
            "search_web",
            "fetch_url",
            "pdf2md",
            "agenda_read",
            "home_status",
            "reminder_list",
        }
    )


@dataclass(frozen=True)
class Command:
    name: str
    body: str
    namespace: str | None = None
    description: str = ""
    argument_hint: str = ""
    read_only: bool = False
    tools: frozenset[str] | None = None
    required_tools: frozenset[str] = frozenset()
    schedulable: bool = True

    def scheduled_grants(self, available: frozenset[str]) -> frozenset[str] | None:
        grants = available & read_only_tools(self.tools)
        if not self.schedulable or not self.required_tools <= grants:
            return None
        # Only a nonempty declared list implies some tool is necessary.
        if self.tools and not grants:
            return None
        return grants

    def permits_schedule(self, available: frozenset[str]) -> bool:
        return self.scheduled_grants(available) is not None

    @property
    def qualified_name(self) -> str:
        return f"/{self.namespace}:{self.name}" if self.namespace else f"/{self.name}"

    @property
    def accepts_arguments(self) -> bool:
        # The hint is optional even in templates that consume the user's text.
        return bool(self.argument_hint.strip()) or "$ARGUMENTS" in self.body

    @property
    def telegram_name(self) -> str:
        return (
            f"{self.namespace}_{self.name}" if self.namespace else self.name
        ).replace("-", "_")

    def metadata(self) -> dict[str, str]:
        return {
            "name": self.qualified_name,
            "description": self.description,
            "argument_hint": self.argument_hint,
            "telegram_name": self.telegram_name,
            "completion": "insert" if self.accepts_arguments else "submit",
        }


class CommandCatalog:
    def __init__(self, commands: Iterable[Command] = ()) -> None:
        self._commands: dict[str, Command] = {}
        for command in commands:
            self.add(command)

    @property
    def commands(self) -> tuple[Command, ...]:
        return tuple(self._commands.values())

    def add(self, command: Command) -> None:
        if not _NAME.fullmatch(command.name) or (
            command.namespace is not None
            and not _NAMESPACE.fullmatch(command.namespace)
        ):
            raise ConfigError("invalid plugin command name")
        if command.qualified_name in self._commands:
            raise ConfigError(f"duplicate command {command.qualified_name}")
        self._commands[command.qualified_name] = command

    def extend(self, other: CommandCatalog) -> None:
        duplicates = self._commands.keys() & other._commands.keys()
        if duplicates:
            raise ConfigError(f"duplicate command {sorted(duplicates)[0]}")
        self._commands.update(other._commands)

    def metadata(self) -> list[dict[str, str]]:
        # Session controls are interactive only. They have no model prompt,
        # tool grant or schedulable entry in the template catalog.
        return [
            command.metadata()
            for command in self.commands
            if command.qualified_name not in SESSION_COMMANDS
        ] + [
            {
                "name": name,
                "description": description,
                "argument_hint": "",
                "telegram_name": name[1:],
                "kind": "session",
                "completion": "submit",
            }
            for name, description in SESSION_COMMANDS.items()
        ]

    def telegram_commands(self, *, reserved: Iterable[str] = ()) -> tuple[Command, ...]:
        blocked = {name.lstrip("/") for name in reserved}
        counts: dict[str, int] = {}
        for command in self.commands:
            counts[command.telegram_name] = counts.get(command.telegram_name, 0) + 1
        return tuple(
            command
            for command in self.commands
            if _TELEGRAM.fullmatch(command.telegram_name)
            and command.telegram_name not in blocked
            and counts[command.telegram_name] == 1
            and self.resolve("/" + command.telegram_name, reserved=blocked) is not None
        )

    def match(self, raw: str, *, reserved: Iterable[str] = ()) -> Command | None:
        match = re.match(r"^/([^\s]+)(?:\s+([\s\S]*))?$", raw.lstrip())
        if match is None:
            return None
        # Command names are lowercase by construction; Telegram clients and
        # users may still type /Review, so matching is case-insensitive.
        name = match[1].split("@", 1)[0].lower()
        blocked = {item.lstrip("/").lower() for item in reserved}
        if name in blocked:
            return None
        # Qualified names cannot collide with frontend commands. Everything else
        # has one combined candidate set, including Telegram's lossy aliases.
        if ":" in name:
            command = self._commands.get("/" + name)
        else:
            candidates = [
                command
                for command in self.commands
                if command.name == name
                or (command.telegram_name == name and _TELEGRAM.fullmatch(name))
            ]
            command = candidates[0] if len(candidates) == 1 else None
        return command

    def resolve(self, raw: str, *, reserved: Iterable[str]) -> UserInput | None:
        if session_command(raw):
            return None
        command = self.match(raw, reserved=reserved)
        if command is None:
            return None
        parts = raw.lstrip().split(None, 1)
        return UserInput(
            text=command.body.replace("$ARGUMENTS", parts[1] if len(parts) > 1 else ""),
            display_text=raw,
            read_only=command.read_only,
            command_tools=command.tools,
        )


def load_commands(root: Path, namespace: str | None = None) -> CommandCatalog:
    """Read ``*.md`` in a commands directory without importing plugin code."""
    root = Path(root)
    catalog = CommandCatalog()
    if not root.exists():
        return catalog
    try:
        with confined_directory(root.parent, root.name) as directory:
            for name, _, is_file, is_symlink in sorted(directory.iter_entries()):
                if not name.endswith(".md"):
                    continue
                if is_symlink or not is_file:
                    raise ConfigError(f"command {name!r} must be a regular file")
                with directory.open_regular(name) as handle:
                    payload = handle.read(_MAX_BYTES + 1)
                if len(payload) > _MAX_BYTES:
                    raise ConfigError(f"command {name!r} is too large")
                content = payload.decode("utf-8").replace("\r\n", "\n")
                metadata = {}
                body = content
                if content.startswith("---\n"):
                    parts = content.split("\n---", 1)
                    if len(parts) != 2 or (parts[1] and not parts[1].startswith("\n")):
                        raise ConfigError(f"invalid command frontmatter in {name!r}")
                    parsed = yaml.safe_load(parts[0][4:]) or {}
                    if (
                        not isinstance(parsed, dict)
                        or set(parsed)
                        - {
                            "description",
                            "argument_hint",
                            "read_only",
                            "tools",
                            "required_tools",
                            "schedulable",
                        }
                        or any(
                            not isinstance(parsed[key], str)
                            for key in ("description", "argument_hint")
                            if key in parsed
                        )
                        or any(
                            not isinstance(parsed[key], bool)
                            for key in ("read_only", "schedulable")
                            if key in parsed
                        )
                        or any(
                            not isinstance(parsed[key], list)
                            or any(
                                not isinstance(t, str) or not _NAME.fullmatch(t)
                                for t in parsed[key]
                            )
                            for key in ("tools", "required_tools")
                            if key in parsed
                        )
                        or (
                            "tools" in parsed
                            and not set(parsed.get("required_tools", []))
                            <= set(parsed["tools"])
                        )
                    ):
                        raise ConfigError(f"invalid command metadata in {name!r}")
                    metadata = parsed
                    body = parts[1].removeprefix("\n")
                catalog.add(
                    Command(
                        Path(name).stem,
                        body,
                        namespace,
                        description=metadata.get("description", ""),
                        argument_hint=metadata.get("argument_hint", ""),
                        read_only=metadata.get("read_only", False),
                        tools=frozenset(metadata["tools"])
                        if "tools" in metadata
                        else None,
                        required_tools=frozenset(metadata.get("required_tools", ())),
                        schedulable=metadata.get("schedulable", True),
                    )
                )
    except (OSError, UnicodeError, yaml.YAMLError, PathEscapeError) as exc:
        raise ConfigError(
            f"cannot load commands from {root.name!r}: {type(exc).__name__}"
        ) from None
    return catalog


def discover_commands(profile: object) -> CommandCatalog:
    """Discover explicitly enabled commands without loading tool/hook modules."""
    from lingcore.plugins.discovery import discover_plugins, require_healthy
    from lingcore.plugins.manifest import component_path

    source_dir = getattr(profile, "_source_dir", None)
    catalog = CommandCatalog()
    problems: dict[str, str] = {}
    found = discover_plugins(source_dir, problems=problems)
    require_healthy(getattr(profile, "plugins", ()), problems)
    for name in getattr(profile, "plugins", ()):
        if name not in found:
            raise ConfigError(f"unknown enabled plugin {name!r}")
        plugin = found[name]
        if plugin.manifest.commands is not None:
            catalog.extend(
                load_commands(
                    component_path(plugin.root, plugin.manifest.commands), name
                )
            )
    if source_dir is not None:
        catalog.extend(load_commands(source_dir / "commands"))
    return catalog
