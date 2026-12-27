"""Parsing and runtime binding for built-in tool options.

This module lives above ``lingcore.tools.builtin`` so profile loading and
offline diagnostics can validate options without importing and registering the
built-in tool package.
"""

from __future__ import annotations

import ipaddress
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lingcore.errors import ConfigError

if TYPE_CHECKING:
    from lingcore.config import AgentProfile
    from lingcore.plugins.commands import CommandCatalog

# Confinement and chat-channel routing must agree about every state file.
# Daily state is always scoped because the home service can use it without tools.
PROFILE_STATE_FILES = (
    ("daily_state", ".lingcore/daily.sqlite3", frozenset[str]()),
    ("memory", "memory.md", frozenset({"memory"})),
    ("world", ".lingcore/world.md", frozenset({"world"})),
    (
        "calendar",
        "calendar.ics",
        frozenset(
            {"calendar_add", "calendar_update", "calendar_list", "calendar_remove"}
        ),
    ),
)


def runtime_options(
    profile: AgentProfile,
    overrides: dict[str, Any] | None,
    commands: CommandCatalog,
    state_dir: Path | None,
) -> dict[str, Any]:
    """Bind host-owned options to this agent's effective tool settings."""
    from lingcore.home.config import bind_home_options
    from lingcore.paths import PathEscapeError, resolve_confined

    options = overrides if overrides is not None else dict(profile.tool_options)
    if state_dir is not None:
        for key, default, _ in PROFILE_STATE_FILES:
            settings = options.get(key, {})
            raw = Path(settings.get("path", default))
            if raw.is_absolute() and not settings.get("allow_absolute_path", False):
                raise ConfigError(f"absolute {key} path requires allow_absolute_path")
            try:
                resolve_confined(state_dir, raw)
            except PathEscapeError:
                raise ConfigError(
                    f"{key} path escapes the explicit state directory"
                ) from None
    bind_home_options(profile, options, commands, isolated=state_dir is not None)
    return options


SEARCH_OPTION_PATH = "tool_options.search"
SEARCH_DEFAULT_EXCLUDE_DIRS = (
    ".git",
    ".hg",
    ".svn",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    "dist",
    "build",
    ".next",
    ".nuxt",
    ".svelte-kit",
    ".astro",
    ".turbo",
    ".parcel-cache",
    ".vite",
    "storybook-static",
)
_SEARCH_OPTION_NAMES = frozenset(
    {
        "max_hits",
        "max_hits_per_file",
        "max_line_chars",
        "max_files_scanned",
        "max_dir_entries",
        "max_file_bytes",
        "max_depth",
        "max_context_lines",
        "time_budget_ms",
        "offload_over_chars",
        "exclude_dirs",
    }
)


@dataclass(frozen=True, slots=True)
class SearchOptions:
    max_hits: int
    max_hits_per_file: int
    max_line_chars: int
    max_files_scanned: int
    max_dir_entries: int
    max_file_bytes: int
    max_depth: int
    max_context_lines: int
    time_budget_ms: int
    offload_over_chars: int
    exclude_dirs: frozenset[str]


def int_option(
    options: Mapping[str, Any],
    name: str,
    default: int,
    *,
    minimum: int = 0,
    maximum: int | None = None,
    option_path: str,
) -> int:
    """Read a bounded integer while preserving the built-ins' error style."""
    raw = options.get(name, default)
    if isinstance(raw, bool):
        raise ConfigError(f"{option_path}.{name} must be an integer")
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise ConfigError(f"{option_path}.{name} must be an integer") from None
    if value < minimum or (maximum is not None and value > maximum):
        upper = f" and <= {maximum}" if maximum is not None else ""
        raise ConfigError(f"{option_path}.{name} must be >= {minimum}{upper}")
    return value


def bool_option(
    options: Mapping[str, Any], name: str, default: bool, *, option_path: str
) -> bool:
    """Read a strict boolean option (strings and integers are rejected)."""
    raw = options.get(name, default)
    if not isinstance(raw, bool):
        raise ConfigError(f"{option_path}.{name} must be a boolean")
    return raw


def split_hook_options(
    key: str, raw: Mapping[str, Any]
) -> tuple[bool, Mapping[str, Any]]:
    """Separate the runner's notice setting from a hook plugin's own options."""
    if "silent" not in raw:
        return False, raw
    silent = bool_option(raw, "silent", False, option_path=f"tool_options.{key}")
    return silent, {k: v for k, v in raw.items() if k != "silent"}


def str_tuple_option(
    options: Mapping[str, Any],
    name: str,
    default: Sequence[str],
    *,
    option_path: str,
) -> tuple[str, ...]:
    """Read a list/tuple of non-empty strings as an immutable tuple."""
    raw = options.get(name, default)
    if not isinstance(raw, (list, tuple)) or any(
        not isinstance(item, str) or not item.strip() for item in raw
    ):
        raise ConfigError(f"{option_path}.{name} must be a list of non-empty strings")
    return tuple(item.strip() for item in raw)


def parse_search_options(raw: object) -> SearchOptions:
    """Validate and normalize the complete ``tool_options.search`` mapping."""
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{SEARCH_OPTION_PATH} must be a mapping")
    unknown = [name for name in raw if name not in _SEARCH_OPTION_NAMES]
    if unknown:
        name = sorted(str(item) for item in unknown)[0]
        raise ConfigError(f"{SEARCH_OPTION_PATH}.{name} is not supported")
    excludes = str_tuple_option(
        raw,
        "exclude_dirs",
        SEARCH_DEFAULT_EXCLUDE_DIRS,
        option_path=SEARCH_OPTION_PATH,
    )
    for name in excludes:
        if name in {".", ".."} or Path(name).name != name:
            raise ConfigError(
                f"{SEARCH_OPTION_PATH}.exclude_dirs entries must be directory names"
            )
    return SearchOptions(
        max_hits=int_option(
            raw, "max_hits", 100, minimum=1, option_path=SEARCH_OPTION_PATH
        ),
        max_hits_per_file=int_option(
            raw, "max_hits_per_file", 10, minimum=1, option_path=SEARCH_OPTION_PATH
        ),
        max_line_chars=int_option(
            raw, "max_line_chars", 200, minimum=1, option_path=SEARCH_OPTION_PATH
        ),
        max_files_scanned=int_option(
            raw,
            "max_files_scanned",
            5_000,
            minimum=1,
            option_path=SEARCH_OPTION_PATH,
        ),
        max_dir_entries=int_option(
            raw,
            "max_dir_entries",
            10_000,
            minimum=1,
            option_path=SEARCH_OPTION_PATH,
        ),
        max_file_bytes=int_option(
            raw,
            "max_file_bytes",
            256 * 1024,
            minimum=1,
            option_path=SEARCH_OPTION_PATH,
        ),
        max_depth=int_option(
            raw, "max_depth", 25, minimum=0, option_path=SEARCH_OPTION_PATH
        ),
        max_context_lines=int_option(
            raw,
            "max_context_lines",
            5,
            minimum=0,
            option_path=SEARCH_OPTION_PATH,
        ),
        time_budget_ms=int_option(
            raw,
            "time_budget_ms",
            5_000,
            minimum=1,
            option_path=SEARCH_OPTION_PATH,
        ),
        offload_over_chars=int_option(
            raw,
            "offload_over_chars",
            8_000,
            minimum=0,
            option_path=SEARCH_OPTION_PATH,
        ),
        exclude_dirs=frozenset(excludes),
    )


TODO_OPTION_PATH = "tool_options.todo_write"
_TODO_OPTION_NAMES = frozenset({"max_items"})


def parse_todo_max_items(raw: object) -> int:
    """Validate ``tool_options.todo_write`` and return its item cap."""
    from lingcore.todos import DEFAULT_MAX_TODOS

    if not isinstance(raw, Mapping):
        raise ConfigError(f"{TODO_OPTION_PATH} must be a mapping")
    unknown = sorted(str(name) for name in raw if name not in _TODO_OPTION_NAMES)
    if unknown:
        raise ConfigError(f"unknown {TODO_OPTION_PATH} option(s): {', '.join(unknown)}")
    return int_option(
        raw,
        "max_items",
        DEFAULT_MAX_TODOS,
        minimum=1,
        maximum=100,
        option_path=TODO_OPTION_PATH,
    )


FETCH_OPTION_PATH = "tool_options.fetch_url"

IPNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network


@dataclass(frozen=True, slots=True)
class NetworkPolicy:
    """The public-web policy for every LingCore network client.

    It lives under ``tool_options.fetch_url`` and governs both ``fetch_url``
    and the bundled browser plugin, so the two can never disagree.
    """

    allow_private_hosts: bool = False
    confirm_private_hosts: bool = True
    confirm_urls: bool = False
    allowed_networks: tuple[IPNetwork, ...] = ()


NETWORK_POLICY_KEYS = frozenset(
    {"allow_private_hosts", "confirm_private_hosts", "allowed_networks"}
)


def parse_network_policy(raw: object) -> NetworkPolicy:
    """Validate the network-policy keys of ``tool_options.fetch_url``.

    The other fetch options keep their call-time parsing. Booleans are strict:
    an environment expansion such as ``"${VAR:-false}"`` arrives as a string,
    and treating it as truthy would silently open private hosts.
    """
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{FETCH_OPTION_PATH} must be a mapping")
    return NetworkPolicy(
        allow_private_hosts=bool_option(
            raw, "allow_private_hosts", False, option_path=FETCH_OPTION_PATH
        ),
        confirm_private_hosts=bool_option(
            raw, "confirm_private_hosts", True, option_path=FETCH_OPTION_PATH
        ),
        confirm_urls=bool_option(
            raw, "confirm_urls", False, option_path=FETCH_OPTION_PATH
        ),
        allowed_networks=parse_fetch_allowed_networks(raw),
    )


def parse_fetch_allowed_networks(raw: object) -> tuple[IPNetwork, ...]:
    """Validate ``tool_options.fetch_url.allowed_networks`` as CIDR ranges.

    Strict parsing rejects host bits (``198.18.0.1/15``) so a typo can't
    silently widen or shift the exempted range.
    """
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{FETCH_OPTION_PATH} must be a mapping")
    entries = str_tuple_option(
        raw, "allowed_networks", (), option_path=FETCH_OPTION_PATH
    )
    networks: list[IPNetwork] = []
    for entry in entries:
        try:
            networks.append(ipaddress.ip_network(entry))
        except ValueError as exc:
            raise ConfigError(
                f"{FETCH_OPTION_PATH}.allowed_networks: invalid network {entry!r} ({exc})"
            ) from None
    return tuple(networks)
