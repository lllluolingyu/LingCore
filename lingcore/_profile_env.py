"""Profile-local environment loading and explicit model selection."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

from lingcore.errors import ConfigError

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _load_profile_env(profile_file: Path) -> dict[str, str]:
    """Parse only ``<profile dir>/.env`` without mutating ``os.environ``.

    An explicit path is important here: ``python-dotenv`` can discover files by
    walking parent directories when no path is supplied, which would make a
    launch depend on the caller's CWD and could import variables from an
    unrelated checkout. Profile selection is the trust decision, so its exact
    sibling file is the only implicit source.
    """
    env_path = profile_file.parent / ".env"
    if not env_path.is_file():
        return {}
    try:
        # interpolate=False: this file's primary payload is secrets, and an
        # opaque token may legally contain ``${``. Composition belongs to the
        # YAML's own ${VAR} expansion, not to dotenv rewriting values.
        parsed = dotenv_values(
            dotenv_path=env_path,
            encoding="utf-8",
            interpolate=False,
        )
    except (OSError, UnicodeError) as e:
        raise ConfigError(
            f"could not read profile environment file {env_path}: {e}"
        ) from None
    # A bare key (``NAME`` with no '=') has value None in python-dotenv and is
    # intentionally ignored, matching load_dotenv's behavior.
    return {name: value for name, value in parsed.items() if value is not None}


def _expand(value: Any, environment: Mapping[str, str] | None = None) -> Any:
    """Recursively expand ${VAR} / ${VAR:-default} in strings."""
    env = os.environ if environment is None else environment
    if isinstance(value, str):

        def repl(m: re.Match[str]) -> str:
            name, default = m.group(1), m.group(2)
            if name in env:
                return env[name]
            if default is not None:
                return default
            raise ConfigError(
                f"environment variable {name!r} referenced in profile is not set "
                "and has no default"
            )

        return _ENV_PATTERN.sub(repl, value)
    if isinstance(value, dict):
        return {k: _expand(v, env) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v, env) for v in value]
    return value


def expand_profile(raw: dict[str, Any], env: Mapping[str, str]) -> dict[str, Any]:
    """Select one complete llm block before expanding its provider settings."""
    llm = raw.get("llm")
    if isinstance(llm, dict) and "select" in llm:
        options = llm.get("options")
        if set(llm) != {"select", "options"} or not isinstance(options, dict):
            raise ConfigError("llm.select requires only select and options")
        name = _expand(llm["select"], env)
        if not isinstance(name, str) or not isinstance(options.get(name), dict):
            raise ConfigError("llm.select must name a configured model option")
        raw = {**raw, "llm": options[name]}
    return {k: _expand(v, env) for k, v in raw.items()}
