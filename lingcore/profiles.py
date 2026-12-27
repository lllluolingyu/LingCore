"""Immutable profile templates and writable user-profile initialization."""

from __future__ import annotations

import os
import re
import shutil
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path

from lingcore.errors import ConfigError
from lingcore.paths import confined_directory

_REPO_PROFILE_ROOT = Path(__file__).resolve().parents[1] / "profiles"
_PACKAGED_TEMPLATE_ROOT = Path(__file__).resolve().parent / "profile_templates"
_PROFILE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def initialize_state_directory(path: Path, *, root: Path | None = None) -> Path:
    """Create empty private state without copying source memories or sessions."""
    absolute = path.expanduser().absolute()
    package = Path(__file__).resolve().parent
    if absolute.resolve().is_relative_to(package):
        raise ConfigError("state directory is inside the installed package")
    base = root.absolute() if root is not None else Path(absolute.anchor)
    if not absolute.is_relative_to(base):
        raise ConfigError("state directory escapes its configured root")
    with confined_directory(
        base,
        absolute.relative_to(base),
        create=True,
        permissions=0o700,
    ) as directory:
        return directory.path


# Keep this manifest explicit: profile workspaces, sessions, memories, secrets,
# and other ignored local artifacts must never leak into a wheel template.
PROFILE_TEMPLATE_FILES: dict[str, tuple[str, ...]] = {
    "psycho": (
        "config.yaml",
        ".env.example",
        "role.md",
        "workflow.md",
        "commands/checkin.md",
        "commands/listen.md",
        "commands/memories.md",
    ),
    "team": (
        "config.yaml",
        ".env.example",
        "lark.yaml",
        "roles/router.yaml",
        "roles/router.md",
        "roles/executor.yaml",
        "roles/executor.md",
        "roles/observer.yaml",
    ),
    "coding": (
        "roles/explorer.yaml",
        "roles/reviewer.yaml",
        "roles/skeptic.yaml",
        "roles/writer.yaml",
        "workflows/review-changes.yaml",
        ".env.example",
        "config.yaml",
        "commands/init.md",
        "role.md",
        "workflow.md",
        "world.md",
    ),
    "frontend": (
        ".env.example",
        "config.yaml",
        "role.md",
        "workflow.md",
        "world.md",
    ),
    "daily": (
        ".env.example",
        "config.yaml",
        "models/rewrite.yaml",
        "role.md",
        "workflow.md",
        "world.md",
        "commands/brief.md",
        "commands/compare.md",
        "commands/event.md",
        "commands/plan.md",
        "commands/summarize.md",
        "commands/today.md",
    ),
    "teaching": (
        ".env.example",
        "config.yaml",
        "role.md",
        "workflow.md",
        "world.md",
    ),
}


def state_home(environment: Mapping[str, str] | None = None) -> Path:
    """Return LingCore's per-user writable application-state directory."""
    env = os.environ if environment is None else environment
    explicit = env.get("LINGCORE_STATE_HOME")
    if explicit:
        return Path(explicit).expanduser().resolve()
    if sys.platform == "win32":
        base = env.get("LOCALAPPDATA")
        if base:
            return (Path(base).expanduser() / "LingCore").resolve()
    if sys.platform == "darwin":
        return (Path.home() / "Library" / "Application Support" / "LingCore").resolve()
    xdg = env.get("XDG_STATE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".local" / "state"
    return (base / "lingcore").resolve()


def user_profiles_dir(environment: Mapping[str, str] | None = None) -> Path:
    return state_home(environment) / "profiles"


def default_profile_path(
    environment: Mapping[str, str] | None = None,
) -> Path:
    """Use the checkout example when present, else the initialized user copy."""
    checkout = _REPO_PROFILE_ROOT / "coding"
    if (checkout / "config.yaml").is_file():
        return checkout
    return user_profiles_dir(environment) / "coding"


def _template_root() -> Path:
    if _PACKAGED_TEMPLATE_ROOT.is_dir():
        return _PACKAGED_TEMPLATE_ROOT
    if _REPO_PROFILE_ROOT.is_dir():
        return _REPO_PROFILE_ROOT
    raise ConfigError("LingCore profile templates are missing from this installation")


def validate_profile_name(profile_name: str) -> None:
    if not _PROFILE_NAME.fullmatch(profile_name):
        raise ConfigError(
            "profile name must start with an ASCII letter or digit and contain "
            "only letters, digits, '.', '_', or '-'"
        )


def initialize_profile(
    template: str = "coding",
    *,
    name: str | None = None,
    destination: str | Path | None = None,
    environment: Mapping[str, str] | None = None,
) -> Path:
    """Copy one immutable template into a new writable profile directory.

    Existing destinations are never merged or overwritten. Copying through a
    sibling temporary directory makes a successfully returned profile complete,
    while failures leave no half-initialized destination behind.
    """
    files = PROFILE_TEMPLATE_FILES.get(template)
    if files is None:
        raise ConfigError(
            f"unknown profile template {template!r}; "
            f"available: {', '.join(PROFILE_TEMPLATE_FILES)}"
        )
    profile_name = template if name is None else name
    validate_profile_name(profile_name)
    if destination is not None and name is not None:
        raise ConfigError(
            "pass either a profile name or an explicit destination, not both"
        )
    target = (
        Path(destination).expanduser().resolve()
        if destination is not None
        else user_profiles_dir(environment) / profile_name
    )
    if target.exists():
        raise ConfigError(f"profile destination already exists: {target}")

    source = _template_root() / template
    missing = [relative for relative in files if not (source / relative).is_file()]
    if missing:
        raise ConfigError(
            f"profile template {template!r} is incomplete; missing: {missing}"
        )

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=f".{target.name}-", dir=target.parent))
        try:
            for relative in files:
                out = temporary / relative
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source / relative, out)
            if template == "daily":
                from lingcore.profile_upgrade import stamp_new

                stamp_new(temporary, template)
            temporary.replace(target)
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
    except OSError as exc:
        raise ConfigError(f"could not initialize profile at {target}: {exc}") from None
    return target
