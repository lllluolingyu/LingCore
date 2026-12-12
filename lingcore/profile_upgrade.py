"""Offline update of declared template files. Never diff personal file contents."""

from __future__ import annotations

import hashlib
import json
import secrets
from pathlib import Path

from lingcore.errors import ConfigError
from lingcore.paths import PathEscapeError, confined_directory
from lingcore.profiles import PROFILE_TEMPLATE_FILES, _template_root

_STAMP = Path(".lingcore/template.json")
_LIMIT = 2 * 1024 * 1024
# Daily installs before per-profile receipts. These are SHA-256 hashes of
# the distributed files in v0.7.1 and v0.7.2, never of personal profiles.
_LEGACY: dict[str, set[str]] = {
    ".env.example": {
        "4645b0db609cd9e2c8f8390ba61b71557753ac1bc5775a0a0d73f3ce988c4c98"
    },
    "commands/brief.md": {
        "44163359af2e532d2d73e8b2822915abfd3ec49c96a5ea52a8352ae793f93c6f"
    },
    "commands/compare.md": {
        "b616552a4a15c0810db2362cb2ab8c78d3e8b4f745542d1aa9c9076a417b1159"
    },
    "commands/event.md": {
        "91a22db15fcb5ca7fa85b276914ff2fe01b7a73381d2b3c835c60bb9da16fb90"
    },
    "commands/plan.md": {
        "6cfbf8fc3c6cb5a1c427bf528879febc4dadc27aec6b1198d578349aa37b668e"
    },
    "commands/summarize.md": {
        "65847f2aac4d12ffcfd30c428e347c6f63ff03da8a7db308e13bd3c26b082032"
    },
    "commands/today.md": {
        "26b84378b2b625100d821e7b08c3a968fdb2cff20e421697ca17563266560d58",
        "690ebd31ab3cdd7f783f25d2642d37a593c79c83b1805eea3073388b4c054bbe",
    },
    "config.yaml": {
        "c62641b9705f48a9daf2d4182a35f40f6645135ce96905117af0e079fcd529cf",
        "3238dd0ba17b0e76431d3da62f8b33fb6e4194901d274b80f8c2a688bd3e8816",
    },
    "role.md": {"133df7013725976d91ad43d18786bbca7c8349c383254b2ac4e0cafac09e3f9e"},
    "workflow.md": {
        "21a689792cef59b2cd1298766a799e4cd3a14030131b473da51f9f7b058c55a5",
        "f77cc3fcfce97a7b26a534b40a2a07acd70e9070c21ba891b44105bd4868340b",
    },
    "world.md": {"240958eefad07401b7e7aa606f6049ce77275ef8b3455d2f7a838918af7bcb2f"},
}


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read(root: Path, path: Path) -> bytes | None:
    try:
        with confined_directory(root, path.parent) as directory:
            return directory.read_regular(path.name, max_bytes=_LIMIT)
    except FileNotFoundError:
        return None
    except PathEscapeError as exc:
        if isinstance(exc.__cause__, FileNotFoundError):
            return None
        raise


def _publish(root: Path, path: Path, expected: bytes | None, content: bytes) -> None:
    with confined_directory(
        root, path.parent, create=True, permissions=0o700
    ) as parent:
        temp = ".upgrade-" + secrets.token_hex(12)
        out = parent.open_exclusive(temp, mode=0o600)
        try:
            with out:
                out.write(content)
            if expected is None:
                parent.link_new(temp, path.name)
                return
            if not parent.same_bytes(path.name, expected):
                raise ConfigError(
                    f"{path} changed during upgrade. Run profile diff again."
                )
            parent.replace(temp, path.name)
        finally:
            parent.unlink(temp, missing_ok=True)


def _receipt(template: str, hashes: dict[str, str]) -> bytes:
    return json.dumps({"template": template, "files": hashes}, sort_keys=True).encode()


def stamp_new(root: Path, template: str) -> None:
    hashes = {
        name: _hash((root / name).read_bytes())
        for name in PROFILE_TEMPLATE_FILES[template]
    }
    _publish(root, _STAMP, None, _receipt(template, hashes))


def update_profile(root: Path, template: str, *, apply: bool = False) -> dict[str, str]:
    if template not in PROFILE_TEMPLATE_FILES:
        raise ConfigError("unknown profile template")
    source = _template_root() / template
    if root.is_symlink() or not root.is_dir() or root.resolve() == source.resolve():
        raise ConfigError("choose an existing writable profile copy")
    try:
        raw = _read(root, _STAMP)
        saved = (
            json.loads(raw) if raw is not None else {"template": template, "files": {}}
        )
        if (
            not isinstance(saved, dict)
            or saved.get("template") != template
            or not isinstance(saved.get("files"), dict)
            or not all(isinstance(v, str) for v in saved["files"].values())
        ):
            raise ConfigError(
                "profile template receipt is invalid or belongs to another template"
            )
        if _read(root, Path("config.yaml")) is None:
            raise ConfigError("profile is missing config.yaml")
        baseline: dict[str, str] = saved["files"]
        plan: dict[str, str] = {}
        changes = []
        for name in PROFILE_TEMPLATE_FILES[template]:
            path = Path(name)
            old = _read(root, path)
            new = (source / path).read_bytes()
            known = baseline.get(name)
            if old == new:
                plan[name] = "current"
            elif old is None:
                # Missing files on an untracked installation may have been
                # deliberately removed. Never reactivate deleted commands.
                if (raw is None and name in _LEGACY) or known:
                    plan[name] = "missing (preserved)"
                    baseline.setdefault(name, "removed")
                    continue
                plan[name] = "add"
            elif _hash(old) == known or (
                raw is None
                and template == "daily"
                and _hash(old) in _LEGACY.get(name, set())
            ):
                plan[name] = "update"
            else:
                plan[name] = "conflict (local edits preserved)"
                baseline.setdefault(name, "custom")
                continue
            baseline[name] = _hash(new)
            if old != new:
                changes.append((path, old, new))
        if apply:
            for path, previous, payload in changes:
                _publish(root, path, previous, payload)
            receipt = _receipt(template, baseline)
            if receipt != raw:
                _publish(root, _STAMP, raw, receipt)
        return plan
    except (OSError, ValueError, PathEscapeError) as exc:
        raise ConfigError(
            f"cannot safely inspect or upgrade template files ({type(exc).__name__})"
        ) from exc
