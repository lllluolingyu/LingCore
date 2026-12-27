"""Profile-authorized model choices. Only the selected option is expanded."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from lingcore._profile_env import _effective_env, _expand
from lingcore.errors import ConfigError
from lingcore.paths import PathEscapeError, confined_directory

if TYPE_CHECKING:
    from lingcore.config import AgentProfile, LLMCfg

_NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,79}")
_REF = re.compile(r"(shared|local|builtin)/([a-zA-Z0-9][a-zA-Z0-9._-]{0,79})")


@dataclass(frozen=True, slots=True)
class ModelChoice:
    """Display-safe, active model selection. No client, URL or credentials."""

    name: str
    model: str
    backend: str
    effort: str | None = None
    efforts: tuple[str, ...] = ()


class _Effort(BaseModel):
    model_config = ConfigDict(extra="forbid")
    select: str
    options: list[str] | dict[str, int]
    when_model: str | None = Field(default=None, min_length=1)


def _reference(block: dict[str, Any]) -> tuple[str, str]:
    ref = block.get("ref")
    match = _REF.fullmatch(ref) if isinstance(ref, str) else None
    if not match or block.keys() - {"ref", "effort"}:
        raise ConfigError(
            "Use ref: shared/name, local/name or builtin/name with optional effort"
        )
    return match[1], match[2]


def _read(block: dict[str, Any], root: Path) -> dict[str, Any]:
    scope, name = _reference(block)
    subdir = "models"
    if scope == "builtin":
        root = Path(__file__).resolve().parent
        subdir = "bundled_models"
    elif scope == "shared":
        root = Path(os.environ.get("XDG_CONFIG_HOME") or "~/.config").expanduser()
        if not root.is_absolute():
            raise ConfigError("XDG_CONFIG_HOME must be absolute")
        subdir = "lingcore/models"
    try:
        with confined_directory(root, subdir) as directory:
            data = directory.read_regular(f"{name}.yaml", max_bytes=65_536)
        loaded = yaml.safe_load(data.decode("utf-8"))
    except (OSError, UnicodeError, PathEscapeError, yaml.YAMLError, RecursionError):
        raise ConfigError(
            f"Cannot read model {scope}/{name} in {root / subdir}"
        ) from None
    if not isinstance(loaded, dict) or "ref" in loaded or "select" in loaded:
        raise ConfigError(
            f"Model {scope}/{name} must contain a single model definition"
        )
    return loaded


def _set_effort(
    block: dict[str, Any], requested: str | None
) -> tuple[str | None, tuple[str, ...]]:
    if "effort" not in block:
        if requested is not None:
            raise ConfigError("This model has no selectable effort levels")
        return None, ()
    try:
        spec = _Effort.model_validate(block.pop("effort"), strict=True)
    except ValidationError:
        raise ConfigError("effort requires select and options") from None
    options = tuple(spec.options)
    selected = spec.select if requested is None else requested
    if (
        not all(_NAME.fullmatch(name) for name in options)
        or len(set(options)) != len(options)
        or spec.select not in options
        or selected not in options
    ):
        raise ConfigError("Choose an effort from the model's declared options")
    # A definition can allow a model override via the profile environment.
    # Keep model-specific controls off requests for a replacement model.
    if spec.when_model is not None and spec.when_model != block.get("model"):
        if requested is not None:
            raise ConfigError("This model has no selectable effort levels")
        return None, ()
    sampling = block.setdefault("sampling", {})
    if not isinstance(sampling, dict):
        raise ConfigError("sampling must be a mapping")
    backend = block.get("backend", "openai")
    extra = sampling.get("extra_body")
    if (
        "reasoning_effort" in sampling
        or any(
            isinstance(sampling.get(k), dict) and "effort" in sampling[k]
            for k in ("reasoning", "output_config")
        )
        or isinstance(extra, dict)
        and {"reasoning_effort", "reasoning", "output_config", "thinking"}.intersection(
            extra
        )
    ):
        raise ConfigError(
            "Do not combine selectable effort with a fixed sampling effort"
        )
    if isinstance(spec.options, dict):
        limit = sampling.get("max_tokens", 4096)
        if (
            backend != "anthropic"
            or type(limit) is not int
            or not all(1024 <= n < limit for n in spec.options.values())
            or "thinking" in sampling
        ):
            raise ConfigError(
                "Token budgets require anthropic, no fixed thinking setting, "
                "and values from 1024 up to (but excluding) max_tokens"
            )
        sampling["thinking"] = {
            "type": "enabled",
            "budget_tokens": spec.options[selected],
        }
    elif backend == "openai":
        sampling["reasoning_effort"] = selected
    else:
        key = "output_config" if backend == "anthropic" else "reasoning"
        native = sampling.setdefault(key, {})
        if not isinstance(native, dict):
            raise ConfigError(f"sampling.{key} must be a mapping")
        native["effort"] = selected
    return selected, options


def _resolve(
    block: dict[str, Any], root: Path, env: Mapping[str, str], effort: str | None = None
) -> tuple[dict[str, Any], str | None, tuple[str, ...]]:
    if "ref" in block:
        override = _expand(block.get("effort"), env)
        block = _read(block, root)
    else:
        override = None
    try:
        expanded = _expand(block, env)
    except RecursionError:
        raise ConfigError("Recursive or excessively nested model definition") from None
    if override is not None:
        if not isinstance(override, str) or not isinstance(
            expanded.get("effort"), dict
        ):
            raise ConfigError("The referenced model needs selectable effort levels")
        expanded["effort"]["select"] = override
    selected, options = _set_effort(expanded, effort)
    if override is not None and not options:
        raise ConfigError("The referenced model needs selectable effort levels")
    return expanded, selected, options


@dataclass(frozen=True, slots=True, repr=False)
class ModelCatalog:
    """Unexpanded definitions, scoped to one profile, never serialized to a client."""

    root: Path
    options: dict[str, dict[str, Any]]
    default: str
    effort: str | None
    efforts: tuple[str, ...]

    def resolve(
        self, profile: AgentProfile, name: str, effort: str | None = None
    ) -> tuple[LLMCfg, ModelChoice]:
        from lingcore.config import LLMCfg

        if name not in self.options:
            raise ConfigError("Model is not enabled by this profile")
        scoped = getattr(profile, "_profile_env", {})
        raw, selected, options = _resolve(
            self.options[name], self.root, _effective_env(scoped), effort
        )
        try:
            cfg = LLMCfg.model_validate(raw)
        except ValidationError:
            raise ConfigError(f"Invalid configuration for model {name}") from None
        object.__setattr__(cfg, "_profile_env", scoped)
        return cfg, ModelChoice(name, cfg.model, cfg.backend, selected, options)


def expand_profile(
    raw: dict[str, Any], env: Mapping[str, str], root: Path
) -> tuple[dict[str, Any], ModelCatalog | None]:
    """Resolve only the chosen LLM and independently configured auxiliary roles."""
    llm = raw.get("llm")
    catalog = None
    if isinstance(llm, dict) and ("select" in llm or "ref" in llm or "effort" in llm):
        if "select" in llm:
            options = llm.get("options")
            if isinstance(options, list) and all(isinstance(k, str) for k in options):
                if len(set(options)) != len(options):
                    raise ConfigError("Duplicate llm.options")
                options = {k: {"ref": f"local/{k}"} for k in options}
            if set(llm) != {"select", "options"} or not isinstance(options, dict):
                raise ConfigError("llm.select requires only select and options")
            name = _expand(llm["select"], env)
        else:
            name, options = "default", {"default": llm}
        if not isinstance(name, str) or name not in options:
            raise ConfigError("llm.select must name a configured model option")
        for alias, option in options.items():
            if (
                not isinstance(alias, str)
                or not _NAME.fullmatch(alias)
                or not isinstance(option, dict)
            ):
                raise ConfigError("Invalid llm.options name or definition")
            if "ref" in option:
                _reference(option)
        llm, selected, levels = _resolve(options[name], root, env)
        catalog = ModelCatalog(root, options, name, selected, levels)
    result = {}
    for key, value in raw.items():
        if key == "llm" and catalog:
            result[key] = llm
        elif key in ("media_fallback", "output_rewrite", "delegation") and isinstance(
            value, dict
        ):
            expanded = {}
            for subkey, item in value.items():
                if (key, subkey) in {
                    ("media_fallback", "image"),
                    ("output_rewrite", "llm"),
                } and isinstance(item, dict):
                    expanded[subkey] = _resolve(item, root, env)[0]
                elif (
                    key == "delegation"
                    and subkey == "models"
                    and isinstance(item, dict)
                ):
                    expanded[subkey] = {
                        k: _resolve(v, root, env)[0] if isinstance(v, dict) else v
                        for k, v in item.items()
                    }
                else:
                    expanded[subkey] = _expand(item, env)
            result[key] = expanded
        else:
            result[key] = _expand(value, env)
    return result, catalog
