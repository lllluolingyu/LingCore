"""Local model checks for interactive hosts. No client, login or network I/O."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from lingcore.errors import ConfigError

if TYPE_CHECKING:
    from lingcore.config import AgentProfile, LLMCfg

Status = Literal["ready", "missing_key", "sign_in", "invalid"]


@dataclass(frozen=True, slots=True)
class ModelReadiness:
    """A local configuration check, not a guarantee of provider access.

    The hint is for the local operator. Remote clients need only the alias,
    display model ID, protocol and status. Never forward paths, URLs or account details.
    """

    name: str
    backend: str | None
    status: Status
    hint: str
    model: str | None = None
    key_env: str | None = None

    @property
    def ready(self) -> bool:
        return self.status == "ready"


@dataclass(frozen=True, slots=True)
class ModelStart:
    """Request local readiness checks and optionally choose a model before a turn."""

    name: str | None = None
    confirm_history: bool = False


class ModelUnavailable(ConfigError):
    """An interactive host can offer an explicit choice before trying again."""

    def __init__(self, name: str, message: str, *, history: bool) -> None:
        super().__init__(message)
        self.name = name
        self.history = history


def check_model(profile: AgentProfile, name: str, cfg: LLMCfg) -> ModelReadiness:
    """Check only the primary model and the auxiliary clients it needs."""
    # Arbitrary model strings can be paths, URLs or other provider data.
    # Only publish plain model IDs in the list of inactive destinations.
    model = (
        cfg.model
        if re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,119}", cfg.model)
        else None
    )
    checks = [cfg]
    if "image" not in cfg.modalities and profile.media_fallback.image is not None:
        checks.append(profile.media_fallback.image)
    if profile.output_rewrite.enabled and profile.output_rewrite.llm is not None:
        checks.append(profile.output_rewrite.llm)
    for item in checks:
        if item.backend == "openai-siwc":
            from lingcore._siwc_readiness import account_problem
            from lingcore.siwc import SIWCCredentialStore

            problem = account_problem(SIWCCredentialStore(), item.siwc_account)
            if problem:
                return ModelReadiness(name, cfg.backend, "sign_in", problem, model)
        elif key := item.api_key_env:
            environment = getattr(profile, "_profile_env", {})
            try:
                item.resolve_api_key(environment)
            except ConfigError:
                label = key if re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", key) else None
                field = label or "the API key"
                hint = (
                    f"Set {field} in the profile .env. Its empty value masks shell exports."
                    if key in environment
                    else f"Set {field} in the profile .env or process environment."
                )
                return ModelReadiness(
                    name,
                    cfg.backend,
                    "missing_key",
                    hint,
                    model,
                    label,
                )
    hint = (
        "SIWC session saved with ChatGPT plan permission"
        if cfg.backend == "openai-siwc"
        else "Ready locally"
    )
    return ModelReadiness(name, cfg.backend, "ready", hint, model)


def model_readiness(profile: AgentProfile) -> tuple[ModelReadiness, ...]:
    """Inspect every authorized alias independently without changing the default."""
    catalog = profile._model_catalog
    if catalog is None:
        return (check_model(profile, "default", profile.llm),)
    result = []
    for name in catalog.options:
        try:
            cfg, _ = catalog.resolve(profile, name)
        except ConfigError:
            result.append(
                ModelReadiness(
                    name,
                    None,
                    "invalid",
                    "Check the model definition and required variables.",
                )
            )
        else:
            result.append(check_model(profile, name, cfg))
    return tuple(result)
