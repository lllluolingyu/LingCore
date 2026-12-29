"""Local model checks for interactive hosts. No client, login or network I/O."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal
from urllib.parse import urlsplit

from lingcore.errors import ConfigError

if TYPE_CHECKING:
    from lingcore.config import AgentProfile, LLMCfg

Status = Literal["ready", "missing_key", "sign_in", "invalid"]


def provider_label(cfg: LLMCfg) -> str:
    """Never display a configured URL, tenant, userinfo or account identifier."""
    if cfg.backend == "openai-siwc":
        return "ChatGPT"
    try:
        url = urlsplit(cfg.base_url)
        if url.scheme == "https" and url.port in (None, 443) and url.username is None:
            return {
                "api.openai.com": "OpenAI",
                "api.anthropic.com": "Anthropic",
                "api.deepseek.com": "DeepSeek",
                "openrouter.ai": "OpenRouter",
                "generativelanguage.googleapis.com": "Google",
            }.get(url.hostname or "", "Custom endpoint")
    except ValueError:
        pass
    return "Custom endpoint"


def display_model(model: str) -> str | None:
    """An endpoint, credential or local path is not a display model ID."""
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,119}", model):
        return None
    if model.startswith(("sk-", "ghp_", "github_pat_", "AKIA")):
        return None
    return model


def destination_scope(cfg: LLMCfg) -> str:
    """Stable identity shared by saved choices, host approvals and native replay."""
    values = [
        cfg.backend,
        cfg.base_url.rstrip("/"),
        cfg.model,
        cfg.siwc_account,
        cfg.api_key_env,
    ]
    return hashlib.sha256(json.dumps(values).encode()).hexdigest()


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
    _scope: str | None = field(default=None, repr=False)
    provider: str | None = None

    @property
    def ready(self) -> bool:
        return self.status == "ready"

    def confirmed_start(self) -> ModelStart:
        """Call only after the user approves this specific destination."""
        if not self.ready or self._scope is None:
            raise ConfigError("The selected model is unavailable")
        return ModelStart(self.name, confirm_history=True, expected_scope=self._scope)


@dataclass(frozen=True, slots=True)
class ModelStart:
    """Request local readiness checks and optionally choose a model before a turn."""

    name: str | None = None
    confirm_history: bool = False
    expected_scope: str | None = field(default=None, repr=False)


class ModelUnavailable(ConfigError):
    """An interactive host can offer an explicit choice before trying again."""

    def __init__(
        self,
        name: str,
        message: str,
        *,
        history: bool,
        requires_consent: bool = False,
        fixed_choice: ModelReadiness | None = None,
        destination_reason: Literal["unknown", "changed"] | None = None,
    ) -> None:
        super().__init__(message)
        self.name = name
        self.history = history
        self.requires_consent = requires_consent
        self.fixed_choice = fixed_choice
        self.destination_reason = destination_reason

    def choices(self, profile: AgentProfile) -> tuple[ModelReadiness, ...]:
        """An injected client cannot be replaced by any profile alias."""
        if self.fixed_choice is not None:
            return (self.fixed_choice,)
        return model_readiness(profile)


def check_model(
    profile: AgentProfile, name: str, cfg: LLMCfg, *, injected: bool = False
) -> ModelReadiness:
    """Check only the primary model and the auxiliary clients it needs."""
    # Arbitrary model strings can be paths, URLs or other provider data.
    # Only publish plain model IDs in the list of inactive destinations.
    model = display_model(cfg.model)
    provider = provider_label(cfg)
    if injected:
        return ModelReadiness(
            name,
            "injected",
            "ready",
            "Host-supplied client",
            model,
            _scope=destination_scope(cfg),
            provider="Host client",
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
                return ModelReadiness(
                    name, cfg.backend, "sign_in", problem, model, provider=provider
                )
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
                    provider=provider,
                )
    hint = (
        "SIWC session saved with ChatGPT plan permission"
        if cfg.backend == "openai-siwc"
        else "Ready locally"
    )
    return ModelReadiness(
        name,
        cfg.backend,
        "ready",
        hint,
        model,
        _scope=destination_scope(cfg),
        provider=provider,
    )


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
