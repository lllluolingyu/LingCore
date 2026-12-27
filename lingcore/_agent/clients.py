"""Construct and track agent-owned clients, including model-dependent helpers."""

from __future__ import annotations

from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any

from lingcore.config import AgentProfile, LLMCfg
from lingcore.errors import ConfigError
from lingcore.execution import ExecutionBudget
from lingcore.modality import MediaAdapter
from lingcore.output_rewrite import OutputRewriter
from lingcore.permissions import CommandReviewer
from lingcore.tracing import TraceRecorder
from lingcore.tracing.requests import InstrumentedClient, RequestLedger
from lingcore.usage import UsageMeter, UsageSink

if TYPE_CHECKING:
    from lingcore.agent import Agent, _LLMLike


@dataclass(slots=True)
class ModelBinding:
    """One connection lifetime, with in-place effort changes between turns."""

    cfg: LLMCfg
    stack: AsyncExitStack = field(default_factory=AsyncExitStack)
    sampling: dict[str, Any] = field(init=False)

    def __post_init__(self) -> None:
        # Main, summary and approval review read this mapping on each request.
        self.sampling = self.cfg.sampling.as_kwargs()

    def update_sampling(self, cfg: LLMCfg) -> None:
        self.cfg = cfg
        self.sampling.clear()
        self.sampling.update(cfg.sampling.as_kwargs())


def check_sign_in(cfg: LLMCfg) -> None:
    """Reject an unusable interactive switch before the current client is retired."""
    if cfg.backend == "openai-siwc":
        from lingcore._siwc_readiness import account_problem
        from lingcore.siwc import SIWCCredentialStore

        if account_problem(SIWCCredentialStore(), cfg.siwc_account):
            raise ConfigError(
                "Sign in with ChatGPT is unavailable. Check the account and "
                "plan-use consent with `lingcore siwc login`."
            )


@dataclass(slots=True)
class Clients:
    profile: AgentProfile
    meter: UsageMeter
    recorder: TraceRecorder
    ledger: RequestLedger
    budget: ExecutionBudget | None
    route: str
    injected: _LLMLike | None = None
    vision: _LLMLike | None = None

    def create(
        self,
        cfg: LLMCfg,
        stack: AsyncExitStack,
        *,
        purpose: str | None = None,
        sampling: dict[str, Any] | None = None,
    ) -> _LLMLike:
        from lingcore.llm import LLMClient

        api_key: Any
        if cfg.backend == "openai-siwc":
            from lingcore.siwc import SIWC_RESPONSES_URL, SIWCAuth

            api_key = SIWCAuth(cfg.siwc_account).async_access_token
            base_url = SIWC_RESPONSES_URL
        else:
            api_key = cfg.resolve_api_key(getattr(self.profile, "_profile_env", {}))
            # A lazily selected definition can name a credential that had
            # no declaration in the original profile's trace configuration.
            if (
                self.recorder.enabled
                and cfg.api_key_env
                and api_key not in self.recorder.secrets
            ):
                self.recorder.secrets = (*self.recorder.secrets, api_key)
            base_url = cfg.base_url
        sink: UsageSink = self.meter.record
        if purpose == "approval_review":
            sink = partial(self.meter.record, purpose="approval_review")
        elif purpose == "output_rewrite":
            sink = partial(self.meter.record, purpose="output_rewrite")
        kwargs: dict[str, Any] = {
            "model": cfg.model,
            "api_key": api_key,
            "base_url": base_url,
            "sampling": cfg.sampling.as_kwargs() if sampling is None else sampling,
            "max_retries": cfg.max_retries,
            "max_request_bytes": cfg.max_request_bytes,
            "timeout": cfg.timeout,
            "modalities": cfg.modalities,
            "stream_usage": cfg.stream_usage,
            "usage_sink": sink,
            "preserve_reasoning": cfg.preserve_reasoning,
        }
        if cfg.backend == "anthropic":
            from lingcore.llm_anthropic import AnthropicLLMClient

            raw: LLMClient | AnthropicLLMClient = AnthropicLLMClient(
                **kwargs, prompt_caching=cfg.prompt_caching
            )
        elif cfg.backend == "openai-responses":
            from lingcore.llm_responses import ResponsesLLMClient

            raw = ResponsesLLMClient(**kwargs, transport=cfg.transport)
        elif cfg.backend == "openai-siwc":
            from lingcore.llm_responses import SIWCResponsesLLMClient

            raw = SIWCResponsesLLMClient(**kwargs, transport=cfg.transport)
        else:
            raw = LLMClient(**kwargs)
        if closer := getattr(raw, "aclose", None):
            stack.push_async_callback(closer)
        route = self.route
        if purpose == "approval_review":
            route = f"review-{route}"
        if cfg.send_session_id:
            raw.session_id = route
        if cfg.send_prompt_cache_key and isinstance(raw, LLMClient):
            raw._prompt_cache_key = route
        return raw

    def instrument(
        self, raw: _LLMLike, cfg: LLMCfg, purpose: str | None = None
    ) -> _LLMLike:
        if not self.recorder.enabled and self.budget is None:
            return raw
        return InstrumentedClient(
            raw,
            self.recorder,
            self.ledger,
            model=cfg.model,
            provider=cfg.backend,
            max_retries=cfg.max_retries,
            default_purpose=purpose,
            budget=self.budget,
        )

    def main(self, binding: ModelBinding) -> tuple[_LLMLike, _LLMLike]:
        from lingcore.llm import LLMClient

        cfg = binding.cfg
        if self.injected is None:
            raw = self.create(cfg, binding.stack, sampling=binding.sampling)
        else:
            raw = self.injected
            _bind(raw, self.meter.record)
            if cfg.send_prompt_cache_key and isinstance(raw, LLMClient):
                raw._prompt_cache_key = self.route
        return self.instrument(raw, cfg), self.instrument(raw, cfg, "summary")

    def media(self, cfg: LLMCfg, stack: AsyncExitStack) -> MediaAdapter | None:
        native = frozenset(cfg.modalities)
        vision = self.vision
        if vision is not None:
            _bind(vision, self.meter.record)
        if native == frozenset({"image", "file"}):
            return None
        fb = self.profile.media_fallback
        if vision is None and "image" not in native and fb.image is not None:
            vision = self.create(fb.image, stack)
        if vision is not None:
            vision = self.instrument(vision, fb.image or cfg, "vision")
        return MediaAdapter(
            native,
            pdf_mode=fb.pdf,
            pdf_max_chars=fb.pdf_max_chars,
            vision=vision,
            vision_prompt=fb.image_prompt,
            vision_max_chars=fb.image_max_chars,
        )

    def rewriter(
        self, injected: _LLMLike | None, stack: AsyncExitStack
    ) -> OutputRewriter | None:
        rewrite = self.profile.output_rewrite
        if not rewrite.enabled:
            return None
        assert rewrite.llm is not None
        if injected is not None:
            _bind(injected, partial(self.meter.record, purpose="output_rewrite"))
            raw = injected
        else:
            raw = self.create(rewrite.llm, stack, purpose="output_rewrite")
        return OutputRewriter(
            self.instrument(raw, rewrite.llm, "output_rewrite"), rewrite
        )

    def reviewer(self, agent: Agent, binding: ModelBinding) -> CommandReviewer:
        def build(model: str | None) -> _LLMLike:
            cfg = binding.cfg
            target = cfg.model_copy(update={"model": model}) if model else cfg
            raw = self.injected
            if raw is None:
                raw = self.create(
                    target,
                    binding.stack,
                    purpose="approval_review",
                    sampling=binding.sampling,
                )
            return self.instrument(raw, target, "approval_review")

        return CommandReviewer(build, lambda: agent._turn_user_message, self.meter)


def _bind(client: _LLMLike, sink: UsageSink) -> None:
    if hasattr(client, "usage_sink") and getattr(client, "usage_sink") is None:
        setattr(client, "usage_sink", sink)
