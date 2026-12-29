"""Agent-local model switching. Never move a session lease or replace its tools."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

from lingcore._agent.clients import Clients, ModelBinding
from lingcore.config import LLMCfg
from lingcore.errors import ConfigError
from lingcore.message import Message
from lingcore.model_catalog import ModelChoice
from lingcore.model_readiness import (
    ModelStart,
    ModelUnavailable,
    check_model,
    destination_scope,
)
from lingcore.sessions import SessionContext

if TYPE_CHECKING:
    from lingcore.agent import Agent
    from lingcore.context import SummarizingContext


def _label(cfg: LLMCfg, choice: ModelChoice) -> str:
    sampling = cfg.sampling.as_kwargs()
    native = sampling.get("reasoning")
    effort = choice.effort or (
        native.get("effort") if isinstance(native, dict) else None
    )
    effort = effort or sampling.get("reasoning_effort")
    parts: list[str] = [cfg.backend, cfg.transport]
    if isinstance(effort, str) and effort:
        parts.append(f"{effort} effort")
    return " · ".join(parts)


class ModelSession:
    def __init__(
        self,
        clients: Clients,
        saved: dict[str, Any] | None,
        *,
        start: ModelStart | None = None,
        history: bool = False,
    ) -> None:
        self.clients = clients
        profile = clients.profile
        self.catalog = profile._model_catalog
        cfg = profile.llm
        # Approving visible history does not prove which provider produced
        # unscoped reasoning on an older transcript.
        self.legacy_scope = "" if history else destination_scope(cfg)
        self.offered: dict[str, str | None] = {}
        self.efforts: dict[str, str] = {}
        self.choice = ModelChoice("default", cfg.model, cfg.backend)
        if self.catalog is not None:
            cat = self.catalog
            self.choice = ModelChoice(
                cat.default, cfg.model, cfg.backend, cat.effort, cat.efforts
            )
        previous = self.choice.name
        saved_alias = False
        if saved is not None:
            saved_name, efforts = saved.get("name"), saved.get("efforts")
            if (
                not isinstance(saved_name, str)
                or not isinstance(efforts, dict)
                or not all(isinstance(e, str) for e in efforts.values())
            ):
                raise ConfigError(
                    "Saved model selection is unavailable in this profile"
                )
            if self.catalog is not None and saved.get("fixed") is not True:
                saved_alias = True
                previous = saved_name
                self.efforts = {
                    k: v for k, v in efforts.items() if k in self.catalog.options
                }
            self.legacy_scope = str(saved.get("legacy", ""))
        requested = start.name if start is not None else None
        confirmed = start is not None and start.confirm_history is True
        if requested is not None:
            if clients.injected is not None or self.catalog is None:
                if not (history and confirmed and requested == previous):
                    raise ConfigError("The model is fixed for this session")
            elif requested not in self.catalog.options:
                raise ConfigError("Model is not enabled by this profile")
            if history and requested != previous and not confirmed:
                raise ConfigError("Confirm sharing history with the selected model")
        name = previous if requested is None else requested
        changed_alias = False
        try:
            if self.catalog is not None and (saved_alias or requested is not None):
                cfg, self.choice = self.catalog.resolve(
                    profile, name, self.efforts.get(name)
                )
            self.active_scope = destination_scope(cfg)
            matches = saved is not None and saved.get("scope") == self.active_scope
            if saved_alias and name == previous and not matches:
                changed_alias = True
                raise ConfigError(
                    "Saved model destination changed. Restore its definition or start a new session."
                )
        except ConfigError:
            if start is None or clients.injected is not None:
                raise
            raise ModelUnavailable(
                name,
                "The saved model destination changed. Restore its definition or choose a different model."
                if changed_alias
                else "Model definition changed or unavailable. Check the profile.",
                history=history,
                destination_reason="changed" if changed_alias else None,
            ) from None
        if start is not None and clients.injected is None:
            status = check_model(profile, name, cfg)
            if not status.ready:
                raise ModelUnavailable(name, status.hint, history=history)
        stale = start is not None and start.expected_scope not in (
            None,
            self.active_scope,
        )
        if stale or (history and not matches and not confirmed):
            changed = stale or bool(saved and saved.get("scope"))
            raise ModelUnavailable(
                name,
                "The model destination changed during setup. Review it again."
                if stale
                else "The saved model destination changed. Confirm before sharing this conversation."
                if changed
                else "This older chat has no recorded model destination. Confirm before sharing it.",
                destination_reason="changed" if changed else "unknown",
                history=history,
                requires_consent=True,
                fixed_choice=check_model(profile, name, cfg, injected=True)
                if clients.injected is not None
                else None,
            )
        if self.choice.effort:
            self.efforts[self.choice.name] = self.choice.effort
        self.binding = ModelBinding(cfg)

    @property
    def cfg(self) -> LLMCfg:
        return self.binding.cfg

    def selection(self) -> dict[str, Any]:
        return {
            "name": self.choice.name,
            "efforts": self.efforts,
            "scope": self.active_scope,
            "legacy": self.legacy_scope,
            **({"fixed": True} if self.catalog is None else {}),
        }

    def bind(self, agent: Agent, compactor: SummarizingContext) -> None:
        self.compactor = compactor
        agent._models = self
        agent._session_model = self.cfg.model
        agent._runtime_label = _label(self.cfg, self.choice)
        agent.tool_ctx.reviewer = self.clients.reviewer(agent, self.binding)
        if isinstance(agent.context, SessionContext):
            agent.context.pending_model_selection = self.selection()
        agent._client_stack.push_async_callback(self.aclose)

    async def aclose(self) -> None:
        await self.binding.stack.aclose()

    def replay_native(self, message: Message) -> bool:
        """Token estimates and wire requests must agree about private state."""
        return (message.replay_scope or self.legacy_scope) == self.active_scope

    def replay(self, messages: list[Message]) -> list[Message]:
        """Project a portable request without editing history or invalidating snapshots."""
        return [
            msg.model_copy(
                update={
                    "reasoning_content": None,
                    "responses_content": None,
                    "anthropic_content": None,
                    "replay_scope": None,
                }
            )
            if msg.role == "assistant"
            and (
                msg.reasoning_content or msg.responses_content or msg.anthropic_content
            )
            and not self.replay_native(msg)
            else msg
            for msg in messages
        ]

    async def switch(
        self,
        agent: Agent,
        name: str,
        effort: str | None,
        *,
        confirm_history: bool,
    ) -> ModelChoice:
        if self.catalog is None or name not in self.catalog.options:
            raise ConfigError("Model is not enabled by this profile")
        if self.clients.injected is not None:
            raise ConfigError("The host supplied a fixed model client")
        if name != self.choice.name and confirm_history is not True:
            raise ConfigError(
                "Confirm sharing context, attachments and memory with the selected model"
            )
        level = self.efforts.get(name) if effort is None else effort
        cfg, choice = await asyncio.to_thread(
            self.catalog.resolve, self.clients.profile, name, level
        )
        same = name == self.choice.name
        if same and cfg.model_copy(update={"sampling": self.cfg.sampling}) != self.cfg:
            raise ConfigError("Model definition changed. Reload the profile first.")
        if not same:
            if name in self.offered and self.offered[name] != destination_scope(cfg):
                raise ConfigError(
                    "Model destination changed. Review the updated choices first."
                )
            status = await asyncio.to_thread(
                check_model, self.clients.profile, name, cfg
            )
            if not status.ready:
                raise ConfigError(status.hint)
        if agent._closed:
            raise ConfigError("Agent is closed")
        if choice == self.choice:
            return self.choice
        target = destination_scope(cfg)
        efforts = dict(self.efforts)
        if choice.effort:
            efforts[name] = choice.effort
        saved = {
            "name": name,
            "efforts": efforts,
            "scope": target,
            "legacy": self.legacy_scope,
        }
        replacement = None if same else ModelBinding(cfg)
        try:
            if replacement is not None:
                client, summary = self.clients.main(replacement)
                media = self.clients.media(cfg, replacement.stack)
                reviewer = self.clients.reviewer(agent, replacement)
            if agent._session_store is not None and agent._session_lease is not None:
                agent._session_store.set_model_selection(agent._session_lease, saved)
        except BaseException as exc:
            if replacement is not None:
                await _retire(replacement)
            if isinstance(exc, ConfigError) or not isinstance(exc, Exception):
                raise
            raise ConfigError(
                "Could not prepare the model or save the selection"
            ) from None

        # No await between the fenced write and publication of the complete choice.
        self.choice, self.efforts, self.active_scope = choice, efforts, target
        agent._runtime_label = _label(cfg, choice)
        if isinstance(agent.context, SessionContext):
            agent.context.pending_model_selection = saved
        if agent.tool_ctx.delegation is not None:
            supervisor = agent.tool_ctx.delegation
            supervisor.profile = supervisor.profile.model_copy(update={"llm": cfg})
        if replacement is None:
            self.binding.update_sampling(cfg)
        else:
            previous, self.binding = self.binding, replacement
            agent.llm = client
            agent.stream_retries = cfg.stream_retries
            agent.media_adapter = media
            agent.tool_ctx.reviewer = reviewer
            agent._session_model = cfg.model
            agent._metrics.last_input = None
            self.compactor.change_model(cfg.model, summary)
            await _retire(previous)
        return choice


async def _retire(binding: ModelBinding) -> None:
    try:
        await binding.stack.aclose()
    except Exception:
        # A transport shutdown error cannot roll back a published selection.
        logging.getLogger(__name__).warning("Failed to close a retired model client")
