"""Validated, bounded actions and assertions for a single browser flow."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from lingcore.errors import ToolError


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


_TARGETLESS = {"navigate", "reload", "assert_url"}


class Target(Args):
    role: str | None = None
    name: str = ""
    label: str | None = None
    text: str | None = None
    exact: bool = True
    scope_role: str | None = None
    scope_name: str = ""

    @model_validator(mode="after")
    def one_selector(self) -> Target:
        if sum(value is not None for value in (self.role, self.label, self.text)) != 1:
            raise ValueError("Choose one target: role/name, label, or text")
        return self

    def locator(self, page: Any) -> Any:
        scope = page
        if self.scope_role:
            scope = scope.get_by_role(
                self.scope_role,
                **({"name": self.scope_name, "exact": True} if self.scope_name else {}),
            )
        if self.role:
            return scope.get_by_role(
                self.role,
                **({"name": self.name, "exact": self.exact} if self.name else {}),
            )
        if self.label is not None:
            return scope.get_by_label(self.label, exact=self.exact)
        return scope.get_by_text(self.text, exact=self.exact)


class Step(Args):
    action: Literal[
        "navigate",
        "reload",
        "click",
        "fill",
        "press",
        "select",
        "check",
        "uncheck",
        "assert_visible",
        "assert_hidden",
        "assert_count",
        "assert_text",
        "assert_value",
        "assert_enabled",
        "assert_disabled",
        "assert_checked",
        "assert_unchecked",
        "assert_url",
    ]
    target: Target | None = None
    value: str = Field(
        default="",
        description="URL for navigate/assert_url; text for fill/press/select/assert_text/assert_value.",
    )
    count: int = Field(default=1, ge=0)
    status: int | None = Field(
        default=None,
        ge=100,
        le=599,
        description="navigate/reload only: require this HTTP status, e.g. 404 for a deliberate error page. Without it, any status >= 400 fails.",
    )

    @model_validator(mode="after")
    def validate_action(self) -> Step:
        if self.action not in _TARGETLESS and self.target is None:
            raise ValueError("This action needs a target")
        if self.action in {"navigate", "assert_url"} and not self.value:
            raise ValueError("This action needs a URL in value")
        if self.status is not None and self.action not in {"navigate", "reload"}:
            raise ValueError("status applies only to navigate and reload")
        return self

    def check_status(self, response: Any, verb: str) -> None:
        status = None if response is None else response.status
        if self.status is not None and status != self.status:
            raise ToolError(
                f"{verb} returned HTTP {status or 'no response'}; expected {self.status}"
            )
        if self.status is None and status is not None and status >= 400:
            raise ToolError(f"{verb} returned HTTP {status}")


class FlowArgs(Args):
    since_snapshot: str | None = Field(
        default=None,
        description="Optional ID of a previous flow snapshot still in context, to request a shorter diff.",
    )
    steps: list[Step] = Field(min_length=1, max_length=50)
    timeout_ms: int = Field(
        default=5000,
        ge=100,
        le=30000,
        description="Per action/assertion timeout; entire flow is capped at 120 seconds",
    )


async def run_step(step: Step, page: Any, timeout: int) -> None:
    from playwright.async_api import expect

    if step.action in {"navigate", "reload"}:
        options = {"wait_until": "domcontentloaded", "timeout": timeout}
        response = (
            await page.goto(step.value, **options)
            if step.action == "navigate"
            else await page.reload(**options)
        )
        step.check_status(response, step.action)
    elif step.action == "assert_url":
        await expect(page).to_have_url(step.value, timeout=timeout)
    else:
        assert step.target is not None
        target = step.target.locator(page)
        if step.action.startswith("assert_"):
            check = expect(target)
            if step.action == "assert_count":
                await check.to_have_count(step.count, timeout=timeout)
            elif step.action in {"assert_value", "assert_text"}:
                method = (
                    check.to_have_value
                    if step.action == "assert_value"
                    else check.to_have_text
                )
                await method(step.value, timeout=timeout)
            elif step.action == "assert_unchecked":
                await check.not_to_be_checked(timeout=timeout)
            else:
                await getattr(check, step.action.replace("assert_", "to_be_"))(
                    timeout=timeout
                )
        elif step.action in {"fill", "press", "select"}:
            method = (
                target.select_option
                if step.action == "select"
                else getattr(target, step.action)
            )
            await method(step.value, timeout=timeout)
        else:
            await getattr(target, step.action)(timeout=timeout)
