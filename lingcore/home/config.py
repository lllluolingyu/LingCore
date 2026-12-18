"""Operator-owned identities, notification routes and scheduled work."""

from __future__ import annotations

from datetime import date, time
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

if TYPE_CHECKING:
    from lingcore.config import AgentProfile
    from lingcore.plugins.commands import CommandCatalog


Name = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_-]{0,47}$")]
Weekday = Annotated[int, Field(ge=0, le=6)]
Identity = Annotated[
    str, Field(pattern=r"^(telegram:[1-9][0-9]*|(feishu|lark):[\w-]+(:[\w-]+)?)$")
]


class HomeModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class OneTimeReminder(HomeModel):
    at: AwareDatetime
    message: str = Field(min_length=1, max_length=500)


class PromptSchedule(HomeModel):
    command: str = Field(pattern=r"^/[a-z][a-z0-9_-]*( .*)?$", max_length=2000)
    at: time
    weekdays: set[Weekday] = Field(default_factory=lambda: set(range(7)), min_length=1)
    expires: date | None = None

    @field_validator("at")
    @classmethod
    def local_minute(cls, value: time) -> time:
        if value.tzinfo or value.second or value.microsecond:
            raise ValueError("use a local hour and minute")
        return value


class FileCondition(HomeModel):
    file: str = Field(min_length=1, max_length=512)
    expires: date | None = None

    @field_validator("file")
    @classmethod
    def confined(cls, value: str) -> str:
        if value.startswith("/") or any(p in {"", ".", ".."} for p in value.split("/")):
            raise ValueError("condition file must be workspace-relative")
        return value


class Principal(HomeModel):
    identities: list[Identity] = Field(default_factory=list)
    notify: str = "local"
    quiet_hours: tuple[time, time] | None = None
    alarms: bool = True
    prompts: dict[Name, PromptSchedule] = Field(default_factory=dict)
    conditions: dict[Name, FileCondition] = Field(default_factory=dict)

    @model_validator(mode="after")
    def private_route(self) -> Principal:
        if self.notify != "local" and (
            self.notify not in self.identities or self.notify.count(":") != 1
        ):
            raise ValueError("notify must be local or a linked private identity")
        if self.quiet_hours and (
            self.quiet_hours[0] == self.quiet_hours[1]
            or any(t.tzinfo for t in self.quiet_hours)
        ):
            raise ValueError("give two distinct local times for quiet_hours")
        return self


class HomeConfig(HomeModel):
    principals: dict[Name, Principal] = Field(
        default_factory=lambda: {"owner": Principal()}
    )
    tick_seconds: int = Field(default=30, ge=1, le=300)

    @model_validator(mode="after")
    def unique_identities(self) -> HomeConfig:
        if "owner" not in self.principals:
            raise ValueError("the owner principal is required for the local CLI")
        ids = [i for person in self.principals.values() for i in person.identities]
        if len(ids) != len(set(ids)):
            raise ValueError("a channel identity can belong to only one principal")
        return self


def bind_home_options(
    profile: AgentProfile,
    options: dict[str, Any],
    commands: CommandCatalog,
    *,
    isolated: bool,
) -> None:
    """Use the selected principal for home reads and schedule validation."""
    if profile.home is not None:
        if not isolated:
            options.setdefault("_home_principal", "owner")
            options.setdefault("_home_workspace", str(profile.workspace_path()))
        principal = options.get("_home_principal")
        if "home_status" in profile.tools and principal in profile.home.principals:
            from lingcore.home.status import settings_for

            options["_home_status"] = settings_for(profile, principal)
    if "schedule" in profile.tools:
        options["_home_commands"] = commands
        options["_home_scheduled_tools"] = scheduled_tools(profile)


def scheduled_tools(profile: AgentProfile) -> frozenset[str]:
    return profile.initial_tool_set() & {
        "read_file",
        "list_dir",
        "search",
        "calendar_list",
        "task_list",
        "agenda_read",
        "home_status",
    }


def validate_scheduled_commands(profile: AgentProfile) -> None:
    from lingcore.errors import ConfigError
    from lingcore.plugins.commands import discover_commands

    if not profile.home or not any(
        person.prompts for person in profile.home.principals.values()
    ):
        return
    commands = discover_commands(profile)
    invalid = [
        f"{name}.prompts.{job}: {prompt.command.split()[0]}"
        for name, person in profile.home.principals.items()
        for job, prompt in person.prompts.items()
        if (command := commands.match(prompt.command)) is None
        or not command.permits_schedule(scheduled_tools(profile))
    ]
    if invalid:
        raise ConfigError(
            "unknown or ambiguous scheduled command or unavailable scheduled tools in "
            + ", ".join(invalid)
        )
