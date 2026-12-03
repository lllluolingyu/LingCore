"""Temporary daily profiles and owner confirmation for home tests."""

from __future__ import annotations

from datetime import timezone

from lingcore.config import AgentProfile
from lingcore.home.config import HomeConfig
from lingcore.profiles import initialize_profile

UTC = timezone.utc


def daily(tmp_path, settings):
    dest = initialize_profile("daily", destination=tmp_path / "daily")
    profile = AgentProfile.load(dest)
    profile.home = HomeConfig.model_validate({"principals": settings})
    profile.tool_options["clock"]["timezone"] = "UTC"
    return dest, profile


async def yes(_):
    return True
