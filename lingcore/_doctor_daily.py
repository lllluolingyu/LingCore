"""Daily and web search capability diagnostics without provider calls or creating state."""

from __future__ import annotations

import os
from importlib.util import find_spec

from pydantic import ValidationError

from lingcore._doctor_models import DoctorFinding
from lingcore._doctor_plugins import _plugin_discovery
from lingcore.bundled_plugins.search.options import API_KEY_ENVS, SearchOptions
from lingcore.config import AgentProfile
from lingcore.errors import ConfigError, ToolError
from lingcore.home.status import service_state
from lingcore.timezones import clock_zone


def findings(profile: AgentProfile) -> list[DoctorFinding]:
    if not profile.home and profile.name != "daily":
        return _search_findings(profile)
    root = getattr(profile, "_source_dir", None)
    available = profile.initial_tool_set()
    result = []
    enabled = [
        label
        for tool, label in [
            ("calendar_list", "calendar"),
            ("task_list", "tasks"),
            ("episode_read", "episodes"),
            ("daily_recall", "session recall"),
            ("agenda_read", "agenda"),
        ]
        if tool in available
    ]
    result.append(
        DoctorFinding(
            "info", "Daily tools enabled at startup: " + (", ".join(enabled) or "none")
        )
    )
    try:
        zone = clock_zone(profile.tool_options)
        result.append(DoctorFinding("info", "Daily timezone: " + zone.name))
    except ToolError:
        result.append(DoctorFinding("error", "invalid Daily clock timezone"))
    if profile.home:
        route = profile.home.principals["owner"].notify.split(":")[0]
        result.append(
            DoctorFinding(
                "info",
                f"Home service: {service_state(root)}. Owner notification route: {route}.",
            )
        )
    if "pdf2md" in available and find_spec("pymupdf") is None:
        result.append(
            DoctorFinding(
                "warning", "PDF extraction unavailable. Install lingcore[pdf]."
            )
        )
    return [*result, *_search_findings(profile)]


def _search_findings(profile: AgentProfile) -> list[DoctorFinding]:
    result: list[DoctorFinding] = []
    if "search_web" in profile.initial_tool_set():
        try:
            discovered, engaged, _ = _plugin_discovery(profile)
        except ConfigError:
            # The environment pass already reports broken engaged plugins.
            return result
        providers = [
            name
            for name in engaged
            if "search_web" in discovered[name].manifest.provides
        ]
        if len(providers) > 1:
            result.append(
                DoctorFinding(
                    "error",
                    "Multiple plugins provide search_web: "
                    + ", ".join(sorted(providers)),
                )
            )
            return result
        if providers != ["search"] or discovered["search"].source != "bundled":
            result.append(
                DoctorFinding(
                    "info",
                    "Web search uses a custom provider. Check its configuration.",
                )
            )
            return result
        env = getattr(profile, "_profile_env", {})
        try:
            options = SearchOptions.model_validate(
                profile.tool_options.get("search_web", {})
            )
        except ValidationError as exc:
            # Report known option names only. Inputs can contain credentials.
            fields = sorted(
                {
                    str(loc[0])
                    for e in exc.errors()
                    if (loc := e["loc"]) and loc[0] in SearchOptions.model_fields
                }
            )
            detail = ": " + ", ".join(fields) if fields else ""
            return [
                *result,
                DoctorFinding("error", "invalid search_web options" + detail),
            ]
        provider = options.provider
        if provider == "searxng":
            key = "SEARXNG_URL"
            value = options.searxng_url or env.get(key, os.getenv(key))
        else:
            key = options.api_key_env or API_KEY_ENVS[provider]
            value = env.get(key, os.getenv(key))
        if not isinstance(value, str) or not value.strip():
            result.append(
                DoctorFinding(
                    "warning",
                    f"Web search unavailable. Configure {key} for {provider}.",
                )
            )
        else:
            result.append(
                DoctorFinding(
                    "info",
                    f"Web search configured for {provider}. Connectivity unchecked.",
                )
            )
    return result
