"""Offline, secret-safe diagnostics for a loaded agent profile.

``lingcore doctor`` validates the configuration needed to *start* a profile
without opening its session database, creating a workspace, building an agent,
or contacting any provider. Diagnostics name variables and their source but
never include values.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import Iterable, Mapping
from pathlib import Path

from dotenv import dotenv_values
from pydantic import ValidationError

from lingcore._doctor_models import DoctorFinding, DoctorLevel, DoctorReport
from lingcore._doctor_plugins import (
    _add_requirement,
    _plugin_environment_requirements,
    _plugin_findings,
)
from lingcore.config import AgentProfile, LLMCfg
from lingcore.errors import ConfigError, ToolError
from lingcore.home.config import validate_scheduled_commands
from lingcore.knowledge import DEFAULT_API_KEY_ENV, embedding_options, reranker_options
from lingcore.outer_agents import (
    OUTER_AGENTS,
    parse_outer_agent_options,
    resolve_outer_agent_executable,
)
from lingcore.sandbox import (
    OCI_IMAGE_INSPECT_FORMAT,
    BubblewrapSandbox,
    OciSandbox,
    bubblewrap_system_mount_args,
    parse_oci_image_metadata,
    parse_shell_options,
    resolve_sandbox_executable,
    sandbox_environment_names,
)
from lingcore.tool_options import parse_search_options

__all__ = ["DoctorFinding", "DoctorLevel", "DoctorReport"]


def _add_provider_requirement(
    requirements: dict[str, set[str]],
    config_errors: list[str],
    options: Mapping[str, object],
    consumer: str,
) -> None:
    raw_name = options.get("api_key_env", DEFAULT_API_KEY_ENV)
    if not isinstance(raw_name, str) or not raw_name.strip():
        config_errors.append(f"{consumer} must name an environment variable")
        return
    _add_requirement(requirements, raw_name, consumer)


def _profile_requirements(
    profile: AgentProfile,
) -> tuple[dict[str, set[str]], set[str], list[str]]:
    """Return runtime env requirements, example keys, and config errors."""
    requirements: dict[str, set[str]] = {}
    example_names: set[str] = set()
    config_errors: list[str] = []

    from lingcore._responses_sampling import responses_sampling

    for consumer, llm in (
        ("llm", profile.llm),
        ("media_fallback.image", profile.media_fallback.image),
        (
            "output_rewrite.llm",
            profile.output_rewrite.llm if profile.output_rewrite.enabled else None,
        ),
    ):
        if llm is not None and llm.backend in {"openai-responses", "openai-siwc"}:
            try:
                if llm.backend == "openai-siwc":
                    LLMCfg.model_validate(llm.model_dump())
                else:
                    responses_sampling(llm.sampling.as_kwargs())
            except (ValidationError, ValueError) as exc:
                config_errors.append(f"{consumer}: {exc}")

    _add_requirement(requirements, profile.llm.api_key_env, "llm.api_key_env")
    vision = profile.media_fallback.image
    if vision is not None:
        _add_requirement(
            requirements, vision.api_key_env, "media_fallback.image.api_key_env"
        )
    if profile.output_rewrite.enabled and profile.output_rewrite.llm is not None:
        _add_requirement(
            requirements,
            profile.output_rewrite.llm.api_key_env,
            "output_rewrite.llm.api_key_env",
        )

    _plugin_environment_requirements(
        profile, requirements, example_names, config_errors
    )

    if "knowledge" in profile.tools:
        raw_knowledge = profile.tool_options.get("knowledge", {})
        if not isinstance(raw_knowledge, Mapping):
            config_errors.append("tool_options.knowledge must be a mapping")
        else:
            backend = raw_knowledge.get("backend", "grep")
            if backend not in {"grep", "index", "hybrid"}:
                config_errors.append(
                    "tool_options.knowledge.backend must be grep, index, or hybrid"
                )
            elif backend in {"index", "hybrid"}:
                try:
                    embedding = embedding_options(raw_knowledge)
                    reranker = reranker_options(raw_knowledge)
                except ConfigError as exc:
                    config_errors.append(str(exc))
                else:
                    if not embedding.get("enabled", False):
                        config_errors.append(
                            "knowledge backend requires embedding.enabled: true"
                        )
                    else:
                        _add_provider_requirement(
                            requirements,
                            config_errors,
                            embedding,
                            "tool_options.knowledge.embedding.api_key_env",
                        )
                    if reranker.get("enabled", False):
                        _add_provider_requirement(
                            requirements,
                            config_errors,
                            reranker,
                            "tool_options.knowledge.reranker.api_key_env",
                        )

    if "search" in profile.tools:
        try:
            parse_search_options(profile.tool_options.get("search", {}))
        except ConfigError as exc:
            # AgentProfile normally catches this first; retaining the branch
            # diagnoses options mutated by an embedding application afterward.
            config_errors.append(str(exc))

    if "run_shell" in profile.tools:
        raw_shell = profile.tool_options.get("run_shell", {})
        try:
            shell = parse_shell_options(raw_shell)
        except (TypeError, ValueError) as exc:
            # AgentProfile normally catches this first; retaining the branch
            # keeps diagnostics robust for programmatically constructed data.
            config_errors.append(f"invalid tool_options.run_shell: {exc}")
        else:
            for name in sandbox_environment_names(shell):
                _add_requirement(
                    requirements,
                    name,
                    "tool_options.run_shell.sandbox.pass_env",
                )

    from lingcore._doctor_delegation import environment

    try:
        for name, consumer in environment(profile).items():
            _add_requirement(requirements, name, consumer)
    except Exception as exc:
        config_errors.append(f"superagent source configuration: {exc}")
    example_names.update(requirements)
    return requirements, example_names, config_errors


def required_environment_names(profile: AgentProfile) -> frozenset[str]:
    """Runtime environment names without values, clients, or writable state."""
    requirements, _, _ = _profile_requirements(profile)
    return frozenset(requirements)


def required_example_names(profile: AgentProfile) -> frozenset[str]:
    """Names a profile's ``.env.example`` must document."""
    _, example_names, _ = _profile_requirements(profile)
    return frozenset(example_names)


def _example_findings(path: Path, required: set[str]) -> list[DoctorFinding]:
    if not required:
        return [DoctorFinding("info", "no .env.example is required for this profile")]
    if not path.is_file():
        return [
            DoctorFinding(
                "warning",
                f"missing {path}; add a secret-free template documenting "
                + ", ".join(sorted(required)),
            )
        ]
    try:
        parsed = dotenv_values(path, interpolate=False, encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        return [
            DoctorFinding("warning", f"could not read .env.example at {path}: {exc}")
        ]
    missing = sorted(required - set(parsed))
    if missing:
        return [
            DoctorFinding(
                "warning",
                f"{path} does not document: " + ", ".join(missing),
            )
        ]
    return [DoctorFinding("ok", f".env.example documents {len(required)} variable(s)")]


def _probe(argv: list[str], *, timeout: float = 5) -> bool:
    """Run a bounded, non-interactive local capability probe."""
    try:
        completed = subprocess.run(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return completed.returncode == 0


def _probe_output(argv: list[str], *, timeout: float = 5) -> tuple[bool, bytes]:
    """Run a metadata probe whose successful output is intentionally bounded."""
    try:
        completed = subprocess.run(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False, b""
    return completed.returncode == 0, completed.stdout[: 256 * 1024]


def _executable_finding(
    path_text: str, label: str, workspace: Path
) -> tuple[Path | None, DoctorFinding]:
    try:
        resolved = resolve_sandbox_executable(path_text, workspace, label)
    except ToolError as exc:
        return None, DoctorFinding("error", str(exc))
    return resolved, DoctorFinding("ok", f"{label} executable: {resolved}")


def _mount_findings(
    backend: BubblewrapSandbox | OciSandbox,
) -> list[DoctorFinding]:
    findings: list[DoctorFinding] = []
    for mount in backend.read_only_mounts:
        if Path(mount.source).exists():
            findings.append(
                DoctorFinding("ok", f"sandbox mount source exists: {mount.source}")
            )
        else:
            findings.append(
                DoctorFinding(
                    "error", f"sandbox mount source is missing: {mount.source}"
                )
            )
    return findings


def _bubblewrap_findings(
    config: BubblewrapSandbox, workspace: Path
) -> list[DoctorFinding]:
    findings: list[DoctorFinding] = []
    if not sys.platform.startswith("linux"):
        return [
            DoctorFinding("error", "Bubblewrap run_shell profiles require a Linux host")
        ]
    executable, finding = _executable_finding(
        config.executable, "Bubblewrap", workspace
    )
    findings.append(finding)
    findings.extend(_mount_findings(config))
    if executable is None:
        return findings

    argv = [
        str(executable),
        "--die-with-parent",
        "--unshare-user",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
        "--unshare-cgroup-try",
        "--disable-userns",
        "--cap-drop",
        "ALL",
    ]
    if not config.network:
        argv.append("--unshare-net")
    argv.extend(bubblewrap_system_mount_args())
    argv.append("/bin/true")
    if _probe(argv):
        findings.append(DoctorFinding("ok", "Bubblewrap isolation probe passed"))
    else:
        findings.append(
            DoctorFinding(
                "error",
                "Bubblewrap isolation probe failed; user/network namespaces "
                "or the configured policy are unavailable",
            )
        )
    return findings


def _oci_findings(config: OciSandbox, workspace: Path) -> list[DoctorFinding]:
    findings: list[DoctorFinding] = []
    if config.container_os == "windows" and os.name != "nt":
        findings.append(
            DoctorFinding(
                "error", "native Windows OCI sandboxes require a Windows host"
            )
        )
    executable, finding = _executable_finding(
        config.executable, config.runtime, workspace
    )
    findings.append(finding)
    findings.extend(_mount_findings(config))
    if executable is None:
        return findings

    if not _probe([str(executable), "info"], timeout=10):
        findings.append(
            DoctorFinding(
                "error", f"{config.runtime} engine is unavailable or not responding"
            )
        )
        return findings
    findings.append(DoctorFinding("ok", f"{config.runtime} engine is responding"))

    image_present = _probe(
        [str(executable), "image", "inspect", config.image], timeout=10
    )
    if image_present:
        findings.append(DoctorFinding("ok", f"OCI image is available: {config.image}"))
        metadata_ok, metadata_output = _probe_output(
            [
                str(executable),
                "image",
                "inspect",
                "--format",
                OCI_IMAGE_INSPECT_FORMAT,
                config.image,
            ],
            timeout=10,
        )
        if not metadata_ok:
            findings.append(
                DoctorFinding("error", "could not inspect OCI image safety metadata")
            )
        else:
            try:
                metadata = parse_oci_image_metadata(metadata_output)
            except ValueError as exc:
                findings.append(DoctorFinding("error", str(exc)))
            else:
                if metadata.os_name != config.container_os:
                    findings.append(
                        DoctorFinding(
                            "error",
                            f"OCI image reports OS {metadata.os_name!r}, expected "
                            f"{config.container_os!r}",
                        )
                    )
                if metadata.volumes:
                    findings.append(
                        DoctorFinding(
                            "error",
                            "OCI image declares unsupported writable volumes: "
                            + ", ".join(metadata.volumes),
                        )
                    )
        if config.pull == "always":
            findings.append(
                DoctorFinding(
                    "info", "pull policy 'always' will refresh the image at execution"
                )
            )
    elif config.pull == "never":
        findings.append(
            DoctorFinding(
                "error",
                f"OCI image is missing and pull policy is 'never': {config.image}",
            )
        )
    else:
        findings.append(
            DoctorFinding(
                "info",
                f"OCI image is not local; execution will pull it: {config.image}",
            )
        )
    return findings


def _shell_sandbox_findings(profile: AgentProfile) -> list[DoctorFinding]:
    if "run_shell" not in profile.tools:
        return []
    try:
        options = parse_shell_options(profile.tool_options.get("run_shell", {}))
    except (TypeError, ValueError):
        # _profile_requirements reports the validation error. Keep this second
        # diagnostic pass safe for profiles mutated after model validation.
        return []
    if options.sandbox is None:
        return [
            DoctorFinding(
                "warning",
                "run_shell uses the legacy host runner; no OS sandbox is configured",
            )
        ]
    workspace = profile.workspace_path()
    if isinstance(options.sandbox, BubblewrapSandbox):
        return _bubblewrap_findings(options.sandbox, workspace)
    return _oci_findings(options.sandbox, workspace)


def _outer_agent_findings(profile: AgentProfile) -> list[DoctorFinding]:
    """Validate outer-agent options and locate their CLIs without running them.

    The tools validate ``tool_options.<tool>`` only when first called, so this
    is where a typo'd key surfaces before a session starts. A CLI missing from
    PATH is a warning (the skill is optional and fails loudly on activation);
    an explicitly configured executable that does not resolve is an error.
    """
    findings: list[DoctorFinding] = []
    workspace = profile.workspace_path()
    for spec in OUTER_AGENTS:
        if spec.tool not in profile.tools:
            continue
        try:
            options = parse_outer_agent_options(profile.tool_options.get(spec.tool, {}))
        except ConfigError as exc:
            findings.append(
                DoctorFinding("error", f"invalid tool_options.{spec.tool}: {exc}")
            )
            continue
        try:
            resolved = resolve_outer_agent_executable(
                spec, options.executable, workspace
            )
        except ToolError as exc:
            level: DoctorLevel = "error" if options.executable else "warning"
            findings.append(DoctorFinding(level, str(exc)))
        else:
            findings.append(
                DoctorFinding("ok", f"{spec.label} agent executable: {resolved}")
            )
    return findings


def _siwc_account_finding(
    store: object,
    account_id: str | None,
    *,
    now: float,
    plan_scope: str,
    epoch: object,
    error_cls: type[Exception],
) -> DoctorFinding:
    from lingcore.siwc import SIWCCredentialStore, _epoch

    assert isinstance(store, SIWCCredentialStore)
    assert epoch is _epoch
    try:
        account = store.account(account_id)
    except error_cls as exc:
        if "no SIWC account is connected" in str(exc):
            suffix = f" ({account_id})" if account_id else ""
            return DoctorFinding(
                "error",
                f"no SIWC account is available{suffix}; run `lingcore siwc login`",
            )
        return DoctorFinding(
            "error",
            "SIWC credential storage cannot be read safely; check its local "
            "directory and permissions",
        )
    access_token = account.get("access_token")
    access_expires_at = _epoch(account.get("access_token_expires_at"))
    has_access = (
        isinstance(access_token, str)
        and bool(access_token)
        and access_expires_at is not None
        and access_expires_at > now
    )
    refresh_token = account.get("refresh_token")
    has_refresh = isinstance(refresh_token, str) and bool(refresh_token)
    if not has_access and not has_refresh:
        return DoctorFinding(
            "error",
            f"SIWC account {account['client_id']} is signed out; run "
            f"`lingcore siwc login --account {account['client_id']}`",
        )

    scopes = account.get("scopes")
    if not isinstance(scopes, list) or plan_scope not in scopes:
        return DoctorFinding(
            "error",
            "SIWC account lacks ChatGPT plan-use consent; run "
            f"`lingcore siwc login --account {account['client_id']} --consent`",
        )

    earliest_refresh = _epoch(account.get("earliest_refresh_at"))
    if (
        not has_access
        and has_refresh
        and earliest_refresh is not None
        and earliest_refresh > now
    ):
        return DoctorFinding(
            "error",
            "SIWC access has expired and refresh is not available yet",
        )
    return DoctorFinding("ok", "SIWC account and ChatGPT plan-use consent are ready")


def _siwc_findings(profile: AgentProfile) -> list[DoctorFinding]:
    siwc_llms: list[LLMCfg] = []
    for llm in (
        profile.llm,
        profile.media_fallback.image,
        profile.output_rewrite.llm if profile.output_rewrite.enabled else None,
    ):
        if llm is not None and llm.backend == "openai-siwc":
            siwc_llms.append(llm)
    for raw_model in profile.delegation.models.values():
        if isinstance(raw_model, Mapping) and raw_model.get("backend") == "openai-siwc":
            try:
                siwc_llms.append(LLMCfg.model_validate(raw_model))
            except (ValidationError, ValueError):
                continue
    if not siwc_llms:
        return []
    from lingcore.siwc import (
        SIWC_PLAN_SCOPE,
        SIWCCredentialStore,
        SIWCError,
        _epoch,
    )

    store = SIWCCredentialStore()
    now = time.time()
    requested_accounts = list(dict.fromkeys(cfg.siwc_account for cfg in siwc_llms))
    findings: list[DoctorFinding] = []
    for account_id in requested_accounts:
        finding = _siwc_account_finding(
            store,
            account_id,
            now=now,
            plan_scope=SIWC_PLAN_SCOPE,
            epoch=_epoch,
            error_cls=SIWCError,
        )
        findings.append(finding)
        if "SIWC credential storage cannot be read safely" in finding.message:
            break
    return findings


def diagnose_profile(
    profile: AgentProfile,
    *,
    additional_environment_requirements: (
        Mapping[str, str | Iterable[str]] | None
    ) = None,
) -> DoctorReport:
    """Inspect one loaded profile without side effects or provider calls.

    Integrations may add named environment requirements without changing
    ordinary doctor behavior. Values are consumer labels, never secret values.
    """
    source_dir = getattr(profile, "_source_dir", None)
    profile_env: Mapping[str, str] = getattr(profile, "_profile_env", {})
    findings: list[DoctorFinding] = [
        DoctorFinding("ok", f"profile {profile.name!r} loaded and validated")
    ]
    if profile.output_rewrite.enabled:
        findings.append(
            DoctorFinding("info", "experimental output rewriting is enabled")
        )

    if source_dir is None:
        findings.append(DoctorFinding("warning", "profile has no source directory"))
    else:
        env_path = source_dir / ".env"
        if env_path.is_file():
            findings.append(DoctorFinding("ok", f"profile environment: {env_path}"))
        else:
            findings.append(
                DoctorFinding(
                    "info", "profile .env is absent; exported values/defaults apply"
                )
            )

    requirements, example_names, config_errors = _profile_requirements(profile)
    findings.extend(_siwc_findings(profile))
    for raw_name, raw_consumers in (additional_environment_requirements or {}).items():
        name = raw_name.strip()
        if not name:
            config_errors.append(
                "an additional environment requirement has an empty name"
            )
            continue
        additional_consumers = (
            [raw_consumers] if isinstance(raw_consumers, str) else list(raw_consumers)
        )
        for consumer in additional_consumers:
            _add_requirement(requirements, name, str(consumer))
        example_names.add(name)
    findings.extend(DoctorFinding("error", message) for message in config_errors)
    findings.extend(_shell_sandbox_findings(profile))
    findings.extend(_outer_agent_findings(profile))
    findings.extend(_plugin_findings(profile))
    from lingcore._doctor_daily import findings as daily_findings

    findings.extend(daily_findings(profile))
    from lingcore._doctor_delegation import findings as delegation_findings

    findings.extend(delegation_findings(profile))

    try:
        validate_scheduled_commands(profile)
    except ConfigError as exc:
        findings.append(DoctorFinding("error", str(exc)))
    for name, consumers in sorted(requirements.items()):
        used_by = ", ".join(sorted(consumers))
        if name in profile_env:
            if profile_env[name]:
                findings.append(
                    DoctorFinding(
                        "ok", f"{name} is set by profile .env (used by {used_by})"
                    )
                )
            else:
                findings.append(
                    DoctorFinding(
                        "error",
                        f"{name} is empty in profile .env (required by {used_by})",
                    )
                )
        elif os.environ.get(name):
            findings.append(
                DoctorFinding(
                    "ok", f"{name} is set by process environment (used by {used_by})"
                )
            )
        elif name in os.environ:
            findings.append(
                DoctorFinding(
                    "error",
                    f"{name} is empty in process environment (required by {used_by})",
                )
            )
        else:
            findings.append(
                DoctorFinding("error", f"{name} is missing (required by {used_by})")
            )

    if source_dir is not None:
        findings.extend(_example_findings(source_dir / ".env.example", example_names))
    return DoctorReport(profile_name=profile.name, findings=tuple(findings))


def print_doctor_report(report: DoctorReport) -> None:
    """Render a deterministic, value-free report to stdout."""
    print(f"LingCore doctor · profile {report.profile_name}")
    for finding in report.findings:
        print(f"[{finding.level}] {finding.message}")
    if report.errors:
        print(
            f"doctor found {len(report.errors)} error(s) and "
            f"{len(report.warnings)} warning(s)"
        )
    else:
        print(f"doctor passed with {len(report.warnings)} warning(s)")
