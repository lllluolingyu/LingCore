"""Offline profile-doctor and shipped ``.env.example`` coverage."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest
from dotenv import dotenv_values

from lingcore.__main__ import main
from lingcore.config import AgentProfile
from lingcore.doctor import diagnose_profile, required_example_names
from lingcore.errors import ConfigError

REPO_ROOT = Path(__file__).parent.parent


def test_doctor_rejects_mutated_responses_sampling():
    from lingcore.config import SamplingCfg

    profile = AgentProfile.model_validate(
        {"llm": {"model": "alias", "backend": "openai-responses"}}
    )
    profile.llm.sampling = SamplingCfg(extra_body=42)
    report = diagnose_profile(profile)
    assert report.exit_code == 1
    assert any(
        "sampling.extra_body must be a mapping" in f.message for f in report.errors
    )


def _profile(tmp_path: Path, body: str) -> Path:
    root = tmp_path / "profile"
    root.mkdir()
    (root / "config.yaml").write_text(body, encoding="utf-8")
    return root


@pytest.mark.parametrize("scheme", ["ws", "wss"])
def test_websocket_profiles_require_http_base_url(tmp_path, scheme):
    root = _profile(
        tmp_path,
        "llm:\n  backend: openai-responses\n  model: alias\n  transport: websocket\n"
        f"  base_url: {scheme}://example.test/v1\n",
    )
    with pytest.raises(ConfigError, match="base_url must use http or https"):
        AgentProfile.load(root)


@pytest.mark.parametrize("backend", ["openai", "anthropic", "openai-responses"])
def test_doctor_revalidates_edited_websocket_settings(backend):
    profile = AgentProfile(
        llm={"model": "alias", "backend": backend, "base_url": "wss://example.test/v1"}
    )
    profile.llm.transport = "websocket"
    report = diagnose_profile(profile)
    expected = (
        "base_url must use http or https"
        if backend == "openai-responses"
        else "websocket requires"
    )
    assert report.exit_code == 1
    assert any(expected in error.message for error in report.errors)


def test_doctor_checks_siwc_readiness_without_mutating_credentials(
    tmp_path, monkeypatch
):
    from lingcore.config import SamplingCfg
    from lingcore.siwc import SIWC_PLAN_SCOPE, SIWCCredentialStore

    config_home = tmp_path / "config"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config_home))
    root = _profile(
        tmp_path,
        "name: siwc-test\nllm:\n  model: gpt-6.2-sol\n  backend: openai-siwc\n",
    )
    profile = AgentProfile.load(root)

    report = diagnose_profile(profile)
    assert any("no SIWC account" in finding.message for finding in report.errors)
    assert not config_home.exists()

    store = SIWCCredentialStore()
    store.save_account(
        {
            "client_id": "oaiapp_doctor",
            "subject": "doctor-subject",
            "email": None,
            "access_token": "private-access",
            "refresh_token": "private-refresh",
            "access_token_expires_at": time.time() + 3600,
            "earliest_refresh_at": 0,
            "scopes": [SIWC_PLAN_SCOPE],
        }
    )
    state_path = store.path
    lock_path = store.directory / ".credentials.lock"
    state_before = state_path.stat().st_mtime_ns
    lock_before = lock_path.stat().st_mtime_ns

    ready = diagnose_profile(profile)
    assert ready.exit_code == 0
    assert any("SIWC account and ChatGPT" in f.message for f in ready.findings)
    assert state_path.stat().st_mtime_ns == state_before
    assert lock_path.stat().st_mtime_ns == lock_before

    store.update_account("oaiapp_doctor", {"scopes": []})
    consent_missing = diagnose_profile(profile)
    assert any(
        "lacks ChatGPT plan-use consent" in f.message for f in consent_missing.errors
    )

    store.update_account(
        "oaiapp_doctor",
        {
            "scopes": [SIWC_PLAN_SCOPE],
            "access_token": "",
            "refresh_token": "",
            "access_token_expires_at": 0,
        },
    )
    signed_out = diagnose_profile(profile)
    assert any("is signed out" in f.message for f in signed_out.errors)

    profile.llm.sampling = SamplingCfg(temperature=0.2)
    invalid = diagnose_profile(profile)
    assert any("does not support" in finding.message for finding in invalid.errors)

    secondary = AgentProfile.model_validate(
        {
            "name": "secondary-siwc",
            "llm": {"model": "local-text", "modalities": ["file"]},
            "media_fallback": {
                "image": {
                    "model": "gpt-6.2-sol",
                    "backend": "openai-siwc",
                    "siwc_account": "oaiapp_missing_vision",
                }
            },
        }
    )
    secondary_report = diagnose_profile(secondary)
    assert any(
        "oaiapp_missing_vision" in finding.message
        for finding in secondary_report.errors
    )


def test_doctor_passes_without_side_effects_or_secret_output(
    tmp_path, monkeypatch, capsys
):
    root = _profile(
        tmp_path,
        """
name: healthy
llm:
  model: test-model
  api_key_env: DOCTOR_TEST_KEY
""",
    )
    (root / ".env").write_text(
        "DOCTOR_TEST_KEY=profile-secret-sentinel\n", encoding="utf-8"
    )
    (root / ".env.example").write_text("DOCTOR_TEST_KEY=\n", encoding="utf-8")
    monkeypatch.setenv("DOCTOR_TEST_KEY", "process-secret-sentinel")

    before = {path.name for path in root.iterdir()}
    assert main(["doctor", "--profile", str(root)]) == 0
    after = {path.name for path in root.iterdir()}

    out = capsys.readouterr().out
    assert "doctor passed" in out
    assert "DOCTOR_TEST_KEY is set by profile .env" in out
    assert "profile-secret-sentinel" not in out
    assert "process-secret-sentinel" not in out
    assert after == before
    assert not (root / "sessions.db").exists()
    assert not (root / "workspace").exists()


def test_doctor_reports_missing_required_variable(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("DOCTOR_MISSING_KEY", raising=False)
    root = _profile(
        tmp_path,
        """
name: missing
llm:
  model: test-model
  api_key_env: DOCTOR_MISSING_KEY
""",
    )
    (root / ".env.example").write_text("DOCTOR_MISSING_KEY=\n", encoding="utf-8")

    assert main(["--profile", str(root), "doctor"]) == 1

    out = capsys.readouterr().out
    assert "DOCTOR_MISSING_KEY is missing" in out
    assert "doctor found 1 error" in out


def test_doctor_honors_empty_profile_override(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DOCTOR_EMPTY_KEY", "ambient-secret-sentinel")
    root = _profile(
        tmp_path,
        """
name: empty
llm:
  model: test-model
  api_key_env: DOCTOR_EMPTY_KEY
""",
    )
    (root / ".env").write_text("DOCTOR_EMPTY_KEY=\n", encoding="utf-8")
    (root / ".env.example").write_text("DOCTOR_EMPTY_KEY=\n", encoding="utf-8")

    assert main(["doctor", "-p", str(root)]) == 1

    out = capsys.readouterr().out
    assert "DOCTOR_EMPTY_KEY is empty in profile .env" in out
    assert "ambient-secret-sentinel" not in out


def test_doctor_keeps_grep_offline_and_keyless(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("SILICONFLOW_API_KEY", raising=False)
    root = _profile(
        tmp_path,
        """
name: offline
llm:
  model: local-model
tools: [knowledge]
tool_options:
  knowledge:
    backend: grep
    embedding:
      enabled: false
""",
    )

    assert main(["doctor", "-p", str(root)]) == 0

    out = capsys.readouterr().out
    assert "doctor passed" in out
    assert "SILICONFLOW_API_KEY" not in out
    assert "no .env.example is required" in out


def test_doctor_rejects_invalid_search_options_at_load(tmp_path, capsys):
    root = _profile(
        tmp_path,
        """
name: invalid-search
llm:
  model: local-model
tools: [search]
tool_options:
  search:
    max_hitz: 10
""",
    )

    assert main(["doctor", "-p", str(root)]) == 2

    err = capsys.readouterr().err
    assert "tool_options.search.max_hitz is not supported" in err


def test_doctor_reports_canvas_configuration(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("CANVAS_TOKEN", raising=False)
    root = _profile(
        tmp_path,
        """
name: canvas-test
llm:
  model: local-model
skills: [canvas]
tools: []
tool_options:
  canvas:
    base_url: ""
    token_env: CANVAS_TOKEN
""",
    )
    (root / ".env.example").write_text(
        "CANVAS_URL=https://school.example\nCANVAS_TOKEN=\n", encoding="utf-8"
    )

    assert main(["doctor", "-p", str(root)]) == 1

    out = capsys.readouterr().out
    assert "Canvas base_url is empty" in out
    assert "CANVAS_TOKEN is missing" in out
    assert ".env.example documents 2 variable(s)" in out


def test_every_shipped_profile_that_needs_env_has_complete_safe_example(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import lingcore.config as config_module

    # A developer may have real ignored files under profiles/. Template tests
    # must inspect repository defaults without reading or depending on them.
    monkeypatch.setattr(config_module, "_load_profile_env", lambda _: {})
    for name in (
        "LINGCORE_API_KEY_ENV",
        "LINGCORE_BASE_URL",
        "LINGCORE_MODEL",
        "LINGCORE_WORKSPACE",
        "LINGCORE_SIWC_MODEL",
        "LINGCORE_REASONING_EFFORT",
        "LINGCORE_REWRITE_ENABLED",
        "LINGCORE_SEARCH_API_KEY_ENV",
        "DEEPSEEK_API_KEY",
        "CANVAS_URL",
        "CANVAS_TOKEN",
    ):
        monkeypatch.delenv(name, raising=False)

    expected = {
        "team": {"DEEPSEEK_API_KEY", "LARK_APP_ID", "LARK_APP_SECRET"},
        "coding": set(),
        "frontend": set(),
        "psycho": {"DEEPSEEK_API_KEY", "SEARXNG_URL", "PSYCHO_SEARCH_API_KEY"},
        "daily": {"DEEPSEEK_API_KEY", "SEARXNG_URL", "EXA_API_KEY"},
        "teaching": {"CANVAS_URL", "CANVAS_TOKEN"},
    }
    found = {path.name for path in (REPO_ROOT / "profiles").iterdir() if path.is_dir()}
    assert found == set(expected)

    for profile_name, names in expected.items():
        root = REPO_ROOT / "profiles" / profile_name
        selector = f"LINGCORE_{profile_name.upper()}_BACKEND"
        monkeypatch.delenv(selector, raising=False)
        profile = AgentProfile.load(root)
        assert required_example_names(profile) == names
        example = root / ".env.example"
        parsed = dotenv_values(example, interpolate=False)
        lines = example.read_text("utf-8").splitlines()
        assert all(
            value is None
            for key, value in parsed.items()
            if key.endswith(("KEY", "TOKEN", "SECRET"))
        )
        catalog = profile._model_catalog
        assert catalog is not None
        for alias in catalog.options:
            assert f"# {selector}={alias}" in lines
            monkeypatch.setenv(selector, alias)
            for key in required_example_names(AgentProfile.load(root)):
                # A fresh copy must not mask a credential exported by the host.
                assert key in parsed and parsed[key] is None


def test_daily_example_preserves_exported_search_settings(tmp_path):
    from lingcore.config import _load_profile_env

    template = REPO_ROOT / "profiles" / "daily" / ".env.example"
    (tmp_path / ".env").write_bytes(template.read_bytes())
    overrides = _load_profile_env(tmp_path / "config.yaml")
    assert {"SEARXNG_URL", "EXA_API_KEY"}.isdisjoint(overrides)


def test_canvas_skill_example_remains_secret_free_and_complete():
    path = REPO_ROOT / "lingcore" / "bundled_plugins" / "canvas" / ".env.example"
    parsed = dotenv_values(path, interpolate=False)
    assert {"CANVAS_URL", "CANVAS_TOKEN"} <= set(parsed)
    assert parsed["CANVAS_TOKEN"] == ""


def test_doctor_probes_bubblewrap_and_tracks_passed_environment(monkeypatch):
    import lingcore.doctor as doctor_module

    monkeypatch.setattr(doctor_module.sys, "platform", "linux")
    monkeypatch.setattr(doctor_module, "_probe", lambda argv, timeout=5: True)
    monkeypatch.setenv("SANDBOX_BUILD_TOKEN", "secret-not-for-output")
    profile = AgentProfile.model_validate(
        {
            "name": "sandboxed",
            "llm": {"model": "test"},
            "tools": ["run_shell"],
            "tool_options": {
                "run_shell": {
                    "sandbox": {
                        "backend": "bubblewrap",
                        "executable": sys.executable,
                        "pass_env": ["SANDBOX_BUILD_TOKEN"],
                    }
                }
            },
        }
    )

    report = diagnose_profile(profile)
    messages = "\n".join(finding.message for finding in report.findings)
    assert not report.errors
    assert "Bubblewrap isolation probe passed" in messages
    assert "SANDBOX_BUILD_TOKEN is set by process environment" in messages
    assert "secret-not-for-output" not in messages


def test_doctor_reports_shell_options_mutated_after_validation():
    profile = AgentProfile.model_validate(
        {
            "name": "mutated-shell-options",
            "llm": {"model": "test"},
            "tools": ["run_shell"],
        }
    )
    profile.tool_options["run_shell"] = {"timeout": 0}

    report = diagnose_profile(profile)

    assert any(
        "invalid tool_options.run_shell" in finding.message for finding in report.errors
    )


def test_doctor_reports_search_options_mutated_after_validation():
    profile = AgentProfile.model_validate(
        {
            "name": "mutated-search-options",
            "llm": {"model": "test"},
            "tools": ["search"],
        }
    )
    profile.tool_options["search"] = {"max_hitz": 10}

    report = diagnose_profile(profile)

    assert any(
        "tool_options.search.max_hitz is not supported" in finding.message
        for finding in report.errors
    )


def test_doctor_checks_oci_image_without_pulling(monkeypatch):
    import lingcore.doctor as doctor_module

    calls: list[list[str]] = []

    def fake_probe(argv: list[str], *, timeout: float = 5) -> bool:
        calls.append(argv)
        return argv[1] == "info"

    monkeypatch.setattr(doctor_module, "_probe", fake_probe)
    profile = AgentProfile.model_validate(
        {
            "name": "containerized",
            "llm": {"model": "test"},
            "tools": ["run_shell"],
            "tool_options": {
                "run_shell": {
                    "sandbox": {
                        "backend": "oci",
                        "runtime": "docker",
                        "executable": sys.executable,
                        "image": "example.test/build:fixed",
                        "pull": "missing",
                        "container_os": "linux",
                        "user": "1000:1000",
                        "resources": {
                            "cpus": 1,
                            "memory_mb": 128,
                            "pids": 32,
                            "ephemeral_storage_mb": 64,
                        },
                    }
                }
            },
        }
    )

    report = diagnose_profile(profile)
    messages = "\n".join(finding.message for finding in report.findings)
    assert not report.errors
    assert "execution will pull it" in messages
    assert any(argv[1:3] == ["image", "inspect"] for argv in calls)
    assert all("pull" not in argv for argv in calls)


def test_doctor_never_executes_backend_from_writable_workspace(tmp_path, monkeypatch):
    import lingcore.doctor as doctor_module

    executable = tmp_path / "fake-bwrap"
    marker = tmp_path / "doctor-executed-backend"
    executable.write_text(
        f"#!/bin/sh\ntouch {marker}\n",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    monkeypatch.setattr(doctor_module.sys, "platform", "linux")
    monkeypatch.setattr(
        doctor_module,
        "_probe",
        lambda *args, **kwargs: pytest.fail("workspace executable was probed"),
    )
    profile = AgentProfile.model_validate(
        {
            "name": "unsafe-doctor",
            "workspace": str(tmp_path),
            "llm": {"model": "test"},
            "tools": ["run_shell"],
            "tool_options": {
                "run_shell": {
                    "sandbox": {
                        "backend": "bubblewrap",
                        "executable": str(executable),
                    }
                }
            },
        }
    )

    report = diagnose_profile(profile)
    assert any("writable workspace" in finding.message for finding in report.errors)
    assert not marker.exists()


def test_doctor_rejects_oci_image_declared_volumes(monkeypatch):
    import lingcore.doctor as doctor_module

    def fake_probe(argv: list[str], *, timeout: float = 5) -> bool:
        return argv[1] == "info" or argv[1:3] == ["image", "inspect"]

    monkeypatch.setattr(doctor_module, "_probe", fake_probe)
    monkeypatch.setattr(
        doctor_module,
        "_probe_output",
        lambda argv, timeout=5: (True, b'linux\n{"/data": {}}\n'),
    )
    profile = AgentProfile.model_validate(
        {
            "name": "volume-image",
            "llm": {"model": "test"},
            "tools": ["run_shell"],
            "tool_options": {
                "run_shell": {
                    "sandbox": {
                        "backend": "oci",
                        "runtime": "docker",
                        "executable": sys.executable,
                        "image": "example.test/volume:fixed",
                        "pull": "never",
                        "container_os": "linux",
                        "user": "1000:1000",
                        "resources": {
                            "cpus": 1,
                            "memory_mb": 128,
                            "pids": 32,
                            "ephemeral_storage_mb": 64,
                        },
                    }
                }
            },
        }
    )

    report = diagnose_profile(profile)
    assert any(
        "unsupported writable volumes" in finding.message for finding in report.errors
    )
