"""Catalog isolation, complete model options and provider-specific effort settings."""

from __future__ import annotations

from pathlib import Path

import pytest

from lingcore.config import AgentProfile
from lingcore.errors import ConfigError
from lingcore.profiles import initialize_profile


def _write(root: Path, text: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.yaml").write_text(text)
    return root


@pytest.mark.parametrize(
    ("profile", "chatgpt", "default", "flash"),
    [
        ("daily", "openai-siwc", "medium", "openai"),
        ("psycho", "gpt", "xhigh", "deepseek"),
        ("coding", "gpt", "medium", "deepseek"),
    ],
)
def test_bundled_efforts_are_independent(
    tmp_path: Path, profile: str, chatgpt: str, default: str, flash: str
) -> None:
    root = initialize_profile(profile, destination=tmp_path / profile)
    env = root / ".env"
    settings = (
        f"LINGCORE_{profile.upper()}_BACKEND={chatgpt}\n"
        "LINGCORE_MODEL=deepseek-flash\nLINGCORE_SIWC_MODEL=\n"
    )
    for value in ("", "low"):
        env.write_text(settings + f"LINGCORE_REASONING_EFFORT={value}\n")
        loaded = AgentProfile.load(root)
        catalog = loaded._model_catalog
        assert catalog and catalog.default == chatgpt
        assert catalog.effort == (value or default)
        assert loaded.llm.sampling.as_kwargs()["reasoning"]["effort"] == (
            value or default
        )
        cfg, choice = catalog.resolve(loaded, flash)
        assert choice.efforts == ("low", "high", "max")
        assert choice.effort == cfg.sampling.as_kwargs()["reasoning_effort"] == "high"
        with pytest.raises(ConfigError, match="declared options"):
            catalog.resolve(loaded, flash, "xhigh")
        with pytest.raises(ConfigError, match="declared options"):
            catalog.resolve(loaded, chatgpt, "max")


def test_replacement_model_does_not_receive_flash_effort(tmp_path: Path) -> None:
    root = _write(tmp_path, "llm: {ref: builtin/deepseek}")
    (root / ".env").write_text("LINGCORE_MODEL=another-chat-model\n")
    profile = AgentProfile.load(root)
    catalog = profile._model_catalog
    assert catalog and not catalog.efforts and catalog.effort is None
    assert profile.llm.sampling.as_kwargs() == {"temperature": 0.6}
    with pytest.raises(ConfigError, match="no selectable effort"):
        catalog.resolve(profile, "default", "max")
    with pytest.raises(ConfigError, match="needs selectable effort"):
        AgentProfile.load(_write(root, "llm: {ref: builtin/deepseek, effort: max}"))


def test_shared_definition_has_independent_defaults_and_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    shared = tmp_path / "lingcore/models"
    shared.mkdir(parents=True)
    (shared / "chat.yaml").write_text(
        """
backend: openai-responses
model: ${SLUG:-example}
api_key_env: KEY
sampling: {reasoning: {summary: auto}}
effort: {select: medium, options: [low, medium, high]}
"""
    )
    (shared / ".env").write_text("SLUG=wrong\nKEY=wrong")
    for name, level in [("one", "high"), ("two", "low")]:
        root = _write(
            tmp_path / name,
            f"""
llm:
  select: chat
  options:
    chat: {{ref: shared/chat, effort: {level}}}
    unused: {{model: "${{NOT_CONFIGURED_YET}}"}}
    optional: {{ref: shared/not-installed}}
output_rewrite:
  enabled: true
  llm: {{ref: shared/chat, effort: low}}
media_fallback:
  image: {{ref: shared/chat}}
delegation:
  models:
    review: {{ref: shared/chat, effort: high}}
""",
        )
        (root / ".env").write_text(f"SLUG={name}\nKEY=secret-{name}")
    one, two = (AgentProfile.load(tmp_path / name) for name in ("one", "two"))
    for profile, name, level in [(one, "one", "high"), (two, "two", "low")]:
        assert profile.llm.model == name
        assert profile.llm.resolve_api_key() == f"secret-{name}"
        assert profile.llm.sampling.as_kwargs()["reasoning"] == {
            "summary": "auto",
            "effort": level,
        }
        assert (
            profile.output_rewrite.llm.sampling.as_kwargs()["reasoning"]["effort"]
            == "low"
        )
        assert (
            profile.media_fallback.image.sampling.as_kwargs()["reasoning"]["effort"]
            == "medium"
        )
        assert (
            profile.delegation.models["review"]["sampling"]["reasoning"]["effort"]
            == "high"
        )
        assert "secret-" not in profile.model_dump_json() + repr(profile)
        assert "NOT_CONFIGURED_YET" not in profile.model_dump_json()


@pytest.mark.parametrize(
    ("backend", "options", "expected"),
    [
        (
            "anthropic",
            "{small: 1024, large: 2048}",
            {"thinking": {"type": "enabled", "budget_tokens": 2048}},
        ),
        ("anthropic", "[small, large]", {"output_config": {"effort": "large"}}),
        ("openai", "[small, large]", {"reasoning_effort": "large"}),
        ("openai-siwc", "[small, large]", {"reasoning": {"effort": "large"}}),
    ],
)
def test_local_effort_levels(
    tmp_path: Path, backend: str, options: str, expected: dict[str, object]
) -> None:
    root = _write(tmp_path, "llm: {select: chat, options: [chat]}")
    (root / "models").mkdir()
    (root / "models/chat.yaml").write_text(
        f"backend: {backend}\nmodel: test\neffort: {{select: large, options: {options}}}"
    )
    assert AgentProfile.load(root).llm.sampling.as_kwargs() == expected


@pytest.mark.parametrize(
    "llm",
    [
        "{ref: shared/../a}",
        "{ref: local/path/file}",
        "{ref: /absolute}",
        "{ref: local/chat, base_url: https://other.example}",
        "{model: m, effort: {select: high, options: [low]}}",
        "{model: m, effort: {select: low, options: [low, low]}}",
        "{model: m, effort: {when_model: '', select: low, options: [low]}}",
        "{model: m, effort: {select: low, options: [low]}, sampling: {reasoning_effort: high}}",
        "{model: m, backend: anthropic, effort: {select: low, options: {low: 4096}}}",
        "{select: a, options: {a: {model: m}, b: {ref: local/..}}}",
        "{model: m, effort: {select: low, options: [low]}, sampling: {extra_body: {reasoning_effort: high}}}",
    ],
)
def test_invalid_model_definitions(tmp_path: Path, llm: str) -> None:
    with pytest.raises(ConfigError):
        AgentProfile.load(_write(tmp_path, f"llm: {llm}"))


def test_references_refuse_symlinks_nested_refs_and_bad_yaml(tmp_path: Path) -> None:
    root = _write(tmp_path, "llm: {ref: local/test}")
    (root / "models").mkdir()
    outside = root / "outside"
    outside.write_text("model: wrong")
    path = root / "models/test.yaml"
    path.symlink_to(outside)
    with pytest.raises(ConfigError):
        AgentProfile.load(root)
    path.unlink()
    for text in (
        "ref: local/test",
        "model: &loop [*loop]",
        "model: [secret-marker",
        "model: " + "x" * 70000,
    ):
        path.write_text(text)
        with pytest.raises(ConfigError) as exc:
            AgentProfile.load(root)
        assert "secret-marker" not in str(exc.value)


def test_referenced_validation_error_hides_expanded_inputs(tmp_path: Path) -> None:
    root = _write(tmp_path, "llm: {ref: local/test}")
    (root / "models").mkdir()
    (root / ".env").write_text("SECRET=private-marker")
    (root / "models/test.yaml").write_text("model: m\ntimeout: ${SECRET}")
    with pytest.raises(ConfigError, match="timeout") as exc:
        AgentProfile.load(root)
    assert "private-marker" not in str(exc.value)
