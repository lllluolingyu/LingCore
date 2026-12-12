"""Daily doctor and CLI upgrades use template files only, never live profiles."""

from __future__ import annotations

import pytest

from lingcore import profile_upgrade
from lingcore.__main__ import main
from lingcore.doctor import diagnose_profile
from lingcore.paths import ConfinedDirectory
from lingcore.profiles import initialize_profile
from tests.support.daily_home import daily
from tests.support.plugin_foundation import write_plugin


@pytest.mark.parametrize("name", [".hidden", "../outside", "daily copy", "日常", ""])
def test_profile_diff_uses_init_name_validation(name, capsys):
    for command in ("diff", "upgrade"):
        assert main(["profile", command, "daily", "--name", name]) == 2
        assert "profile name must start" in capsys.readouterr().err


def test_legacy_diff_preserves_deleted_command_and_adds_new_template_file(
    tmp_path, monkeypatch, capsys
):
    # role.md has the same published contents in 0.7.1 and 0.7.2.
    root, _ = daily(tmp_path, {"owner": {}})
    stamp = root / ".lingcore/template.json"
    stamp.unlink()
    (root / "commands/event.md").unlink()
    (root / "config.yaml").write_text("local changes")
    source = initialize_profile("daily", destination=tmp_path / "distribution/daily")
    (source / "role.md").write_text("updated role")
    (source / "commands/new.md").write_text("new command")
    monkeypatch.setattr(profile_upgrade, "_template_root", lambda: source.parent)
    files = profile_upgrade.PROFILE_TEMPLATE_FILES
    monkeypatch.setitem(files, "daily", (*files["daily"], "commands/new.md"))

    assert main(["profile", "diff", "daily", "-d", str(root)]) == 0
    preview = capsys.readouterr().out
    assert "update  role.md" in preview
    assert "missing (preserved)  commands/event.md" in preview
    assert "add  commands/new.md" in preview
    assert "conflict (local edits preserved)  config.yaml" in preview
    assert not stamp.exists() and not (root / "commands/new.md").exists()
    assert (root / "role.md").read_text() != "updated role"

    assert main(["profile", "upgrade", "daily", "-d", str(root)]) == 0
    assert (root / "role.md").read_text() == "updated role"
    assert (root / "commands/new.md").read_text() == "new command"
    assert (root / "config.yaml").read_text() == "local changes"
    assert stamp.is_file() and not (root / "commands/event.md").exists()
    plan = profile_upgrade.update_profile(root, "daily")
    assert plan["commands/new.md"] == "current"
    assert plan["commands/event.md"] == "missing (preserved)"


def test_receipt_published_only_after_successful_write(tmp_path, monkeypatch):
    root, _ = daily(tmp_path, {"owner": {}})
    receipt = root / ".lingcore/template.json"
    receipt.unlink()

    def interrupted(self, source, destination):
        assert destination == "template.json"
        assert not receipt.exists()
        assert self.read_regular(source, max_bytes=16384).endswith(b"}")
        raise OSError("interrupted")

    monkeypatch.setattr(ConfinedDirectory, "link_new", interrupted)
    assert main(["profile", "upgrade", "daily", "-d", str(root)]) == 2
    assert not receipt.exists() and not list(receipt.parent.glob(".upgrade-*"))


@pytest.mark.parametrize(
    "options,field",
    [
        ({"searxng_url": 42}, "searxng_url"),
        ({"provider": "exa", "api_key_env": "私密"}, "api_key_env"),
        ({"timeout": "private-string"}, "timeout"),
    ],
)
def test_doctor_validates_search_options_without_echoing_values(
    tmp_path, options, field
):
    _, p = daily(tmp_path, {"owner": {}})
    p.tool_options["search_web"] = options
    report = diagnose_profile(p)
    assert any(
        "invalid search_web options" in f.message and field in f.message
        for f in report.errors
    )
    assert "private-string" not in str(report) and "私密" not in str(report)


def test_doctor_does_not_fall_back_to_broken_search_override(tmp_path, monkeypatch):
    root, p = daily(tmp_path, {"owner": {}})
    monkeypatch.delenv("SEARXNG_URL", raising=False)
    write_plugin(root / "plugins/search", "search", unknown=True)
    report = diagnose_profile(p)
    assert any("search" in f.message for f in report.errors)
    assert not any("SEARXNG_URL" in f.message for f in report.warnings)


@pytest.mark.parametrize("collides", [True, False])
def test_doctor_identifies_search_provider_by_engaged_tool(
    tmp_path, monkeypatch, collides
):
    root, p = daily(tmp_path, {"owner": {}})
    monkeypatch.delenv("SEARXNG_URL", raising=False)
    if not collides:
        # A local shadow disables auto-engagement of the bundled provider.
        write_plugin(root / "plugins/search", "search")
        p.plugins.remove("search")
    plugin = write_plugin(
        root / "plugins/search-web",
        "search-web",
        module="provider.py",
        provides=["search_web"],
    )
    (plugin / "provider.py").write_text(
        "raise AssertionError('doctor must not execute this')\n"
    )
    p.plugins.append("search-web")
    report = diagnose_profile(p)
    assert not any("SEARXNG_URL" in f.message for f in report.warnings)
    if collides:
        assert any(
            "Multiple plugins provide search_web" in f.message for f in report.errors
        )
    else:
        assert any("custom provider" in f.message for f in report.findings)
