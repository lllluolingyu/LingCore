"""Health probes use existing state and expose only operational information."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import pytest

from lingcore.home.activity import HomeActivity
from lingcore.home.scheduler import Scheduler
from lingcore.home.service import home_command, reserve_home
from lingcore.home.state import context, database
from lingcore.home.status import owner_health
from lingcore.sessions import SessionStore
from tests.support.daily_home import daily


def test_status_does_not_create_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root, profile = daily(tmp_path, {"owner": {}})
    before = set(root.rglob("*"))
    assert owner_health(profile)["scheduler"] == "offline"
    assert home_command(["status", "-p", str(root), "--json"]) == 1
    info = json.loads(capsys.readouterr().out)
    assert info["database"] == "unavailable" and info["pending_notifications"] is None
    assert set(root.rglob("*")) == before
    assert "_home_status" not in profile.tool_options


def test_health_distinguishes_stale_scans_and_pending_deliveries(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root, profile = daily(tmp_path, {"owner": {}})
    assert profile.home
    ctx = context(profile)
    with reserve_home(profile):
        with database(ctx) as db:
            db.execute(
                "INSERT INTO checkpoint VALUES ('cursor',?)", (str(time.time() - 4000),)
            )
        assert owner_health(profile)["scheduler"] == "stale"
        with database(ctx) as db:
            db.execute(
                "UPDATE checkpoint SET value=? WHERE key='cursor'", (str(time.time()),)
            )
            db.execute(
                "INSERT INTO outbox VALUES ('private-key','local','notice','private-body',0,NULL)"
            )
        assert home_command(["status", "-p", str(root), "--json"]) == 0
        report = json.loads(capsys.readouterr().out)
        assert report["scheduler"] == "healthy" and report["pending_notifications"] == 1
        with database(ctx) as db:
            db.execute(
                "INSERT INTO delivery_failures VALUES ('private-key',?,?)",
                (time.time(), profile.home.delivery_attempts),
            )
        assert home_command(["status", "-p", str(root)]) == 1
        output = capsys.readouterr().out
        assert "Paused deliveries" in output
        assert "private" not in output and str(root) not in output
        assert owner_health(profile)["paused_deliveries"] == 1
    assert owner_health(profile)["scheduler"] == "offline"


@pytest.mark.parametrize("broken", ["corrupt", "schema", "symlink"])
def test_unreadable_state_is_never_replaced(tmp_path: Path, broken: str) -> None:
    root, profile = daily(tmp_path, {"owner": {}})
    path = root / ".lingcore/daily.sqlite3"
    path.parent.mkdir(exist_ok=True)
    if broken == "corrupt":
        path.write_bytes(b"not a database")
    elif broken == "schema":
        conn = sqlite3.connect(path)
        conn.execute("CREATE TABLE private_data (example TEXT)")
        conn.close()
    else:
        target = tmp_path / "unrelated"
        target.write_bytes(b"private")
        path.symlink_to(target)
    before = path.read_bytes()
    with reserve_home(profile):
        info = owner_health(profile)
    assert info["scheduler"] == "unknown" and info["database"] == "unavailable"
    assert path.read_bytes() == before


def test_session_probe_is_read_only(tmp_path: Path) -> None:
    with SessionStore(tmp_path / "sessions.db") as store:
        assert store.check_readable()
        assert not store.list()
    assert not store.check_readable()


async def test_graceful_stop_leaves_pending_deliveries_for_next_scan(
    tmp_path: Path,
) -> None:
    route = "telegram:11"
    _, profile = daily(tmp_path, {"owner": {"identities": [route], "notify": route}})
    activity = HomeActivity()
    sent: list[str] = []

    async def send(destination: str, body: str, key: str) -> None:
        assert destination == route and activity.deliveries == 1
        sent.append(key)

    scheduler = Scheduler(profile, send, activity=activity)
    with database(context(profile)) as db:
        db.execute("INSERT INTO outbox VALUES('k',?,'text','notice',0,NULL)", (route,))
    with reserve_home(profile):
        assert owner_health(profile)["scheduler"] == "waiting"
        activity.paused_until = time.monotonic() + 60
        await scheduler.tick()
        assert not sent and owner_health(profile)["pending_notifications"] == 1
        activity.paused_until = 0
        await scheduler.tick()
        await scheduler.tick()
        assert sent == ["k"] and activity.deliveries == 0
        assert owner_health(profile)["pending_notifications"] == 0


def test_activity_releases_admission_on_interruption() -> None:
    activity = HomeActivity()
    with pytest.raises(RuntimeError), activity.admit() as admitted:
        assert admitted and activity.turns == 1
        raise RuntimeError("interrupted")
    assert activity.turns == 0
    activity.paused_until = time.monotonic() - 1
    with activity.admit() as admitted:
        assert admitted
