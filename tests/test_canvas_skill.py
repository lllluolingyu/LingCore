"""Tests for the Canvas skill's shipped tools (``lingcore/bundled_plugins/canvas``).

The Canvas module is loaded the same way the framework loads it (importlib via
``load_skill_tools``), then exercised against a mocked Canvas API using
``httpx.MockTransport``.  ``canvas_tools`` does attribute access
``httpx.AsyncClient``, so patching that attribute injects the mock transport.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

import lingcore.tools.builtin  # noqa: F401
from lingcore.errors import ToolError
from lingcore.paths import ConfinedDirectory
from lingcore.tools import ToolContext

_CANVAS_PATH = (
    Path(__file__).parent.parent
    / "lingcore"
    / "bundled_plugins"
    / "canvas"
    / "canvas_tools.py"
)


def _load_canvas():
    """Load the canvas skill the way the framework does — via ``load_skill_tools``
    — so its tools register exactly once under the canonical synthetic module
    name. A later ``from_profile`` that loads the teaching profile then
    re-imports the same path idempotently instead of colliding on the canvas
    tool names in the process-global REGISTRY (test isolation)."""
    from lingcore.plugins.discovery import discover_plugins
    from lingcore.skills import _load_tool_module

    plugin = discover_plugins(None)["canvas"]
    _load_tool_module(
        "canvas",
        plugin.root / plugin.manifest.module,
        plugin.manifest.provides,
        prefix="canvas",
    )
    name = next(n for n in sys.modules if n.startswith("lingcore_skill_tools.canvas."))
    return sys.modules[name]


canvas = _load_canvas()


def _ctx(tmp_path, **canvas_opts):
    opts = {"base_url": "https://canvas.test", "token_env": "CANVAS_TEST_TOKEN"}
    opts.update(canvas_opts)
    return ToolContext(workspace=tmp_path, options={"canvas": opts})


def _patch_canvas(handler):
    """Patch httpx.AsyncClient so the Canvas client speaks to a MockTransport."""
    real = httpx.AsyncClient

    def factory(*a, **kw):
        kw["transport"] = httpx.MockTransport(handler)
        return real(*a, **kw)

    return patch("httpx.AsyncClient", side_effect=factory)


@pytest.fixture(autouse=True)
def _token(monkeypatch):
    monkeypatch.setenv("CANVAS_TEST_TOKEN", "secret-token")


# --------------------------------------------------------------------------- #
# Config / credential handling                                                #
# --------------------------------------------------------------------------- #


async def test_missing_token_is_toolerror(tmp_path, monkeypatch):
    monkeypatch.delenv("CANVAS_TEST_TOKEN", raising=False)
    with pytest.raises(ToolError, match=r"token.*\.env"):
        await canvas.canvas_courses(canvas.CoursesArgs(), _ctx(tmp_path))


async def test_profile_environment_overrides_exported_token(tmp_path):
    seen = {}

    def handler(request):
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json=[])

    ctx = _ctx(tmp_path)
    ctx.environment = {"CANVAS_TEST_TOKEN": "profile-secret"}
    with _patch_canvas(handler):
        await canvas.canvas_courses(canvas.CoursesArgs(), ctx)

    assert seen["auth"] == "Bearer profile-secret"
    assert os.environ["CANVAS_TEST_TOKEN"] == "secret-token"


async def test_missing_base_url_is_toolerror(tmp_path):
    ctx = ToolContext(
        workspace=tmp_path, options={"canvas": {"token_env": "CANVAS_TEST_TOKEN"}}
    )
    with pytest.raises(ToolError, match="base_url|not configured"):
        await canvas.canvas_courses(canvas.CoursesArgs(), ctx)


async def test_network_error_is_toolerror(tmp_path):
    def handler(request):
        raise httpx.ConnectError("down private-transport-detail", request=request)

    with _patch_canvas(handler):
        with pytest.raises(ToolError, match="request failed|failed") as failure:
            await canvas.canvas_courses(canvas.CoursesArgs(), _ctx(tmp_path))
        assert "private-transport-detail" not in str(failure.value)


async def test_bearer_token_is_sent(tmp_path):
    seen = {}

    def handler(request):
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json=[])

    with _patch_canvas(handler):
        await canvas.canvas_courses(canvas.CoursesArgs(), _ctx(tmp_path))
    assert seen["auth"] == "Bearer secret-token"


async def test_download_omits_token_off_origin(tmp_path):
    # Canvas file URLs often point at signed S3/CDN hosts; the bearer token must
    # NOT be forwarded off the configured Canvas origin.
    body = b"%PDF-1.4 x"
    seen = {}

    def handler(request):
        p = request.url.path
        if p.endswith("/courses"):
            return httpx.Response(200, json=[{"id": 1, "name": "Bio"}])
        if p.endswith("/folders"):
            return httpx.Response(200, json=[])
        if p.endswith("/files"):
            return httpx.Response(
                200,
                json=[
                    {
                        "id": 7,
                        "display_name": "lecture.pdf",
                        "folder_id": None,
                        "size": len(body),
                        "url": "https://files.test/lecture.pdf",
                    },
                ],
            )
        if request.url.host == "files.test":
            seen["file_auth"] = request.headers.get("authorization")
            return httpx.Response(200, content=body)
        return httpx.Response(404)

    with _patch_canvas(handler):
        await canvas.canvas_sync(canvas.SyncArgs(), _ctx(tmp_path, download_dir="c"))
    assert seen["file_auth"] is None


async def test_download_sends_token_on_origin(tmp_path):
    # A same-origin download URL does receive the token.
    body = b"%PDF-1.4 y"
    seen = {}

    def handler(request):
        p = request.url.path
        if p.endswith("/courses"):
            return httpx.Response(200, json=[{"id": 1, "name": "Bio"}])
        if p.endswith("/folders"):
            return httpx.Response(200, json=[])
        if p.endswith("/files"):
            return httpx.Response(
                200,
                json=[
                    {
                        "id": 7,
                        "display_name": "lecture.pdf",
                        "folder_id": None,
                        "size": len(body),
                        "url": "https://canvas.test:443/files/7/download",
                    },
                ],
            )
        if "/files/7/download" in p:
            seen["file_auth"] = request.headers.get("authorization")
            return httpx.Response(200, content=body)
        return httpx.Response(404)

    with _patch_canvas(handler):
        await canvas.canvas_sync(canvas.SyncArgs(), _ctx(tmp_path, download_dir="c"))
    assert seen["file_auth"] == "Bearer secret-token"


async def test_pagination_off_origin_link_refused(tmp_path):
    # A next-link pointing off the Canvas origin is refused (credential leak).
    def handler(request):
        return httpx.Response(
            200,
            json=[{"id": 1, "name": "Bio"}],
            headers={"Link": '<https://evil.test/api/v1/courses?page=2>; rel="next"'},
        )

    with _patch_canvas(handler):
        with pytest.raises(ToolError, match="off-origin"):
            await canvas.canvas_courses(canvas.CoursesArgs(), _ctx(tmp_path))


# --------------------------------------------------------------------------- #
# Pagination + course filter                                                  #
# --------------------------------------------------------------------------- #


async def test_courses_pagination_follows_next(tmp_path):
    def handler(request):
        if request.url.params.get("page") == "2":
            return httpx.Response(
                200, json=[{"id": 2, "name": "Chem", "course_code": "CHEM"}]
            )
        return httpx.Response(
            200,
            json=[{"id": 1, "name": "Bio", "course_code": "BIO"}],
            headers={
                "Link": '<https://canvas.test:443/api/v1/courses?page=2>; rel="next"'
            },
        )

    with _patch_canvas(handler):
        out = await canvas.canvas_courses(canvas.CoursesArgs(), _ctx(tmp_path))
    assert "Bio" in out and "Chem" in out  # both pages collected


async def test_course_ids_filter(tmp_path):
    def handler(request):
        return httpx.Response(
            200,
            json=[{"id": 1, "name": "Bio"}, {"id": 2, "name": "Chem"}],
        )

    with _patch_canvas(handler):
        out = await canvas.canvas_courses(
            canvas.CoursesArgs(), _ctx(tmp_path, course_ids=[2])
        )
    assert "Chem" in out and "Bio" not in out


# --------------------------------------------------------------------------- #
# Assignments                                                                 #
# --------------------------------------------------------------------------- #


async def test_assignments_drops_unpublished_and_sorts(tmp_path):
    def handler(request):
        if request.url.path.endswith("/courses"):
            return httpx.Response(200, json=[{"id": 1, "name": "Bio"}])
        if request.url.path.endswith("/assignments"):
            return httpx.Response(
                200,
                json=[
                    {
                        "id": 9,
                        "name": "Hidden",
                        "published": False,
                        "due_at": "2026-01-01",
                    },
                    {
                        "id": 10,
                        "name": "Later",
                        "published": True,
                        "due_at": "2026-12-01",
                        "points_possible": 5,
                    },
                    {
                        "id": 11,
                        "name": "Sooner",
                        "published": True,
                        "due_at": "2026-06-01",
                    },
                ],
            )
        return httpx.Response(404)

    with _patch_canvas(handler):
        out = await canvas.canvas_assignments(canvas.AssignmentsArgs(), _ctx(tmp_path))
    assert "Hidden" not in out
    assert "5 pts" in out
    # Sorted by due date: Sooner (2026-06) before Later (2026-12).
    assert out.index("Sooner") < out.index("Later")


# --------------------------------------------------------------------------- #
# Sync: download, skip-if-unchanged, confinement                              #
# --------------------------------------------------------------------------- #


def test_confined_rejects_escape(tmp_path):
    with pytest.raises(ToolError, match="escapes workspace"):
        canvas._confined(tmp_path, "../escape.pdf")
    inside = canvas._confined(tmp_path, "canvas/x.pdf")
    assert str(inside).startswith(str(tmp_path.resolve()))


async def test_sync_downloads_then_skips(tmp_path):
    body = b"%PDF-1.4 fake"

    def handler(request):
        p = request.url.path
        if p.endswith("/courses"):
            return httpx.Response(200, json=[{"id": 1, "name": "Bio"}])
        if p.endswith("/folders"):
            return httpx.Response(200, json=[])
        if p.endswith("/files"):
            return httpx.Response(
                200,
                json=[
                    {
                        "id": 7,
                        "display_name": "lecture.pdf",
                        "folder_id": None,
                        "size": len(body),
                        "url": "https://files.test/lecture.pdf",
                    },
                    {
                        "id": 8,
                        "display_name": "skip.txt",
                        "folder_id": None,
                        "size": 3,
                        "url": "https://files.test/skip.txt",
                    },
                ],
            )
        if "lecture.pdf" in p:
            return httpx.Response(200, content=body)
        return httpx.Response(404)

    ctx = _ctx(tmp_path, download_dir="canvas")
    with _patch_canvas(handler):
        first = await canvas.canvas_sync(canvas.SyncArgs(), ctx)
    dest = tmp_path / "canvas" / "Bio" / "lecture.pdf"
    assert dest.is_file() and dest.read_bytes() == body
    assert "1 downloaded" in first
    # .txt filtered out (not in default file_ext).
    assert not (tmp_path / "canvas" / "Bio" / "skip.txt").exists()

    # Re-sync: size matches → skipped, not re-downloaded.
    with _patch_canvas(handler):
        second = await canvas.canvas_sync(canvas.SyncArgs(), ctx)
    assert "0 downloaded" in second and "1 skipped" in second


async def test_sync_part_symlink_does_not_redirect_download(tmp_path):
    # The ``<dest>.part`` temp name is predictable. A pre-planted symlink there
    # must not receive the download (it once redirected the body outside the
    # workspace, then got installed as the completed destination). The write
    # path clears the link and creates its own regular file exclusively.
    body = b"%PDF-1.4 fake"

    def handler(request):
        p = request.url.path
        if p.endswith("/courses"):
            return httpx.Response(200, json=[{"id": 1, "name": "Bio"}])
        if p.endswith("/folders"):
            return httpx.Response(200, json=[])
        if p.endswith("/files"):
            return httpx.Response(
                200,
                json=[
                    {
                        "id": 7,
                        "display_name": "lecture.pdf",
                        "folder_id": None,
                        "size": len(body),
                        "url": "https://files.test/lecture.pdf",
                    },
                ],
            )
        if "lecture.pdf" in p:
            return httpx.Response(200, content=body)
        return httpx.Response(404)

    workspace = tmp_path / "ws"
    escape_target = tmp_path / "outside-part"  # outside the workspace
    course_dir = workspace / "canvas" / "Bio"
    course_dir.mkdir(parents=True)
    (course_dir / "lecture.pdf.part").symlink_to(escape_target)

    ctx = _ctx(workspace, download_dir="canvas")
    with _patch_canvas(handler):
        out = await canvas.canvas_sync(canvas.SyncArgs(), ctx)

    assert "1 downloaded" in out
    assert not escape_target.exists()  # nothing written through the link
    dest = course_dir / "lecture.pdf"
    assert dest.is_file() and not dest.is_symlink()
    assert dest.read_bytes() == body


async def test_sync_parent_swap_cannot_redirect_download(tmp_path, monkeypatch):
    """A parent replaced after validation cannot redirect the .part create."""
    body = b"%PDF-1.4 fake"

    def handler(request):
        p = request.url.path
        if p.endswith("/courses"):
            return httpx.Response(200, json=[{"id": 1, "name": "Bio"}])
        if p.endswith("/folders"):
            return httpx.Response(200, json=[])
        if p.endswith("/files"):
            return httpx.Response(
                200,
                json=[
                    {
                        "id": 7,
                        "display_name": "lecture.pdf",
                        "folder_id": None,
                        "size": len(body),
                        "url": "https://files.test/lecture.pdf",
                    },
                ],
            )
        if "lecture.pdf" in p:
            return httpx.Response(200, content=body)
        return httpx.Response(404)

    workspace = tmp_path / "ws"
    canvas_dir = workspace / "canvas"
    course_dir = canvas_dir / "Bio"
    course_dir.mkdir(parents=True)
    # Move the already-open tree outside the workspace, then put a symlink at an
    # *intermediate* component. A pathname-based anchor check would follow it and
    # see the same Bio inode; descriptor re-walk with O_NOFOLLOW must refuse it.
    outside = tmp_path / "outside"
    real_open = ConfinedDirectory.open_exclusive
    swapped = False

    def swap_then_open(self, name, mode=0o644):
        nonlocal swapped
        if name == "lecture.pdf.part" and not swapped:
            canvas_dir.rename(outside)
            canvas_dir.symlink_to(outside, target_is_directory=True)
            swapped = True
        return real_open(self, name, mode)

    monkeypatch.setattr(ConfinedDirectory, "open_exclusive", swap_then_open)

    with _patch_canvas(handler):
        out = await canvas.canvas_sync(
            canvas.SyncArgs(), _ctx(workspace, download_dir="canvas")
        )

    assert "0 downloaded" in out and "1 errors" in out
    assert not (outside / "Bio" / "lecture.pdf").exists()
    assert not (outside / "Bio" / "lecture.pdf.part").exists()


async def test_sync_reports_download_error(tmp_path):
    def handler(request):
        p = request.url.path
        if p.endswith("/courses"):
            return httpx.Response(200, json=[{"id": 1, "name": "Bio"}])
        if p.endswith("/folders"):
            return httpx.Response(200, json=[])
        if p.endswith("/files"):
            return httpx.Response(
                200,
                json=[
                    {
                        "id": 7,
                        "display_name": "broken.pdf",
                        "folder_id": None,
                        "size": 10,
                        "url": "https://files.test/broken.pdf",
                    },
                ],
            )
        return httpx.Response(500)  # the download fails

    with _patch_canvas(handler):
        out = await canvas.canvas_sync(canvas.SyncArgs(), _ctx(tmp_path))
    assert "1 errors" in out and "broken.pdf" in out
    # A failed download leaves no partial file behind.
    assert not (tmp_path / "canvas" / "Bio" / "broken.pdf").exists()


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #


def test_next_link_parsing():
    hdr = '<https://c/api/v1/x?page=2>; rel="next", <https://c/api/v1/x?page=9>; rel="last"'
    assert canvas._next_link(hdr) == "https://c/api/v1/x?page=2"
    assert canvas._next_link('<https://c/x>; rel="last"') is None


@pytest.mark.parametrize(
    ("url", "base_url", "expected"),
    [
        ("https://canvas.test:443/x", "https://canvas.test", True),
        ("https://canvas.test/x", "https://canvas.test:443", True),
        ("http://canvas.test:80/x", "http://canvas.test", True),
        ("https://canvas.test:444/x", "https://canvas.test", False),
    ],
)
def test_same_origin_normalizes_default_ports(url, base_url, expected):
    assert canvas._same_origin(url, base_url) is expected


def test_folder_path_reconstruction():
    folders = {
        1: {"id": 1, "name": "course files", "parent_folder_id": None},
        2: {"id": 2, "name": "Week 1", "parent_folder_id": 1},
        3: {"id": 3, "name": "Slides", "parent_folder_id": 2},
    }
    assert str(canvas._folder_path(folders[3], folders)) == "Week 1/Slides"
    assert str(canvas._folder_path(folders[1], folders)) == "."


# --------------------------------------------------------------------------- #
# End-to-end: the real teaching profile builds in this (already-polluted) proc #
# --------------------------------------------------------------------------- #


async def test_teaching_profile_loads_without_collision(tmp_path: Path) -> None:
    # This module already registered the canvas tools at import time (the
    # ``canvas = _load_canvas()`` above). Building the *real* teaching profile
    # must still succeed: the framework re-imports the same canvas module path
    # idempotently rather than colliding on its tool names in the global
    # REGISTRY. Doubles as the end-to-end check that the teaching profile
    # authorizes the canvas tools (their code is loaded before subset()).
    from lingcore.agent import Agent
    from lingcore.config import AgentProfile
    from lingcore.profiles import initialize_profile
    from tests.fakes import FakeLLMClient, ScriptedTurn

    root = initialize_profile("teaching", destination=tmp_path / "teaching")
    prof = AgentProfile.load(root)
    async with Agent.from_profile(
        prof, llm=FakeLLMClient([ScriptedTurn(text="hi")])
    ) as agent:
        assert {
            "canvas_courses",
            "canvas_assignments",
            "canvas_announcements",
            "canvas_sync",
        } <= set(agent.tools.names())
