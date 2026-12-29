# Development

Use the [architecture map](architecture.md) to find the implementation
and the [runtime invariants](invariants.md) to check the behavior a
change must preserve. [AGENTS.md](../AGENTS.md) summarizes repository
instructions.

## Set up a checkout

LingCore targets Python 3.11 and later. The [CI matrix](../.github/workflows/ci.yml)
tests Python 3.11 through 3.14. Install [uv](https://docs.astral.sh/uv/)
and run the following from the repository root.

```sh
uv sync --locked
uv run lingcore profile list
uv run lingcore doctor -p profiles/coding
```

The profile check can report missing local credentials or sandbox support.
The unit tests use scripted clients and need no provider account. For
a live session see [getting started](getting-started.md).

## Run checks

Run the four checks in both LingCore and LingChat, using each project’s
environment. In LingCore, use pytest-xdist to run the suite in parallel.
Choose a smaller worker count such as `-n 3` on a resource-limited host.

```sh
uv run pytest -q -n auto
uv run ruff check
uv run ruff format --check
uv run mypy
```

For a focused run, pass a file or pytest node ID. The CLI and profile
tests include offline examples of running a turn and validating settings.

```sh
uv run pytest -q tests/test_config.py
uv run pytest -q tests/test_cli_steering.py tests/test_cli_rewind.py
uv run pytest -q tests/test_skill_tools.py::test_from_profile_authorizes_and_advertises_skill_tool
```

[LingChat](https://github.com/lllluolingyu/LingChat) is a separate
repository. The compatibility job checks it out under `LingCore/LingChat/`,
where its editable dependency on `..` resolves to this checkout.
From that directory, run the following with its own lock and environment.

```sh
uv sync
uv run pytest -q
uv run ruff check
uv run ruff format --check
uv run mypy
```

### Integration checks

- Browser checks use Playwright. Install its Chromium build with
  `uv run playwright install chromium`. See [frontend development](frontend.md).
- To exercise a real shell sandbox, choose the backend for your host
  from the [sandbox CI matrix](../.github/workflows/sandbox-e2e.yml).
  For example, this runs the Linux Bubblewrap tests.

  ```sh
  LINGCORE_SANDBOX_E2E=bubblewrap uv run pytest -q tests/test_shell_sandbox_e2e.py
  ```

- The trusted sandbox workflow runs Bubblewrap, Docker and rootless Podman
  on hosted Linux for relevant pushes to `main`. All eight self-hosted jobs
  also run when the repository sets `LINGCORE_SANDBOX_SELF_HOSTED=true`
  or configures `LINGCORE_WINDOWS_IMAGE`. Manual dispatch requests both
  matrices. The native jobs require the labeled runners in the workflow
  and a compatible Windows container image.
- The [Harbor bridge](../adapters/harbor-bridge/README.md) has its own
  Python 3.12+ environment, lock, tests and checks. Never install Harbor
  into LingCore’s environment or pass model credentials to the bridge.
  [Evaluation checks](evaluation.md#automated-checks) include the
  additional Docker integration and separate, optional live recall trials.

## Source and test conventions

Use `from __future__ import annotations`, full type hints and Pydantic v2.
Keep I/O-facing APIs async. Run blocking operations off the event loop.
Pin dependency versions exactly in [pyproject.toml](../pyproject.toml)
and update the matching lock when changing them.

Keep repository-owned source and test files under 700 physical lines.
Aim for 300–500 lines per file. Documentation and lockfiles are exempt.
Split by responsibility and preserve public imports. The agent, session
store, CLI and knowledge tool already use private implementation packages.
Keep configuration and argument construction separate from process
supervision. Keep plugin data models and codecs separate from tool entry
points.

Group tests by feature in [tests/](../tests/). Use
[FakeLLMClient](../tests/fakes.py) with `ScriptedTurn` or `StreamFailure`
for repeatable model behavior. Put shared builders and fixtures in
[tests/support/](../tests/support/) and explicitly import fixtures into
feature tests for pytest discovery. Async mode is automatic. Include
regression coverage for permission, failure, cancellation and replay
paths affected by your change.

## Profiles and packaging

A profile in [profiles/](../profiles/) can define a new kind of assistant
without a runtime branch. Keep credentials out of template files and provide
a secret-free `.env.example` when environment names are required.
Prefer [model references](model-selection.md) for shared provider settings.
Use a bare variable name in the example to preserve exports when copied.
Check profile and plugin metadata without launching the model. Run
`doctor` for each startup alias, since it checks only the selected option.

```sh
uv run lingcore doctor -p profiles/teaching
LINGCORE_TEACHING_BACKEND=deepseek uv run lingcore doctor -p profiles/teaching
uv run lingcore plugin list -p profiles/teaching
uv run lingcore plugin info canvas -p profiles/teaching
```

When adding template assets, update both `PROFILE_TEMPLATE_FILES` in
[profiles.py](../lingcore/profiles.py) and the wheel’s `force-include`
manifest in [pyproject.toml](../pyproject.toml). Keep the manifests
explicit so credentials, databases, workspaces and other runtime files
stay out of the wheel. Build from a clean checkout with `uv build`. Check
the source archive for unintended files and test the
[installed profile flow](getting-started.md#from-an-installed-wheel).
The root README supplies the package’s long description.

[Documentation index](README.md)
