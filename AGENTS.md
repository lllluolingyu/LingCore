# Working on LingCore

LingCore is a config-driven async agent framework. Add agent types through
profiles in `profiles/`. Keep the runtime independent of any one profile,
model provider or frontend.

## Before changing code

- Use the [architecture map](docs/architecture.md) to locate the relevant
  modules. Preserve the applicable [runtime invariants](docs/invariants.md).
  Their numbers match references in source comments and tests.
- Keep SDK details in provider adapters. The loop calls an async streaming
  client. Frontends consume `AgentEvent` and close agents with `aclose()`.
- Pass per-session state through `ToolContext`. Read settings with `ctx.getenv`.
  Keep secrets out of YAML, logs, errors and examples. Document required
  names in the profile’s `.env.example`.
- Enforce the profile’s tool ceiling in both schemas and dispatch. Preserve
  batch authorization, explicit consent, path confinement and sandbox
  isolation. Never fall back to a host shell on sandbox failure.
- Keep complete tool-call/result groups together. Preserve prompt-cache
  stability, usage accounting, Stop and steering behavior, session leases
  and replay. Test the affected paths.

## Conventions

- Use Python 3.11+, `from __future__ import annotations`, full type hints,
  Pydantic v2 and async I/O. Keep dependency pins exact.
- Keep source and test files under 700 physical lines. Aim for 300–500.
  Split by responsibility and preserve public entry points.
- Put feature tests in `tests/` and reusable fixtures in `tests/support/`.
  Use `FakeLLMClient` from [tests/fakes.py](tests/fakes.py) for offline
  loop tests. Pytest discovers async tests automatically.
- Keep the [Harbor bridge](adapters/harbor-bridge/README.md) in its own
  environment. Never give the bridge model credentials.

## Verification

Run these checks in **both LingCore and LingChat**, each from its own
project directory. See [development setup](docs/development.md) for
dependencies and optional integration tests.

```sh
uv run pytest -q
uv run ruff check
uv run ruff format --check
uv run mypy
```

LingCore supports `uv run pytest -q -n auto` for parallel runs. Check
each changed profile with `doctor`, e.g. `uv run lingcore doctor -p profiles/coding`.

## GitHub releases

Mark every release before `v1.0.0` as a pre-release, including when publishing
a draft. Pass `--prerelease` to `gh release create` or `gh release edit`.
Verify that `gh release view <tag> --json isPrerelease --jq .isPrerelease`
returns `true`.
