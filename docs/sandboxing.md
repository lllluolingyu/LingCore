# Sandboxed shell runner

`run_shell` has three runners. A profile chooses exactly one:

- no `sandbox` block: the legacy host shell, retained for compatibility;
- `backend: bubblewrap`: a Linux user-namespace sandbox;
- `backend: oci`: a fresh Docker or Podman container per command.

The selection is fail-closed. Once a sandbox is configured, a missing binary,
unsupported host, unavailable namespace/runtime, missing mount or environment
variable, image failure, or container setup failure returns a tool error. It
never retries the command on the host. Every result includes `runner: ...`.

Confirmation remains independent. Sandboxing limits what approved code can do;
confirmation controls whether that code may run at all.

The interactive CLI's [Full_access mode](coding-cli.md#choose-permissions)
explicitly selects the host runner for foreground `run_shell` calls and
skips routine command approval. Ask, Edit and Auto keep the configured
runner. Switching back restores the original policy.

## Command approval and timeouts

The coding and frontend profiles set `require_confirmation: true` with
an empty `allow_patterns` list. In Edit mode this asks before each command
unless you allow a reusable prefix for the session. Ask requires a fresh
decision every time. [Auto review](coding-cli.md#auto-review-costs-and-caching)
handles commands that would otherwise prompt.

A one-token pattern such as `ls` matches only that bare command. A
multi-token pattern such as `uv run pytest` also accepts **any trailing
arguments**. Review the implications before approving a prefix. Shell
operators, redirects, substitutions, grouping and newlines make a command
ineligible for an allowlist match. Process tools maintain their own list.

A command can request a timeout up to `max_timeout`, which defaults to
`timeout` if omitted. On timeout or Stop the runner kills and reaps the
process group or removes the container. Output continues draining after
`max_capture_bytes` to prevent blocked pipes. The retained output can be
[staged in the workspace](workspace-tools.md#large-results).

## Bubblewrap (Linux)

The bundled `coding` profile uses this configuration (`frontend` differs only
in a 180-second default timeout and a 1 GiB `tmpfs_mb`).

```yaml
tool_options:
  run_shell:
    timeout: 120
    max_timeout: 1800
    require_confirmation: true
    allow_patterns: []
    sandbox:
      backend: bubblewrap
      executable: /usr/bin/bwrap
      network: false
      tmpfs_mb: 512
      path: /usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
      pass_env: []
      read_only_mounts: []
```

The runner starts from an empty mount namespace. It exposes `/usr` read-only
and mirrors the host's actual `/bin`, `/sbin`, `/lib`, and `/lib64` directory or
symlink layout instead of assuming a particular usrmerge scheme. It also
provides a minimal set of account/name-resolution files, private `/proc` and
`/dev`, a bounded `/tmp`, and the workspace at `/workspace` read-write. It
creates user, PID, IPC, UTS, and cgroup namespaces, drops all capabilities,
disables nested user namespaces, and removes networking when `network: false`.
The sandbox inherits neither the host home directory nor the host environment.
Every runner, the host runner included, gives the command `/dev/null` as stdin,
so a command can never read from (or switch into raw mode) the terminal of the
frontend that launched it.

Bubblewrap does not create or manage a resource-control cgroup. `tmpfs_mb`
bounds `/tmp` only; CPU time, memory, process count, and writable workspace
growth remain subject to whatever limits the host, service manager, or invoking
user already has. Operators who need enforced per-command CPU, memory, and PID
budgets should use the OCI backend.

With `network: true`, Bubblewrap skips network-namespace isolation and gives the
command the host network namespace, including host loopback and private
services. It does not apply the public-address checks used by `fetch_url` or an
egress allowlist. OCI networking is likewise all-or-nothing at this layer:
`false` selects no network and `true` leaves the runtime's normal networking in
place. The bundled `process` plugin’s [port bridge](frontend.md#port-bridge)
lets the agent’s browser reach one declared server port while keeping
`network: false`.

Tools installed outside `/usr` must be explicitly mounted. The mount target is
visible read-only:

```yaml
read_only_mounts:
  - source: /opt/toolchains/rust
    target: /opt/toolchains/rust
```

Bubblewrap is Linux-only. On macOS or Windows, select an OCI backend instead.

## Docker or Podman

An OCI profile must explicitly select its runtime, executable, image, pull
policy, container OS, non-root identity, and resource budget:

```yaml
tool_options:
  run_shell:
    timeout: 60
    require_confirmation: true
    allow_patterns: []
    sandbox:
      backend: oci
      runtime: docker                 # docker or podman
      executable: /usr/bin/docker
      image: python:3.13-slim
      pull: missing                   # missing, always, or never
      pull_timeout: 300
      container_os: linux
      command_prefix: [/bin/sh, -c]
      workspace_target: /workspace
      user: "1000:1000"
      network: false
      pass_env: []
      read_only_mounts: []
      resources:
        cpus: 2
        memory_mb: 2048
        pids: 256
        ephemeral_storage_mb: 512
```

The runner checks the image OS and rejects images that declare Dockerfile
`VOLUME` paths, pulling according to policy, then performs
`create -> attached start -> exit-code inspect -> forced remove with volumes`.
Containers receive a unique name and LingCore label. A separate watchdog starts
before `create`, removes partially created or running containers after
cancellation or process death, and also cleans up staged environment data.

Linux containers have a read-only root filesystem, a size-limited `/tmp`, the
workspace as their only writable host bind, no added capabilities,
`no-new-privileges`, the runtime's default seccomp policy, an explicit non-root
user, and CPU/memory/PID/tmpfs limits. Numeric spellings of UID zero and the
name `root` are rejected; when a group is supplied, root and numeric GID zero
are rejected too. `network: false` selects the runtime's `none` network.

Docker and Podman run Linux containers on Linux. Docker Desktop or a Podman
machine supplies the trusted Linux VM on macOS and Windows.

### Native Windows containers

Native Windows images use a distinct contract:

```yaml
sandbox:
  backend: oci
  runtime: docker
  executable: C:\Program Files\Docker\Docker\resources\bin\docker.exe
  image: mcr.microsoft.com/windows/nanoserver:ltsc2025
  pull: missing
  container_os: windows
  command_prefix: [cmd.exe, /S, /C]
  workspace_target: C:\workspace
  user: ContainerUser
  network: false
  pass_env: []
  read_only_mounts: []
  resources:
    cpus: 2
    memory_mb: 2048
    ephemeral_storage_mb: 512
```

Only Docker is accepted for this mode. LingCore forces Hyper-V isolation and a
non-administrator `ContainerUser`, plus CPU, memory, and writable-layer storage
limits. A numeric PID limit is intentionally rejected: Hyper-V gives the
container its own kernel, so guest PIDs do not consume the host PID namespace.
The Windows image must be compatible with the host and Docker engine mode.

## Environment and mounts

Sandboxes do not inherit arbitrary credentials. Each name in `pass_env` is
resolved from the selected profile's `.env` first and the process environment
second. A missing name stops the command before backend launch. Values are not
stored in profile YAML:

```yaml
pass_env: [CARGO_REGISTRIES_PRIVATE_TOKEN]
```

Passed values are injected only into the guest command; they are never added to
the environment used to start Bubblewrap or invoke the OCI runtime. Bubblewrap
carries values under randomized inert names and restores the requested names
inside the sandbox. OCI uses a mode-`0600` temporary env file, starts its cleanup
watchdog before container creation, and deletes the file immediately after the
create attempt. OCI env-file values may not contain NUL, carriage-return, or
newline characters.

Read-only mount sources and backend executables must be absolute host paths.
Mount targets must be absolute paths for the guest OS. The workspace bind is
always read-write because builds need to produce artifacts; additional
read-write host mounts are not supported.

## Diagnostics

Run this before enabling a profile in a frontend:

```bash
lingcore doctor --profile profiles/coding
```

Doctor validates the typed configuration, executable and mount paths, required
environment names, and local backend capabilities. Bubblewrap gets a bounded
namespace capability probe, not a rehearsal of every mount used by a real
launch. OCI diagnostics contact the local engine and inspect image presence, OS
metadata, and declared volumes but never pull an image. Doctor refuses to
execute a backend binary resolved inside the writable workspace. A missing
image is an error only under `pull: never`; otherwise doctor reports that
execution will pull it.

## Threat model and limits

The target is untrusted build scripts and dependencies. LingCore trusts the
host kernel, Bubblewrap or the selected container runtime, and (for OCI) the
configured image and VM boundary. This is process/container isolation, not a
VM-grade defense against kernel or runtime exploits.

The workspace is intentionally writable and is not quota-limited; keep it under
version control and do not place secrets there. Temporary storage is bounded,
but workspace output can consume host disk. OCI commands have mandatory CPU,
memory, temporary-storage, and (on Linux) PID budgets. Bubblewrap bounds `/tmp`
but does not independently cap CPU, memory, or PIDs, so hostile workloads can
consume the invoking host allocation unless limits are supplied outside
LingCore. The runner does not currently offer fine-grained egress allowlists,
GPU/device passthrough, an interactive TTY, or per-mount writable quotas. Add
explicit read-only mounts and passed environment variables sparingly: each
expands what untrusted code can observe.

[Documentation index](README.md)
