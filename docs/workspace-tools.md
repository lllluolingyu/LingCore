# Workspace tools

Set the working directory with `lingcore -w /path/to/project`. Without a
workspace setting, tools use `<profile>/workspace/`. Each tool must appear
in the [profile’s permissions](skills.md#tool-permissions). A shell has its
own [execution boundary](sandboxing.md).

## Read and search files

| Tool | Use |
| --- | --- |
| `list_dir` | List a directory in stable order. The default limit is 200 entries. |
| `read_file` | Read numbered lines starting at `offset` (one-based) for up to `limit` lines. Recognized images and PDFs are returned as attachments. |
| `search` | Find text with `mode: content` or filenames with `mode: files`. Restrict the walk using `path` and `glob`. |
| `pdf2md` | Extract text from a PDF with the [PDF extra](getting-started.md#optional-dependencies). |
| `history_read` | Page through the [current conversation](sessions.md), including tool results. |

For example, to find references to `SessionContext` in Python files, use
these `search` arguments.

```json
{"path": "lingcore", "glob": "*.py", "query": "SessionContext", "context": 2}
```

A glob without `/` matches basenames at any depth. A path glob is relative
to the search root. A leading `**/` also matches files at that root.
Matching is literal by default. Use `ignore_case` or `regex` to change it.
Regular expressions use Python syntax with the `regex` package’s VERSION0
matching. Unicode case folding can differ from the standard library.

Search runs in a worker thread, visits entries in sorted order, skips
symlinks and prunes configured directories. It always skips `.lingcore`.
Each result reports coverage. A timeout during a match still returns
earlier results. Check coverage before concluding that a string is absent.
The [coding profile](../profiles/coding/config.yaml) lists the available
`tool_options.search` budgets for files, bytes, depth, time and hits.

Broad search and knowledge indexing skip private configuration such as
`.env`, credential files, private key formats, databases and app state.
Public templates such as `.env.example` remain searchable. Use `read_file`
or an exact `.env` basename glob for key names with masked values.
Recognized credentials are masked before previews and output staging.
These filters reduce accidental disclosure. They cannot identify every
secret. Shell commands, external CLIs and explicitly attached files have
their own access paths.

For repeated queries over a selected corpus, see [knowledge retrieval](knowledge.md).
For public search results, see [web search](daily-plugins.md#bundled-search-plugin).

## Inspect Git

The `git` tool supports `status`, `diff`, `log`, `show` and `branches`
without shell approval. It accepts structured arguments such as `paths`,
`revision` and `staged` for a diff. Paths are literal. It disables pathspec
magic, external diff and text conversion, hooks, filesystem monitors,
credential helpers, lazy fetching and optional index locks.

The checkout must be rooted at the workspace. Parent checkouts, linked or
separate worktrees and alternate object stores are refused. For changes
to repository state or network operations, use `run_shell` under the
[active command policy](coding-cli.md#choose-permissions).

## Change files and track work

- `write_file` and `edit_file` write or replace text in a workspace file.
- `patch_file` applies a unified diff to a single file.
- `apply_patch` accepts a `*** Begin Patch` block with `Add File`,
  `Update File`, optional `Move to` and `Delete File` sections. LingCore
  checks paths and hunks before installing edits.
- `todo_write` replaces the current checklist. The list follows the
  session through Stop, Edit and compaction. Frontends receive `TodoUpdated`.
  For lasting commitments, see [Daily tasks](daily-home.md#tasks-and-history).

After a changed turn the CLI shows a [local diff summary](coding-cli.md#review-and-rewind-changes).
Only tracked edits are eligible for file restoration. An arbitrary shell
command can have effects outside those records.

## Attachments

Type `@path` in the CLI or attach a file through a supporting frontend.
LingCore tries to copy each user attachment into `<workspace>/attachments/`
under a collision-safe name and tells the model the resulting path. A
failed copy produces a diagnostic. The general limits are eight attachments
and 20 MiB combined, with a 5 MiB limit per image and 10 MiB per other
file. Channels can impose tighter limits.

| Kind | Handling |
| --- | --- |
| `image` | PNG, JPEG, GIF or WebP with a matching file signature. An optional vision model can describe it. |
| `file` | PDF with a matching signature. PyMuPDF can extract Markdown. |
| `text` | UTF-8 without NUL bytes. Inline up to 32,768 characters. |
| `binary` | Other bytes. The model receives a workspace pointer when the copy succeeds. |

`modalities` defaults to `[image, file]` in each
[model definition](model-selection.md). List only the native kinds
your model accepts. For a text-only model, use an empty list. Add the
following fallback alongside the profile's top-level `llm` block to use
the bundled ChatGPT model for images.

```yaml
media_fallback:
  pdf: markdown
  image: {ref: builtin/chatgpt}
```

The extra vision request sends the image to that provider and contributes
to usage. Set `pdf: none` to disable extraction. Unavailable conversions
produce a short note. Original payloads stay in [session history](sessions.md)
so a later model can receive them natively.

## Large results

Large `search`, `run_shell` and `fetch_url` results can return a short
preview and a path under `<workspace>/.lingcore/tool-output/`. File names
include a content hash. Use `read_file` to page through the rest of the
captured output. Configure `offload_over_chars` per tool. A value of zero
disables staging. Disabled or failed staging falls back to truncation.
Shell capture limits still apply before staging.

## Web access

`fetch_url` accepts HTTP and HTTPS URLs without embedded credentials. It
checks every resolved address and each redirect, including numeric variants
of IP addresses. Loopback, link-local, private and reserved addresses
normally require approval. An approval covers one host and address within
that fetch. Missing or declined approval blocks the request.

The tool connects to a vetted IP while retaining the hostname for the Host
header, TLS and certificate verification. DNS resolution and body size are
bounded. The [browser](frontend.md#browser-network-policy) and
[search plugin](daily-plugins.md#bundled-search-plugin) use the same policy
under `tool_options.fetch_url`.

```yaml
tool_options:
  fetch_url:
    allow_private_hosts: false
    confirm_private_hosts: true
    allowed_networks: []
```

- Set `confirm_urls: true` to ask before resolving each URL, including
  redirects. Private destinations still follow the separate network policy.
- Set `confirm_private_hosts: false` to refuse non-public destinations
  without asking.
- `allowed_networks` exempts specific CIDRs from private-address prompts
  while retaining pinning. The coding, frontend and Daily profiles exempt
  `198.18.0.0/15` and `2001:2::/48` for TUN proxies that return synthetic
  IPs. The proxy chooses the final destination, which can hide private
  addresses. Set the list to `[]` to remove those exemptions.
- `allow_private_hosts: true` skips the private-address check and IP
  pinning in `fetch_url`. Use this only for trusted environments.

These options require YAML booleans and a list of networks. Quoted
strings such as `"false"` fail validation. Shell networking is configured
[separately](sandboxing.md#bubblewrap-linux).

[Documentation index](README.md)
