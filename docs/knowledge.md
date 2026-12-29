# Knowledge retrieval

Use `knowledge` when you want to search a selected collection of workspace
documents with source references. For one-off file or pattern lookup see
[workspace search](workspace-tools.md#read-and-search-files). Retrieval
happens through an explicit tool call. The runtime does not inject results
into the prompt automatically.

Both retrieval paths apply [workspace privacy filters](workspace-tools.md#read-and-search-files).
Recognized credentials are masked before chunking and sending document
text for embedding or reranking. Existing indexes use a different
configuration fingerprint. Rebuild them with the usual explicit index
action. An upgrade cannot recall data sent to a previous provider.

## Search files offline

Add `knowledge` to the profile’s `tools` list and define workspace-relative
source globs. The default `grep` backend needs no provider or index.

```yaml
tools:
  - knowledge

tool_options:
  knowledge:
    backend: grep
    sources: ["docs/**/*.md", "notes/**/*.txt", "papers/**/*.pdf"]
    embedding:
      enabled: false  # default even when this block is omitted
```

Use `action: query` with a nonblank query to get `path:line` matches.
`action: index` has no effect in this mode. `action: status` checks
configuration and index state without calling a provider. Offline search
runs timed regular expressions in a worker thread. A query that reaches
`time_budget_ms` (default 2,000 ms) or the 250 ms per-match ceiling
returns partial coverage.

## Enable semantic or hybrid search

Keep `knowledge` in the tool list and replace its options. The `index`
backend ranks by embedding similarity. `hybrid` combines that ranking
with SQLite full-text search. Both require `embedding.enabled: true`.
Enabling embeddings sends text to the configured provider. A reranker
can send a second request with candidate excerpts and requires a separate
opt-in.

```yaml
tool_options:
  knowledge:
    backend: hybrid
    sources: ["docs/**/*.md", "papers/**/*.pdf"]
    embedding:
      enabled: true
      provider: siliconflow
      base_url: https://api.siliconflow.cn/v1
      api_key_env: SILICONFLOW_API_KEY
      model: Qwen/Qwen3-VL-Embedding-8B
      dimensions: 768
      batch_size: 32
    reranker:
      enabled: false  # optional second API call; also off by default
      provider: siliconflow
      base_url: https://api.siliconflow.cn/v1
      api_key_env: SILICONFLOW_API_KEY
      model: Qwen/Qwen3-VL-Reranker-8B
```

```dotenv
# my-agent/.env (or export the same variable)
SILICONFLOW_API_KEY=...
```

```bash
uv run lingcore --profile my-agent --workspace /path/to/corpus
# Ask the agent to call knowledge with action=index, then action=query.
```

## Refresh and query the index

The default index is `<workspace>/.lingcore/knowledge.sqlite3`. A full
`index` call removes deleted files. Pass `paths` for a partial update
of selected workspace-relative files, directories or globs. Updates
reuse unchanged vectors by content hash. Query results omit changed
and deleted documents until reindexing and report stale data.

LingCore chunks UTF-8 text by line range and extracts PDFs page by page
with the [PDF extra](getting-started.md#optional-dependencies).
`max_hits`, `max_excerpt_chars` and `max_context_chars` limit the results.
Citations are part of the text returned to the model. Use the source
path, line or page to verify a match.

Index updates serialize across tasks and processes using a persistent
adjacent `.lock` file. Waiting for the lock is cancellable. The runtime
excludes its own artifacts from the corpus and reads and publishes the
database through [confined filesystem operations](invariants.md#16-knowledge-retrieval).

The built-in adapters implement SiliconFlow’s
[embedding](https://api-docs.siliconflow.cn/docs/api/embeddings-post) and
[reranking](https://api-docs.siliconflow.cn/docs/api/rerank-post) APIs.
Other providers can implement `EmbeddingProvider` and `RerankingProvider` in
[lingcore/knowledge.py](../lingcore/knowledge.py).

[Documentation index](README.md)
