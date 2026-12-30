# 4. Lifecycle and embedding

[Previous: pipelines](03-pipelines.md) | [Design overview](../DESIGN.md) | [Next: Claude Code integration](05-integration.md)

## 4.1 Retention

Memories have no expiry date or automatic size cap. A memory stays current until an agent or operator replaces or forgets it.

| Action                          | Stored change                                                                                                    | Effect on recall                                                                                                                          |
| ------------------------------- | ---------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| `replace <id> "<text>"`         | Create a successor and set the target's `replaced_by` when the worker commits.                                   | Return the successor; exclude the old version.                                                                                            |
| `forget <id>`                   | Set `deleted_at`; keep the row.                                                                                  | Exclude the forgotten memory.                                                                                                             |
| `insights meta <id> key=value`  | Rewrite current rows' meta pairs in place across the store's family. Log old and new pairs in oplog `detail`.    | The keyword channel and `--basic` match the new pairs and no longer the old ones.                                                         |
| `store remove <name>`           | Delete the store and its queued writes. Refuse a branch, or a store that holds a branch token.                   | Remove the entire collection.                                                                                                             |
| `store branch <parent> <label>` | Create an empty SQLite store over the live parent, marked with `branch_parent`.                                  | `--store <branch>` recall ranks the branch's rows with the parent's current rows. Parent recall is unaffected.                            |
| `store merge <branch>`          | Insert the branch's own rows into the parent, repeat its replaces and forgets on copied rows, delete the branch. | The parent returns the branch's own current rows and applies the branch's retirements. A conflicting retirement keeps the parent's state. |
| `store drop <branch>`           | Delete the branch and list its current rows.                                                                     | Remove the branch. Parent recall is unaffected.                                                                                           |

No command undoes a forget or makes a replaced row current again. Replacing the successor corrects a wrong correction. `insights show <id> --history` displays the chain. Forgotten entries omit their content.

`forget` refuses a current memory whose predecessor has not been forgotten. The error directs the caller to `replace` so the correction history remains intact. Both commands require a started scheduler.

The operation log has its own retention rules. Maintenance trims entries older than 180 days (`OPLOG_RETENTION_DAYS`) in stores where a drain completed work. A 5,000-entry cap (`MAX_OPLOG_ENTRIES`) applies when the enrichment pass that follows has work. Neither limit affects a stored memory ([drain maintenance](03-pipelines.md#maintenance-after-each-drain)).

## 4.2 Memory inspection

| Command                        | Purpose                                                                   |
| ------------------------------ | ------------------------------------------------------------------------- |
| `insights show <id>`           | Inspect a current or replaced memory in full.                             |
| `insights show <id> --history` | Inspect its replacement chain, including forgotten entries.               |
| `insights review`              | Find current memories whose text matches a temporary-information pattern. |

Review uses the same pattern checks as write-time `quality_warnings`: an AWS instance ID, a resource count, a verification receipt ("all verified"), a state observation ("state clean"), a deployment receipt ("deployed via"), a `line N` reference, a line count, a symbol followed by a line number, a line-number correction (two numbers joined by a right arrow), a `memory[N]` back-reference, an uppercase section header, the word `currently`, a dated observation (`as of YYYY-MM-DD`), "next step", a numbered step or phase finished or done, "cycle N", and "should be changed to". A warning never blocks a write. It asks the agent to reread the claim. A lasting fact that only matches a pattern stays as written. The agent replaces session state with the finding it reached, or forgets it when it holds none. `forget` takes a fresh write only after the drain. The separate CLI validation rules reject line references, leading labels, and other invalid input before queueing.

[Inspection commands](../USAGE.md#insights) lists the limits and output.

## 4.3 Embedding support

An embedding is a numeric representation of memory content used for semantic search. Vectors from different models are not interchangeable, even when their dimensions match.

Each store records an **embedding fingerprint** in `meta.embed_fingerprint`: model and vector dimension. Recall, the worker, and re-enrichment build their client from this fingerprint through `bound_embedder`, so stores in one process can use different embedding models.

The global `MEMMAN_EMBED_MODEL` setting serves three purposes:

| Role                 | Effect                                                                                                                                                                                              |
| -------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| New store            | Supplies the fingerprint when `store create` makes a store. A branch copies its parent's fingerprint instead. Recall and `store merge` refuse a branch whose fingerprint differs from the parent's. |
| Model change         | Selects the target for `embed reembed`. Changing it alone does not convert existing vectors.                                                                                                        |
| Store-opening checks | Normal store sessions also construct this model's client. A missing `MEMMAN_API_KEY` can stop the command before retrieval.                                                                         |

The diagnostic and maintenance paths for `doctor`, `embed status`, `embed swap`, `migrate`, and `backup` bypass the normal fingerprint initialization check. The related-memory read in `remember` also avoids model clients.

If the shared endpoint lacks credentials, recall falls back to keyword and recency ranking, and the worker fails queued writes that need those credentials. This fallback cannot recover a command that already failed while building the global model's client.

`embed status` reports the fingerprint, any swap in progress, and whether the endpoint has credentials. The `embed_fingerprint` check in `doctor` fails when that key is missing, and on a store that holds memories but has no fingerprint. The drain refuses such a store.

### Embedding endpoint

Every embedding call goes to `<MEMMAN_ENDPOINT>/embeddings` with `MEMMAN_API_KEY`. The shipped default model is `voyageai/voyage-4-lite`, which returns 1024-dimension vectors. A store binds its client by the fingerprint's model on the shared endpoint. A model other than the default requires an initial embedding probe to determine its dimension. [Provider setup](../USAGE.md#provider-setup) lists the endpoint settings.

### Vector storage

| Backend  | Representation                                        | Search                                                         |
| -------- | ----------------------------------------------------- | -------------------------------------------------------------- |
| SQLite   | Little-endian float64 BLOB, eight bytes per dimension | Matrix product over vectors matching the query width.          |
| Postgres | pgvector `vector(N)`, stored as float32               | HNSW approximate-nearest-neighbor index for vector candidates. |

A new Postgres store sizes its vector column from the embedding client. On SQLite, a vector with a different width contributes zero similarity.

### Text sent for embedding

| Operation          | Model selection       | Text                    |
| ------------------ | --------------------- | ----------------------- |
| Drain and `enrich` | Store fingerprint     | Original memory content |
| Recall             | Store fingerprint     | Query                   |
| `embed swap`       | Explicit target       | Original memory content |
| `embed reembed`    | Global embed settings | Original memory content |

The worker attempts embedding after enrichment. A handled HTTP or provider runtime failure leaves the memory without a vector. Missing credentials fail the queued write. A later enrichment pass can repair incomplete memories, as described in [failure and retry](03-pipelines.md#failure-and-retry).

### Embedding model changes

A configuration change alone leaves an existing store's fingerprint unchanged. One of these operations changes it, with the scheduler stopped:

| Command         | Scope                                                                  | During the operation                                          |
| --------------- | ---------------------------------------------------------------------- | ------------------------------------------------------------- |
| `embed swap`    | One SQLite or Postgres store                                           | Recall uses old vectors until an atomic switch.               |
| `embed reembed` | SQLite stores in the data directory, Postgres-parent branches excepted | It rewrites vectors in place, so recall can see mixed models. |

The [embedding command reference](../USAGE.md#embedding-operations) gives complete stop, change, and restart examples.

### Embedding swap

A swap writes target-model vectors to `embedding_pending`, then switches the store to them. The swap records its progress in `embed_swap_*` metadata. The implementation is [embed/swap.py](../../src/memman/embed/swap.py).

| State            | Meaning                                                 | Recovery after interruption                                        |
| ---------------- | ------------------------------------------------------- | ------------------------------------------------------------------ |
| `backfilling`    | Fill pending vectors in batches, then cut over.         | `--resume` fills the missing vectors. `--abort` discards the swap. |
| No swap metadata | No swap is in progress.                                 | `embed status` reports the active fingerprint.                     |

Cutover is one transaction. It moves the vectors, sets `embedding_model` on every memory that takes a new one, writes the target fingerprint, deletes every `embed_swap_*` key, and sets an existing `embed_reembed_state` to `idle`. On SQLite it copies pending vectors into `embedding` and clears the pending column. On Postgres it locks `insights` in access exclusive mode, then replaces the old column and index with the pending ones. On both, it refuses while a current memory has no pending vector. A refusal or an error rolls the whole switch back and leaves the swap in `backfilling`.

A start and a `--resume` hold `drain.lock` for the whole run. The lock covers one host. On a shared Postgres server, the check at cutover covers the memories other hosts stored before it. A memory that another host's drain began before the cutover and stores after it keeps an old-model vector when both models have the same width, so a swap on a shared server needs the scheduler stopped on every host.

Postgres builds the pending HNSW index concurrently before backfill and requires Postgres 12 or newer. `MEMMAN_EMBED_SWAP_INDEX_TIMEOUT` limits that index build. Zero means no timeout. `MEMMAN_EMBED_SWAP_BATCH_SIZE` controls batch size, defaulting to 200. Both are process-environment settings.

Only current memories receive new vectors. At cutover, Postgres clears vectors on retired memories. SQLite keeps their old vectors. A swap to the current fingerprint does nothing, unless an interrupted `embed reembed` left the store with vectors from two models. The swap then converts every current memory. Returning to an earlier model requires another swap.

`--abort` discards pending vectors and swap metadata at any time before cutover commits. It does not require a stopped scheduler and does not take `drain.lock`. `doctor` reports leftover swap metadata through `no_stale_swap_meta` until the swap completes or `--abort` clears it.

### In-place re-embedding

`embed reembed` visits all SQLite stores, except a branch whose parent is not a local SQLite store, and rewrites current memories whose model or vector width differs from the target, or whose vector is missing. It skips matching vectors and retired memories and writes each store's fingerprint after completion. A rerun after an interruption scans each store from the start, so it also converts a memory stored in between. `embed_reembed_state` reads `in_progress` until a store completes.

It refuses to start with a Postgres store selected and otherwise skips Postgres stores. A run that writes holds `drain.lock` for the whole sweep. `--dry-run` counts the changes without writing, and requires neither a stopped scheduler nor the lock.
