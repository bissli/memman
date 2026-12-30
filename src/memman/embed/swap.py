"""Embedding swap orchestration shared by both backends.

State machine: '' (not started) -> backfilling -> done.

Per-store progress is persisted in `meta.embed_swap_*` keys, and a
filled `embedding_pending` marks a completed row, so a crashed swap
resumes without re-embedding it. Backend-specific DDL (lazy
`embedding_pending` column, cutover, abort cleanup) lives on each backend
instance:

- `backend.swap_prepare(target_dim)` -- idempotent ADD COLUMN
- `backend.iter_for_swap(batch)` -- rows where
  `embedding_pending is null`, ordered by id
- `backend.write_swap_batch(items)` -- batch update of
  `embedding_pending` for each (id, vec)
- `backend.swap_cutover(target)` -- switch the vectors to the `target`
  `Fingerprint` (drop+rename on Postgres, copy+null on SQLite), inside
  the transaction where the orchestrator writes the new fingerprint
- `backend.swap_abort()` -- drop/clear `embedding_pending` and clear
  swap meta

The `embed_swap:<store>` advisory lock is acquired by the caller
(typically the `embed swap` CLI), not the orchestrator -- the lock
must be held continuously across multiple orchestrator calls when
resuming.
"""

import logging
import os
from dataclasses import dataclass

from memman import config
from memman.embed import EmbeddingProvider
from memman.embed.fingerprint import Fingerprint, stored_fingerprint
from memman.embed.fingerprint import write_fingerprint
from memman.store.backend import Backend

logger = logging.getLogger('memman')

STATE_BACKFILLING = 'backfilling'
STATE_DONE = 'done'

DEFAULT_BATCH_SIZE = 200

META_STATE = 'embed_swap_state'
META_MODEL = 'embed_swap_target_model'
META_DIM = 'embed_swap_target_dim'

_META_KEYS = (
    META_STATE, META_MODEL, META_DIM)


@dataclass
class SwapPlan:
    """Target embedder fingerprint for a swap.
    """
    target_model: str
    target_dim: int


@dataclass
class SwapProgress:
    """Snapshot of swap meta keys read from a backend.
    """
    state: str
    target_model: str
    target_dim: int


def batch_size_from_env() -> int:
    """Read `MEMMAN_EMBED_SWAP_BATCH_SIZE` (default 200).
    """
    raw = os.environ.get(config.EMBED_SWAP_BATCH_SIZE)
    if not raw:
        return DEFAULT_BATCH_SIZE
    try:
        n = int(raw)
    except ValueError:
        return DEFAULT_BATCH_SIZE
    return n if n > 0 else DEFAULT_BATCH_SIZE


def read_progress(backend: Backend) -> SwapProgress:
    """Snapshot the swap meta keys from a backend.
    """
    meta = backend.meta
    dim_raw = meta.get(META_DIM) or '0'
    try:
        dim = int(dim_raw)
    except ValueError:
        dim = 0
    return SwapProgress(
        state=meta.get(META_STATE) or '',
        target_model=meta.get(META_MODEL) or '',
        target_dim=dim)


def swap_remedy(store: str) -> str:
    """The commands that settle an in-flight swap, for an error message.

    Parameters
    ----------
    store : str
        Store name, spliced into each command.

    Returns
    -------
    str
        A clause naming `--resume` and `--abort`.
    """
    return (
        f'run `memman --store {store} embed swap --resume` to finish it,'
        f' or `memman --store {store} embed swap --abort` to discard it')


def abort_swap(backend: Backend) -> None:
    """Drop `embedding_pending`/null shadow values and clear all swap meta.

    Raises
    ------
    RuntimeError
        When another session holds the swap lock.
    """
    with backend.swap_lock() as held:
        if not held:
            raise RuntimeError(
                'another swap is in progress; wait for it to finish')
        backend.swap_abort()
        with backend.transaction():
            for key in _META_KEYS:
                backend.meta.delete(key)


def run_swap(
        backend: Backend, ec_new: EmbeddingProvider, plan: SwapPlan,
        ) -> SwapProgress:
    """Run the whole swap: start or resume, backfill, then cut over.

    Idempotent and resumable.

    Parameters
    ----------
    backend : Backend
        Store to swap.
    ec_new : EmbeddingProvider
        Embedder for the target model, used to re-embed each row.
    plan : SwapPlan
        Target fingerprint.

    Returns
    -------
    SwapProgress
        Final progress, always in the done state.

    Raises
    ------
    RuntimeError
        When an in-flight swap targets a different fingerprint, the
        recorded state is unknown, or `embed_batch` returns the wrong
        number of vectors.
    SwapCutoverRefused
        When a current row has no pending vector at cutover. The swap
        stays in backfill.
    """
    batch_size = batch_size_from_env()
    progress = read_progress(backend)
    target = Fingerprint(model=plan.target_model, dim=plan.target_dim)
    done = SwapProgress(
        state=STATE_DONE,
        target_model=plan.target_model,
        target_dim=plan.target_dim)
    if progress.state == '':
        # An interrupted reembed leaves rows on a model that the
        # fingerprint does not name.
        if (stored_fingerprint(backend) == target
                and backend.meta.get('embed_reembed_state') != 'in_progress'):
            return done
        backend.swap_prepare(plan.target_dim)
        with backend.transaction():
            backend.meta.set(META_STATE, STATE_BACKFILLING)
            backend.meta.set(META_MODEL, plan.target_model)
            backend.meta.set(META_DIM, str(plan.target_dim))
    elif progress.state == STATE_BACKFILLING:
        if (progress.target_model != plan.target_model
                or progress.target_dim != plan.target_dim):
            raise RuntimeError(
                f'in-flight swap target'
                f' ({progress.target_model}/dim={progress.target_dim})'
                f' does not match requested target'
                f' ({plan.target_model}/dim={plan.target_dim});'
                ' abort first or pass --resume without --to')
    else:
        raise RuntimeError(
            f'unknown swap state {progress.state!r}; manual cleanup'
            ' required')

    while True:
        rows = backend.iter_for_swap(batch_size)
        if not rows:
            break
        texts = [content for (_id, content) in rows]
        vecs = ec_new.embed_batch(texts)
        if len(vecs) != len(rows):
            raise RuntimeError(
                f'embed_batch returned {len(vecs)} vectors for'
                f' {len(rows)} inputs')
        items = [(rid, vecs[i]) for i, (rid, _) in enumerate(rows)]
        with backend.transaction():
            backend.write_swap_batch(items)

    with backend.transaction():
        backend.swap_cutover(target)
        write_fingerprint(backend, target)
        for key in _META_KEYS:
            backend.meta.delete(key)
        if backend.meta.get('embed_reembed_state') is not None:
            backend.meta.set('embed_reembed_state', 'idle')
    return done
