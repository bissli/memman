"""Postgres online swap workflow.

Verifies the DDL workflow: PG version preflight, ADD COLUMN
embedding_pending, CREATE INDEX CONCURRENTLY, backfill predicate
WHERE embedding_pending IS NULL, atomic cutover (drop+rename),
and abort cleanup. Recall is expected to keep working throughout
because the reads continue to hit `embedding` until cutover commits.
"""

import os
from pathlib import Path

import pytest
from click.testing import CliRunner

psycopg = pytest.importorskip('psycopg')

from memman import config
from memman.cli import cli
from memman.embed import registry
from memman.embed.fingerprint import Fingerprint, stored_fingerprint
from memman.embed.fingerprint import write_fingerprint
from memman.embed.swap import STATE_DONE, SwapPlan, abort_swap, run_swap
from memman.setup import scheduler as sched_mod
from memman.store.errors import BackendError
from memman.store.model import Insight
from memman.store.postgres import _assert_vector_dim_matches, _store_schema
from memman.store.postgres import open_postgres_backend
from tests.conftest import EMBEDDING_DIM

pytestmark = pytest.mark.postgres


def _pg_vec(seed: int, dim: int = EMBEDDING_DIM) -> list[float]:
    return [(seed + i) * 0.001 for i in range(dim)]


class _StubEmbedder:
    """Second embedder bound to a different (model, dim).
    """

    def __init__(self, dim: int = 768) -> None:
        self.model = f'stub-target-d{dim}'
        self.dim = dim

    def available(self) -> bool:
        return True

    def prepare(self) -> None:
        return

    def embed(self, text: str) -> list[float]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [_pg_vec(hash(t) % 1000, dim=self.dim) for t in texts]

    def unavailable_message(self) -> str:
        return ''


def _drop_schema(pg_dsn: str, store_name: str) -> None:
    schema = _store_schema(store_name)
    with psycopg.connect(pg_dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(f'drop schema if exists {schema} cascade')


def _seed(backend, n: int) -> list[str]:
    """Insert n insights with current-dim embeddings; return ids.
    """
    ids = []
    with backend.transaction():
        for i in range(n):
            rid = f'seed{i:04d}'
            ids.append(rid)
            backend.nodes.insert(Insight(id=rid, content=f'content {i}'))
            backend.nodes.update_embedding(
                rid, _pg_vec(i), 'voyage-3-lite')
    return ids


@pytest.fixture
def swap_backend(pg_dsn):
    store_name = 'pg_swap'
    _drop_schema(pg_dsn, store_name)
    backend = open_postgres_backend(store_name, pg_dsn, create=True)
    write_fingerprint(
        backend,
        Fingerprint(
            model='voyage-3-lite',
            dim=EMBEDDING_DIM))
    try:
        yield backend, pg_dsn, store_name
    finally:
        backend.close()
        _drop_schema(pg_dsn, store_name)


def test_swap_completes_full_workflow(swap_backend, monkeypatch):
    """run_swap walks all rows, cuts over, marks done.

    Mutation: cutover leaving `embedding_pending` in place, or not
        resizing `embedding` to the target dimension.
    Oracle: `information_schema` column set and `atttypmod` of 384.
    """
    backend, pg_dsn, store_name = swap_backend
    _seed(backend, 4)
    schema = _store_schema(store_name)
    ec = _StubEmbedder(dim=384)
    plan = SwapPlan(
        target_model='stub-target-d384',
        target_dim=384)

    monkeypatch.setenv('MEMMAN_EMBED_SWAP_BATCH_SIZE', '2')
    progress = run_swap(backend, ec, plan)

    assert progress.state == STATE_DONE
    with psycopg.connect(pg_dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                'select column_name from information_schema.columns'
                ' where table_schema = %s and table_name = %s',
                (schema, 'insights'))
            cols = {r[0] for r in cur.fetchall()}
            cur.execute(
                'select atttypmod from pg_attribute'
                " where attrelid = (%s||'.insights')::regclass"
                '   and attname = %s and not attisdropped',
                (schema, 'embedding'))
            row = cur.fetchone()
    assert 'embedding' in cols
    assert 'embedding_pending' not in cols
    assert int(row[0]) == 384


def test_swap_writes_fingerprint(swap_backend, monkeypatch):
    """meta.embed_fingerprint reflects the target after cutover.

    Mutation: `run_swap` skipping `write_fingerprint`, so the store
        keeps claiming the old model and dim.
    Oracle: the `Fingerprint` built from the plan's hand-set values.
    """
    backend, _pg_dsn, _store_name = swap_backend
    _seed(backend, 2)
    ec = _StubEmbedder(dim=256)
    plan = SwapPlan(
        target_model='stub-target-d256',
        target_dim=256)

    monkeypatch.setenv('MEMMAN_EMBED_SWAP_BATCH_SIZE', '10')
    run_swap(backend, ec, plan)

    fp = stored_fingerprint(backend)
    assert fp == Fingerprint(
        model='stub-target-d256',
        dim=256)


def test_swap_abort_drops_pending_column(swap_backend):
    """abort_swap drops embedding_pending and clears swap meta.

    Mutation: `abort_swap` clearing the meta but leaving the pending
        column, or the reverse.
    Oracle: `information_schema` column set and the empty swap state.
    """
    backend, pg_dsn, store_name = swap_backend
    _seed(backend, 3)
    schema = _store_schema(store_name)
    backend.swap_prepare(384)
    backend.meta.set('embed_swap_state', 'backfilling')
    backend.meta.set('embed_swap_target_dim', '384')

    abort_swap(backend)

    with psycopg.connect(pg_dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                'select column_name from information_schema.columns'
                ' where table_schema = %s and table_name = %s',
                (schema, 'insights'))
            cols = {r[0] for r in cur.fetchall()}
    assert 'embedding_pending' not in cols
    assert (backend.meta.get('embed_swap_state') or '') == ''


def test_assert_dim_accepts_pending_during_swap(swap_backend):
    """_assert_vector_dim_matches accepts pending dim during backfill.

    Mutation: the check comparing against `embedding` only, so opening
        the store mid-swap with the new client raises.
    Oracle: no raise for both the pending dim 256 and the live dim.
    """
    backend, pg_dsn, store_name = swap_backend
    _seed(backend, 1)
    backend.swap_prepare(256)
    backend.meta.set('embed_swap_state', 'backfilling')

    _assert_vector_dim_matches(pg_dsn, store_name, 256)
    _assert_vector_dim_matches(pg_dsn, store_name, EMBEDDING_DIM)


def test_swap_lock_blocks_concurrent_swap(swap_backend):
    """The session-scoped embed_swap lock blocks a second swap.

    Mutation: `swap_lock` using a per-connection key or a
        non-exclusive lock, so both holders acquire it.
    Oracle: the first holder sees True, the second sees False.
    """
    backend, pg_dsn, store_name = swap_backend
    other = open_postgres_backend(store_name, pg_dsn)
    try:
        with backend.swap_lock() as held_a:
            assert held_a is True
            with other.swap_lock() as held_b:
                assert held_b is False
    finally:
        other.close()


def test_swap_resume_recovers_after_the_cutover_check_refuses(
        swap_backend, monkeypatch):
    """A refused cutover leaves the swap in backfill so --resume ends it.

    Mutation: the refusal leaving the swap in a state no resume can
        backfill from.
    Oracle: a row inserted after the backfill's last read - the case the
        check exists to catch - and the plan's target fingerprint once
        the second resume finishes.
    """
    backend, _pg_dsn, _store_name = swap_backend
    _seed(backend, 4)
    ec = _StubEmbedder(dim=384)
    plan = SwapPlan(
        target_model='stub-target-d384',
        target_dim=384)
    real_embed_batch = ec.embed_batch
    calls = {'n': 0}

    def _crash_on_second_batch(texts):
        calls['n'] += 1
        if calls['n'] == 2:
            raise RuntimeError('embed outage')
        return real_embed_batch(texts)

    monkeypatch.setenv('MEMMAN_EMBED_SWAP_BATCH_SIZE', '2')
    monkeypatch.setattr(ec, 'embed_batch', _crash_on_second_batch)
    with pytest.raises(RuntimeError, match='embed outage'):
        run_swap(backend, ec, plan)
    real_iter = backend.iter_for_swap
    late = []

    def _iter_then_add(batch):
        rows = real_iter(batch)
        if not rows and not late:
            late.append('0000-new')
            with backend.transaction():
                backend.nodes.insert(
                    Insight(id='0000-new', content='late row'))
                backend.nodes.update_embedding(
                    '0000-new', _pg_vec(99), 'voyage-3-lite')
        return rows

    monkeypatch.setattr(backend, 'iter_for_swap', _iter_then_add)
    with pytest.raises(BackendError, match='backfill is incomplete'):
        run_swap(backend, ec, plan)
    progress = run_swap(backend, ec, plan)

    assert progress.state == STATE_DONE
    assert stored_fingerprint(backend) == Fingerprint(
        model='stub-target-d384', dim=384)


def test_swap_abort_refuses_while_another_session_holds_the_lock(swap_backend):
    """abort_swap refuses while another session holds the swap lock.

    Mutation: abort taking no lock, so it drops `embedding_pending`
        under a running swap whose cutover then finds no column, skips
        the switch, and writes the target fingerprint over old vectors.
    Oracle: the pending column the first session prepared, still
        present after the refused abort.
    """
    backend, pg_dsn, store_name = swap_backend
    _seed(backend, 2)
    backend.swap_prepare(384)
    other = open_postgres_backend(store_name, pg_dsn)
    try:
        with backend.swap_lock() as held:
            assert held is True
            with pytest.raises(RuntimeError, match='another swap'):
                abort_swap(other)
    finally:
        other.close()

    with psycopg.connect(pg_dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                'select 1 from information_schema.columns'
                ' where table_schema = %s and table_name = %s'
                " and column_name = 'embedding_pending'",
                (_store_schema(store_name), 'insights'))
            assert cur.fetchone() is not None


def test_a_lock_timeout_at_cutover_prints_one_line_and_resumes(
        swap_backend, monkeypatch):
    """A switch that cannot lock the table fails cleanly and resumes.

    Mutation: the driver error leaving the cutover untranslated, which
        prints a traceback, or the swap leaving the backfilling state.
    Oracle: a second session reading `insights` inside an open
        transaction, which blocks an access exclusive lock.
    """
    backend, pg_dsn, store_name = swap_backend
    _seed(backend, 2)
    backend.swap_prepare(384)
    backend.meta.set('embed_swap_state', 'backfilling')
    backend.meta.set('embed_swap_target_model', 'stub-target-d384')
    backend.meta.set('embed_swap_target_dim', '384')
    data_dir = os.environ['MEMMAN_DATA_DIR']
    env_file = Path(data_dir) / 'env'
    env_file.write_text(
        env_file.read_text()
        + f'{config.BACKEND_FOR(store_name)}=postgres\n'
        + f'{config.POSTGRES_DSN_FOR(store_name)}={pg_dsn}\n')
    monkeypatch.setattr(
        sched_mod, 'read_state', lambda: sched_mod.STATE_STOPPED)
    monkeypatch.setitem(
        registry._GET_FOR_CACHE, 'stub-target-d384', _StubEmbedder(dim=384))
    args = ['--data-dir', data_dir, '--store', store_name,
            'embed', 'swap', '--resume']

    with psycopg.connect(pg_dsn) as holder:
        holder.execute(
            f'select 1 from {_store_schema(store_name)}.insights')
        with monkeypatch.context() as patch:
            patch.setenv('PGOPTIONS', '-c lock_timeout=500ms')
            refused = CliRunner().invoke(cli, args)

    assert refused.exit_code == 1, refused.output
    lines = refused.output.strip().splitlines()
    assert len(lines) == 1, refused.output
    assert 'lock timeout' in lines[0]
    assert backend.meta.get('embed_swap_state') == 'backfilling'

    result = CliRunner().invoke(cli, args)

    assert result.exit_code == 0, result.output
    assert stored_fingerprint(backend) == Fingerprint(
        model='stub-target-d384', dim=384)
