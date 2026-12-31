"""Baseline contract tests against raw psycopg + pgvector.

Validates the primitives a future Postgres backend depends on:

1. `vector(512)` round-trip with a Voyage-shaped 512-dim list[float].
2. `pg_try_advisory_lock` contention: only one connection wins.
3. `SET search_path` persists across cursor close in autocommit
   mode (pool-reuse hazard documentation).
4. Advisory lock released on connection close (no explicit unlock
   needed -- the crash-recovery mechanism `reembed_lock` and
   `swap_lock` rely on).

Gated behind `@pytest.mark.postgres` so SQLite-only `make test`
runs are unaffected.
"""


import random
import socket
from typing import Any

import pytest

psycopg = pytest.importorskip('psycopg')
pytest.importorskip('pgvector')

from memman.store import postgres as pg_mod
from memman.store.errors import BackendError
from memman.store.postgres import _read_stored_dim, _store_schema
from memman.store.postgres import open_postgres_backend
from pgvector.psycopg import register_vector
from tests.fixtures.postgres import SCHEMA, connection_pair
from tests.fixtures.postgres import simulate_connection_drop, wait_for

pytestmark = pytest.mark.postgres


def _voyage_shape_vector(seed: int = 0, dim: int = 512) -> list[float]:
    """A deterministic float list shaped like a Voyage embedding.

    Parameters
    ----------
    seed : int
        Seeds the generator; equal seeds give equal vectors.
    dim : int
        Vector length.

    Returns
    -------
    list[float]
        Components in [-1, 1], not unit-normalized. pgvector cosine
        distance normalizes implicitly.
    """
    rng = random.Random(seed)
    return [rng.uniform(-1.0, 1.0) for _ in range(dim)]


def test_vector_512_round_trip(pg_conn):
    """Verify a 512-dim list[float] round-trips through pgvector.

    Mutation: A column declared with the wrong dimension or a lossy adapter
        that truncates or reorders components.
    Oracle: The original Python list, compared per component within 1e-5.
    """
    register_vector(pg_conn)
    with pg_conn.cursor() as cur:
        cur.execute(f'set search_path = {SCHEMA}, public')
        cur.execute(
            'create table vec_test ('
            ' id integer primary key,'
            ' embedding vector(512))')
        original = _voyage_shape_vector(seed=42)
        cur.execute(
            'insert into vec_test (id, embedding) values (%s, %s)',
            (1, original))
        cur.execute('select embedding from vec_test where id = 1')
        roundtripped = cur.fetchone()[0].to_list()
    assert len(roundtripped) == 512
    for a, b in zip(original, roundtripped):
        assert abs(a - b) < 1e-5, (
            'pgvector float32 truncation should be < 1e-5 per dim')


def test_pg_try_advisory_lock_contention(pg_dsn):
    """Verify a second connection is denied an advisory lock the first holds.

    Mutation: A blocking or transaction-scoped lock call, or a key that differs
        per connection, so both connections win.
    Oracle: The literal booleans pg_try_advisory_lock returns before and after
        pg_advisory_unlock on the holder.
    """
    lock_id = 9991
    with connection_pair(pg_dsn) as (conn_a, conn_b):
        with conn_a.cursor() as cur_a:
            cur_a.execute(
                'select pg_try_advisory_lock(%s)', (lock_id,))
            assert cur_a.fetchone()[0] is True, (
                'first connection should win the advisory lock')
        with conn_b.cursor() as cur_b:
            cur_b.execute(
                'select pg_try_advisory_lock(%s)', (lock_id,))
            assert cur_b.fetchone()[0] is False, (
                'second connection should be denied while first holds')
        with conn_a.cursor() as cur_a:
            cur_a.execute(
                'select pg_advisory_unlock(%s)', (lock_id,))
            assert cur_a.fetchone()[0] is True
        with conn_b.cursor() as cur_b:
            cur_b.execute(
                'select pg_try_advisory_lock(%s)', (lock_id,))
            assert cur_b.fetchone()[0] is True, (
                'second connection should now acquire after release')
            cur_b.execute(
                'select pg_advisory_unlock(%s)', (lock_id,))


def test_search_path_persists_across_cursor_close_in_autocommit(pg_dsn):
    """`set search_path` in autocommit mode survives cursor close.

    A pooled connection keeps the schema of its last request, so the recall
    session must reset `search_path` before returning it to the pool.

    Mutation: A driver or session change that resets search_path on cursor
        close, which would make that reset dead code.
    Oracle: `show search_path` on a second cursor of the same connection.
    """
    with psycopg.connect(pg_dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(f'create schema if not exists {SCHEMA}')
            cur.execute(f'set search_path = {SCHEMA}, public')
            cur.execute('show search_path')
            assert SCHEMA in cur.fetchone()[0]
        with conn.cursor() as cur2:
            cur2.execute('show search_path')
            after = cur2.fetchone()[0]
            assert SCHEMA in after, (
                f'search_path should persist across cursor close in'
                f' autocommit mode; got {after!r}. Pool reuse without'
                f' explicit reset would leak schema selection.')


def test_advisory_lock_released_on_connection_close(pg_dsn):
    """Verify closing a connection releases its advisory lock.

    This is the crash-recovery path `reembed_lock` and `swap_lock` rely on:
    Postgres frees the lock when the holder session dies.

    Mutation: A lock taken with a transaction-independent key that outlives the
        session, such as a table-backed lock row, so a dead holder blocks every
        later sweep.
    Oracle: A second connection sees the lock denied while the holder is open,
        then acquires it within 5 seconds of the holder dropping.
    """
    lock_id = 9992
    holder = psycopg.connect(pg_dsn, autocommit=True)
    try:
        with holder.cursor() as cur:
            cur.execute(
                'select pg_try_advisory_lock(%s)', (lock_id,))
            assert cur.fetchone()[0] is True
        with psycopg.connect(pg_dsn, autocommit=True) as observer:
            with observer.cursor() as cur:
                cur.execute(
                    'select pg_try_advisory_lock(%s)', (lock_id,))
                assert cur.fetchone()[0] is False, (
                    'lock should still be held by holder')
    finally:
        simulate_connection_drop(holder)
    with psycopg.connect(pg_dsn, autocommit=True) as later:

        def _can_acquire() -> bool:
            with later.cursor() as cur:
                cur.execute(
                    'select pg_try_advisory_lock(%s)', (lock_id,))
                got = cur.fetchone()[0]
                if got:
                    cur.execute(
                        'select pg_advisory_unlock(%s)', (lock_id,))
                return bool(got)

        assert wait_for(_can_acquire, timeout_sec=5.0), (
            'advisory lock should be released within 5s of'
            ' connection close (Postgres detects dead session)')


@pytest.fixture
def _pg_store_backend(pg_dsn):
    """A PostgresBackend bound to a fresh `store_pg_salvage` schema.
    """
    store_name = 'pg_salvage'
    schema = _store_schema(store_name)
    with psycopg.connect(pg_dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(f'drop schema if exists {schema} cascade')
    backend = open_postgres_backend(store_name, pg_dsn, create=True)
    try:
        yield backend, pg_dsn, store_name
    finally:
        backend.close()
        with psycopg.connect(pg_dsn, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute(f'drop schema if exists {schema} cascade')


def test_reembed_lock_session_scoped_and_releases_on_close(
        pg_dsn):
    """Verify `reembed_lock` denies a second holder until release.

    Mutation: A lock key that varies per connection, a blocking acquire, or a
        release path that leaves the lock held.
    Oracle: The yielded booleans: True, then False for the competitor, then
        True once the first block exits.
    """
    store_name = 'pg_reembed'
    schema = _store_schema(store_name)
    with psycopg.connect(pg_dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(f'drop schema if exists {schema} cascade')
    a = open_postgres_backend(store_name, pg_dsn, create=True)
    b = open_postgres_backend(store_name, pg_dsn)
    try:
        with a.reembed_lock('reembed') as got_a:
            assert got_a is True
            with b.reembed_lock('reembed') as got_b:
                assert got_b is False
        with b.reembed_lock('reembed') as got_b2:
            assert got_b2 is True
    finally:
        a.close()
        b.close()
        with psycopg.connect(pg_dsn, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute(f'drop schema if exists {schema} cascade')


@pytest.mark.parametrize('lock_name', ['reembed_lock', 'swap_lock'])
def test_lock_connection_sets_client_tcp_keepalive(
        pg_dsn, monkeypatch, lock_name):
    """Verify each advisory-lock connection keeps TCP keepalive at 30s.

    Mutation: `reembed_lock` or `swap_lock` opening its connection
        without `keepalives=True`, or `_open_connection` dropping
        `keepalives_idle`, so a holder on a dead network path keeps
        the lock until the kernel default idle of hours runs out.
    Oracle: `TCP_KEEPIDLE` read from the lock connection's own client
        socket; the server's `show tcp_keepalives_idle` reports the
        server socket and reads the same either way.
    """
    store_name = 'pg_keepalive'
    schema = _store_schema(store_name)
    with psycopg.connect(pg_dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(f'drop schema if exists {schema} cascade')
    original = pg_mod._open_connection
    keepidle = []

    def spy(dsn: str, **kwargs: Any) -> psycopg.Connection:
        conn = original(dsn, **kwargs)
        sock = socket.socket(fileno=conn.pgconn.socket)
        try:
            keepidle.append(sock.getsockopt(
                socket.IPPROTO_TCP, socket.TCP_KEEPIDLE))
        finally:
            sock.detach()
        return conn

    backend = open_postgres_backend(store_name, pg_dsn, create=True)
    try:
        monkeypatch.setattr(pg_mod, '_open_connection', spy)
        lock = (backend.reembed_lock('reembed') if lock_name == 'reembed_lock'
                else backend.swap_lock())
        with lock as got:
            assert got is True
    finally:
        backend.close()
        with psycopg.connect(pg_dsn, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute(f'drop schema if exists {schema} cascade')
    assert keepidle == [30]


def test_read_stored_dim_distinguishes_absent_from_unreachable(
        pg_dsn, monkeypatch):
    """Verify _read_stored_dim tells an absent schema from an outage.

    None for an absent schema; BackendError, with the driver error as
    `__cause__`, for an unreachable server.

    Mutation: A handler that swallows every exception, so a connection outage
        reads as a fresh schema and the next fingerprint check passes on an
        unknown dimension.
    Oracle: A dropped schema for the None case and an unresolvable host name
        for the raise case.
    """
    schema = _store_schema('absent_store')
    with psycopg.connect(pg_dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(f'drop schema if exists {schema} cascade')
    assert _read_stored_dim(pg_dsn, 'absent_store') is None

    bad_dsn = 'postgresql://user@nonexistent.invalid:5432/x'
    with pytest.raises(BackendError) as caught:
        _read_stored_dim(bad_dsn, 'absent_store')
    assert isinstance(caught.value.__cause__, psycopg.OperationalError)


def test_read_only_open_leaves_a_dropped_index_dropped(_pg_store_backend):
    """Verify a read-only open runs no baseline schema statement.

    Mutation: the baseline `create index if not exists` run on a
        read-only open, so a branch's read of its parent rebuilds an
        index on the parent.
    Oracle: the catalog, after the index is dropped by name.
    """
    _, pg_dsn, store_name = _pg_store_backend
    index_name = f'idx_insights_created_{_store_schema(store_name)}'
    with psycopg.connect(pg_dsn, autocommit=True) as conn:
        conn.execute(f'drop index {_store_schema(store_name)}.{index_name}')

    open_postgres_backend(store_name, pg_dsn, read_only=True).close()

    with psycopg.connect(pg_dsn, autocommit=True) as conn:
        row = conn.execute(
            'select 1 from pg_class where relname = %s',
            (index_name,)).fetchone()
    assert row is None


def test_read_only_open_refuses_a_write(_pg_store_backend):
    """Verify a write through a read-only backend raises and changes nothing.

    Mutation: a read-only open handing back a writable connection, so
        an overlay bug writes branch work into the parent.
    Oracle: the server's read-only refusal, and the meta key read on a
        fresh connection.
    """
    _, pg_dsn, store_name = _pg_store_backend
    backend = open_postgres_backend(store_name, pg_dsn, read_only=True)

    try:
        with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
            backend.meta.set('probe', 'written')
    finally:
        backend.close()

    with psycopg.connect(pg_dsn, autocommit=True) as conn:
        row = conn.execute(
            f'select value from {_store_schema(store_name)}.meta'
            " where key = 'probe'").fetchone()
    assert row is None
