"""Driver errors must reach callers as `BackendError`.

memman's contract is that a backend raises `BackendError` and the CLI
catches it.

Translating inside `_connection` covers every statement run in its
scope. A caller that branches on a driver type nests its handler at
the statement -- `_read_stored_dim` returns None when the schema is
absent -- which runs first and keeps that branch intact.
"""

import traceback

import pytest
from memman.migrate import MigrateError, preflight
from memman.store.errors import BackendError

psycopg = pytest.importorskip('psycopg')

from memman.store import postgres as pg  # noqa: E402

DEAD_DSN = 'postgresql://u:p@127.0.0.1:1/nodb'
MALFORMED_DSNS = [
    'postgresql://u:SECRET%zz@127.0.0.1:1/nodb',
    'postgresql://u:SE@SECRET@127.0.0.1:1/nodb',
    'postgresql://u:Ab@SECRET/pW@127.0.0.1:1/nodb',
    'postgresql://u:HU?SH@SECRET@127.0.0.1:1/nodb',
    'host=127.0.0.1 port=SECRET',
    ]


def test_connection_scope_translates_a_statement_error(monkeypatch):
    """A statement that fails inside the block becomes BackendError.

    The connection must succeed first, or the error comes from
    `_open_connection` and this never exercises the scope at all.

    Mutation: dropping `_connection`'s `except _psycopg.Error`
    clause, so the driver error escapes the scope untranslated.
    Oracle: `BackendError` out of a block whose statement raised
    `psycopg.OperationalError`, with `__cause__` preserved.
    """
    class _Conn:
        def close(self):
            pass

    monkeypatch.setattr(pg, '_open_connection', lambda *a, **kw: _Conn())

    with pytest.raises(BackendError) as caught, pg._connection(DEAD_DSN):
        raise psycopg.OperationalError('statement blew up')

    assert isinstance(caught.value.__cause__, psycopg.OperationalError)


def test_read_stored_dim_translates_a_non_missing_schema_error(
        monkeypatch):
    """Only "schema absent" is special-cased; other errors translate.

    A block-wide `translate=False` would let every driver error out
    raw: a permission failure on `meta` would reach
    `open_postgres_backend` as a psycopg exception, past the CLI's
    `except BackendError`.

    Mutation: widening the statement handler to `psycopg.Error`, or
    restoring a block-wide opt-out.
    Oracle: `InsufficientPrivilege` from the statement arrives as
    `BackendError`, while `UndefinedTable` still yields None.
    """
    class _Cur:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, *a, **kw):
            raise psycopg.errors.InsufficientPrivilege('denied')

    class _Conn:
        def cursor(self):
            return _Cur()

        def close(self):
            pass

    monkeypatch.setattr(pg, '_open_connection', lambda *a, **kw: _Conn())

    with pytest.raises(BackendError):
        pg._read_stored_dim(DEAD_DSN, 'shop')


def test_read_stored_dim_still_returns_none_for_a_missing_schema(
        monkeypatch):
    """The branching caller keeps its documented None result.

    `_read_stored_dim` returns None when the schema does not
    exist, which it detects by catching `psycopg.errors.UndefinedTable`
    around its `_connection` block.

    Mutation: moving the handler from the statement to around the
    block, where `_connection` translates first and the probe raises
    instead of reporting "no schema".
    Oracle: a stubbed connection raising UndefinedTable yields None.
    """
    class _Cur:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, *a, **kw):
            raise psycopg.errors.UndefinedTable('no such table')

    class _Conn:
        def cursor(self):
            return _Cur()

        def close(self):
            pass

    monkeypatch.setattr(
        pg, '_open_connection', lambda *a, **kw: _Conn())

    assert pg._read_stored_dim(DEAD_DSN, 'shop') is None


def test_connect_failure_outside_a_scope_translates():
    """`_open_connection` translates a refused connection too.

    The lock-holding paths call it directly rather than through
    `_connection`, so an unreachable server there would still raise a
    driver error.

    Mutation: wrapping only `_connection` and leaving
    `_open_connection` raw.
    Oracle: `pytest.raises(BackendError)` against a closed port.
    """
    with pytest.raises(BackendError):
        pg._open_connection(DEAD_DSN, autocommit=True)


def test_open_postgres_backend_reports_a_dead_server_as_backend_error():
    """The public entry point an operator hits is covered end to end.

    Mutation: translating only in helpers that this path does not
    use, leaving `memman --store X status` on a down server as a
    traceback.
    Oracle: `pytest.raises(BackendError)` opening a store against a
    closed port.
    """
    with pytest.raises(BackendError):
        pg.open_postgres_backend('shop', DEAD_DSN)


@pytest.mark.parametrize('dsn', MALFORMED_DSNS)
def test_open_connection_withholds_a_malformed_dsn_password(dsn):
    """A DSN that fails to parse keeps its password out of the error.

    Mutation: carrying the driver text into the `BackendError` message
    or its cause for any of the three cases, or dropping the host or
    port check.
    Oracle: libpq quotes back an invalid percent-encoded password, a
    host holding part of a password with an unescaped `@`, and a
    non-integer port, so `SECRET` appears in the driver text of each.
    """
    with pytest.raises(BackendError) as caught:
        pg._open_connection(dsn)
    rendered = ''.join(traceback.format_exception(caught.value))
    assert 'SECRET' not in rendered


@pytest.mark.parametrize('dsn', MALFORMED_DSNS)
def test_migrate_preflight_withholds_a_malformed_dsn_password(dsn):
    """`memman migrate` keeps a malformed DSN's password out of its error.

    Mutation: carrying the driver text into the `MigrateError` message
    or its cause, or skipping the DSN check before connecting.
    Oracle: the libpq quotes of the `_open_connection` test.
    """
    with pytest.raises(MigrateError) as caught:
        preflight(dsn)
    rendered = ''.join(traceback.format_exception(caught.value))
    assert 'SECRET' not in rendered


@pytest.mark.parametrize('dsn', [
    'postgresql://u:pw@h1:5432,h2:5433/db',
    'postgresql://u:pw@[::1]:5432/db',
    'postgresql://u%40corp:pw@h/db',
    'postgresql://u:pw@h/db?options=-c%20x@y',
    'postgresql://u:p?w@h/db',
    'postgresql:///db?host=/var/run/postgresql',
    "host=a,b port=' 5432,+5433' password=p@s@s",
    ])
def test_dsn_parses_accepts_a_dsn_libpq_connects_with(dsn):
    """The DSN check passes every shape libpq accepts.

    Mutation: counting `@` past the `?` or in key=value form, or a
    port pattern that refuses the spaces and sign libpq allows.
    Oracle: hand-picked DSNs libpq parses into a usable host and port.
    """
    assert pg._dsn_parses(dsn)
