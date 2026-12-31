"""`memman migrate --to sqlite` (postgres -> sqlite) tests.

Verifies the postgres-to-sqlite migration orchestration: pg_dump
pre-flight, target-dir-absent guard, copy-to-tmp + atomic rename,
postgres schema archive, env-key flip, and
warn-only schema drop. Round-trip preservation of insight ids,
edge keys, and oplog ids (via `coalesce(legacy_id, id)`) is the
cornerstone test.
"""

import shutil
from datetime import datetime, timezone
from pathlib import Path

import pytest
from click.testing import CliRunner
from memman.cli import cli
from memman.embed.vector import serialize_vector
from memman.migrate import MigrateError
from memman.store.db import open_db, set_meta, store_dir
from memman.store.model import Insight, format_timestamp
from memman.store.node import insert_insight
from memman.store.postgres import PostgresMigrator, _store_schema
from memman.store.sqlite import SqliteMigrator

psycopg = pytest.importorskip('psycopg')

pytestmark = pytest.mark.postgres


def _seed_sqlite_store(data_dir: Path, store: str) -> Path:
    """Build a minimal SQLite store with one insight + one meta row.
    """
    sdir = store_dir(str(data_dir), store)
    db = open_db(sdir)
    try:
        ins = Insight(
            id=f'rb-{store}-1',
            content='reverse migrate test insight',
            updated_at=datetime.now(timezone.utc),
            deleted_at=None)
        insert_insight(db, ins)
        set_meta(db, 'embed_fingerprint',
                 '{"model":"voyage-3-lite","dim":512}')
    finally:
        db.close()
    return Path(sdir)


def _drop_schema(pg_dsn: str, store: str) -> None:
    schema = _store_schema(store)
    with psycopg.connect(pg_dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(f'drop schema if exists {schema} cascade')


def test_migrate_to_sqlite_round_trip(tmp_path, pg_dsn):
    """Verify a sqlite -> postgres -> sqlite round-trip keeps row counts.

    Mutation: the reverse gather or apply drops the insight or the meta rows.
    Oracle: one seeded insight, counted in the payload and the restored db.
    """

    store = 'rb_round'
    _seed_sqlite_store(tmp_path, store)
    _drop_schema(pg_dsn, store)
    try:
        source = store_dir(str(tmp_path), store)
        src_mig = SqliteMigrator(str(tmp_path))
        src_mig.preflight_source(store)
        payload = src_mig.gather(store)
        tgt_mig = PostgresMigrator(dsn=pg_dsn)
        tgt_mig.preflight_target(store)
        tgt_mig.apply(store, payload)
        shutil.rmtree(source)

        target = store_dir(str(tmp_path), store)
        rev_src = PostgresMigrator(dsn=pg_dsn)
        rev_src.preflight_source(store)
        rev_payload = rev_src.gather(store)
        rev_tgt = SqliteMigrator(str(tmp_path))
        rev_tgt.preflight_target(store)
        rev_tgt.apply(store, rev_payload)
        assert len(rev_payload.insights) == 1
        assert len(rev_payload.meta) >= 1

        db = open_db(target)
        try:
            actual = db.conn.execute(
                'select count(*) from insights').fetchone()[0]
            assert actual == 1
        finally:
            db.close()
    finally:
        _drop_schema(pg_dsn, store)


def test_migrate_to_sqlite_preserves_insight_ids(tmp_path, pg_dsn):
    """Verify an insight id survives the round-trip unchanged.

    Mutation: the reverse apply mints a fresh id instead of copying the id.
    Oracle: the literal id the seed helper wrote.
    """

    store = 'rb_ids'
    _seed_sqlite_store(tmp_path, store)
    _drop_schema(pg_dsn, store)
    try:
        source = store_dir(str(tmp_path), store)
        src_mig = SqliteMigrator(str(tmp_path))
        src_mig.preflight_source(store)
        payload = src_mig.gather(store)
        tgt_mig = PostgresMigrator(dsn=pg_dsn)
        tgt_mig.preflight_target(store)
        tgt_mig.apply(store, payload)
        shutil.rmtree(source)

        target = store_dir(str(tmp_path), store)
        rev_src = PostgresMigrator(dsn=pg_dsn)
        rev_src.preflight_source(store)
        rev_payload = rev_src.gather(store)
        rev_tgt = SqliteMigrator(str(tmp_path))
        rev_tgt.preflight_target(store)
        rev_tgt.apply(store, rev_payload)

        db = open_db(target)
        try:
            row = db.conn.execute(
                'select id from insights').fetchone()
            assert row[0] == f'rb-{store}-1'
        finally:
            db.close()
    finally:
        _drop_schema(pg_dsn, store)


def test_migrate_to_sqlite_preserves_oplog_legacy_ids(tmp_path, pg_dsn):
    """Verify restored oplog ids equal the original sqlite ids.

    Mutation: the reverse apply numbers oplog rows anew instead of using
        coalesce(legacy_id, id).
    Oracle: oplog ids read from the source db before the migration.
    """

    store = 'rb_oplog'
    _seed_sqlite_store(tmp_path, store)
    source = store_dir(str(tmp_path), store)
    db = open_db(source)
    try:
        db.conn.execute(
            "insert into oplog (operation, insight_id, detail, created_at)"
            " values ('insert', 'rb-X-1', 'seed', '2026-05-01T00:00:00Z')")
    finally:
        db.close()

    _drop_schema(pg_dsn, store)
    try:
        original_oplog_ids = []
        db = open_db(source)
        try:
            original_oplog_ids = [
                r[0] for r in db.conn.execute(
                    'select id from oplog order by id').fetchall()
                ]
        finally:
            db.close()

        src_mig = SqliteMigrator(str(tmp_path))
        src_mig.preflight_source(store)
        payload = src_mig.gather(store)
        tgt_mig = PostgresMigrator(dsn=pg_dsn)
        tgt_mig.preflight_target(store)
        tgt_mig.apply(store, payload)
        shutil.rmtree(source)

        target = store_dir(str(tmp_path), store)
        rev_src = PostgresMigrator(dsn=pg_dsn)
        rev_src.preflight_source(store)
        rev_payload = rev_src.gather(store)
        rev_tgt = SqliteMigrator(str(tmp_path))
        rev_tgt.preflight_target(store)
        rev_tgt.apply(store, rev_payload)

        db = open_db(target)
        try:
            restored_ids = [
                r[0] for r in db.conn.execute(
                    'select id from oplog order by id').fetchall()
                ]
        finally:
            db.close()
        assert restored_ids == original_oplog_ids
    finally:
        _drop_schema(pg_dsn, store)


_FIDELITY_ROW = {
    'id': 'rb-fid-1',
    'content': 'field fidelity round-trip subject',
    'summary': 'the summary text',
    'enrich_attempted_at': datetime(
        2026, 2, 3, 4, 5, 6, tzinfo=timezone.utc),
    'enriched_at': datetime(2026, 3, 4, 5, 6, 7, tzinfo=timezone.utc),
    'created_at': datetime(2026, 4, 5, 6, 7, 8, tzinfo=timezone.utc),
    'updated_at': datetime(2026, 5, 6, 7, 8, 9, tzinfo=timezone.utc),
    'deleted_at': None,
    'embedding_model': 'em-cccc',
    'queue_uuid': 'quuid-eeee',
    'replaced_by': 'rb-fid-successor',
    'author': 'author-ffff',
    'summary_model': 'sm-gggg',
    }


def _seed_fidelity_store(data_dir: Path, store: str) -> Path:
    """Write one insight whose every column carries a distinct value.
    """
    r = _FIDELITY_ROW
    sdir = store_dir(str(data_dir), store)
    db = open_db(sdir)
    try:
        db.conn.execute(
            'insert into insights ('
            ' id, content, summary,'
            ' enrich_attempted_at, enriched_at, created_at,'
            ' updated_at, deleted_at,'
            ' embedding_model, queue_uuid, replaced_by,'
            ' author, summary_model)'
            ' values (?, ?, ?, ?, ?, ?,'
            ' ?, ?, ?, ?, ?, ?, ?)',
            (r['id'], r['content'], r['summary'],
             format_timestamp(r['enrich_attempted_at']),
             format_timestamp(r['enriched_at']),
             format_timestamp(r['created_at']),
             format_timestamp(r['updated_at']), None,
             r['embedding_model'],
             r['queue_uuid'], r['replaced_by'],
             r['author'], r['summary_model']))
        db.conn.commit()
        set_meta(db, 'embed_fingerprint',
                 '{"model":"voyage-3-lite","dim":512}')
    finally:
        db.close()
    return Path(sdir)


def test_round_trip_preserves_every_insight_field(tmp_path, pg_dsn):
    """Verify each insight column survives sqlite -> postgres -> sqlite.

    Mutation: dropping or inserting a column in either migrator's
        `iter_for_swap` select or apply insert without moving the
        `r[N]` indices and the `idx` base offset with it, e.g.
        `enrich_attempted_at` landing in `enriched_at`, or a
        timestamp landing in `deleted_at` and soft-deleting the row.
    Oracle: `_FIDELITY_ROW`, hand-written with a different value in
        every column, compared field by field after the round-trip.
    """

    store = 'rb_fidelity'
    _seed_fidelity_store(tmp_path, store)
    _drop_schema(pg_dsn, store)
    try:
        source = store_dir(str(tmp_path), store)
        src_mig = SqliteMigrator(str(tmp_path))
        src_mig.preflight_source(store)
        payload = src_mig.gather(store)
        tgt_mig = PostgresMigrator(dsn=pg_dsn)
        tgt_mig.preflight_target(store)
        tgt_mig.apply(store, payload)
        shutil.rmtree(source)

        target = store_dir(str(tmp_path), store)
        rev_src = PostgresMigrator(dsn=pg_dsn)
        rev_src.preflight_source(store)
        rev_payload = rev_src.gather(store)
        rev_tgt = SqliteMigrator(str(tmp_path))
        rev_tgt.preflight_target(store)
        rev_tgt.apply(store, rev_payload)

        assert len(rev_payload.insights) == 1
        got = rev_payload.insights[0]
        for name, want in _FIDELITY_ROW.items():
            assert getattr(got, name) == want, (
                f'postgres gather returned {name}='
                f'{getattr(got, name)!r}, want {want!r}')

        db = open_db(target)
        try:
            row = db.conn.execute(
                'select content, summary,'
                ' enrich_attempted_at, enriched_at, created_at,'
                ' updated_at, deleted_at,'
                ' embedding_model, queue_uuid, replaced_by,'
                ' author, summary_model from insights where id = ?',
                (_FIDELITY_ROW['id'],)).fetchone()
        finally:
            db.close()
        r = _FIDELITY_ROW
        assert tuple(row) == (
            r['content'],
            r['summary'],
            '2026-02-03T04:05:06Z', '2026-03-04T05:06:07Z',
            '2026-04-05T06:07:08Z', '2026-05-06T07:08:09Z', None,
            r['embedding_model'],
            r['queue_uuid'], r['replaced_by'],
            r['author'], r['summary_model'])
    finally:
        _drop_schema(pg_dsn, store)


def test_postgres_gather_returns_embedding_as_floats(tmp_path, pg_dsn):
    """Verify postgres gather reads a stored embedding back as its floats.

    Mutation: `list(r[3])` on the pgvector 0.5 `Vector`, which has no
        `__iter__`, so gather raises TypeError on any embedded row.
    Oracle: hand-picked values exact in float32, written through sqlite.
    """

    store = 'rb_embed'
    want = [0.5, -0.25, 1.0, 0.125]
    ins = Insight(
        id='rb-embed-1',
        content='embedded row',
        updated_at=datetime.now(timezone.utc),
        deleted_at=None)
    db = open_db(store_dir(str(tmp_path), store))
    try:
        insert_insight(db, ins)
        db.conn.execute(
            'update insights set embedding = ? where id = ?',
            (serialize_vector(want), ins.id))
        db.conn.commit()
        set_meta(db, 'embed_fingerprint',
                 '{"model":"voyage-3-lite","dim":4}')
    finally:
        db.close()
    _drop_schema(pg_dsn, store)
    try:
        payload = SqliteMigrator(str(tmp_path)).gather(store)
        tgt_mig = PostgresMigrator(dsn=pg_dsn)
        tgt_mig.preflight_target(store)
        tgt_mig.apply(store, payload)

        rev_payload = PostgresMigrator(dsn=pg_dsn).gather(store)

        assert rev_payload.insights[0].embedding == want
    finally:
        _drop_schema(pg_dsn, store)


def test_migrate_to_sqlite_errors_when_schema_missing(tmp_path, pg_dsn):
    """Verify reverse migrate of a missing postgres schema raises MigrateError.

    Mutation: preflight_source accepts a missing schema.
    Oracle: MigrateError matching 'does not exist' after the schema is dropped.
    """

    store = 'rb_missing'
    _drop_schema(pg_dsn, store)
    rev_src = PostgresMigrator(dsn=pg_dsn)
    with pytest.raises(MigrateError, match='does not exist'):
        rev_src.preflight_source(store)


def test_migrate_to_sqlite_errors_when_fingerprint_missing(
        tmp_path, pg_dsn):
    """Verify a schema with no embed_fingerprint row raises MigrateError.

    Mutation: preflight_source skips the fingerprint check, so the migrated
        store carries no embed fingerprint.
    Oracle: a hand-built schema whose meta table is empty.
    """

    store = 'rb_nofp'
    schema = _store_schema(store)
    _drop_schema(pg_dsn, store)
    try:
        with psycopg.connect(pg_dsn, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute(f'create schema {schema}')
                cur.execute(
                    f'create table {schema}.meta'
                    ' (key text primary key, value text not null)')
                cur.execute(
                    f'create table {schema}.insights'
                    ' (id text primary key)')
                cur.execute(
                    f'create table {schema}.edges'
                    ' (source_id text, target_id text, edge_type text,'
                    '  primary key (source_id, target_id, edge_type))')
                cur.execute(
                    f'create table {schema}.oplog (id bigserial primary key)')
        rev_src = PostgresMigrator(dsn=pg_dsn)
        with pytest.raises(MigrateError, match='embed_fingerprint'):
            rev_src.preflight_source(store)
    finally:
        _drop_schema(pg_dsn, store)


def test_migrate_cli_to_sqlite_archives_dump_and_drops_schema(
        tmp_path, env_file, pg_dsn):
    """Verify the CLI reverse migrate archives, drops the schema, flips env.

    Mutation: the dump is not archived, the schema is not dropped, or the
        env row keeps pointing at postgres.
    Oracle: the archive file, a pg_namespace query, and the env file text.
    """

    store = 'rb_cli_full'
    data_dir = tmp_path / 'memman'
    _seed_sqlite_store(data_dir, store)
    _drop_schema(pg_dsn, store)
    try:
        source = store_dir(str(data_dir), store)
        src_mig = SqliteMigrator(str(data_dir))
        src_mig.preflight_source(store)
        payload = src_mig.gather(store)
        tgt_mig = PostgresMigrator(dsn=pg_dsn)
        tgt_mig.preflight_target(store)
        tgt_mig.apply(store, payload)
        shutil.rmtree(source)
        env_file('MEMMAN_BACKEND_' + store, 'postgres')
        env_file('MEMMAN_POSTGRES_DSN_' + store, pg_dsn)

        runner = CliRunner()
        result = runner.invoke(
            cli, [
                '--data-dir', str(data_dir),
                'migrate', '--to', 'sqlite',
                '--store', store, '--yes'],
            catch_exceptions=False)
        assert result.exit_code == 0, result.output
        assert '(verified)' in result.output
        assert 'Archived postgres schema' in result.output
        assert f'MEMMAN_BACKEND_{store}=sqlite' in result.output

        archive_root = data_dir / 'archive' / store
        slots = sorted(archive_root.iterdir())
        assert len(slots) == 1
        dump = slots[0] / 'dump.pgdump'
        assert dump.exists()
        assert dump.stat().st_size > 0

        env_text = (data_dir / 'env').read_text()
        assert f'MEMMAN_BACKEND_{store}=sqlite' in env_text
        assert f'MEMMAN_POSTGRES_DSN_{store}=' not in env_text
        assert (data_dir / 'data' / store / 'memman.db').exists()

        schema = _store_schema(store)
        with psycopg.connect(pg_dsn, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    'select 1 from pg_namespace where nspname = %s',
                    (schema,))
                assert cur.fetchone() is None
    finally:
        _drop_schema(pg_dsn, store)


def test_migrate_cli_to_sqlite_refuses_a_short_copy(
        tmp_path, env_file, pg_dsn, monkeypatch):
    """Verify a SQLite copy one oplog row short stops the migration.

    Mutation: printing "(verified)" with no count of the new store, or
        counting after the env key moved.
    Oracle: a wrapped apply that deletes one of two oplog rows, the env
        file text, the absent target directory and the rows left on
        Postgres.
    """
    store = 'rb_short_copy'
    data_dir = tmp_path / 'memman'
    source = _seed_sqlite_store(data_dir, store)
    db = open_db(str(source))
    try:
        for detail in ('first', 'second'):
            db.conn.execute(
                'insert into oplog (operation, insight_id, detail,'
                ' created_at) values (?, ?, ?, ?)',
                ('add', f'rb-{store}-1', detail, '2026-01-01T00:00:00Z'))
        db.conn.commit()
    finally:
        db.close()
    _drop_schema(pg_dsn, store)
    real_apply = SqliteMigrator.apply

    def short_apply(self, store_arg, payload):
        real_apply(self, store_arg, payload)
        copied = open_db(store_dir(self.data_dir, store_arg))
        try:
            copied.conn.execute("delete from oplog where detail = 'second'")
            copied.conn.commit()
        finally:
            copied.close()

    try:
        payload = SqliteMigrator(str(data_dir)).gather(store)
        PostgresMigrator(dsn=pg_dsn).apply(store, payload)
        shutil.rmtree(source)
        env_file('MEMMAN_BACKEND_' + store, 'postgres')
        env_file('MEMMAN_POSTGRES_DSN_' + store, pg_dsn)
        monkeypatch.setattr(SqliteMigrator, 'apply', short_apply)

        result = CliRunner().invoke(
            cli, [
                '--data-dir', str(data_dir),
                'migrate', '--to', 'sqlite',
                '--store', store, '--yes'],
            catch_exceptions=False)

        assert result.exit_code == 1, result.output
        assert 'oplog: source=2 dest=1' in result.output
        env_text = (data_dir / 'env').read_text()
        assert f'MEMMAN_BACKEND_{store}=postgres' in env_text
        assert not source.exists()
        assert not list(data_dir.glob('migrate-*'))
        kept = PostgresMigrator(dsn=pg_dsn).gather(store)
        assert len(kept.oplog) == 2
    finally:
        _drop_schema(pg_dsn, store)


def test_migrate_cli_to_sqlite_errors_when_pg_dump_missing(
        tmp_path, env_file, pg_dsn, monkeypatch):
    """Verify a reverse migrate without pg_dump fails with an install hint.

    Mutation: the pg_dump gate is dropped, so the migrate runs with no dump.
    Oracle: shutil.which stubbed to None; output names postgresql-client and
        no target data dir exists.
    """

    store = 'rb_nopgdump'
    data_dir = tmp_path / 'memman'
    _seed_sqlite_store(data_dir, store)
    _drop_schema(pg_dsn, store)
    try:
        source = store_dir(str(data_dir), store)
        src_mig = SqliteMigrator(str(data_dir))
        src_mig.preflight_source(store)
        payload = src_mig.gather(store)
        tgt_mig = PostgresMigrator(dsn=pg_dsn)
        tgt_mig.preflight_target(store)
        tgt_mig.apply(store, payload)
        shutil.rmtree(source)
        env_file('MEMMAN_BACKEND_' + store, 'postgres')
        env_file('MEMMAN_POSTGRES_DSN_' + store, pg_dsn)

        real_which = shutil.which

        def fake_which(name, *args, **kwargs):
            if name == 'pg_dump':
                return None
            return real_which(name, *args, **kwargs)

        monkeypatch.setattr('shutil.which', fake_which)

        runner = CliRunner()
        result = runner.invoke(
            cli, [
                '--data-dir', str(data_dir),
                'migrate', '--to', 'sqlite',
                '--store', store, '--yes'],
            catch_exceptions=False)
        assert result.exit_code != 0
        assert 'pg_dump' in result.output
        assert 'postgresql-client' in result.output
        assert (data_dir / 'data' / store).exists() is False
    finally:
        _drop_schema(pg_dsn, store)


def test_migrate_cli_to_postgres_errors_when_pg_dump_missing(
        tmp_path, env_file, pg_dsn, monkeypatch):
    """Verify a forward migrate also fails at entry without pg_dump.

    Mutation: the pg_dump gate covers only the reverse direction.
    Oracle: shutil.which stubbed to None; output names postgresql-client.
    """

    store = 'fwd_nopgdump'
    data_dir = tmp_path / 'memman'
    _seed_sqlite_store(data_dir, store)

    real_which = shutil.which

    def fake_which(name, *args, **kwargs):
        if name == 'pg_dump':
            return None
        return real_which(name, *args, **kwargs)

    monkeypatch.setattr('shutil.which', fake_which)
    env_file('MEMMAN_DEFAULT_POSTGRES_DSN', pg_dsn)

    runner = CliRunner()
    result = runner.invoke(
        cli, [
            '--data-dir', str(data_dir),
            'migrate', '--to', 'postgres',
            '--store', store, '--yes'],
        catch_exceptions=False)
    assert result.exit_code != 0
    assert 'pg_dump' in result.output
    assert 'postgresql-client' in result.output


def test_migrate_cli_to_sqlite_refuses_when_target_dir_exists(
        tmp_path, env_file, pg_dsn):
    """Verify a reverse migrate refuses to overwrite an existing data/<store>/.

    Mutation: the target-dir guard is dropped, so the existing db is replaced.
    Oracle: nonzero exit and 'already exists' in the output.
    """

    store = 'rb_target_exists'
    data_dir = tmp_path / 'memman'
    _seed_sqlite_store(data_dir, store)
    _drop_schema(pg_dsn, store)
    try:
        src_mig = SqliteMigrator(str(data_dir))
        src_mig.preflight_source(store)
        payload = src_mig.gather(store)
        tgt_mig = PostgresMigrator(dsn=pg_dsn)
        tgt_mig.preflight_target(store)
        tgt_mig.apply(store, payload)
        env_file('MEMMAN_BACKEND_' + store, 'postgres')
        env_file('MEMMAN_POSTGRES_DSN_' + store, pg_dsn)

        runner = CliRunner()
        result = runner.invoke(
            cli, [
                '--data-dir', str(data_dir),
                'migrate', '--to', 'sqlite',
                '--store', store, '--yes'],
            catch_exceptions=False)
        assert result.exit_code != 0
        assert 'already exists' in result.output
    finally:
        _drop_schema(pg_dsn, store)


def test_migrate_cli_to_sqlite_warns_when_already_sqlite(
        tmp_path, env_file, pg_dsn):
    """Verify --to sqlite on a sqlite-routed store warns and exits 0.

    Mutation: the routing check is dropped, so the migrate runs or errors.
    Oracle: exit code 0 and 'already on sqlite' in the output.
    """

    store = 'rb_already_sqlite'
    data_dir = tmp_path / 'memman'
    _seed_sqlite_store(data_dir, store)

    runner = CliRunner()
    result = runner.invoke(
        cli, [
            '--data-dir', str(data_dir),
            'migrate', '--to', 'sqlite',
            '--store', store, '--yes'],
        catch_exceptions=False)
    assert result.exit_code == 0, result.output
    assert 'already on sqlite' in result.output


def test_migrate_cli_to_postgres_warns_when_already_postgres(
        tmp_path, env_file, pg_dsn):
    """Verify --to postgres on a postgres-routed store warns and exits 0.

    Mutation: the routing check is dropped, so the migrate runs or errors.
    Oracle: exit code 0 and 'already on postgres' in the output.
    """

    store = 'rb_already_pg'
    data_dir = tmp_path / 'memman'
    _seed_sqlite_store(data_dir, store)
    _drop_schema(pg_dsn, store)
    try:
        source = store_dir(str(data_dir), store)
        src_mig = SqliteMigrator(str(data_dir))
        src_mig.preflight_source(store)
        payload = src_mig.gather(store)
        tgt_mig = PostgresMigrator(dsn=pg_dsn)
        tgt_mig.preflight_target(store)
        tgt_mig.apply(store, payload)
        shutil.rmtree(source)
        env_file('MEMMAN_BACKEND_' + store, 'postgres')
        env_file('MEMMAN_POSTGRES_DSN_' + store, pg_dsn)

        runner = CliRunner()
        result = runner.invoke(
            cli, [
                '--data-dir', str(data_dir),
                'migrate', '--to', 'postgres',
                '--store', store, '--yes'],
            catch_exceptions=False)
        assert result.exit_code == 0, result.output
        assert 'already on postgres' in result.output
    finally:
        _drop_schema(pg_dsn, store)


def test_migrate_cli_to_sqlite_drop_failure_is_warn_only(
        tmp_path, env_file, pg_dsn, monkeypatch):
    """Verify a schema-drop failure warns and the migrate still succeeds.

    Mutation: the drop exception propagates and aborts after the data moved.
    Oracle: exit 0, the warning text, the restored db, and the flipped env row.
    """

    store = 'rb_dropfail'
    data_dir = tmp_path / 'memman'
    _seed_sqlite_store(data_dir, store)
    _drop_schema(pg_dsn, store)
    try:
        source = store_dir(str(data_dir), store)
        src_mig = SqliteMigrator(str(data_dir))
        src_mig.preflight_source(store)
        payload = src_mig.gather(store)
        tgt_mig = PostgresMigrator(dsn=pg_dsn)
        tgt_mig.preflight_target(store)
        tgt_mig.apply(store, payload)
        shutil.rmtree(source)
        env_file('MEMMAN_BACKEND_' + store, 'postgres')
        env_file('MEMMAN_POSTGRES_DSN_' + store, pg_dsn)

        def fake_drop(*args, **kwargs):
            raise RuntimeError('simulated drop failure')

        monkeypatch.setattr(
            'memman.store.postgres.drop_postgres_store', fake_drop)

        runner = CliRunner()
        result = runner.invoke(
            cli, [
                '--data-dir', str(data_dir),
                'migrate', '--to', 'sqlite',
                '--store', store, '--yes'],
            catch_exceptions=False)
        assert result.exit_code == 0, result.output
        assert 'failed to drop postgres schema' in result.output
        assert (data_dir / 'data' / store / 'memman.db').exists()

        env_text = (data_dir / 'env').read_text()
        assert f'MEMMAN_BACKEND_{store}=sqlite' in env_text
    finally:
        _drop_schema(pg_dsn, store)


def test_migrate_to_postgres_explicit_flag_matches_default(
        tmp_path, env_file, pg_dsn):
    """Verify --to postgres behaves like the flagless default.

    Mutation: the --to value is ignored or mapped to the wrong direction.
    Oracle: '(verified)' and the postgres env row in the output.
    """

    store = 'rb_explicit_pg'
    data_dir = tmp_path / 'memman'
    _seed_sqlite_store(data_dir, store)
    env_file('MEMMAN_DEFAULT_POSTGRES_DSN', pg_dsn)
    _drop_schema(pg_dsn, store)
    try:
        runner = CliRunner()
        result = runner.invoke(
            cli, [
                '--data-dir', str(data_dir),
                'migrate', '--to', 'postgres',
                '--store', store, '--yes'],
            catch_exceptions=False)
        assert result.exit_code == 0, result.output
        assert '(verified)' in result.output
        assert f'MEMMAN_BACKEND_{store}=postgres' in result.output
    finally:
        _drop_schema(pg_dsn, store)


def test_postgres_preflight_source_refuses_a_store_mid_swap(
        tmp_path, pg_dsn):
    """Verify a Postgres store with an embed swap in flight is refused.

    Mutation: dropping the swap check from the Postgres
        `preflight_source`, so a migrate back to SQLite restarts the
        swap with its cursor reset.
    Oracle: `embed_swap_state` set in the schema's meta table, as
        `run_swap` leaves it until cutover.
    """

    store = 'rb_mid_swap'
    _seed_sqlite_store(tmp_path, store)
    _drop_schema(pg_dsn, store)
    try:
        src_mig = SqliteMigrator(str(tmp_path))
        payload = src_mig.gather(store)
        tgt_mig = PostgresMigrator(dsn=pg_dsn)
        tgt_mig.preflight_target(store)
        tgt_mig.apply(store, payload)
        schema = _store_schema(store)
        with psycopg.connect(pg_dsn, autocommit=True) as conn:
            conn.execute(
                f'insert into {schema}.meta (key, value)'
                " values ('embed_swap_state', 'backfilling')")
        with pytest.raises(MigrateError, match='embed swap'):
            tgt_mig.preflight_source(store)
    finally:
        _drop_schema(pg_dsn, store)
