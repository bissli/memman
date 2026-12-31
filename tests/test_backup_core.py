"""Unit tests for memman.backup core (snapshot, bundle, restore).
"""

import json
import os
import sqlite3
import tarfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import memman.backup as backup_mod
import pytest
from memman import config
from memman.backup import BACKUP_FORMAT_VERSION, build_bundle, restore
from memman.backup import run_backup, snapshot_sqlite
from memman.embed.fingerprint import Fingerprint, write_fingerprint
from memman.queue import enqueue, queue_db, queue_db_path
from memman.setup.scheduler import _write_env_keys
from memman.store.db import read_active, store_dir, write_active
from memman.store.sqlite import open_sqlite_backend
from tests.conftest import make_insight

_FP = Fingerprint('voyage-3-lite', 512)


def _data_dir() -> str:
    return os.environ['MEMMAN_DATA_DIR']


def _seed_store(data_dir: str, store: str = 'default', n: int = 3) -> None:
    """Materialize a sqlite store with a fingerprint and `n` insights.
    """
    backend = open_sqlite_backend(store, data_dir, create=True)
    write_fingerprint(backend, _FP)
    for i in range(n):
        backend.nodes.insert(
            make_insight(id=f'{store}-{i}', content=f'memory {i}'))
    backend.close()
    write_active(data_dir, store)


def _stub_tool(tmp_path, monkeypatch, name, body):
    """Put a shell script called `name` first on PATH.
    """
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    tool = bin_dir / name
    tool.write_text(f'#!/bin/sh\n{body}\n')
    tool.chmod(0o755)
    monkeypatch.setenv('PATH', f'{bin_dir}{os.pathsep}{os.environ["PATH"]}')


class TestSnapshotSqlite:
    """Online sqlite snapshot fidelity.
    """

    def test_row_count_parity(self):
        """The snapshot copy has the same insight count as the source.

        Mutation: snapshot_sqlite copying an empty or partial database.
        Oracle: row count of three inserted insights.
        """
        data_dir = _data_dir()
        _seed_store(data_dir, 'default', n=3)
        dst = Path(data_dir) / 'snap.db'
        snapshot_sqlite('default', data_dir, dst)
        conn = sqlite3.connect(str(dst))
        count = conn.execute('select count(*) from insights').fetchone()[0]
        conn.close()
        assert count == 3

    def test_succeeds_with_open_writer_connection(self):
        """Snapshot works while a live backend connection stays open.

        Mutation: opening the source read-write, or failing while a writer
            holds the db.
        Oracle: the row inserted through the still-open backend appears in the
            copy.
        """
        data_dir = _data_dir()
        backend = open_sqlite_backend('default', data_dir, create=True)
        write_fingerprint(backend, _FP)
        backend.nodes.insert(make_insight(id='a', content='live'))
        write_active(data_dir, 'default')
        dst = Path(data_dir) / 'snap_live.db'
        snapshot_sqlite('default', data_dir, dst)
        backend.close()
        conn = sqlite3.connect(str(dst))
        count = conn.execute('select count(*) from insights').fetchone()[0]
        conn.close()
        assert count == 1


class TestBuildBundle:
    """Bundle assembly: atomicity, contents, secret exclusion.
    """

    def test_atomic_and_complete(self, tmp_path):
        """A successful bundle leaves no staging and holds every member.

        Mutation: build_bundle leaving files in .memman-incoming, omitting a
            member, or copying the -wal/-shm side files.
        Oracle: member names read back from the tar, and an empty staging
            directory.
        """
        data_dir = _data_dir()
        _seed_store(data_dir, 'default', n=2)
        target = tmp_path / 'archive'
        result = build_bundle(data_dir, str(target))
        bundle = Path(result['bundle'])
        assert bundle.exists()
        incoming = target / '.memman-incoming'
        assert list(incoming.iterdir()) == []
        with tarfile.open(bundle) as tar:
            names = set(tar.getnames())
        assert './manifest.json' in names
        assert './env.nonsecret' in names
        assert './stores/default/memman.db' in names
        assert not any(n.endswith(('-wal', '-shm')) for n in names)

    def test_secret_keys_excluded(self, tmp_path, env_file):
        """env.nonsecret keeps per-store backend but strips every secret.

        Mutation: is_secret passing a per-store DSN or the default DSN into
            env.nonsecret.
        Oracle: absent secret keys and the present sqlite backend key in the
            env text.
        """
        data_dir = _data_dir()
        _seed_store(data_dir, 's1', n=1)
        env_file('MEMMAN_BACKEND_s1', 'sqlite')
        env_file('MEMMAN_POSTGRES_DSN_s1', 'postgresql://u:pw@h/db')
        env_file('MEMMAN_DEFAULT_POSTGRES_DSN', 'postgresql://u:pw@h/default')
        target = tmp_path / 'archive_sec'
        result = build_bundle(data_dir, str(target))
        with tarfile.open(result['bundle']) as tar:
            env_text = tar.extractfile('./env.nonsecret').read().decode()
        assert 'MEMMAN_BACKEND_s1=sqlite' in env_text
        assert 'MEMMAN_POSTGRES_DSN_s1' not in env_text
        assert 'MEMMAN_DEFAULT_POSTGRES_DSN' not in env_text
        assert 'MEMMAN_API_KEY' not in env_text

    def test_partial_store_failure_does_not_abort(self, tmp_path, monkeypatch):
        """A failing store snapshot is marked failed; the bundle completes.

        Mutation: the per-store except clause removed, so one snapshot error
            aborts the bundle.
        Oracle: a stub snapshot raising for one store; the other store status
            is ok.
        """
        data_dir = _data_dir()
        _seed_store(data_dir, 'good', n=2)
        _seed_store(data_dir, 'bad', n=1)
        real = backup_mod.snapshot_sqlite

        def flaky(store, dd, dst):
            if store == 'bad':
                raise RuntimeError('disk full')
            real(store, dd, dst)

        monkeypatch.setattr(backup_mod, 'snapshot_sqlite', flaky)
        result = build_bundle(data_dir, str(tmp_path / 'archive_partial'))
        by_name = {e['name']: e for e in result['stores']}
        assert by_name['good']['status'] == 'ok'
        assert by_name['bad']['status'] == 'failed'
        assert 'disk full' in by_name['bad']['error']
        assert Path(result['bundle']).exists()

    def test_unreachable_postgres_store_is_marked_failed(
            self, tmp_path, env_file):
        """A store on an unreachable server gets a failed entry.

        Mutation: bundling only what list_stores returns, which omits a
            store whose server does not answer.
        Oracle: a backend key naming the store, and a DSN on a closed port.
        """
        data_dir = _data_dir()
        _seed_store(data_dir, 'local', n=1)
        env_file('MEMMAN_BACKEND_remote', 'postgres')
        env_file(
            'MEMMAN_POSTGRES_DSN_remote', 'postgresql://u:hush@127.0.0.1:1/db')
        result = build_bundle(data_dir, str(tmp_path / 'archive_pg'))
        by_name = {e['name']: e for e in result['stores']}
        assert by_name['local']['status'] == 'ok'
        assert by_name['remote']['status'] == 'failed'
        assert by_name['remote']['error']
        assert 'hush' not in by_name['remote']['error']

    def test_dump_error_withholds_the_dsn_password(
            self, tmp_path, monkeypatch, env_file, caplog):
        """A pg_dump that quotes the DSN back leaks none of it.

        Mutation: running pg_dump on a DSN with an unencoded `@` in its
            password, whose stderr names part of the password as a host.
        Oracle: a stub pg_dump that prints its arguments; no part of the
            password in the entry, the bundle's manifest or the log.
        """
        pytest.importorskip('psycopg')
        data_dir = _data_dir()
        _seed_store(data_dir, 'remote', n=1)
        env_file('MEMMAN_BACKEND_remote', 'postgres')
        env_file(
            'MEMMAN_POSTGRES_DSN_remote',
            'postgresql://u:HUSH@SECRET@127.0.0.1:1/db')
        _stub_tool(tmp_path, monkeypatch, 'pg_dump', 'echo "$@" >&2; exit 1')
        result = build_bundle(data_dir, str(tmp_path / 'archive_pw'))
        with tarfile.open(result['bundle'], 'r:gz') as tar:
            manifest = tar.extractfile('./manifest.json').read().decode()
        entry = {e['name']: e for e in result['stores']}['remote']
        assert entry['status'] == 'failed'
        for text in (entry['error'], manifest, caplog.text):
            assert 'HUSH' not in text
            assert 'SECRET' not in text

    def test_postgres_store_that_is_gone_gets_no_entry(
            self, tmp_path, monkeypatch, env_file):
        """A leftover backend key for a dropped store adds no entry.

        Mutation: marking every keyed store that list_stores omits as
            failed, so one stale key makes each bundle partial.
        Oracle: a stub store_exists that answers False.
        """
        data_dir = _data_dir()
        _seed_store(data_dir, 'local', n=1)
        env_file('MEMMAN_BACKEND_gone', 'postgres')
        monkeypatch.setattr(
            backup_mod.factory, 'store_exists', lambda store, dd: False)
        result = build_bundle(data_dir, str(tmp_path / 'archive_gone'))
        assert [e['name'] for e in result['stores']] == ['local']

    def test_another_hosts_store_gets_no_entry(self, tmp_path, monkeypatch):
        """A store another host keeps on a shared server adds no entry.

        Mutation: snapshotting every listed name, so a schema with no key
            here resolves to SQLite and fails each run.
        Oracle: a stub list_stores naming a store with no directory here.
        """
        data_dir = _data_dir()
        _seed_store(data_dir, 'local', n=1)
        monkeypatch.setattr(
            backup_mod.factory, 'list_stores', lambda dd: ['local', 'other'])
        result = build_bundle(data_dir, str(tmp_path / 'archive_other'))
        assert [e['name'] for e in result['stores']] == ['local']

    def test_queue_captured_and_restored(self, tmp_path):
        """Pending queue rows are snapshotted into the bundle and restored.

        Mutation: skipping queue.db in the bundle, or restore not copying it
            back.
        Oracle: pending count of one in the manifest and in the restored queue
            table.
        """
        data_dir = _data_dir()
        _seed_store(data_dir, 'default', n=1)
        with queue_db(data_dir) as conn:
            enqueue(conn, 'default', 'a pending memory')
        target = tmp_path / 'archive_q'
        result = build_bundle(data_dir, str(target))
        with tarfile.open(result['bundle']) as tar:
            assert './queue.db' in tar.getnames()
        manifest = json.loads(next(target.glob('*.manifest.json')).read_text())
        assert manifest['queue_pending'] == 1

        fresh = str(tmp_path / 'fresh_q')
        res = restore(result['bundle'], fresh)
        assert res['queue_restored'] is True
        conn = sqlite3.connect(queue_db_path(fresh))
        pending = conn.execute(
            "select count(*) from queue where status = 'pending'").fetchone()[0]
        conn.close()
        assert pending == 1

    def test_queue_snapshotted_before_stores(self, tmp_path, monkeypatch):
        """queue.db is copied before any store db, for loss safety.

        Mutation: moving the queue copy after the store loop, so a done row
            could outrun its insight.
        Oracle: copy order recorded by a spy on _online_copy.
        """
        data_dir = _data_dir()
        _seed_store(data_dir, 'default', n=1)
        with queue_db(data_dir) as conn:
            enqueue(conn, 'default', 'pending')
        order: list = []
        real = backup_mod._online_copy

        def recording(src, dst):
            order.append(Path(dst).name)
            real(src, dst)

        monkeypatch.setattr(backup_mod, '_online_copy', recording)
        build_bundle(data_dir, str(tmp_path / 'archive_ord'))
        assert order[0] == 'queue.db'
        assert 'memman.db' in order[1:]

    def test_host_local_backup_keys_excluded(self, tmp_path, env_file):
        """BACKUP_CRON, TARGET and KEEP are host-local and stay out of the bundle.

        Mutation: _HOST_LOCAL_KEYS losing a key, so a restore adopts the source
            host schedule.
        Oracle: absent key names in env.nonsecret text.
        """
        data_dir = _data_dir()
        _seed_store(data_dir, 'default', n=1)
        env_file('MEMMAN_BACKUP_CRON', '0 3 * * *')
        env_file('MEMMAN_BACKUP_TARGET', '/some/host/path')
        env_file('MEMMAN_BACKUP_KEEP', '5')
        result = build_bundle(data_dir, str(tmp_path / 'archive_hl'))
        with tarfile.open(result['bundle']) as tar:
            env_text = tar.extractfile('./env.nonsecret').read().decode()
        assert 'MEMMAN_BACKUP_CRON' not in env_text
        assert 'MEMMAN_BACKUP_TARGET' not in env_text
        assert 'MEMMAN_BACKUP_KEEP' not in env_text

    def test_manifest_records_parseable_fingerprint(self, tmp_path):
        """The manifest's per-store fingerprint parses back to a Fingerprint.

        Mutation: recording no fingerprint, or a string Fingerprint.from_json
            rejects.
        Oracle: the fingerprint written by the seed helper, dim 512.
        """
        data_dir = _data_dir()
        _seed_store(data_dir, 'default', n=1)
        target = tmp_path / 'archive_fp'
        build_bundle(data_dir, str(target))
        sidecar = next(target.glob('*.manifest.json'))
        manifest = json.loads(sidecar.read_text())
        entry = manifest['stores'][0]
        assert entry['backend'] == 'sqlite'
        assert Fingerprint.from_json(entry['embed_fingerprint']).dim == 512


class TestRunBackup:
    """Pruning after a run whose snapshot failed.
    """

    @pytest.mark.parametrize('failure', ['store', 'queue'])
    def test_partial_bundles_never_push_out_whole_ones(
            self, tmp_path, monkeypatch, env_file, failure):
        """Verify keep whole bundles and keep partial ones survive.

        Mutation: pruning by age alone, which leaves no bundle that holds
            the failing store or queue; or pruning nothing after a failure,
            which adds a bundle every night.
        Oracle: thirteen one-minute-apart runs, the last ten failing, with
            runs 0 to 2 and 10 to 12 expected left at keep=3.
        """
        data_dir = _data_dir()
        _seed_store(data_dir, 'good', n=1)
        _seed_store(data_dir, 'bad', n=1)
        with queue_db(data_dir) as conn:
            enqueue(conn, 'good', 'a pending write')
        env_file('MEMMAN_BACKUP_KEEP', '3')
        start = datetime(2026, 6, 27, 3, 0, tzinfo=timezone.utc)
        run_no = 0

        class RunClock(datetime):
            """datetime whose now() is one minute later per run.
            """

            @classmethod
            def now(cls, tz=None):
                return start + timedelta(minutes=run_no)

        real_copy = backup_mod._online_copy
        broken = {'store': '/bad/', 'queue': 'queue.db'}[failure]

        def copy_or_fail(src, dst):
            if run_no >= 3 and broken in str(src):
                raise sqlite3.DatabaseError('disk image is malformed')
            real_copy(src, dst)

        monkeypatch.setattr(backup_mod, 'datetime', RunClock)
        monkeypatch.setattr(backup_mod, '_online_copy', copy_or_fail)
        target = tmp_path / 'arch'
        for run_no in range(13):
            result = run_backup(data_dir, str(target))

        left = sorted(
            b.name.split('T')[1][:4] for b in target.glob('*.tar.gz'))
        assert left == ['0300', '0301', '0302', '0310', '0311', '0312']
        assert result['failed'] == (['bad'] if failure == 'store' else [])
        assert result['queue_failed'] is (failure == 'queue')


class TestRestore:
    """Restore rebuilds stores + config and reports secrets to re-enter.
    """

    def test_round_trip_into_fresh_dir(self, tmp_path):
        """Restoring into an empty dir recreates the store and active pointer.

        Mutation: restore skipping the db copy or the write_active call.
        Oracle: row count of four and the active store name read from the fresh
            dir.
        """
        data_dir = _data_dir()
        _seed_store(data_dir, 'default', n=4)
        target = tmp_path / 'archive_rt'
        bundle = build_bundle(data_dir, str(target))['bundle']
        fresh = str(tmp_path / 'fresh')
        result = restore(bundle, fresh)
        assert result['active_store'] == 'default'
        assert 'default' in result['restored']
        db_path = Path(store_dir(fresh, 'default')) / 'memman.db'
        conn = sqlite3.connect(str(db_path))
        count = conn.execute('select count(*) from insights').fetchone()[0]
        conn.close()
        assert count == 4
        assert read_active(fresh) == 'default'

    def test_restore_drops_the_destination_wal_and_shm(self, tmp_path):
        """Restore removes the WAL and SHM belonging to the replaced db.

        SQLite replays a WAL it finds beside a database file. Leaving
        the destination's own WAL in place lets it replay over the
        restored file, which is corruption rather than staleness.

        Mutation: dropping the `-wal`/`-shm` unlink from `restore`, or
            unlinking them before `os.replace` instead of after.
        Oracle: side files written into the destination by hand with
            recognizable bytes; both must be gone once restore
            returns, while the restored row count proves the database
            itself arrived.
        """
        data_dir = _data_dir()
        _seed_store(data_dir, 'default', n=4)
        target = tmp_path / 'archive_wal'
        bundle = build_bundle(data_dir, str(target))['bundle']

        dest = str(tmp_path / 'dest_wal')
        dest_store = Path(store_dir(dest, 'default'))
        dest_store.mkdir(parents=True, exist_ok=True)
        (dest_store / 'memman.db').write_bytes(b'')
        (dest_store / 'memman.db-wal').write_bytes(b'STALE-WAL')
        (dest_store / 'memman.db-shm').write_bytes(b'STALE-SHM')

        restore(bundle, dest)

        assert not (dest_store / 'memman.db-wal').exists()
        assert not (dest_store / 'memman.db-shm').exists()
        conn = sqlite3.connect(str(dest_store / 'memman.db'))
        count = conn.execute('select count(*) from insights').fetchone()[0]
        conn.close()
        assert count == 4

    def test_restore_drops_the_queue_wal_and_shm(self, tmp_path):
        """Restore removes the WAL and SHM belonging to the replaced queue.

        Mutation: replacing queue.db and leaving its log files, which
            SQLite then replays over the restored rows.
        Oracle: the log of a live destination queue, copied beside it
            as a killed worker leaves it, and the one row bundled.
        """
        data_dir = _data_dir()
        _seed_store(data_dir, 'default', n=1)
        with queue_db(data_dir) as conn:
            enqueue(conn, 'default', 'the bundled write')
        bundle = build_bundle(data_dir, str(tmp_path / 'arch_qwal'))['bundle']

        dest = tmp_path / 'dest_qwal'
        with queue_db(str(dest)) as conn:
            enqueue(conn, 'default', 'a stale write')
            stale = {
                side: (dest / f'queue.db{side}').read_bytes()
                for side in ('-wal', '-shm')}
        for side, data in stale.items():
            (dest / f'queue.db{side}').write_bytes(data)

        restore(bundle, str(dest))

        assert not (dest / 'queue.db-wal').exists()
        assert not (dest / 'queue.db-shm').exists()
        with queue_db(str(dest)) as conn:
            rows = conn.execute('select content from queue').fetchall()
        assert rows == [('the bundled write',)]

    def test_reports_missing_secrets(self, tmp_path):
        """A fresh restore lists secret keys the operator must re-enter.

        Mutation: secret_keys_needed built from the bundle rather than the
            target env.
        Oracle: the shared API key name, absent from the fresh target env.
        """
        data_dir = _data_dir()
        _seed_store(data_dir, 'default', n=1)
        target = tmp_path / 'archive_sec2'
        bundle = build_bundle(data_dir, str(target))['bundle']
        result = restore(bundle, str(tmp_path / 'fresh2'))
        assert config.API_KEY in result['secret_keys_needed']

    def test_preserves_existing_host_secret(self, tmp_path):
        """Restore merges non-secret config without clobbering host secrets.

        Mutation: restore writing the whole bundled env over the target, or
            dropping a host key.
        Oracle: the host secret value read back from the target env file.
        """
        data_dir = _data_dir()
        _seed_store(data_dir, 'default', n=1)
        target = tmp_path / 'archive_keep'
        bundle = build_bundle(data_dir, str(target))['bundle']
        fresh = str(tmp_path / 'fresh3')
        _write_env_keys(
            {config.API_KEY: 'host-secret'}, data_dir=fresh)
        restore(bundle, fresh)
        env = config.parse_env_file(config.env_file_path(fresh))
        assert env[config.API_KEY] == 'host-secret'

    def test_preserves_the_hosts_worker_interval(self, tmp_path, env_file):
        """Restore leaves the target host's MEMMAN_INTERVAL alone.

        Mutation: bundling MEMMAN_INTERVAL, so the next install applies the
            source host's interval, or refuses one below 60 from a serve host.
        Oracle: the interval written to the target's env before the restore,
            different from the source's.
        """
        data_dir = _data_dir()
        _seed_store(data_dir, 'default', n=1)
        env_file('MEMMAN_INTERVAL', '5')
        bundle = build_bundle(data_dir, str(tmp_path / 'archive_iv'))['bundle']
        fresh = str(tmp_path / 'fresh_iv')
        _write_env_keys({'MEMMAN_INTERVAL': '300'}, data_dir=fresh)

        restore(bundle, fresh)

        env = config.parse_env_file(config.env_file_path(fresh))
        assert env['MEMMAN_INTERVAL'] == '300'

    def test_partial_failure_isolated(self, tmp_path, monkeypatch):
        """A per-store restore failure is isolated; other stores restore.

        Mutation: the per-store except clause removed, so one copy error aborts
            the restore.
        Oracle: a stub copy raising for one store; result lists restored and
            failed.
        """
        data_dir = _data_dir()
        _seed_store(data_dir, 'alpha', n=2)
        _seed_store(data_dir, 'beta', n=1)
        bundle = build_bundle(data_dir, str(tmp_path / 'archive_ri'))['bundle']
        real_copy = backup_mod.shutil.copy2

        def flaky_copy(src, dst, *a, **k):
            if 'beta' in str(src):
                raise OSError('copy denied')
            return real_copy(src, dst, *a, **k)

        monkeypatch.setattr(backup_mod.shutil, 'copy2', flaky_copy)
        result = restore(bundle, str(tmp_path / 'fresh_ri'))
        assert 'alpha' in result['restored']
        assert 'beta' not in result['restored']
        assert any(f['store'] == 'beta' for f in result['failed'])

    @pytest.mark.parametrize(('dsn', 'body', 'reported'), [
        ('postgresql://u:SECRET@127.0.0.1:1/db',
         'echo "relation is locked" >&2; exit 1', 'relation is locked'),
        ('postgresql://u:HUSH@SECRET@127.0.0.1:1/db',
         'echo "$@" >&2; exit 1', 'the DSN does not parse'),
        ], ids=['tool fails', 'malformed dsn'])
    def test_restore_error_withholds_the_dsn_password(
            self, tmp_path, monkeypatch, caplog, dsn, body, reported):
        """A failed pg_restore reports its reason and no part of the DSN.

        Mutation: formatting the CalledProcessError, whose text holds the
            whole command line, into the entry or the log; dropping
            pg_restore's stderr; or running it on a DSN it quotes back.
        Oracle: a stub pg_restore with a known stderr, and a DSN whose
            password is a marker word.
        """
        pytest.importorskip('psycopg')
        source = tmp_path / 'source'
        source.mkdir()
        (source / 'manifest.json').write_text(json.dumps({
            'format_version': BACKUP_FORMAT_VERSION,
            'stores': [{'name': 'remote', 'backend': 'postgres',
                        'status': 'ok'}],
            }))
        bundle = tmp_path / 'bundle.tar.gz'
        with tarfile.open(bundle, 'w:gz') as tar:
            tar.add(source, arcname='.')
        fresh = str(tmp_path / 'fresh_pw')
        _write_env_keys({'MEMMAN_POSTGRES_DSN_remote': dsn}, data_dir=fresh)
        _stub_tool(tmp_path, monkeypatch, 'pg_restore', body)
        result = restore(str(bundle), fresh)
        assert result['restored'] == []
        [failure] = result['failed']
        assert reported in failure['error']
        for text in (failure['error'], caplog.text):
            assert 'HUSH' not in text
            assert 'SECRET' not in text

    def test_names_a_store_the_bundle_lacks(self, tmp_path, monkeypatch):
        """A store whose snapshot failed is reported at restore.

        Mutation: skipping a failed manifest entry without a word.
        Oracle: the store name and error text recorded at bundle time.
        """
        data_dir = _data_dir()
        _seed_store(data_dir, 'alpha', n=1)
        _seed_store(data_dir, 'beta', n=1)
        real = backup_mod.snapshot_sqlite

        def flaky(store, dd, dst):
            if store == 'beta':
                raise RuntimeError('disk full')
            real(store, dd, dst)

        monkeypatch.setattr(backup_mod, 'snapshot_sqlite', flaky)
        bundle = build_bundle(data_dir, str(tmp_path / 'archive_fs'))['bundle']
        result = restore(bundle, str(tmp_path / 'fresh_fs'))
        assert result['restored'] == ['alpha']
        assert result['failed'] == [{'store': 'beta', 'error': 'disk full'}]

    def test_reports_embed_mismatch(self, tmp_path, env_file):
        """A store whose fingerprint differs from the host embed model is flagged.

        Mutation: the comparison of fingerprint model to host model dropped.
        Oracle: host env set to a model other than the seeded fingerprint
            model.
        """
        data_dir = _data_dir()
        _seed_store(data_dir, 'default', n=1)
        env_file('MEMMAN_EMBED_MODEL', 'voyage-3-large')
        bundle = build_bundle(data_dir, str(tmp_path / 'archive_em'))['bundle']
        result = restore(bundle, str(tmp_path / 'fresh_em'))
        assert 'default' in result['embed_mismatch']

    def test_restore_bundle_without_queue(self, tmp_path):
        """A current-format bundle with no queue.db restores cleanly.

        Mutation: making `restore` require queue.db in the archive.
        Oracle: `queue_restored` is False and no exception surfaces.
        """
        staging = tmp_path / 'st_nq'
        staging.mkdir()
        (staging / 'manifest.json').write_text(json.dumps({
            'format_version': BACKUP_FORMAT_VERSION, 'stores': [],
            'active_store': 'default'}))
        (staging / 'env.nonsecret').write_text('\n')
        bundle = tmp_path / 'noqueue.tar.gz'
        with tarfile.open(bundle, 'w:gz') as tar:
            tar.add(staging, arcname='.')
        res = restore(str(bundle), str(tmp_path / 'out_nq'))
        assert res['queue_restored'] is False

    @pytest.mark.parametrize('version', [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    def test_restore_refuses_older_bundle(self, tmp_path, version):
        """A bundle from an older schema is refused, never restored.

        Restore is a byte copy, so an older bundle lays down its own
        schema. A format-5 bundle carries entities, keywords,
        importance and source columns and an entity FTS column, a
        format-7 bundle carries `superseded_by`, a format-8 bundle
        carries `category`, a format-9 bundle carries
        `prompt_version` and lacks `summary_model`, and a format-10
        Postgres dump carries `worker_runs` and the oplog's
        `legacy_id`. Current code opens such a store silently.

        Mutation: forgetting the `BACKUP_FORMAT_VERSION` bump when a
            release changes the stored schema (format 5 would then
            round-trip as current).
        Oracle: `restore` raises naming the unsupported version.
        """
        staging = tmp_path / f'st_v{version}'
        staging.mkdir()
        (staging / 'manifest.json').write_text(json.dumps({
            'format_version': version, 'stores': [],
            'active_store': 'default'}))
        (staging / 'env.nonsecret').write_text('\n')
        bundle = tmp_path / f'v{version}.tar.gz'
        with tarfile.open(bundle, 'w:gz') as tar:
            tar.add(staging, arcname='.')
        with pytest.raises(RuntimeError, match=f'format_version {version}'):
            restore(str(bundle), str(tmp_path / f'out_v{version}'))

    def test_restore_accepts_current_format_version(self, tmp_path):
        """A bundle whose manifest carries the current format_version restores.

        Mutation: bumping `BACKUP_FORMAT_VERSION` without keeping the
            equality check in `restore` intact, so a fresh bundle at
            the new version is refused too.
        Oracle: `BACKUP_FORMAT_VERSION == 11` and `restore` raises
            nothing for a manifest carrying that value.
        """
        assert BACKUP_FORMAT_VERSION == 11
        staging = tmp_path / 'st_v11'
        staging.mkdir()
        (staging / 'manifest.json').write_text(json.dumps({
            'format_version': BACKUP_FORMAT_VERSION, 'stores': [],
            'active_store': 'default'}))
        (staging / 'env.nonsecret').write_text('\n')
        bundle = tmp_path / 'v11.tar.gz'
        with tarfile.open(bundle, 'w:gz') as tar:
            tar.add(staging, arcname='.')
        restore(str(bundle), str(tmp_path / 'out_v11'))

    def test_rejects_unknown_format_version(self, tmp_path):
        """A bundle with a newer format_version is refused.

        Mutation: the format_version check dropped, so a future bundle restores
            as current.
        Oracle: hand-built manifest with format_version 999.
        """
        staging = tmp_path / 'staging'
        staging.mkdir()
        (staging / 'manifest.json').write_text(json.dumps({
            'format_version': 999, 'stores': [],
            'active_store': 'default'}))
        (staging / 'active').write_text('default\n')
        (staging / 'env.nonsecret').write_text('\n')
        bundle = tmp_path / 'bad.tar.gz'
        with tarfile.open(bundle, 'w:gz') as tar:
            tar.add(staging, arcname='.')
        with pytest.raises(RuntimeError):
            restore(str(bundle), str(tmp_path / 'out'))
