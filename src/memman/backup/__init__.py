"""External, durable backup of the whole `~/.memman/` store layout.

Backups write ONLY to a user-specified external directory (e.g. a
Dropbox path), never into `~/.memman/` itself -- that directory is
per-host and disposable, so an in-place archive dies with it. Each
run snapshots every store online and non-disruptively (SQLite via
the `sqlite3` online backup API, Postgres via `pg_dump -Fc`), bundles
them with the non-secret config into one atomic `.tar.gz`, and
rotates old bundles. `restore` rebuilds a working store from a bundle
after total loss of `~/.memman/`.

Secrets (API keys, the default Postgres DSN, and every per-store
`MEMMAN_POSTGRES_DSN_<store>`) are excluded from the bundle and
re-entered / resolved on the target host at restore.
"""

import contextlib
import errno
import json
import logging
import os
import re
import shutil
import socket
import sqlite3
import subprocess
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from memman import config
from memman.embed.fingerprint import Fingerprint, stored_fingerprint
from memman.setup.scheduler import _write_env_keys
from memman.store import factory
from memman.store.db import list_local_store_dirs, read_active, store_dir
from memman.store.db import write_active

logger = logging.getLogger('memman')

# Restore is a byte copy, so a bundle carries its schema with it
# and a version mismatch is refused outright. An older bundle is
# read with the pinned install of the release that wrote it.
BACKUP_FORMAT_VERSION = 11
DB_FILENAME = 'memman.db'
QUEUE_FILENAME = 'queue.db'
DUMP_FILENAME = 'dump.pgdump'
MANIFEST_NAME = 'manifest.json'
ENV_NONSECRET_NAME = 'env.nonsecret'
BUNDLE_PREFIX = 'memman-backup'
INCOMING_DIRNAME = '.memman-incoming'

# Env keys describing THIS host's backup schedule (not portable config);
# excluded from the bundle so a restore onto another host never silently
# adopts the source host's cron/target/retention.
_HOST_LOCAL_KEYS = frozenset({
    config.BACKUP_CRON, config.BACKUP_TARGET, config.BACKUP_KEEP})


def _online_copy(src_db_path: str, dst_db_path: Path) -> None:
    """Copy a live sqlite DB to `dst_db_path` via the online backup API.

    Uses `sqlite3.Connection.backup`, consistent against a live writer
    (no scheduler stop / drain lock). Opens the source read-only and
    leaves the copy as a clean single file (`journal_mode=DELETE`
    removes the destination -wal/-shm).
    """
    src = sqlite3.connect(f'file:{src_db_path}?mode=ro', uri=True)
    try:
        dst = sqlite3.connect(str(dst_db_path))
        try:
            src.backup(dst)
            dst.execute('pragma journal_mode=DELETE')
        finally:
            dst.close()
    finally:
        src.close()


def snapshot_sqlite(store: str, data_dir: str, dst_db_path: Path) -> None:
    """Copy a store's SQLite DB to `dst_db_path` via the online backup API.

    Does NOT run migrations (unlike `open_db`); the source is opened
    read-only.

    Parameters
    ----------
    store : str
        Store name.
    data_dir : str
        The memman data directory holding the store.
    dst_db_path : Path
        Destination file for the copy.
    """
    _online_copy(
        os.path.join(store_dir(data_dir, store), DB_FILENAME), dst_db_path)


def _run_pg_tool(tool: str, dsn: str, args: list[str]) -> None:
    """Run `pg_dump` or `pg_restore` on dsn, keeping dsn out of any error.

    Parameters
    ----------
    tool : str
        `pg_dump` or `pg_restore`.
    dsn : str
        Postgres connection string.
    args : list[str]
        Arguments after `-d <dsn>`.

    Raises
    ------
    RuntimeError
        The tool exits nonzero, with its stderr as the reason. Or the
        DSN does not parse, and the tool never runs, since libpq can
        quote part of the password back.
    """
    from memman.store.postgres import _dsn_parses
    if not _dsn_parses(dsn):
        raise RuntimeError(
            f'{tool} did not run: the DSN does not parse;'
            ' percent-encode any @, / or % in a URI password')
    # `check=True` would raise an error whose text holds the DSN.
    done = subprocess.run(
        [tool, '-d', dsn, *args], capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f'{tool} failed: {done.stderr.strip()}')


def snapshot_postgres(store: str, dsn: str, dst_dump_path: Path) -> None:
    """Dump `store_<store>` to `dst_dump_path` with `pg_dump -Fc`.

    The custom-format dump is MVCC-consistent, so no scheduler stop is
    required.

    Parameters
    ----------
    store : str
        Store name; the schema dumped is `store_<store>`.
    dsn : str
        Postgres connection string.
    dst_dump_path : Path
        Destination file for the dump.

    Raises
    ------
    RuntimeError
        When `pg_dump` fails or the DSN does not parse.
    """
    _run_pg_tool(
        'pg_dump', dsn,
        ['-Fc', '-n', f'store_{store}', '-f', str(dst_dump_path)])


def build_bundle(data_dir: str, target: str) -> dict[str, Any]:
    """Snapshot every store + non-secret config into one `.tar.gz` at `target`.

    Each store is snapshotted in isolation: a store whose snapshot
    raises is recorded with `status='failed'` in the manifest and
    never aborts the whole bundle. So is a store that a
    `MEMMAN_BACKEND_<store>=postgres` key names when its server cannot
    be asked whether the store exists. The bundle is staged under
    `<target>/.memman-incoming/` and atomically published; a sidecar
    `<bundle>.manifest.json` is written alongside for cheap listing.

    Parameters
    ----------
    data_dir : str
        The memman data directory to back up.
    target : str
        External directory that receives the bundle; `~` expands.

    Returns
    -------
    dict[str, Any]
        `bundle` and `manifest` paths, per-store manifest entries under
        `stores`, `queue_pending` (None when `queue.db` could not be
        copied), and the `active_store`.
    """
    target_path = Path(os.path.expanduser(target))
    target_path.mkdir(parents=True, exist_ok=True)
    incoming = target_path / INCOMING_DIRNAME
    incoming.mkdir(parents=True, exist_ok=True)

    host = socket.gethostname()
    created = datetime.now(timezone.utc)
    stamp = created.strftime('%Y%m%dT%H%M%SZ')
    active = read_active(data_dir)

    staging = incoming / f'staging-{stamp}'
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    bundle_name = f'{BUNDLE_PREFIX}-{host}-{stamp}.tar.gz'
    staged_tar = incoming / bundle_name

    def is_secret(key: str) -> bool:
        if key in config.SECRET_VARS:
            return True
        return any(
            secret and key.startswith(prefix)
            for prefix, secret in config.PER_STORE_KEY_SPECS)

    try:
        # The write queue (`queue.db`) is snapshotted BEFORE the store
        # DBs: a queue row marked done in that copy had its insight
        # committed before the later store snapshots (so it is
        # present), while pending/claimed rows re-drain idempotently on
        # the restored host, so a not-yet-drained `remember` is never
        # lost.
        queue_pending: int | None = 0
        queue_src = os.path.join(data_dir, QUEUE_FILENAME)
        if os.path.exists(queue_src):
            try:
                _online_copy(queue_src, staging / QUEUE_FILENAME)
                with contextlib.closing(sqlite3.connect(
                        f'file:{staging / QUEUE_FILENAME}?mode=ro',
                        uri=True)) as queue_conn:
                    row = queue_conn.execute(
                        "select count(*) from queue"
                        " where status = 'pending'").fetchone()
                queue_pending = row[0] if row else 0
            except sqlite3.Error as exc:
                (staging / QUEUE_FILENAME).unlink(missing_ok=True)
                queue_pending = None
                logger.warning('backup: queue.db snapshot failed: %s', exc)

        env_values = config.parse_env_file(config.env_file_path(data_dir))
        backend_prefix = config.BACKEND_FOR('')
        local = set(list_local_store_dirs(data_dir))
        # `list_stores` leaves out a store whose server does not answer,
        # and includes the stores other hosts keep on a shared server.
        keyed = {
            key[len(backend_prefix):] for key, value in env_values.items()
            if key.startswith(backend_prefix) and value.lower() == 'postgres'
            }
        stores_meta: list[dict[str, Any]] = []
        for store in sorted(keyed.union(factory.list_stores(data_dir))):
            backend_kind = factory.resolve_store_backend(store, data_dir)
            store_out = staging / 'stores' / store
            entry: dict[str, Any] = {
                'name': store,
                'backend': backend_kind,
                'embed_fingerprint': None,
                'status': 'ok',
                }
            try:
                if store not in local and not factory.store_exists(
                        store, data_dir):
                    continue
                store_out.mkdir(parents=True, exist_ok=True)
                if backend_kind == 'postgres':
                    if shutil.which('pg_dump') is None:
                        raise RuntimeError('pg_dump not found on PATH')
                    dsn = factory.resolve_store_pg_dsn(store, data_dir)
                    if not dsn:
                        raise RuntimeError(
                            f'no DSN resolved for postgres store {store!r}')
                    snapshot_postgres(store, dsn, store_out / DUMP_FILENAME)
                    backend = factory.open_backend(
                        store, data_dir, read_only=True)
                    try:
                        fp = stored_fingerprint(backend)
                    finally:
                        backend.close()
                    entry['embed_fingerprint'] = fp.to_json() if fp else None
                else:
                    snapshot_sqlite(store, data_dir, store_out / DB_FILENAME)
                    with contextlib.closing(sqlite3.connect(
                            f'file:{store_out / DB_FILENAME}?mode=ro',
                            uri=True)) as copy_conn:
                        row = copy_conn.execute(
                            "select value from meta"
                            " where key = 'embed_fingerprint'").fetchone()
                    entry['embed_fingerprint'] = row[0] if row else None
            except Exception as exc:
                entry['status'] = 'failed'
                entry['error'] = str(exc)
                logger.warning(
                    'backup: store %r snapshot failed: %s', store, exc)
            stores_meta.append(entry)

        nonsecret = {
            k: v
            for k, v in env_values.items()
            if not is_secret(k) and k not in _HOST_LOCAL_KEYS
            }
        manifest = {
            'format_version': BACKUP_FORMAT_VERSION,
            'created_at_utc': created.isoformat(),
            'host': host,
            'active_store': active,
            'queue_pending': queue_pending,
            'stores': stores_meta,
            }
        (staging / MANIFEST_NAME).write_text(
            json.dumps(manifest, indent=2, sort_keys=True))
        (staging / ENV_NONSECRET_NAME).write_text(
            '\n'.join(f'{k}={v}' for k, v in nonsecret.items()) + '\n')

        with tarfile.open(staged_tar, 'w:gz') as tar:
            tar.add(staging, arcname='.')
        fd = os.open(staged_tar, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

        final_tar = target_path / bundle_name
        try:
            os.replace(staged_tar, final_tar)
        except OSError as exc:
            if exc.errno == errno.EXDEV:
                shutil.move(str(staged_tar), str(final_tar))
            else:
                raise
        sidecar = target_path / f'{bundle_name}.manifest.json'
        sidecar.write_text(json.dumps(manifest, indent=2, sort_keys=True))
        return {
            'bundle': str(final_tar),
            'manifest': str(sidecar),
            'stores': stores_meta,
            'queue_pending': queue_pending,
            'active_store': active,
            }
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        if staged_tar.exists():
            try:
                staged_tar.unlink()
            except OSError:
                pass


def host_bundles(target: str) -> list[Path]:
    """This host's bundles at `target`, newest first.

    Parameters
    ----------
    target : str
        Directory holding the bundles; `~` expands.

    Returns
    -------
    list[Path]
        Bundles named `memman-backup-<hostname>-<YYYYMMDDTHHMMSSZ>`
        exactly, so host `a` never gets the bundles of host `a-b`.
        Empty when `target` is not a directory.
    """
    target_path = Path(os.path.expanduser(target))
    if not target_path.is_dir():
        return []
    host = re.escape(socket.gethostname())
    name_re = re.compile(rf'{BUNDLE_PREFIX}-{host}-\d{{8}}T\d{{6}}Z\.tar\.gz')
    return sorted(
        (p for p in target_path.iterdir() if name_re.fullmatch(p.name)),
        reverse=True)


def read_sidecar(bundle: Path) -> dict[str, Any]:
    """The manifest beside `bundle`, or {} when it is missing or malformed.
    """
    sidecar = bundle.with_name(f'{bundle.name}.manifest.json')
    try:
        manifest = json.loads(sidecar.read_text())
    except (OSError, ValueError):
        return {}
    stores = manifest.get('stores') if isinstance(manifest, dict) else None
    if not isinstance(stores, list) or not all(
            isinstance(s, dict) and 'name' in s for s in stores):
        return {}
    return manifest


def failed_stores(stores: list[dict[str, Any]]) -> list[str]:
    """Names in a manifest's `stores` list whose snapshot failed.
    """
    return [s['name'] for s in stores if s.get('status') == 'failed']


def missing_parts(result: dict[str, Any]) -> str | None:
    """What the bundle of a `run_backup` result lacks, or None when whole.
    """
    parts = [f'store {name}' for name in result['failed']]
    if result['queue_failed']:
        parts.append(QUEUE_FILENAME)
    return ', '.join(parts) or None


def prune(target: str, keep: int) -> list[str]:
    """Delete this host's bundles beyond the newest `keep` of each kind.

    A bundle is partial when its sidecar names a failed store, records
    no queue count, or cannot be read. Every other bundle is whole.
    The two kinds are counted apart, so a partial bundle never removes
    a whole one. Each bundle's sidecar is removed with it.

    Parameters
    ----------
    target : str
        Directory holding the bundles; `~` expands.
    keep : int
        Number of newest whole bundles, and of newest partial ones, to
        retain. A negative value counts as 0.

    Returns
    -------
    list[str]
        The removed bundle paths.
    """
    whole: list[Path] = []
    partial: list[Path] = []
    for bundle in host_bundles(target):
        manifest = read_sidecar(bundle)
        is_partial = (
            manifest.get('queue_pending') is None
            or failed_stores(manifest.get('stores', [])))
        (partial if is_partial else whole).append(bundle)

    keep = max(keep, 0)
    removed: list[str] = []
    for bundle in whole[keep:] + partial[keep:]:
        try:
            bundle.unlink()
        except OSError:
            continue
        removed.append(str(bundle))
        sidecar = bundle.with_name(bundle.name + '.manifest.json')
        if sidecar.exists():
            try:
                sidecar.unlink()
            except OSError:
                pass
    return removed


def run_backup(data_dir: str, target: str | None = None) -> dict[str, Any]:
    """Build a bundle then prune, resolving the target if not passed.

    Parameters
    ----------
    data_dir : str
        The memman data directory to back up.
    target : str or None, default None
        Falls back to `MEMMAN_BACKUP_TARGET`.

    Returns
    -------
    dict[str, Any]
        `build_bundle`'s result plus `failed`, the names of the stores
        whose snapshot failed; `queue_failed`, True when `queue.db`
        could not be copied; and `pruned`, the removed paths.

    Raises
    ------
    RuntimeError
        When no target is configured.
    """
    target = target or config.get(config.BACKUP_TARGET)
    if not target:
        raise RuntimeError(
            'no backup target configured; set MEMMAN_BACKUP_TARGET'
            " via 'memman backup schedule' or pass a target")
    result = build_bundle(data_dir, target)
    result['failed'] = failed_stores(result['stores'])
    result['queue_failed'] = result['queue_pending'] is None
    keep_raw = config.get(config.BACKUP_KEEP)
    try:
        keep = int(keep_raw) if keep_raw else 7
    except ValueError:
        keep = 7
    result['pruned'] = prune(target, keep)
    return result


def restore(bundle_path: str, data_dir: str) -> dict[str, Any]:
    """Rebuild stores + non-secret config from a bundle into `data_dir`.

    Validates the manifest format version and every stored
    fingerprint, merges the non-secret env FIRST (so per-store backend
    routing is in place before stores are written and host secrets are
    preserved), then writes each store by its manifest `backend`.
    Postgres stores resolve their DSN on the target host (the DSN is a
    secret and is not in the bundle); a store with no DSN or no
    `pg_restore` is skipped and reported under `pg_restore_skipped`.

    Parameters
    ----------
    bundle_path : str
        The `.tar.gz` bundle to read.
    data_dir : str
        The memman data directory to rebuild.

    Returns
    -------
    dict[str, Any]
        Keys `restored`, `failed`, `pg_restore_skipped`,
        `embed_mismatch`, `queue_restored`, `active_store` and
        `secret_keys_needed`. `failed` also names each store the bundle
        lacks because its snapshot failed.

    Raises
    ------
    RuntimeError
        When the bundle's `format_version` is not the supported one.
    """
    extract_root = Path(tempfile.mkdtemp(prefix='memman-restore-'))
    try:
        with tarfile.open(bundle_path, 'r:gz') as tar:
            tar.extractall(extract_root, filter='data')

        manifest = json.loads((extract_root / MANIFEST_NAME).read_text())
        version = manifest.get('format_version')
        if version != BACKUP_FORMAT_VERSION:
            raise RuntimeError(
                f'unsupported backup format_version {version!r};'
                f' this memman supports {BACKUP_FORMAT_VERSION}')
        for entry in manifest.get('stores', []):
            fingerprint = entry.get('embed_fingerprint')
            if fingerprint:
                Fingerprint.from_json(fingerprint)

        nonsecret = config.parse_env_file(extract_root / ENV_NONSECRET_NAME)
        if nonsecret:
            _write_env_keys(nonsecret, data_dir=data_dir)

        target_env = config.parse_env_file(config.env_file_path(data_dir))
        host_model = target_env.get(config.EMBED_MODEL)

        restored: list[str] = []
        pg_skipped: list[str] = []
        failed: list[dict[str, Any]] = []
        embed_mismatch: list[str] = []
        for entry in manifest.get('stores', []):
            name = entry['name']
            if entry.get('status') == 'failed':
                failed.append({'store': name, 'error': entry.get('error')})
                continue
            src = extract_root / 'stores' / name
            try:
                if entry.get('backend') == 'postgres':
                    dsn = factory.resolve_store_pg_dsn(name, data_dir)
                    if not dsn or shutil.which('pg_restore') is None:
                        pg_skipped.append(name)
                        continue
                    _run_pg_tool(
                        'pg_restore', dsn,
                        ['--clean', '--if-exists', str(src / DUMP_FILENAME)])
                else:
                    dst_dir = Path(store_dir(data_dir, name))
                    dst_dir.mkdir(parents=True, exist_ok=True)
                    tmp = dst_dir / (DB_FILENAME + '.tmp')
                    shutil.copy2(src / DB_FILENAME, tmp)
                    os.replace(tmp, dst_dir / DB_FILENAME)
                    # The WAL and SHM belong to the replaced database.
                    # Leaving them lets SQLite replay a foreign log
                    # over the restored file and corrupt it.
                    for side in (
                            DB_FILENAME + '-wal', DB_FILENAME + '-shm'):
                        (dst_dir / side).unlink(missing_ok=True)
            except (OSError, ImportError, RuntimeError) as exc:
                failed.append({'store': name, 'error': str(exc)})
                logger.warning('restore: store %r failed: %s', name, exc)
                continue
            restored.append(name)
            fp_json = entry.get('embed_fingerprint')
            if fp_json and host_model:
                if Fingerprint.from_json(fp_json).model != host_model:
                    embed_mismatch.append(name)

        queue_member = extract_root / QUEUE_FILENAME
        queue_restored = False
        if queue_member.exists() and manifest.get('queue_pending') is not None:
            dst_queue = Path(data_dir) / QUEUE_FILENAME
            dst_queue.parent.mkdir(parents=True, exist_ok=True)
            tmp_queue = dst_queue.parent / (QUEUE_FILENAME + '.tmp')
            try:
                shutil.copy2(queue_member, tmp_queue)
                os.replace(tmp_queue, dst_queue)
                for side in (QUEUE_FILENAME + '-wal', QUEUE_FILENAME + '-shm'):
                    (dst_queue.parent / side).unlink(missing_ok=True)
            except OSError:
                tmp_queue.unlink(missing_ok=True)
                raise
            queue_restored = True

        active = manifest.get('active_store')
        if active:
            write_active(data_dir, active)
        config.reset_file_cache()

        return {
            'restored': restored,
            'failed': failed,
            'pg_restore_skipped': pg_skipped,
            'embed_mismatch': embed_mismatch,
            'queue_restored': queue_restored,
            'active_store': active,
            'secret_keys_needed': [
                k for k in sorted(config.SECRET_VARS)
                if not target_env.get(k)],
            }
    finally:
        shutil.rmtree(extract_root, ignore_errors=True)
