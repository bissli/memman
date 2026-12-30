"""Store branches: an empty local SQLite store over a live parent.

A branch takes the writes of every session whose notes carry its
instruction line. `store.overlay.OverlayBackend` reads the parent
through it, so recall on a branch ranks both stores. `merge_branch`
replays the branch's writes into the parent and `drop_branch` discards
them.

Notes
-----
- A store is a branch exactly when its meta holds `branch_parent`,
  whose value names the parent. Two readers take a fact from the
  `<parent>__<label>_<hex>` name: `factory.is_branch_name` routes every
  `__` name to SQLite with no env keys, and a drop of a branch whose
  directory is gone reads the parent from the name before the first
  `__`.
- The parent holds `branch_token:<branch>`, and the branch holds the
  same value under `branch_token`: `<instance id>:<hex>`, where the
  instance id is that of the data dir that made the branch.
- A branch row whose id the parent holds is a copy, made when the
  branch retired that parent row. Every other branch row is
  branch-only.
- `insights meta` is the one write that reaches the parent from a
  branch session: `held_family` opens the parent on its own backend.
"""

import contextlib
import dataclasses
import logging
import os
import secrets
import shutil
import sqlite3
from collections.abc import Generator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import click
from memman import drain_lock
from memman.embed.fingerprint import META_KEY, Fingerprint, swap_command
from memman.exceptions import ConfigError, EmbedFingerprintError
from memman.migrate import MigrateInsight
from memman.queue import purge_store, queue_db
from memman.store import db as _db
from memman.store import factory
from memman.store.backend import Backend, chain_head
from memman.store.errors import BackendError, StoreMissingError
from memman.store.model import Insight, format_timestamp, insight_to_delta_dict
from memman.store.overlay import BRANCH_CREATED_AT, BRANCH_MERGING
from memman.store.overlay import BRANCH_PARENT, BRANCH_TOKEN, OverlayBackend
from memman.store.overlay import parent_token_key, token_refusal
from memman.store.sqlite import open_sqlite_backend

logger = logging.getLogger('memman')

_INSTRUCTION = (
    'Use memman store {branch}: pass --store {branch} to every memman'
    ' recall, remember, replace, forget and insights show call.')


def read_branch_info(store: str, data_dir: str) -> dict[str, str] | None:
    """`{parent, created_at}` of a branch, or None for any other store.

    Raises
    ------
    BackendError
        The store directory exists but its database cannot be read.
    """
    if not _db.store_exists(data_dir, store):
        return None
    try:
        with open_sqlite_backend(store, data_dir, read_only=True) as backend:
            parent = backend.meta.get(BRANCH_PARENT)
            created_at = backend.meta.get(BRANCH_CREATED_AT)
    except sqlite3.Error as exc:
        raise BackendError(f'cannot read store {store!r}: {exc}') from exc
    if parent is None:
        return None
    return {'parent': parent, 'created_at': created_at}


def _require_existing(store: str, data_dir: str) -> None:
    """Refuse unless `store` exists on its resolved backend.

    Raises
    ------
    click.ClickException
        The store is missing, its name or routing is invalid, or the
        existence check cannot connect.
    """
    try:
        exists = factory.store_exists(store, data_dir)
    except (ConfigError, BackendError) as exc:
        raise click.ClickException(
            f'cannot check store {store!r}: {exc}') from exc
    if not exists:
        raise click.ClickException(str(StoreMissingError(store)))


def _acquire_drain_lock(data_dir: str) -> int:
    """Take the drain lock, refusing while another holder runs.

    Raises
    ------
    click.ClickException
        Another process holds the lock.
    """
    try:
        return drain_lock.acquire(data_dir)
    except drain_lock.DrainLockBusy as exc:
        raise click.ClickException(
            'a drain, store merge, store drop, migrate, backup restore,'
            ' insights meta, enrich, embed swap or embed reembed is running;'
            ' re-run when it ends') from exc


@contextlib.contextmanager
def held_family(
        data_dir: str, store: str) -> Generator[list[tuple[str, Backend]], None, None]:
    """Open a store's family for an in-place edit, under the drain lock.

    The family is the parent plus every local branch of it, whichever
    member `store` names.

    Parameters
    ----------
    data_dir : str
        Base memman data directory.
    store : str
        The invoking store: the parent or one of its branches.

    Yields
    ------
    list[tuple[str, Backend]]
        `(name, backend)`, parent first, then branches by name. The
        parent opens writable on its own backend; a branch opens as its
        `OverlayBackend`, whose node writes and transaction are the
        branch's. Skipped: a branch directory with no readable
        database, a branch whose merge committed the parent, and a
        sibling whose token differs from the parent's.

    Raises
    ------
    click.ClickException
        The lock is held, the invoking store is missing, the parent
        cannot open, a branch is merging with its token still in the
        parent, or the invoking branch's token differs from the
        parent's. Raised before the caller writes anything.
    """
    lock_fd = _acquire_drain_lock(data_dir)
    try:
        try:
            info = read_branch_info(store, data_dir)
        except BackendError as exc:
            raise click.ClickException(str(exc)) from exc
        parent = store if info is None else info['parent']
        # The run holds the drain lock; the libpq default can block for
        # minutes on a host that drops packets.
        os.environ.setdefault('PGCONNECT_TIMEOUT', '3')
        if info is None:
            _require_existing(store, data_dir)
        with contextlib.ExitStack() as stack:
            try:
                # The writable open would create a missing database.
                with factory.open_backend(parent, data_dir, read_only=True):
                    pass
                parent_backend = stack.enter_context(
                    factory.open_backend(parent, data_dir))
            except (ConfigError, BackendError, sqlite3.Error) as exc:
                raise click.ClickException(
                    f'cannot read store {parent!r}: {exc}') from exc
            members: list[tuple[str, Backend]] = [(parent, parent_backend)]
            for name in sorted(_db.list_local_store_dirs(data_dir)):
                if not name.startswith(f'{parent}__'):
                    continue
                try:
                    branch_info = read_branch_info(name, data_dir)
                except BackendError as exc:
                    logger.debug(f'insights meta skips store {name!r}: {exc}')
                    continue
                if branch_info is None or branch_info['parent'] != parent:
                    continue
                overlay = stack.enter_context(
                    factory.open_backend(name, data_dir))
                assert isinstance(overlay, OverlayBackend), name
                parent_token = parent_backend.meta.get(parent_token_key(name))
                if overlay.branch.meta.get(BRANCH_MERGING) is not None:
                    if parent_token is not None:
                        raise click.ClickException(
                            f'store {name} is merging into its parent;'
                            f' re-run memman store merge {name} to finish it')
                    continue
                if parent_token != overlay.branch.meta.get(BRANCH_TOKEN):
                    if name == store:
                        raise click.ClickException(token_refusal(name, parent))
                    continue
                members.append((name, overlay))
            yield members
    finally:
        drain_lock.release(lock_fd)


def instance_id(data_dir: str) -> str:
    """The random id of `data_dir`, written to its `instance_id` file on
    first use.

    Two processes racing on first use read the same id.
    """
    path = Path(data_dir, 'instance_id')
    if not path.exists():
        staged = path.with_name(f'instance_id.{os.getpid()}.tmp')
        try:
            staged.write_text(secrets.token_hex(16))
            os.link(staged, path)
        except FileExistsError:
            pass
        finally:
            staged.unlink(missing_ok=True)
    return path.read_text().strip()


def made_here(token: str, data_dir: str) -> bool:
    """True when a branch token carries the instance id of `data_dir`.

    A token with no `<id>:` part is never this data dir's.
    """
    return token.rpartition(':')[0] == instance_id(data_dir)


def create_branch(data_dir: str, parent: str, label: str) -> dict[str, Any]:
    """Create `<parent>__<label>_<id>`, an empty branch of `parent`.

    Parameters
    ----------
    data_dir : str
        Base memman data directory.
    parent : str
        Store to branch. Any backend. Gains only the branch's token.
    label : str
        Name part a person reads. Must pass `valid_store_name` and hold
        no `__`.

    Returns
    -------
    dict[str, Any]
        `action: branched`, `store`, `parent`, `path`, `created_at` and
        `instruction`, the line a session pastes to route its memory
        verbs to the branch.

    Raises
    ------
    click.ClickException
        On every refusal, before anything is written: a bad label, a
        missing parent, a parent that is a branch, has no fingerprint,
        holds a corrupt one, or has an embed swap or re-embed in
        progress, or a parent that cannot be read. A failed step after
        the first write removes the branch directory before raising.
    """
    if not _db.valid_store_name(label) or '__' in label:
        raise click.ClickException(
            f'invalid branch label {label!r}: use letters, digits, dashes'
            ' and single underscores')
    _require_existing(parent, data_dir)
    try:
        with factory.open_backend(
                parent, data_dir, read_only=True) as backend:
            parent_meta = _meta_dict(backend)
    except (ConfigError, BackendError) as exc:
        raise click.ClickException(
            f'cannot read store {parent!r}: {exc}') from exc
    if BRANCH_PARENT in parent_meta:
        raise click.ClickException(
            f'store {parent!r} is a branch of'
            f' {parent_meta[BRANCH_PARENT]!r}; branch a store that is'
            ' not a branch')
    if not parent_meta.get(META_KEY):
        raise click.ClickException(
            f'store {parent!r} has no {META_KEY} meta key; it holds no'
            ' embed model to share with a branch')
    try:
        Fingerprint.from_json(parent_meta[META_KEY])
    except EmbedFingerprintError as exc:
        raise click.ClickException(f'store {parent!r}: {exc}') from exc
    if parent_meta.get('embed_swap_state'):
        raise click.ClickException(
            f'store {parent!r} has an embed swap in progress;'
            ' finish or abort it first')
    if parent_meta.get('embed_reembed_state') == 'in_progress':
        raise click.ClickException(
            f'store {parent!r} has a re-embed in progress; finish it first')

    name = f'{parent}__{label}_{secrets.token_hex(2)}'
    while (_db.store_exists(data_dir, name)
           or parent_token_key(name) in parent_meta):
        name = f'{parent}__{label}_{secrets.token_hex(2)}'
    created_at = format_timestamp(datetime.now(timezone.utc))
    token = f'{instance_id(data_dir)}:{secrets.token_hex(16)}'

    branch_dir = Path(_db.store_dir(data_dir, name))
    # exist_ok=False keeps a concurrent branch's directory safe.
    try:
        branch_dir.mkdir(mode=0o755, parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise click.ClickException(
            f'branch name {name!r} was taken meanwhile; re-run') from exc
    except OSError as exc:
        raise click.ClickException(
            f'cannot create branch directory {str(branch_dir)!r}: {exc}'
            ) from exc
    try:
        with open_sqlite_backend(name, data_dir, create=True) as backend, \
                backend.transaction():
            backend.meta.set(META_KEY, parent_meta[META_KEY])
            backend.meta.set(BRANCH_PARENT, parent)
            backend.meta.set(BRANCH_CREATED_AT, created_at)
            backend.meta.set(BRANCH_TOKEN, token)
        with factory.open_backend(parent, data_dir) as backend:
            backend.meta.set(parent_token_key(name), token)
    except BaseException as exc:
        shutil.rmtree(branch_dir, ignore_errors=True)
        if isinstance(exc, (ConfigError, BackendError)):
            raise click.ClickException(f'branch failed: {exc}') from exc
        raise

    return {
        'action': 'branched',
        'store': name,
        'parent': parent,
        'path': str(branch_dir),
        'created_at': created_at,
        'instruction': _INSTRUCTION.format(branch=name),
        }


def _queued_refusal(conn: sqlite3.Connection, branch: str) -> str | None:
    """Refusal text when queue.db holds a pending or failed row for `branch`.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open queue.db connection.
    branch : str
        Branch store name.

    Returns
    -------
    str or None
        The refusal, naming the command that clears each kind of row,
        or None when no such row exists. A claimed row counts as
        pending.
    """
    from memman.setup.scheduler import STATE_STOPPED, read_state
    sql = """
select status, count(*)
from queue
where store = ? and status in ('pending', 'failed')
group by status
"""
    counts = dict(conn.execute(sql, (branch,)).fetchall())
    if not counts:
        return None
    parts = []
    if counts.get('pending'):
        drain = (
            'memman scheduler start' if read_state() == STATE_STOPPED
            else 'memman scheduler trigger')
        parts.append(
            f'{counts["pending"]} pending (run {drain} and wait for the'
            ' drain)')
    if counts.get('failed'):
        parts.append(
            f'{counts["failed"]} failed (see memman scheduler queue'
            ' failed, then memman scheduler queue retry or memman'
            ' scheduler queue discard)')
    return (
        f'store {branch!r} has queued writes: {"; ".join(parts)}; re-run'
        ' after the queue is clear')


def _meta_dict(backend: Backend) -> dict[str, str]:
    """Every meta key of `backend` with its value.
    """
    return {
        key: backend.meta.get(key)
        for key in backend.meta.keys()  # noqa: SIM118
        }


def _read_branch_meta(branch: str, data_dir: str) -> dict[str, str]:
    """Meta of an existing branch, refusing a missing store or a non-branch.

    Raises
    ------
    click.ClickException
        The store is missing or unreadable, or its meta holds no
        `branch_parent`.
    """
    try:
        with factory.open_backend(branch, data_dir, read_only=True) as backend:
            meta = _meta_dict(backend)
    except (ConfigError, BackendError) as exc:
        raise click.ClickException(str(exc)) from exc
    if BRANCH_PARENT not in meta:
        raise click.ClickException(
            f'store {branch!r} is not a branch; merge and drop act only on'
            ' stores made by memman store branch')
    return meta


def _set_merging(data_dir: str, branch: str, value: str | None) -> None:
    """Write the branch's `branch_merging` flag, or clear it for None.
    """
    with open_sqlite_backend(branch, data_dir) as backend:
        if value is None:
            backend.meta.delete(BRANCH_MERGING)
        else:
            backend.meta.set(BRANCH_MERGING, value)


def _remove_branch(
        conn: sqlite3.Connection, branch: str, data_dir: str) -> None:
    """Delete the branch's directory and queue rows in one queue transaction.

    Raises
    ------
    click.ClickException
        A pending or failed row for the branch reached the queue since
        the caller's check. Nothing is removed.
    """
    conn.execute('begin immediate')
    try:
        refusal = _queued_refusal(conn, branch)
        if refusal:
            raise click.ClickException(refusal)
        shutil.rmtree(_db.store_dir(data_dir, branch))
        purge_store(conn, branch)
    except BaseException:
        conn.execute('rollback')
        raise
    conn.execute('commit')


def _parent_state(backend: Backend, row: Insight) -> str:
    """The state of a copied row in the parent.

    Returns
    -------
    str
        `replaced`, else `deleted`, `current`, or
        `current_with_live_predecessor`. A replaced row counts as
        replaced whether or not it is also deleted.
    """
    if row.replaced_by:
        return 'replaced'
    if row.deleted_at is not None:
        return 'deleted'
    if any(p.deleted_at is None for p in backend.nodes.predecessors(row.id)):
        return 'current_with_live_predecessor'
    return 'current'


def _forget_replaced(backend: Backend, branch: str, id: str) -> bool:
    """Forget a replaced parent row, with its merge oplog row.

    Returns True when the row was forgotten, False when it already was.
    """
    before = backend.nodes.get_include_deleted(id)
    if not backend.nodes.soft_delete(id):
        return False
    backend.oplog.log(
        operation='forget', insight_id=id, detail=f'merged from {branch}',
        before=insight_to_delta_dict(before))
    return True


def _retire_copied(
        backend: Backend, branch: str, ins: MigrateInsight, *,
        write: bool) -> dict[str, Any]:
    """Repeat the branch's retirement of one copied row in the parent.

    Parameters
    ----------
    backend : Backend
        The open parent, after the branch-only rows are inserted. Inside
        merge's transaction when `write` is True.
    branch : str
        Branch name, for the oplog detail.
    ins : MigrateInsight
        The branch's copy. `replaced_by` set means `replaced`, whatever
        `deleted_at` holds, else `deleted`.
    write : bool
        False reads the parent only: a row the table would retire is
        reported as a conflict.

    Returns
    -------
    dict[str, Any]
        `{'result': 'retired'}` or `{'result': 'done'}`, or the conflict
        entry `{id, branch_state, parent_state, branch_successor,
        parent_head, branch_content, parent_content}`. `parent_head` is
        the current row ending the parent's chain from `id`, `id` itself
        while current, None when the chain ends in a forgotten row. Each
        content is the text of the row beside it, None with it.
    """
    branch_state = 'replaced' if ins.replaced_by else 'deleted'
    for _ in range(2):
        before = backend.nodes.get_include_deleted(ins.id)
        parent_state = _parent_state(backend, before)
        if not write:
            break
        if branch_state == 'replaced' and parent_state.startswith('current'):
            if backend.nodes.mark_replaced(ins.id, ins.replaced_by):
                successor = backend.nodes.get_include_deleted(ins.replaced_by)
                backend.oplog.log(
                    operation='replace', insight_id=ins.id,
                    detail=f'merged from {branch}',
                    before=insight_to_delta_dict(before),
                    after=(insight_to_delta_dict(successor)
                           if successor is not None else None))
                if ins.deleted_at is not None:
                    _forget_replaced(backend, branch, ins.id)
                return {'result': 'retired'}
            continue
        if (branch_state == 'replaced' and ins.deleted_at is not None
                and parent_state == 'replaced' and before.deleted_at is None
                and before.replaced_by == ins.replaced_by):
            if _forget_replaced(backend, branch, ins.id):
                return {'result': 'retired'}
            continue
        if branch_state == 'deleted' and parent_state == 'current':
            if backend.nodes.soft_delete_current(ins.id):
                backend.oplog.log(
                    operation='forget', insight_id=ins.id,
                    detail=f'merged from {branch}',
                    before=insight_to_delta_dict(before))
                return {'result': 'retired'}
            continue
        break
    if (branch_state == 'replaced' and parent_state == 'replaced'
            and before.replaced_by == ins.replaced_by):
        return {'result': 'done'}
    if branch_state == 'deleted' and parent_state == 'deleted':
        return {'result': 'done'}
    if branch_state == 'replaced' and parent_state == 'deleted':
        branch_head = chain_head(backend.nodes, ins.replaced_by)
        if branch_head is not None and branch_head.deleted_at is not None:
            return {'result': 'done'}
    head = before if parent_state.startswith('current') else None
    if parent_state == 'replaced':
        head = chain_head(backend.nodes, before.id)
        if head is not None and head.deleted_at is not None:
            head = None
    successor = (
        backend.nodes.get_include_deleted(ins.replaced_by)
        if ins.replaced_by else None)
    return {
        'id': ins.id,
        'branch_state': branch_state,
        'parent_state': parent_state,
        'branch_successor': ins.replaced_by,
        'parent_head': head.id if head is not None else None,
        'branch_content': successor.content if successor is not None else None,
        'parent_content': head.content if head is not None else None,
        }


def merge_branch(data_dir: str, branch: str) -> dict[str, Any]:
    """Replay a branch into its parent, then delete the branch.

    Parameters
    ----------
    data_dir : str
        Base memman data directory.
    branch : str
        A store whose meta holds `branch_parent`. The target is that
        parent, never the active or `--store` store.

    Returns
    -------
    dict[str, Any]
        `action: merged`, `store`, `parent`, `copied` (branch-only rows
        inserted by this run; a retired one whose vector width differs
        from the parent's goes in with no vector), `retired`
        (retirements this run applied in the parent) and `conflicts`,
        the copied rows whose branch and parent states disagree, left
        as the parent holds them (see `_retire_copied`). A resumed run
        reports the conflicts as the parent holds them now.

    Raises
    ------
    click.ClickException
        On every refusal, before the parent is written. Any failure
        before the parent step clears the merge flag, so the branch
        stays writable. A failure in the parent step says to re-run;
        a re-run after a commit finishes the merge.

    Notes
    -----
    - Retirement table, for a copied row the branch retired:

          branch    parent                         result
          replaced  current (with or without a     mark_replaced
                    live predecessor)
          replaced  replaced by the same row       done
          replaced  replaced by another            conflict
          replaced  deleted, branch chain ending   conflict
                    current
          replaced  deleted, branch chain ending   done
                    forgotten
          deleted   current                        soft_delete_current
          deleted   current_with_live_predecessor  conflict
          deleted   deleted                        done
          deleted   replaced                       conflict

    - A replaced copy that the branch also forgot is then forgotten in
      the parent, where it is replaced by the same row.
    - The parent transaction inserts the branch-only rows, applies the
      retirements and removes the parent's token together. A re-run
      that finds the flag set, the token gone and every branch id in
      the parent writes nothing to the parent, then removes the branch.
    """
    lock_fd = _acquire_drain_lock(data_dir)
    try:
        meta = _read_branch_meta(branch, data_dir)
        parent = meta[BRANCH_PARENT]
        if _db.read_active(data_dir) == branch:
            raise click.ClickException(
                f'store {branch!r} is the active store; run memman store'
                f' use {parent} first')
        # Merge holds the drain lock; the libpq default can block for
        # minutes on a host that drops packets.
        os.environ.setdefault('PGCONNECT_TIMEOUT', '3')
        _require_existing(parent, data_dir)
        try:
            with factory.open_backend(
                    parent, data_dir, read_only=True) as backend:
                parent_meta = _meta_dict(backend)
                parent_ids = backend.nodes.get_all_ids()
        except (ConfigError, BackendError) as exc:
            raise click.ClickException(
                f'cannot read store {parent!r}: {exc}') from exc
        resume = (BRANCH_MERGING in meta
                  and parent_token_key(branch) not in parent_meta)
        if not resume:
            if meta.get(META_KEY) != parent_meta.get(META_KEY):
                raise click.ClickException(
                    f'store {branch!r} and its parent {parent!r} use'
                    f' different embed models; run {swap_command(branch)}'
                    " with the parent's model first")
            for name, store_meta in ((branch, meta), (parent, parent_meta)):
                if (store_meta.get('embed_swap_state')
                        or store_meta.get('embed_reembed_state')
                        == 'in_progress'):
                    raise click.ClickException(
                        f'store {name!r} has an embed swap or re-embed in'
                        ' progress; finish it first')
            if parent_meta.get(parent_token_key(branch)) != meta.get(
                    BRANCH_TOKEN):
                raise click.ClickException(token_refusal(branch, parent))
            if BRANCH_MERGING not in meta:
                _set_merging(
                    data_dir, branch,
                    format_timestamp(datetime.now(timezone.utc)))

        try:
            with open_sqlite_backend(branch, data_dir, read_only=True) as backend:
                rows = [
                    backend.nodes.get_raw(row_id)
                    for row_id in sorted(backend.nodes.get_all_ids())
                    ]
            if resume and not {row.id for row in rows} <= parent_ids:
                raise click.ClickException(token_refusal(branch, parent))
            retired_ids = {
                row.id for row in rows
                if row.replaced_by or row.deleted_at is not None
                }
            # In `begin immediate`, so a write enqueue let past the flag
            # check has committed before this read.
            with queue_db(data_dir) as conn:
                conn.execute('begin immediate')
                try:
                    refusal = _queued_refusal(conn, branch)
                    pending_targets = {
                        row[0] for row in conn.execute(
                            'select replaced_id from queue where store = ?'
                            " and status in ('pending', 'failed')"
                            ' and replaced_id is not null',
                            (parent,)).fetchall()
                        }
                finally:
                    conn.execute('commit')
            if not refusal and not resume and pending_targets:
                # A retry follows its target's chain in the parent, so a
                # target replaced since it was queued counts by its chain.
                chained = set()
                with factory.open_backend(
                        parent, data_dir, read_only=True) as backend:
                    for row_id in pending_targets:
                        while row_id is not None and row_id not in chained:
                            chained.add(row_id)
                            row = backend.nodes.get_include_deleted(row_id)
                            row_id = row.replaced_by if row is not None else None
                if retired_ids & chained:
                    refusal = (
                        f'store {parent!r} has a pending or failed replace of a'
                        ' row the branch retired, directly or by its chain; run'
                        ' memman scheduler trigger and wait for the drain, or see'
                        ' memman scheduler queue failed, then memman scheduler'
                        ' queue retry or memman scheduler queue discard; then'
                        ' re-run')
            if refusal:
                raise click.ClickException(refusal)
        except BaseException:
            if not resume:
                _set_merging(data_dir, branch, None)
            raise

        copied = retired = 0
        conflicts = []
        if not resume:
            try:
                with factory.open_backend(parent, data_dir) as backend, \
                        backend.transaction():
                    if backend.meta.get(META_KEY) != meta.get(META_KEY):
                        raise click.ClickException(
                            f'store {parent!r} moved to another embed model'
                            f' during the merge; run {swap_command(branch)}'
                            " with the parent's model, then re-run memman"
                            f' store merge {branch}')
                    dim = Fingerprint.from_json(meta[META_KEY]).dim
                    held = backend.nodes.get_all_ids()
                    for row in rows:
                        if row.id in held:
                            continue
                        if (row.id in retired_ids and row.embedding is not None
                                and len(row.embedding) != dim):
                            row = dataclasses.replace(row, embedding=None)
                        copied += backend.nodes.insert_raw(row)
                    for row in sorted(
                            rows, key=lambda row: row.replaced_by is None):
                        if row.id not in held or row.id not in retired_ids:
                            continue
                        outcome = _retire_copied(
                            backend, branch, row, write=True)
                        if outcome.get('result') == 'retired':
                            retired += 1
                        elif 'result' not in outcome:
                            conflicts.append(outcome)
                    backend.meta.delete(parent_token_key(branch))
            except click.ClickException:
                raise
            except Exception as exc:
                raise click.ClickException(
                    f'merge of {branch!r} into {parent!r} stopped: {exc};'
                    f' re-run memman store merge {branch}') from exc
        else:
            with factory.open_backend(
                    parent, data_dir, read_only=True) as backend:
                for row in rows:
                    if row.id not in retired_ids:
                        continue
                    outcome = _retire_copied(backend, branch, row, write=False)
                    if 'result' not in outcome:
                        conflicts.append(outcome)
        with queue_db(data_dir) as conn:
            _remove_branch(conn, branch, data_dir)
    finally:
        drain_lock.release(lock_fd)

    return {
        'action': 'merged',
        'store': branch,
        'parent': parent,
        'copied': copied,
        'retired': retired,
        'conflicts': conflicts,
        }


def _drop_missing_branch(data_dir: str, branch: str) -> dict[str, Any]:
    """Clear what a branch removed by hand left behind.

    Parameters
    ----------
    data_dir : str
        Base memman data directory. The caller holds its drain lock.
    branch : str
        A branch name whose directory is gone. The parent is the name
        before its first `__`.

    Returns
    -------
    dict[str, Any]
        `action: dropped`, `store`, `parent`, `directory_missing: True`
        and `dropped`, a `{id: None, content, replaces}` entry per write
        still queued for the branch, which the queue then loses.
        `replaces` names the parent row a queued replace targets, else
        None.

    Raises
    ------
    click.ClickException
        Before anything changes: the parent cannot answer, holds a token
        another host or data dir made, or holds no token while no write
        is queued for the name.
    """
    parent = branch.split('__', 1)[0]
    key = parent_token_key(branch)
    os.environ.setdefault('PGCONNECT_TIMEOUT', '3')
    token = None
    parent_ids: set[str] = set()
    try:
        if factory.store_exists(parent, data_dir):
            with factory.open_backend(
                    parent, data_dir, read_only=True) as backend:
                token = backend.meta.get(key)
                parent_ids = backend.nodes.get_all_ids()
        if token is not None:
            if not made_here(token, data_dir):
                raise click.ClickException(
                    f'store {parent!r} holds the token of branch'
                    f' {branch!r} for another host or data dir; drop it'
                    ' there')
            with factory.open_backend(parent, data_dir) as backend:
                if backend.meta.get(key) == token:
                    backend.meta.delete(key)
    except (ConfigError, BackendError, sqlite3.Error) as exc:
        raise click.ClickException(
            f'cannot clear the token of branch {branch!r} in {parent!r}:'
            f' {exc}; re-run when it answers') from exc
    sql = """
select content, replaced_id
from queue
where store = ? and status != 'done'
order by id
"""
    with queue_db(data_dir) as conn:
        conn.execute('begin immediate')
        try:
            queued = conn.execute(sql, (branch,)).fetchall()
            if token is None and not queued:
                raise click.ClickException(str(StoreMissingError(branch)))
            purge_store(conn, branch)
        except BaseException:
            conn.execute('rollback')
            raise
        conn.execute('commit')
    return {
        'action': 'dropped',
        'store': branch,
        'parent': parent,
        'directory_missing': True,
        'dropped': [
            {
                'id': None,
                'content': content,
                'replaces': replaced_id if replaced_id in parent_ids else None,
                }
            for content, replaced_id in queued
            ],
        }


def drop_branch(data_dir: str, branch: str) -> dict[str, Any]:
    """Delete a branch and list the rows written in it.

    Parameters
    ----------
    data_dir : str
        Base memman data directory.
    branch : str
        A store whose meta holds `branch_parent`, or a branch name whose
        directory was removed by hand (see `_drop_missing_branch`).

    Returns
    -------
    dict[str, Any]
        `action: dropped`, `store`, `parent`, `directory_missing: False`
        and `dropped`, a list of `{id, content, replaces}` for each
        current branch row. A copy is always retired, so none is listed.
        `replaces` names the parent row at the root of the row's chain
        in the branch, else None. It is None for every row when the
        parent cannot answer.

    Raises
    ------
    click.ClickException
        On every refusal, before anything is removed: a missing store or
        a non-branch, the active branch, a running drain, queued writes
        for the branch, a merge stopped after its parent commit, the
        state a re-run of merge finishes, or a merge started while the
        parent exists and cannot answer.

    Notes
    -----
    - The parent's `branch_token:<branch>` is removed after the branch,
      when the parent holds this branch's value and answers. A missing
      parent, or an unreachable one when no merge started, leaves it,
      and the drop goes ahead. A failed removal leaves it and still
      returns the listing.
    """
    lock_fd = _acquire_drain_lock(data_dir)
    try:
        if (factory.is_branch_name(branch)
                and not _db.store_exists(data_dir, branch)):
            return _drop_missing_branch(data_dir, branch)
        meta = _read_branch_meta(branch, data_dir)
        parent = meta[BRANCH_PARENT]
        if _db.read_active(data_dir) == branch:
            raise click.ClickException(
                f'store {branch!r} is the active store; run memman store'
                f' use {parent} first')
        with queue_db(data_dir) as conn:
            refusal = _queued_refusal(conn, branch)
        if refusal:
            raise click.ClickException(refusal)
        with open_sqlite_backend(branch, data_dir, read_only=True) as backend:
            branch_ids = backend.nodes.get_all_ids()
            current = backend.nodes.get_all_active()
            roots = {}
            for ins in current:
                root, seen = ins, {ins.id}
                while earlier := [
                        p for p in backend.nodes.predecessors(root.id)
                        if p.id not in seen]:
                    root = earlier[0]
                    seen.add(root.id)
                if root.id != ins.id:
                    roots[ins.id] = root.id
        # Drop holds the drain lock; the libpq default can block for
        # minutes on a host that drops packets.
        os.environ.setdefault('PGCONNECT_TIMEOUT', '3')
        parent_ids = None
        parent_token = None
        try:
            if factory.store_exists(parent, data_dir):
                with factory.open_backend(
                        parent, data_dir, read_only=True) as backend:
                    parent_ids = backend.nodes.get_all_ids()
                    parent_token = backend.meta.get(parent_token_key(branch))
        except (ConfigError, BackendError, sqlite3.Error) as exc:
            if BRANCH_MERGING in meta:
                raise click.ClickException(
                    f'a merge of {branch!r} started, and {parent!r} cannot'
                    f' say whether it holds the branch: {exc}; re-run memman'
                    f' store merge {branch} or this drop when it answers'
                    ) from exc
            logger.debug(f'drop of {branch!r} cannot read {parent!r}: {exc}')
        if (BRANCH_MERGING in meta and parent_ids is not None
                and parent_token is None and branch_ids <= parent_ids):
            raise click.ClickException(
                f'a merge of {branch!r} stopped part way after writing'
                f' {parent!r}; re-run memman store merge {branch} to finish'
                ' it')
        with queue_db(data_dir) as conn:
            _remove_branch(conn, branch, data_dir)
        if parent_token == meta.get(BRANCH_TOKEN):
            # The branch is gone, so no error here may cost the caller
            # the listing of its rows.
            try:
                with factory.open_backend(parent, data_dir) as backend:
                    backend.meta.delete(parent_token_key(branch))
            except Exception as exc:
                logger.warning(
                    f'drop of {branch!r} left {parent_token_key(branch)} in'
                    f' {parent!r}: {exc}')
    finally:
        drain_lock.release(lock_fd)

    return {
        'action': 'dropped',
        'store': branch,
        'parent': parent,
        'directory_missing': False,
        'dropped': [
            {
                'id': ins.id,
                'content': ins.content,
                'replaces': (
                    roots.get(ins.id)
                    if roots.get(ins.id) in (parent_ids or ()) else None),
                }
            for ins in current
            ],
        }
