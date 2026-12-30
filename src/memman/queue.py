"""Deferred-write queue for memman.

The synchronous write path appends to this queue; a background worker
(`memman scheduler drain`, hidden) drains it and runs the
full remember pipeline.
Single SQLite file at <data_dir>/queue.db with WAL mode. Atomic claim
via update-returning; stale claims are reclaimable after the timeout.
"""

import json
import logging
import os
import sqlite3
import time
import uuid
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from memman.store.errors import BackendError

logger = logging.getLogger('memman')

QUEUE_FILENAME = 'queue.db'
STALE_CLAIM_SECONDS = 600
MAX_ATTEMPTS = 5

STATUS_DONE = 'done'
STATUS_FAILED = 'failed'


@dataclass(slots=True)
class QueueRow:
    """A single queued blob claimed by a worker.
    """

    id: int
    store: str
    content: str
    replaced_id: str | None
    attempts: int
    queue_uuid: str
    author: str | None
    meta: dict[str, str] | None


def queue_db_path(base_dir: str) -> str:
    """Return <base_dir>/queue.db.
    """
    return os.path.join(base_dir, QUEUE_FILENAME)


def open_queue_db(base_dir: str) -> sqlite3.Connection:
    """Open (or create) the queue SQLite database under base_dir.

    Parameters
    ----------
    base_dir : str
        Base data directory, created with any missing parent when
        absent. The database is `<base_dir>/queue.db`.

    Returns
    -------
    sqlite3.Connection
        An open connection the caller owns and closes. `queue_db`
        wraps this function and closes for its callers.

    Raises
    ------
    BackendError
        When `base_dir` cannot be created, or when
        `<base_dir>/queue.db` cannot be opened or read as a database.
        Never a bare `OSError` or `sqlite3.Error`: the CLI root group
        catches `BackendError` alone, and `memman remember` opens the
        queue before any store.
    """
    try:
        Path(base_dir).mkdir(mode=0o755, exist_ok=True, parents=True)
    except OSError as exc:
        raise BackendError(
            f'cannot create data directory {base_dir}: {exc}') from exc
    path = queue_db_path(base_dir)
    try:
        conn = sqlite3.connect(path, isolation_level=None)
    except sqlite3.Error as exc:
        raise BackendError(
            f'cannot open queue database {path}: {exc}') from exc
    try:
        conn.execute('pragma journal_mode=wal')
        conn.execute('pragma busy_timeout=5000')
        _migrate(conn)
    except sqlite3.Error as exc:
        conn.close()
        raise BackendError(
            f'cannot open queue database {path}: {exc}') from exc
    except Exception:
        conn.close()
        raise
    return conn


@contextmanager
def queue_db(base_dir: str) -> Generator[sqlite3.Connection, None, None]:
    """Context-managed open/close around `open_queue_db`.

    The deferred-write queue is always SQLite, so this is the canonical
    way to acquire a queue connection scoped to a function body.
    `open_queue_db` stays available for callers that need a raw
    connection lifetime.
    """
    conn = open_queue_db(base_dir)
    try:
        yield conn
    finally:
        conn.close()


_BASELINE_SCHEMA = """
create table if not exists queue (
    id            integer primary key autoincrement,
    store         text not null,
    content       text not null,
    replaced_id   text,
    queue_uuid    text not null unique,
    queued_at     integer not null,
    claimed_at    integer,
    worker_pid    integer,
    attempts      integer not null default 0,
    status        text not null default 'pending'
                  check(status in ('pending','done','failed')),
    last_error    text,
    processed_at  integer,
    author        text,
    meta          text
);

create index if not exists idx_queue_ready
    on queue(status, queued_at asc)
    where status = 'pending';

create index if not exists idx_queue_store
    on queue(store);

create table if not exists worker_runs (
    id            integer primary key autoincrement,
    started_at    integer not null,
    finished_at   integer,
    worker_pid    integer,
    rows_claimed  integer not null default 0,
    rows_done     integer not null default 0,
    rows_failed   integer not null default 0,
    duration_ms   integer,
    error         text
);

create index if not exists idx_worker_runs_started
    on worker_runs(started_at desc);
"""


def _migrate(conn: sqlite3.Connection) -> None:
    """Apply the canonical queue schema.

    Single-user tool: one authoritative schema (`_BASELINE_SCHEMA`),
    always the latest. `create table if not exists` creates a fresh
    queue database; pre-existing databases must already match the
    canonical shape -- wipe and recreate on schema change rather than
    carrying `alter` migrations.
    """
    conn.executescript(_BASELINE_SCHEMA)


def enqueue(
        conn: sqlite3.Connection,
        store: str,
        content: str,
        replaced_id: str | None = None,
        author: str | None = None,
        meta: dict[str, str] | None = None,
        ) -> tuple[int, str]:
    """Append a blob to the queue.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open queue.db connection.
    store : str
        Store the drain writes the row into.
    content : str
        The memory text, stored as written.
    replaced_id : str or None, default None
        Id of the insight this write replaces when the worker
        commits it; set by the `replace` command. It may name a write
        still in the queue, and `claim` holds this row while that
        write is pending.
    author : str or None, default None
        Resolved from the agent's shell at enqueue time and carried to
        the drain; the drain never re-resolves it from the environment.
    meta : dict[str, str] or None, default None
        The `--meta` pairs as given; an empty value removes its key
        when the drain applies them. None or `{}` stores NULL.

    Returns
    -------
    tuple[int, str]
        `(row_id, queue_uuid)`. `row_id` addresses the queue row, which
        `purge_done` drops a minute after the drain. `queue_uuid`
        becomes the id of the insight the drain stores, so a caller
        holds the insight's id before the insight exists.

    Notes
    -----
    - `queue_uuid` (the idempotency key) is minted here, never passed
      in: a uuid4 survives a `backup.restore` that rewinds the
      AUTOINCREMENT counter, where a fresh enqueue would otherwise
      draw a row id an existing insight already claims and be
      silently dropped.
    """
    now = int(time.time())
    queue_uuid = str(uuid.uuid4())
    sql = """
insert into queue (
    store, content, replaced_id,
    queue_uuid, queued_at, author, meta
)
values (?, ?, ?, ?, ?, ?, ?)
"""
    cur = conn.execute(sql, (
        store, content, replaced_id,
        queue_uuid, now, author,
        json.dumps(meta, ensure_ascii=False) if meta else None))
    row_id = cur.lastrowid
    logger.debug(f'queued blob {row_id} for store {store}')
    return row_id, queue_uuid


def find_pending(
        conn: sqlite3.Connection,
        store: str,
        id_or_prefix: str,
        ) -> str | None:
    """Resolve an id or unambiguous prefix to a write still in the queue.

    A write the drain is storing right now still matches, since it
    stays pending while a worker holds its claim.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open queue.db connection.
    store : str
        Only writes queued for this store match.
    id_or_prefix : str
        A full write id, as `remember` and `replace` print it, or any
        prefix of one.

    Returns
    -------
    str or None
        Full id of the one pending write that matches; None when none
        does.

    Raises
    ------
    ValueError
        When the prefix matches more than one pending write.
    """
    sql = """
select queue_uuid from queue
where store = ? and status = 'pending'
  and substr(queue_uuid, 1, length(?)) = ?
"""
    rows = conn.execute(
        sql, (store, id_or_prefix, id_or_prefix)).fetchall()
    if len(rows) > 1:
        raise ValueError(
            f'prefix {id_or_prefix!r} matches {len(rows)} queued writes')
    return rows[0][0] if rows else None


def find_pending_replace(
        conn: sqlite3.Connection,
        store: str,
        replaced_id: str,
        after_id: int = 0,
        ) -> tuple[str, str] | None:
    """Return the newest pending replace of one target, or None.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open queue.db connection.
    store : str
        Only writes queued for this store match.
    replaced_id : str
        Full id of the target, stored or queued.
    after_id : int, default 0
        Only writes queued after this queue row id match.

    Returns
    -------
    tuple[str, str] or None
        `(id, content)` of the newest pending write whose
        `replaced_id` is `replaced_id`; None when none is pending.
    """
    sql = """
select queue_uuid, content from queue
where store = ? and status = 'pending' and replaced_id = ? and id > ?
order by id desc
limit 1
"""
    row = conn.execute(sql, (store, replaced_id, after_id)).fetchone()
    return (row[0], row[1]) if row else None


def claim(
        conn: sqlite3.Connection,
        worker_pid: int,
        stores: list[str] | None = None,
        ) -> QueueRow | None:
    """Atomically claim the oldest pending (or stale-claimed) row.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open queue.db connection.
    worker_pid : int
        Process id stamped on the claim.
    stores : list[str] or None, default None
        Claim only rows for these stores; None or empty claims from
        every store.

    Returns
    -------
    QueueRow or None
        The claimed row with `attempts` already bumped; None when no
        row is available. The caller retires it with `mark_done` or
        `mark_failed`.

    Notes
    -----
    - A replace waits while an earlier pending write in its store is
      its target or is itself a replace, so replaces land in the order
      they were queued, whatever retries they take. A write that
      fails stops holding the rows behind it.
    - A claim older than `STALE_CLAIM_SECONDS` is reclaimable, so a
      worker that dies mid-row strands nothing.
    """
    now = int(time.time())
    store_filter = ''
    store_params: list = []
    if stores:
        placeholders = ','.join('?' * len(stores))
        store_filter = f' and store in ({placeholders})'
        store_params = list(stores)

    sql = f"""
update queue
set claimed_at = ?,
    worker_pid = ?,
    attempts   = attempts + 1
where id = (
    select id from queue candidate
    where status = 'pending'
      and (claimed_at is null or claimed_at <= ? - ?)
      {store_filter}
      and not exists (
        select 1 from queue earlier
        where earlier.status = 'pending'
          and earlier.store = candidate.store
          and earlier.id < candidate.id
          and (earlier.queue_uuid = candidate.replaced_id
               or (candidate.replaced_id is not null
                   and earlier.replaced_id is not null))
      )
    order by queued_at asc
    limit 1
)
returning id, store, content, replaced_id,
          attempts, queue_uuid, author, meta
"""
    params = [now, worker_pid, now, STALE_CLAIM_SECONDS, *store_params]
    row = conn.execute(sql, params).fetchone()
    if row is None:
        return None
    return QueueRow(
        id=row[0], store=row[1], content=row[2],
        replaced_id=row[3],
        attempts=row[4], queue_uuid=row[5], author=row[6],
        meta=None if row[7] is None else json.loads(row[7]))


def list_pending(conn: sqlite3.Connection, stores: list[str]) -> list[QueueRow]:
    """Pending queue rows of the named stores, claimed rows included.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open queue database.
    stores : list[str]
        Store names to read; an empty list returns no rows.

    Returns
    -------
    list[QueueRow]
        Oldest first. `meta` is None for a write queued without pairs;
        an empty value is a key the write removes.
    """
    if not stores:
        return []
    sql = f"""
select id, store, content, replaced_id, attempts, queue_uuid, author, meta
from queue
where status = 'pending' and store in ({','.join('?' * len(stores))})
order by id
"""
    return [
        QueueRow(
            id=row[0], store=row[1], content=row[2],
            replaced_id=row[3],
            attempts=row[4], queue_uuid=row[5], author=row[6],
            meta=None if row[7] is None else json.loads(row[7]))
        for row in conn.execute(sql, stores).fetchall()
        ]


def mark_done(conn: sqlite3.Connection, row_id: int) -> None:
    """Mark a claimed row as successfully processed.
    """
    now = int(time.time())
    sql = """
update queue
set status = ?,
    processed_at = ?,
    claimed_at = null,
    worker_pid = null
where id = ?
"""
    cur = conn.execute(sql, (STATUS_DONE, now, row_id))
    if cur.rowcount == 0:
        logger.warning(f'mark_done: queue row {row_id} not found')
    else:
        logger.debug(f'queue row {row_id} marked done')


def mark_failed(
        conn: sqlite3.Connection,
        row_id: int,
        error: str,
        ) -> None:
    """Mark a claimed row as failed or release it for retry with backoff.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open queue.db connection.
    row_id : int
        The claimed queue row.
    error : str
        Stored as `last_error`, cut to its first 1000 characters.

    Notes
    -----
    - At `attempts >= MAX_ATTEMPTS` the row moves to status `failed`
      and drops its claim. A missing row logs a warning and changes
      nothing.
    - Below that, the row is released for retry after
      `min(60 * 2**(attempts-1), STALE_CLAIM_SECONDS)` seconds, so a
      permanent failure (bad credentials, rate limits) does not hit
      upstream on every drain tick.
    """
    row = conn.execute(
        'select attempts from queue where id = ?',
        (row_id,)).fetchone()
    if row is None:
        logger.warning(f'mark_failed: queue row {row_id} not found')
        return
    attempts = row[0]
    if attempts >= MAX_ATTEMPTS:
        now = int(time.time())
        fail_sql = """
update queue
set status = ?,
    last_error = ?,
    processed_at = ?,
    claimed_at = null,
    worker_pid = null
where id = ?
"""
        conn.execute(
            fail_sql, (STATUS_FAILED, error[:1000], now, row_id))
        logger.warning(
            f'queue row {row_id} failed after {attempts} attempts: {error[:200]}')
    else:
        backoff_seconds = min(
            60 * (2 ** (attempts - 1)), STALE_CLAIM_SECONDS)
        reclaim_at = (
            int(time.time()) - STALE_CLAIM_SECONDS + backoff_seconds)
        conn.execute(
            'update queue set last_error = ?, claimed_at = ? where id = ?',
            (error[:1000], reclaim_at, row_id))
        logger.debug(
            f'queue row {row_id} deferred for retry (attempt {attempts});'
            f' unlocks in {backoff_seconds}s')


def stats(conn: sqlite3.Connection) -> dict:
    """Return counts by status plus oldest-pending age.

    Returns
    -------
    dict
        One count per queue status (`pending`, `done`, `failed`), and
        `oldest_pending_age_seconds` (None when nothing is pending).
    """
    result = {
        'pending': 0,
        'done': 0,
        'failed': 0,
        'oldest_pending_age_seconds': None,
        }
    rows = conn.execute(
        'select status, count(*) from queue group by status').fetchall()
    for status, count in rows:
        if status in result:
            result[status] = count

    oldest = conn.execute(
        "select queued_at from queue where status = 'pending'"
        ' order by queued_at asc limit 1').fetchone()
    if oldest is not None:
        result['oldest_pending_age_seconds'] = (
            int(time.time()) - oldest[0])
    return result


def list_rows(
        conn: sqlite3.Connection,
        status: str | None = None,
        limit: int = 50,
        ) -> list[dict]:
    """Return queue rows as dicts, newest first.

    Parameters
    ----------
    conn : sqlite3.Connection
        Queue database connection.
    status : str or None, default None
        Keep only rows with this status; None or empty keeps all.
    limit : int, default 50
        Maximum rows returned.

    Returns
    -------
    list[dict]
        One dict per row. `content_preview` is the first 80 characters
        of the content.
    """
    sql = """
select id, store, queued_at, claimed_at,
       attempts, status, processed_at, substr(content, 1, 80),
       last_error
from queue
"""
    params: tuple = ()
    if status:
        sql += ' where status = ?'
        params = (status,)
    sql += ' order by queued_at desc limit ?'
    params = (*params, limit)
    rows = conn.execute(sql, params).fetchall()
    out = [{
            'id': r[0],
            'store': r[1],
            'queued_at': r[2],
            'claimed_at': r[3],
            'attempts': r[4],
            'status': r[5],
            'processed_at': r[6],
            'content_preview': r[7],
            'last_error': r[8],
            } for r in rows]
    return out


def get_row(
        conn: sqlite3.Connection,
        row_id: int,
        ) -> dict | None:
    """One queue row by column name, `meta` decoded, or None when gone.
    """
    sql = """
select id, store, content, queued_at, claimed_at,
       worker_pid, attempts, status, last_error, processed_at,
       queue_uuid, author, replaced_id, meta
from queue
where id = ?
"""
    row = conn.execute(sql, (row_id,)).fetchone()
    if row is None:
        return None
    return {
        'id': row[0], 'store': row[1], 'content': row[2],
        'queued_at': row[3],
        'claimed_at': row[4], 'worker_pid': row[5],
        'attempts': row[6], 'status': row[7],
        'last_error': row[8], 'processed_at': row[9],
        'queue_uuid': row[10], 'author': row[11],
        'replaced_id': row[12],
        'meta': json.loads(row[13]) if row[13] else None,
        }


def retry_row(conn: sqlite3.Connection, row_id: int) -> bool:
    """Re-queue a failed row. Returns True if a row was updated.
    """
    sql = """
update queue
set status = 'pending',
    attempts = 0,
    last_error = null,
    claimed_at = null,
    worker_pid = null,
    processed_at = null
where id = ? and status = ?
"""
    cur = conn.execute(sql, (row_id, STATUS_FAILED))
    return cur.rowcount > 0


def discard_row(conn: sqlite3.Connection, row_id: int) -> bool:
    """Delete a failed row. Returns True if a row was deleted.
    """
    cur = conn.execute(
        'delete from queue where id = ? and status = ?',
        (row_id, STATUS_FAILED))
    return cur.rowcount > 0


DONE_RETENTION_SECONDS = 60


def purge_done(conn: sqlite3.Connection) -> int:
    """Delete `done` queue rows older than `DONE_RETENTION_SECONDS`.

    The grace window avoids racing concurrent readers that may still
    inspect a freshly-completed row via `memman queue list`.
    """
    cutoff = int(time.time()) - DONE_RETENTION_SECONDS
    cur = conn.execute(
        "delete from queue where status = 'done' and processed_at <= ?",
        (cutoff,))
    return cur.rowcount


def purge_store(conn: sqlite3.Connection, store: str) -> int:
    """Delete a store's queue rows and return how many.

    `memman store remove` calls this so the worker does not re-attempt
    the store's in-flight rows against a missing data dir.
    """
    cur = conn.execute(
        'delete from queue where store = ?', (store,))
    return cur.rowcount


def purge_worker_runs(conn: sqlite3.Connection) -> int:
    """Drop worker_runs rows older than 7 days.

    Returns the deleted row count. Every drain writes a heartbeat row
    (an empty drain at most once per `HEARTBEAT_MIN_INTERVAL_SECONDS`),
    so without pruning the table grows without bound. The maintenance
    phase calls this once per drain.
    """
    cutoff = int(time.time()) - 7 * 86400
    cur = conn.execute(
        'delete from worker_runs where started_at < ?', (cutoff,))
    return cur.rowcount


def start_worker_run(
        conn: sqlite3.Connection, worker_pid: int) -> int:
    """Record the start of a drain. Returns the worker_runs.id.
    """
    now = int(time.time())
    cur = conn.execute(
        'insert into worker_runs (started_at, worker_pid)'
        ' values (?, ?)',
        (now, worker_pid))
    return cur.lastrowid


def finish_worker_run(
        conn: sqlite3.Connection,
        run_id: int,
        rows_claimed: int,
        rows_done: int,
        rows_failed: int,
        error: str | None = None) -> None:
    """Stamp finish time, row counts, and duration onto a worker_runs row.

    Parameters
    ----------
    conn : sqlite3.Connection
        Queue database connection.
    run_id : int
        `worker_runs.id` from `start_worker_run`. `duration_ms` is
        NULL when it matches no row.
    rows_claimed : int
        Rows the drain claimed.
    rows_done : int
        Rows that finished successfully.
    rows_failed : int
        Rows that failed.
    error : str or None, default None
        Fatal error text for the run.
    """
    cur = conn.execute(
        'select started_at from worker_runs where id = ?',
        (run_id,)).fetchone()
    now = int(time.time())
    duration_ms: int | None = None
    if cur is not None:
        duration_ms = int((now - cur[0]) * 1000)
    update_sql = """
update worker_runs
set finished_at = ?,
    duration_ms = ?,
    rows_claimed = ?,
    rows_done = ?,
    rows_failed = ?,
    error = ?
where id = ?
"""
    conn.execute(update_sql, (
        now, duration_ms, rows_claimed, rows_done, rows_failed,
        error, run_id))


def last_worker_run(conn: sqlite3.Connection) -> dict | None:
    """Return the most recent worker_runs row as a dict, or None.

    Adds `in_progress` (true when finished_at is null), `elapsed_seconds`
    (time since started_at, useful for both in-progress and finished
    runs), and `alive` (true when the worker_pid is still a live process)
    so callers can distinguish healthy in-progress runs from hung or
    orphaned ones without log parsing.
    """
    sql = """
select id, started_at, finished_at, worker_pid, rows_claimed,
       rows_done, rows_failed, duration_ms, error
from worker_runs
order by started_at desc
limit 1
"""
    row = conn.execute(sql).fetchone()
    if row is None:
        return None

    started_at = row[1]
    finished_at = row[2]
    worker_pid = row[3]
    in_progress = finished_at is None

    elapsed = None
    if started_at:
        ref = finished_at if finished_at is not None else int(time.time())
        elapsed = max(0, ref - started_at)

    alive: bool | None = None
    if in_progress and worker_pid:
        try:
            os.kill(worker_pid, 0)
            alive = True
        except OSError:
            alive = False

    return {
        'id': row[0],
        'started_at': started_at,
        'finished_at': finished_at,
        'worker_pid': worker_pid,
        'rows_claimed': row[4],
        'rows_done': row[5],
        'rows_failed': row[6],
        'duration_ms': row[7],
        'error': row[8],
        'in_progress': in_progress,
        'elapsed_seconds': elapsed,
        'alive': alive,
        }
