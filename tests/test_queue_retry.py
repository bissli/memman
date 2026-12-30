"""`scheduler queue retry` of a failed replace, and `queue discard`.

A failed replace holds text written against a row that another
correction may have replaced since. A retry of it must never retire
that correction.
"""

import json
import os
import socket
import sqlite3
import threading

import pytest
from memman import branch as branch_mod
from memman.queue import enqueue, get_row, queue_db, queue_db_path, retry_row
from memman.store.factory import open_backend
from tests.conftest import force_drain, invoke, queued_contents

THREE = 'The retry cap for batch jobs is three.'
FOUR = 'The retry cap for batch jobs is four.'
FIVE = 'The retry cap for batch jobs is five.'


def _write(runner, *args):
    """Queue one write and return its printed reply.
    """
    result = invoke(runner, list(args))
    assert result.exit_code == 0, result.output
    return json.loads(result.output)


def _fail(data_dir, *writes):
    """Mark each queued write failed, as five failed drains do.
    """
    with queue_db(data_dir) as conn:
        for write in writes:
            conn.execute(
                "update queue set status = 'failed' where id = ?",
                (write['queue_id'],))


def _status(data_dir, write):
    """The queue status of one write, or None when its row is gone.
    """
    with queue_db(data_dir) as conn:
        row = get_row(conn, write['queue_id'])
    return row['status'] if row else None


def _queue(runner, verb, write):
    """Run one `scheduler queue` verb on a write's queue row.
    """
    return invoke(
        runner, ['scheduler', 'queue', verb, str(write['queue_id'])])


def _current(data_dir, store):
    """Contents of the store's current rows.
    """
    with open_backend(store, data_dir, read_only=True) as backend:
        return [row.content for row in backend.nodes.get_all_active()]


@pytest.mark.no_auto_drain
@pytest.mark.parametrize('later', ['stored', 'pending'])
def test_retry_refuses_a_replace_whose_target_was_replaced_since(
        cross_backend_runner, later):
    """Verify a retry never retires the correction that landed after it.

    Mutation: `queue retry` requeuing with no look at the target, so the
        drain follows the chain and the older text becomes current; or
        a look at only the store or only the queue.
    Oracle: exit 1 naming the later correction, the row still failed,
        and the later text current after a drain.
    """
    _, data_dir = cross_backend_runner
    target = _write(cross_backend_runner, 'remember', THREE)
    force_drain(data_dir)
    failed = _write(cross_backend_runner, 'replace', target['id'], FOUR)
    _fail(data_dir, failed)
    correction = _write(cross_backend_runner, 'replace', target['id'], FIVE)
    if later == 'stored':
        force_drain(data_dir)

    result = _queue(cross_backend_runner, 'retry', failed)

    force_drain(data_dir)
    assert _current(data_dir, target['store']) == [FIVE]
    assert result.exit_code == 1, result.output
    assert correction['id'] in result.output
    assert _status(data_dir, failed) == 'failed'


@pytest.mark.no_auto_drain
def test_retry_refusal_names_the_three_commands(mm_runner):
    """Verify the second of two failed replaces is refused with its exits.

    Mutation: a refusal that leaves out how to read the failed text, how
        to write it against the current row, or how to drop it.
    Oracle: the three commands, with the queue id and the id of the row
        the first retry stored.
    """
    _, data_dir = mm_runner
    target = _write(mm_runner, 'remember', THREE)
    force_drain(data_dir)
    first = _write(mm_runner, 'replace', target['id'], FOUR)
    _fail(data_dir, first)
    second = _write(mm_runner, 'replace', target['id'], FIVE)
    _fail(data_dir, second)
    retried = _queue(mm_runner, 'retry', first)
    assert retried.exit_code == 0, retried.output
    force_drain(data_dir)

    result = _queue(mm_runner, 'retry', second)

    assert result.exit_code == 1, result.output
    queue_id = second['queue_id']
    assert f'memman scheduler queue show {queue_id}' in result.output
    assert f'memman replace {first["id"]} "<text>"' in result.output
    assert f'memman scheduler queue discard {queue_id}' in result.output


@pytest.mark.no_auto_drain
def test_two_failed_replaces_retried_in_queue_order_both_pass(mm_runner):
    """Verify an earlier pending replace does not block a later one's retry.

    Mutation: the pending check matching any pending replace of the
        target, so the first retry blocks the second.
    Oracle: both retries exit 0, and the later text is current.
    """
    _, data_dir = mm_runner
    target = _write(mm_runner, 'remember', THREE)
    force_drain(data_dir)
    first = _write(mm_runner, 'replace', target['id'], FOUR)
    _fail(data_dir, first)
    second = _write(mm_runner, 'replace', target['id'], FIVE)
    _fail(data_dir, second)

    results = [_queue(mm_runner, 'retry', w) for w in (first, second)]

    assert [r.exit_code for r in results] == [0, 0], results[1].output
    force_drain(data_dir)
    assert _current(data_dir, 'default') == [FIVE]


@pytest.mark.no_auto_drain
def test_retry_takes_a_replace_the_store_already_holds(mm_runner):
    """Verify a write stored before its row failed retries and finishes.

    Mutation: the target check run on a row whose write committed, which
        refuses the retry that would mark the row done.
    Oracle: exit 0, the row done after a drain, and the later
        correction still the one current row.
    """
    _, data_dir = mm_runner
    target = _write(mm_runner, 'remember', THREE)
    force_drain(data_dir)
    stored = _write(mm_runner, 'replace', target['id'], FOUR)
    force_drain(data_dir)
    _fail(data_dir, stored)
    _write(mm_runner, 'replace', stored['id'], FIVE)
    force_drain(data_dir)

    result = _queue(mm_runner, 'retry', stored)

    assert result.exit_code == 0, result.output
    force_drain(data_dir)
    assert _status(data_dir, stored) == 'done'
    assert _current(data_dir, 'default') == [FIVE]


@pytest.mark.no_auto_drain
def test_retry_check_and_requeue_hold_one_write_lock(mm_runner, monkeypatch):
    """Verify a replace racing between check and requeue cannot queue.

    Mutation: the target check outside the queue's write lock, so a
        correction queued after the check is retired by the older text.
    Oracle: a competing replace with no lock wait, run between the
        check and the requeue; the lock error, and no competing row.
    """
    _, data_dir = mm_runner
    target = _write(mm_runner, 'remember', THREE)
    force_drain(data_dir)
    failed = _write(mm_runner, 'replace', target['id'], FOUR)
    _fail(data_dir, failed)
    outcomes = []

    def _compete_then_retry(conn, row_id):
        writer = sqlite3.connect(
            queue_db_path(data_dir), isolation_level=None, timeout=0)
        try:
            enqueue(
                writer, store='default', content=FIVE,
                replaced_id=target['id'])
            outcomes.append('queued')
        except sqlite3.OperationalError as exc:
            outcomes.append(str(exc))
        finally:
            writer.close()
        return retry_row(conn, row_id)

    monkeypatch.setattr('memman.cli.retry_row', _compete_then_retry)

    result = _queue(mm_runner, 'retry', failed)

    assert result.exit_code == 0, result.output
    assert outcomes == ['database is locked']
    assert FIVE not in queued_contents(data_dir)


@pytest.mark.no_auto_drain
@pytest.mark.parametrize('verb', ['merge', 'drop'])
def test_a_discard_unblocks_the_merge_and_drop_of_a_branch(mm_runner, verb):
    """Verify a refused retry leaves a way to merge or drop its branch.

    Mutation: no command that deletes a failed row, so a write whose
        retry is refused blocks both verbs for good; or a refusal that
        does not name that command.
    Oracle: the verb refused naming `queue discard`, then exit 0 once
        the row is discarded.
    """
    _, data_dir = mm_runner
    target = _write(mm_runner, 'remember', THREE)
    force_drain(data_dir)
    branch = branch_mod.create_branch(data_dir, 'default', 'rearch')['store']
    failed = _write(
        mm_runner, 'replace', '--store', branch, target['id'], FOUR)
    _fail(data_dir, failed)
    _write(mm_runner, 'replace', '--store', branch, target['id'], FIVE)
    force_drain(data_dir)
    assert _queue(mm_runner, 'retry', failed).exit_code == 1

    refused = invoke(mm_runner, ['store', verb, branch])
    discarded = _queue(mm_runner, 'discard', failed)
    result = invoke(mm_runner, ['store', verb, branch])

    assert refused.exit_code == 1, refused.output
    assert 'memman scheduler queue discard' in refused.output
    assert discarded.exit_code == 0, discarded.output
    assert result.exit_code == 0, result.output


@pytest.mark.no_auto_drain
def test_merge_blocked_by_a_failed_parent_replace_names_discard(mm_runner):
    """Verify merge names `queue discard` for a failed replace in the parent.

    Mutation: the parent check naming only `queue failed`, which leaves
        a replace whose retry is refused with no exit.
    Oracle: the command in the refusal, then exit 0 after a discard.
    """
    _, data_dir = mm_runner
    target = _write(mm_runner, 'remember', THREE)
    force_drain(data_dir)
    branch = branch_mod.create_branch(data_dir, 'default', 'rearch')['store']
    _write(mm_runner, 'replace', '--store', branch, target['id'], FIVE)
    force_drain(data_dir)
    failed = _write(mm_runner, 'replace', target['id'], FOUR)
    _fail(data_dir, failed)

    refused = invoke(mm_runner, ['store', 'merge', branch])
    discarded = _queue(mm_runner, 'discard', failed)
    result = invoke(mm_runner, ['store', 'merge', branch])

    assert refused.exit_code == 1, refused.output
    assert 'memman scheduler queue discard' in refused.output
    assert discarded.exit_code == 0, discarded.output
    assert result.exit_code == 0, result.output


@pytest.mark.no_auto_drain
def test_discard_deletes_only_a_failed_write(mm_runner):
    """Verify `queue discard` refuses a pending write and deletes a failed one.

    Mutation: the delete without its status test, which drops a write
        the drain has yet to store.
    Oracle: exit 1 and the row still pending; then, once failed, exit 0
        and the row gone.
    """
    _, data_dir = mm_runner
    write = _write(mm_runner, 'remember', THREE)

    refused = _queue(mm_runner, 'discard', write)

    assert refused.exit_code == 1, refused.output
    assert _status(data_dir, write) == 'pending'
    _fail(data_dir, write)
    result = _queue(mm_runner, 'discard', write)
    assert result.exit_code == 0, result.output
    assert _status(data_dir, write) is None


@pytest.fixture
def silent_server(mm_runner):
    """A port that accepts connections, never answers, and tries a write.

    Yields `(port, outcomes)`. On each connection the server queues a
    write to the `default` store with no wait for the queue's lock, and
    appends 'queued' or the lock error to `outcomes`.
    """
    _, data_dir = mm_runner
    outcomes: list[str] = []
    held = []
    listener = socket.create_server(('127.0.0.1', 0))

    def _serve():
        while True:
            try:
                held.append(listener.accept()[0])
            except OSError:
                return
            writer = sqlite3.connect(
                queue_db_path(data_dir), isolation_level=None, timeout=0)
            try:
                enqueue(writer, store='default', content=THREE)
                outcomes.append('queued')
            except sqlite3.OperationalError as exc:
                outcomes.append(str(exc))
            finally:
                writer.close()

    thread = threading.Thread(target=_serve, daemon=True)
    thread.start()
    yield listener.getsockname()[1], outcomes
    listener.shutdown(socket.SHUT_RDWR)
    listener.close()
    thread.join(timeout=5)
    for conn in held:
        conn.close()


@pytest.mark.no_auto_drain
@pytest.mark.parametrize('silent', ['store', 'branch parent'])
def test_retry_on_a_silent_postgres_server_blocks_no_other_write(
        mm_runner, env_file, monkeypatch, silent_server, silent):
    """Verify a retry holds no queue lock while it waits for Postgres.

    Mutation: the store, or the parent a branch reads through, opened
        inside the queue's write lock, which blocks every `remember`
        until the connect times out; or no connect timeout.
    Oracle: a write from the server's own thread, made during the
        connect with no lock wait; exit 1 with the row still failed.
    """
    pytest.importorskip('psycopg')
    _, data_dir = mm_runner
    monkeypatch.setenv('PGCONNECT_TIMEOUT', 'unset')
    monkeypatch.delenv('PGCONNECT_TIMEOUT')
    port, outcomes = silent_server
    invoke(mm_runner, ['store', 'create', 'work'])
    target = _write(mm_runner, 'remember', '--store', 'work', THREE)
    force_drain(data_dir)
    store = 'work'
    if silent == 'branch parent':
        store = branch_mod.create_branch(data_dir, 'work', 'rearch')['store']
    failed = _write(
        mm_runner, 'replace', '--store', store, target['id'], FOUR)
    _fail(data_dir, failed)
    env_file('MEMMAN_BACKEND_work', 'postgres')
    env_file(
        'MEMMAN_POSTGRES_DSN_work',
        f'host=127.0.0.1 port={port} dbname=x user=x password=x')

    result = _queue(mm_runner, 'retry', failed)

    assert result.exit_code == 1, result.output
    assert outcomes
    assert set(outcomes) == {'queued'}
    assert os.environ['PGCONNECT_TIMEOUT'] == '3'
    assert _status(data_dir, failed) == 'failed'
