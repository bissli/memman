"""Recall ranks the fused keyword, vector and recency anchors directly.

Also covers the prime status line, the stores a maintenance pass opens
and the end of a rebuild whose enrichment fails.
"""

import json
import time
from datetime import datetime, timedelta, timezone
from typing import Any, NoReturn

import pytest
from click.testing import CliRunner
from memman.cli import cli
from memman.maintenance import run_maintenance
from memman.pipeline import enrich
from memman.queue import open_queue_db
from memman.search import recall as recall_mod
from memman.search.recall import ANCHOR_TOP_K, RERANK_SHORTLIST, run_recall
from memman.store import factory
from memman.store.db import open_db
from memman.store.node import insert_insight
from tests.conftest import _vec, invoke, make_insight, parse_remember
from tests.conftest import set_created_at


def _remember(runner: tuple, text: str) -> str:
    """Store `text` verbatim and return its id.
    """
    res = invoke(runner, ['remember', text])
    assert res.exit_code == 0, res.output
    return parse_remember(res, runner)['id']


def test_the_newest_row_scores_above_an_older_one_on_recency(backend):
    """Verify the anchor score carries recency into the blended score.

    Mutation: deleting the anchor term or zeroing its weight, which
        scores both rows 0 on a query with no keyword or vector match.
    Oracle: two rows matching nothing, a day apart: the time channel
        ranks the newer first, so min-max gives it anchor 1.0 and the
        older 0.0.
    """
    now = datetime.now(timezone.utc)
    backend.nodes.insert(make_insight(id='older', content='alpha body'))
    backend.nodes.insert(make_insight(id='newer', content='beta body'))
    set_created_at(backend, 'older', now - timedelta(days=2))
    set_created_at(backend, 'newer', now - timedelta(days=1))

    rows = {r['insight'].id: r for r in run_recall(
        backend, 'zzz', None, 5)['results']}

    assert rows['newer']['signals']['anchor'] == pytest.approx(1.0)
    assert rows['newer']['score'] > rows['older']['score']


def test_the_vector_channel_alone_widens_to_the_rerank_shortlist(
        backend, monkeypatch):
    """Verify the vector channel seeds RERANK_SHORTLIST rows, keyword 30.

    Mutation: the vector channel cut at `anchor_k`, which shrinks the
        rerank pool below its shortlist, or not cut at all, or the
        keyword channel widened with it.
    Oracle: RERANK_SHORTLIST + 5 old rows at positive cosines behind
        ANCHOR_TOP_K recent rows with no vector, counted by `via`, and
        a stub that records the keyword limit.
    """
    now = datetime.now(timezone.utc)
    for i in range(ANCHOR_TOP_K):
        backend.nodes.insert(make_insight(id=f'new-{i}', content=f'row {i}'))
    for i in range(RERANK_SHORTLIST + 5):
        backend.nodes.insert(make_insight(id=f'vec-{i}', content=f'row {i}'))
        backend.nodes.update_embedding(
            f'vec-{i}', _vec(1.0, 0.01 * i), 'test-model')
        set_created_at(backend, f'vec-{i}', now - timedelta(days=1))
    keyword_limits = []
    real_keyword = recall_mod.keyword_search

    def spying_keyword(
            pool: Any, query: str, limit: int, counts: Any) -> Any:
        keyword_limits.append(limit)
        return real_keyword(pool, query, limit, counts)

    monkeypatch.setattr(recall_mod, 'keyword_search', spying_keyword)

    resp = run_recall(backend, 'zzz', _vec(1.0), 0)

    by_vector = [r for r in resp['results'] if r['via'] == 'vector']
    assert len(by_vector) == RERANK_SHORTLIST
    assert keyword_limits == [ANCHOR_TOP_K]


def test_the_time_channel_stays_at_anchor_top_k(backend):
    """Verify recency seeds at most ANCHOR_TOP_K rows.

    Mutation: widening the time channel along with the vector one,
        which floods the pool with recent rows whatever the query.
    Oracle: ANCHOR_TOP_K + 5 rows matching nothing, recalled
        unbounded: only the time channel reaches them.
    """
    for i in range(ANCHOR_TOP_K + 5):
        backend.nodes.insert(make_insight(id=f't-{i}', content=f'row {i}'))

    resp = run_recall(backend, 'zzz', None, 0)

    assert len(resp['results']) == ANCHOR_TOP_K


def test_the_prime_status_line_counts_insights_only(mm_runner):
    """Verify the SessionStart status line counts rows and names no edges.

    Mutation: the status line still reading an edge count, which on a
        store without the table falls back to the bare line with no
        count at all.
    Oracle: the first output line on a one-row store.
    """
    _remember(mm_runner, 'a prime row')

    result = CliRunner().invoke(cli, ['prime'], input='{}')

    first = result.output.splitlines()[0]
    assert '(1 insight' in first
    assert 'edge' not in first


def test_a_maintenance_pass_opens_no_untouched_store(mm_runner, monkeypatch):
    """Verify maintenance opens only the stores the drain touched.

    Mutation: keeping the all-stores pass, which opens every store on
        disk at every drain.
    Oracle: a spy on `open_backend` across a pass with no touched
        store, over two stores on disk.
    """
    _, data_dir = mm_runner
    _remember(mm_runner, 'first store row')
    assert invoke(mm_runner, ['store', 'create', 'quiet']).exit_code == 0
    assert invoke(mm_runner, [
        '--store', 'quiet', 'remember', 'quiet store row']).exit_code == 0
    opened = []
    real_open = factory.open_backend

    def spying_open(store: str, *args: Any, **kwargs: Any) -> Any:
        opened.append(store)
        return real_open(store, *args, **kwargs)

    monkeypatch.setattr(factory, 'open_backend', spying_open)
    conn = open_queue_db(data_dir)
    try:
        run_maintenance(
            queue_conn=conn, touched_stores=set(), store_contexts={},
            deadline_monotonic=time.monotonic() + 60)
    finally:
        conn.close()

    assert opened == []


@pytest.mark.scheduler_stopped
def test_a_rebuild_whose_enrichment_fails_still_terminates(
        tmp_path, monkeypatch):
    """Verify a failing enrichment still ends a rebuild with nothing pending.

    Mutation: selecting pending rows on `enriched_at is null` instead
        of `enrich_attempted_at is null`, so a row whose enrichment
        raises stays selectable and the rebuild loop never exits.
    Oracle: the rebuild's own `remaining`, and the row's two stamps:
        `enrich_attempted_at` set by the attempt, `enriched_at` left
        null.
    """
    monkeypatch.delenv('MEMMAN_STORE', raising=False)
    data_dir = str(tmp_path / 'memman')
    store_path = tmp_path / 'memman' / 'data' / 'default'
    db = open_db(str(store_path))
    insert_insight(db, make_insight(id='fail-1', content='a row to rebuild'))
    db.close()

    def failing_enrich(insight: Any, client: Any) -> NoReturn:
        raise RuntimeError('enrichment down')

    monkeypatch.setattr(enrich, 'enrich_with_llm', failing_enrich)

    result = CliRunner().invoke(cli, [
        '--data-dir', data_dir, 'enrich'])

    assert result.exit_code == 0, result.output
    assert json.loads(result.output)['remaining'] == 0
    db = open_db(str(store_path))
    attempted, enriched = db._conn.execute(
        "select enrich_attempted_at, enriched_at from insights"
        " where id = 'fail-1'"
        ).fetchone()
    db.close()
    assert attempted is not None
    assert enriched is None
