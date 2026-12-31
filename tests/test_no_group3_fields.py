"""An insight's text and meta are searchable, and its summary is graded.

Covers the listing and keyword indexes, the enrichment reply, doctor's
coverage check and the keys `insights review` prints.
"""

import json

from memman.doctor import check_enrichment_coverage
from memman.pipeline.enrich import ENRICHMENT_SYSTEM_PROMPT, enrich_with_llm
from memman.store.db import open_db
from tests.conftest import invoke, make_insight


def _index_definitions(backend):
    """Map each insights index name to its definition, on either backend.
    """
    if hasattr(backend, '_db'):
        rows = backend._db._query(
            "select name, sql from sqlite_master where type = 'index'"
            " and tbl_name = 'insights' and sql is not null").fetchall()
        return {r[0]: r[1] for r in rows}
    with backend._conn.cursor() as cur:
        cur.execute(
            'select indexname, indexdef from pg_indexes'
            " where schemaname = %s and tablename = 'insights'",
            (backend._schema,))
        return {r[0]: r[1] for r in cur.fetchall()}


def test_the_listing_index_covers_created_at(backend):
    """Verify the `--basic` listing index holds created_at.

    Mutation: dropping `created_at` from the listing index in either
        baseline schema, so a newest-first listing sorts every row.
    Oracle: the column list in the catalog's definition of the index.
    """
    definitions = _index_definitions(backend)
    listing = next(d for n, d in definitions.items()
                   if n.startswith('idx_insights_current_listing'))

    assert listing.endswith('(deleted_at, replaced_by, created_at)')


def test_the_sqlite_keyword_index_holds_content_and_meta(tmp_path):
    """Verify `insights_fts` indexes content and meta, and names no entities.

    Mutation: keeping the `entities` column in `_FTS_STATEMENTS`, so
        the keyword channel still matches a name that only the caller
        typed.
    Oracle: `pragma table_info(insights_fts)` and the trigger text in
        `sqlite_master` on a fresh store.
    """
    db = open_db(str(tmp_path / 'fts'))
    try:
        columns = [r[1] for r in db._conn.execute(
            'pragma table_info(insights_fts)')]
        triggers = [r[0] for r in db._conn.execute(
            "select sql from sqlite_master where type = 'trigger'"
            " and name like 'insights_fts_%'")]
    finally:
        db.close()

    assert columns == ['content', 'meta']
    assert len(triggers) == 3
    assert not any('entities' in t for t in triggers)


def test_the_enrichment_prompt_asks_for_a_summary_alone():
    """Verify the enrichment call asks for and returns a summary alone.

    Mutation: keeping the keyword field in `ENRICHMENT_SYSTEM_PROMPT`,
        or passing a returned `keywords` list through, which bills
        output tokens nothing stores.
    Oracle: the prompt text, and the result keys on a reply that
        carries both fields.
    """

    class _Client:
        def complete(self, system, user, **kwargs):
            return json.dumps({
                'keywords': ['kombu'],
                'summary': 'A broker choice.',
                })

    ins = make_insight(
        id='enrich-1',
        content='The team picked RabbitMQ as the broker for the worker pool.')

    result = enrich_with_llm(ins, _Client())

    assert 'keyword' not in ENRICHMENT_SYSTEM_PROMPT.lower()
    assert result == {'summary': 'A broker choice.'}


def test_enrichment_coverage_counts_a_missing_summary(backend):
    """Verify doctor's coverage check counts a row with no summary.

    Mutation: dropping `missing_summary` from the check's detail, or
        counting only rows with an empty string and missing a null.
    Oracle: a one-row store whose row was never enriched.
    """
    backend.nodes.insert(make_insight(id='cov-1', content='coverage row'))

    detail = check_enrichment_coverage(backend)['detail']

    assert detail['missing_summary'] == 1


def test_insights_review_reports_no_importance(mm_runner):
    """Verify `insights review` flags a row and prints no importance.

    Mutation: keeping the `importance` key in `review_results`, which
        reads a field the insight no longer has.
    Oracle: the flagged row's keys, on content that carries an AWS
        instance id.
    """
    invoke(mm_runner, [
        'remember',
        ('An outage traced to instance i-0c220c2402a5245bc running out of'
         ' memory')])

    data = json.loads(invoke(mm_runner, ['insights', 'review']).output)

    assert data['total_flagged'] == 1
    assert set(data['review_results'][0]) == {
        'id', 'content', 'quality_warnings'}
