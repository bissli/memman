"""The swap's final switch, on every backend.
"""

import threading
import time

import pytest
from memman.embed.fingerprint import Fingerprint, stored_fingerprint
from memman.embed.fingerprint import write_fingerprint
from memman.embed.swap import STATE_DONE, SwapPlan, run_swap
from memman.store.errors import SwapCutoverRefused
from memman.store.model import Insight
from tests.conftest import EMBEDDING_DIM

TARGET = Fingerprint(model='stub-target-d384', dim=384)
PLAN = SwapPlan(target_model=TARGET.model, target_dim=TARGET.dim)
OLD_MODEL = 'voyage-3-lite'
OLD = Fingerprint(model=OLD_MODEL, dim=EMBEDDING_DIM)


class _StubEmbedder:
    """Embedder for `TARGET` that can fail on one numbered batch.
    """

    model = TARGET.model

    def __init__(
            self, fail_on_batch: int = 0, dim: int = TARGET.dim) -> None:
        self.dim = dim
        self.fail_on_batch = fail_on_batch
        self.batches = 0

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        self.batches += 1
        if self.batches == self.fail_on_batch:
            raise RuntimeError('embed outage')
        return [[0.5] * self.dim for _ in texts]


def _add_row(backend, rid: str, *, embedded: bool = True) -> None:
    """Insert one current row, on the old model unless `embedded` is False.
    """
    with backend.transaction():
        backend.nodes.insert(Insight(id=rid, content=f'content {rid}'))
        if embedded:
            backend.nodes.update_embedding(
                rid, [0.1] * EMBEDDING_DIM, OLD_MODEL)


def _vectors(backend, backend_kind: str) -> dict[str, tuple[str | None, int]]:
    """`{id: (embedding_model, width)}` of every current row.
    """
    current = 'deleted_at is null and replaced_by is null'
    if backend_kind == 'sqlite':
        rows = backend._db._query(
            'select id, embedding_model, length(embedding) / 8'
            f' from insights where {current}').fetchall()
    else:
        with backend._conn.cursor() as cur:
            cur.execute(
                'select id, embedding_model, vector_dims(embedding)'
                f' from {backend._schema}.insights where {current}')
            rows = cur.fetchall()
    return {r[0]: (r[1], r[2]) for r in rows}


def test_resume_embeds_a_row_that_sorts_before_the_filled_ones(
        backend, backend_kind, monkeypatch):
    """A row stored between stop and resume moves to the target model.

    Mutation: the bug itself - the resumed backfill starting after the
        last id it filled, so a new row with a smaller id keeps its old
        vector under the new fingerprint.
    Oracle: every current row, the late 'a-late' included, on the
        target model and width.
    """
    for rid in ('row-1', 'row-2', 'row-3', 'row-4'):
        _add_row(backend, rid)
    monkeypatch.setenv('MEMMAN_EMBED_SWAP_BATCH_SIZE', '2')
    with pytest.raises(RuntimeError, match='embed outage'):
        run_swap(backend, _StubEmbedder(fail_on_batch=2), PLAN)
    _add_row(backend, 'a-late')

    run_swap(backend, _StubEmbedder(), PLAN)

    assert _vectors(backend, backend_kind) == dict.fromkeys(
        ('a-late', 'row-1', 'row-2', 'row-3', 'row-4'),
        (TARGET.model, TARGET.dim))


def test_cutover_refuses_one_unfilled_row_and_resume_finishes(
        backend, backend_kind, monkeypatch):
    """One unfilled current row stops the switch until a resume fills it.

    Mutation: no check at cutover, or a check comparing the count of
        pending vectors with the count of old ones, which the row that
        has a pending vector and no old one balances.
    Oracle: a row added after the backfill's last read and before the
        switch, then its target vector once the second run ends.
    """
    _add_row(backend, 'row-1')
    _add_row(backend, 'row-bare', embedded=False)
    real_iter = backend.iter_for_swap
    late = []

    def _iter_then_add(*args):
        rows = real_iter(*args)
        if not rows and not late:
            late.append('row-late')
            _add_row(backend, 'row-late')
        return rows

    monkeypatch.setattr(backend, 'iter_for_swap', _iter_then_add)
    with pytest.raises(SwapCutoverRefused, match='backfill is incomplete'):
        run_swap(backend, _StubEmbedder(), PLAN)
    assert backend.meta.get('embed_swap_state') == 'backfilling'

    assert run_swap(backend, _StubEmbedder(), PLAN).state == STATE_DONE

    assert _vectors(backend, backend_kind)['row-late'] == (
        TARGET.model, TARGET.dim)


def test_every_current_row_names_the_target_model_after_a_swap(
        backend, backend_kind):
    """The switch records the target model beside each new vector.

    Mutation: the cutover moving the vector and leaving
        `embedding_model`, so a later `embed reembed` embeds the row
        again.
    Oracle: the plan's hand-set model name on both rows.
    """
    _add_row(backend, 'row-1')
    _add_row(backend, 'row-2')

    run_swap(backend, _StubEmbedder(), PLAN)

    assert _vectors(backend, backend_kind) == {
        'row-1': (TARGET.model, TARGET.dim),
        'row-2': (TARGET.model, TARGET.dim),
        }


def test_a_failed_fingerprint_write_rolls_the_switch_back(
        backend, backend_kind, monkeypatch):
    """Vectors and fingerprint change together or not at all.

    Mutation: the cutover committing before the fingerprint write, so a
        crash between them leaves new vectors under the old fingerprint.
    Oracle: the old model and width on the row, the fingerprint read
        before the run, and the backfilling state.
    """
    _add_row(backend, 'row-1')
    before = stored_fingerprint(backend)

    def _fail(*args, **kwargs):
        raise RuntimeError('fingerprint write failed')

    monkeypatch.setattr('memman.embed.swap.write_fingerprint', _fail)
    with pytest.raises(RuntimeError, match='fingerprint write failed'):
        run_swap(backend, _StubEmbedder(), PLAN)

    assert _vectors(backend, backend_kind) == {
        'row-1': (OLD_MODEL, EMBEDDING_DIM)}
    assert stored_fingerprint(backend) == before
    assert backend.meta.get('embed_swap_state') == 'backfilling'


@pytest.mark.parametrize(('seeded', 'expected'), [
    pytest.param('in_progress', 'idle', id='unfinished-reembed'),
    pytest.param(None, None, id='never-reembedded'),
    ])
def test_swap_settles_an_unfinished_reembed(backend, seeded, expected):
    """A finished swap leaves no re-embed marked as in progress.

    Mutation: the switch leaving `embed_reembed_state` at
        `in_progress`, which refuses a branch of the store, or writing
        the key on a store that never had it.
    Oracle: the hand-set value before the swap and the value after.
    """
    _add_row(backend, 'row-1')
    if seeded:
        backend.meta.set('embed_reembed_state', seeded)

    run_swap(backend, _StubEmbedder(), PLAN)

    assert backend.meta.get('embed_reembed_state') == expected


def test_swap_to_the_stored_model_finishes_an_interrupted_reembed(
        backend, backend_kind):
    """A swap back after a half-done reembed converts the mixed rows.

    Mutation: returning at once because the stored fingerprint names the
        target, which leaves the rows the reembed converted on its model.
    Oracle: a store whose fingerprint names the target, with one row on
        another model and the reembed state in progress.
    """
    write_fingerprint(backend, OLD)
    _add_row(backend, 'row-1')
    with backend.transaction():
        backend.nodes.insert(Insight(id='row-2', content='content row-2'))
        backend.nodes.update_embedding(
            'row-2', [0.2] * OLD.dim, 'half-done-model')
        backend.meta.set('embed_reembed_state', 'in_progress')

    run_swap(
        backend, _StubEmbedder(dim=OLD.dim),
        SwapPlan(target_model=OLD.model, target_dim=OLD.dim))

    assert _vectors(backend, backend_kind) == {
        'row-1': (OLD.model, OLD.dim), 'row-2': (OLD.model, OLD.dim)}
    assert backend.meta.get('embed_reembed_state') == 'idle'


@pytest.mark.parametrize('backend_kind', [
    pytest.param('postgres', marks=pytest.mark.postgres)], indirect=True)
def test_cutover_sees_a_row_another_session_has_yet_to_commit(
        backend, backend_kind):
    """The cutover waits for an open insert, then refuses the unfilled row.

    Mutation: checking for unfilled rows before the table lock, or with
        no lock, so the open insert is missed and its row ends with no
        vector in a store that reports the swap as done.
    Oracle: a second connection that inserts during the backfill and
        commits after the check would have run.
    """
    _add_row(backend, 'row-1')
    other = type(backend)(
        backend._dsn, backend._schema.removeprefix('store_'))
    inserted = threading.Event()

    def _insert_slowly() -> None:
        with other.transaction():
            other.nodes.insert(Insight(id='row-late', content='late'))
            inserted.set()
            time.sleep(1)

    writer = threading.Thread(target=_insert_slowly)

    class _InsertDuringBackfill(_StubEmbedder):
        def embed_batch(self, texts: list[str]) -> list[list[float]]:
            writer.start()
            assert inserted.wait(timeout=10)
            return super().embed_batch(texts)

    try:
        with pytest.raises(SwapCutoverRefused):
            run_swap(backend, _InsertDuringBackfill(), PLAN)
    finally:
        writer.join(timeout=10)
        other.close()
