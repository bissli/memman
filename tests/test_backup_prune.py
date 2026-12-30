"""Unit tests for memman.backup.prune (keep-last-N by UTC stamp).
"""

import json
import socket
from pathlib import Path

import pytest
from memman.backup import prune


@pytest.fixture(autouse=True)
def _host_h1(monkeypatch):
    """Name this host h1, the host the fake bundles carry.
    """
    monkeypatch.setattr(socket, 'gethostname', lambda: 'h1')


def _touch_bundle(target: Path, stamp: str, host: str = 'h1') -> Path:
    """Create a fake bundle + sidecar named with `stamp`.
    """
    bundle = target / f'memman-backup-{host}-{stamp}.tar.gz'
    bundle.write_text('x')
    (target / f'{bundle.name}.manifest.json').write_text('{}')
    return bundle


class TestPrune:
    """Retention deletes oldest bundles beyond `keep`.
    """

    def test_keeps_newest_n_by_timestamp(self, tmp_path):
        """Verify prune keeps the newest `keep` bundles and removes older ones.

        Mutation: sorting ascending, so the newest bundles are removed.
        Oracle: three hand-stamped bundles with the two newest expected left.
        """
        for stamp in ('20260101T000000Z', '20260102T000000Z',
                      '20260103T000000Z'):
            _touch_bundle(tmp_path, stamp)
        removed = prune(str(tmp_path), keep=2)
        remaining = sorted(
            p.name for p in tmp_path.glob('memman-backup-*.tar.gz'))
        assert remaining == [
            'memman-backup-h1-20260102T000000Z.tar.gz',
            'memman-backup-h1-20260103T000000Z.tar.gz']
        assert len(removed) == 1

    def test_removes_sidecar_with_bundle(self, tmp_path):
        """Verify a removed bundle takes its manifest sidecar with it.

        Mutation: deleting the bundle and leaving the `.manifest.json` behind.
        Oracle: filesystem existence after prune(keep=0).
        """
        bundle = _touch_bundle(tmp_path, '20260101T000000Z')
        prune(str(tmp_path), keep=0)
        assert not bundle.exists()
        assert not (tmp_path / f'{bundle.name}.manifest.json').exists()

    def test_keep_geq_count_is_noop(self, tmp_path):
        """Verify keep larger than the bundle count removes nothing.

        Mutation: an off-by-one slice that removes a bundle when keep exceeds
            the count.
        Oracle: an empty removed list and two bundles on disk.
        """
        _touch_bundle(tmp_path, '20260101T000000Z')
        _touch_bundle(tmp_path, '20260102T000000Z')
        removed = prune(str(tmp_path), keep=5)
        assert removed == []
        assert len(list(tmp_path.glob('memman-backup-*.tar.gz'))) == 2

    def test_malformed_name_skipped(self, tmp_path):
        """Verify a bundle without a parseable stamp is never pruned.

        Mutation: pruning or crashing on a file whose name has no timestamp.
        Oracle: filesystem existence after prune(keep=0).
        """
        good = _touch_bundle(tmp_path, '20260102T000000Z')
        bad = tmp_path / 'memman-backup-nostamp.tar.gz'
        bad.write_text('x')
        prune(str(tmp_path), keep=0)
        assert not good.exists()
        assert bad.exists()

    def test_leaves_the_bundles_of_every_other_host(self, tmp_path):
        """Verify prune counts and removes this host's bundles alone.

        Mutation: pruning across hosts, or matching the host as a name
            prefix, so host h1 claims the bundles of host h1-b.
        Oracle: two bundles for each of two hosts, with only the older
            bundle of h1 expected gone.
        """
        old, new = '20260101T000000Z', '20260102T000000Z'
        for host in ('h1', 'h1-b'):
            _touch_bundle(tmp_path, old, host)
            _touch_bundle(tmp_path, new, host)
        removed = prune(str(tmp_path), keep=1)
        assert removed == [str(tmp_path / f'memman-backup-h1-{old}.tar.gz')]
        assert len(list(tmp_path.glob('memman-backup-*.tar.gz'))) == 3

    @pytest.mark.parametrize(
        'stores', [None, 5, ['a'], [{'status': 'failed'}]])
    def test_a_malformed_sidecar_counts_as_partial(self, tmp_path, stores):
        """Verify a sidecar of the wrong shape neither raises nor reads whole.

        Mutation: trusting the shape of a sidecar, so one bad file on the
            backup target stops every later prune.
        Oracle: an older whole bundle that survives keep=1 beside it.
        """
        whole = _touch_bundle(tmp_path, '20260101T000000Z')
        bad = _touch_bundle(tmp_path, '20260102T000000Z')
        for bundle, listed in ((whole, []), (bad, stores)):
            Path(f'{bundle}.manifest.json').write_text(
                json.dumps({'queue_pending': 0, 'stores': listed}))
        assert prune(str(tmp_path), keep=1) == []
