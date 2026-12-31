"""CLI tests for the `memman backup` group.
"""

import json
import logging
import os
import socket
import tarfile
from datetime import datetime
from pathlib import Path

import memman.backup as backup_mod
import memman.cli as cli_mod
import pytest
from memman import config
from memman.cli import _maybe_fire_backup, cli, list_claude_permissions
from memman.embed.fingerprint import Fingerprint, write_fingerprint
from memman.setup import scheduler as sched
from memman.store.db import write_active
from memman.store.sqlite import open_sqlite_backend
from tests.conftest import invoke, make_insight

_WHOLE = {'failed': [], 'queue_failed': False}


def _break(data_dir: str, part: str) -> None:
    """Make the snapshot of one store, or of the queue, fail.
    """
    if part == 'store':
        (Path(data_dir) / 'data' / 'empty').mkdir()
    else:
        (Path(data_dir) / 'queue.db').write_text('not a database' * 100)


def _seed_store(data_dir: str, store: str = 'default') -> None:
    """Materialize a sqlite store with a fingerprint and one insight.
    """
    backend = open_sqlite_backend(store, data_dir)
    write_fingerprint(backend, Fingerprint('voyage-3-lite', 512))
    backend.nodes.insert(make_insight(id='k1', content='hi'))
    backend.close()
    write_active(data_dir, store)


class TestBackupRun:
    """`backup run` builds a bundle to a target dir.
    """

    def test_emits_bundle_json(self, mm_runner, tmp_path):
        """Verify `backup run TARGET` reports the created bundle path.

        Mutation: run printing no bundle path, or a path to a file never
            written.
        Oracle: the JSON action value and the bundle path's existence on disk.
        """
        _, data_dir = mm_runner
        _seed_store(data_dir)
        result = invoke(mm_runner, ['backup', 'run', str(tmp_path / 'arch')])
        assert result.exit_code == 0, result.output
        out = json.loads(result.output)
        assert out['action'] == 'backed_up'
        assert Path(out['bundle']).exists()

    def test_without_target_errors(self, mm_runner):
        """Verify `backup run` with no argument and no config exits with guidance.

        Mutation: run succeeding or crashing with a traceback when no target is
            set.
        Oracle: nonzero exit code and 'no target' in the output.
        """
        result = invoke(mm_runner, ['backup', 'run'])
        assert result.exit_code != 0
        assert 'no target' in result.output.lower()


class TestBackupList:
    """`backup list` reads sidecar manifests at the target.
    """

    def test_reads_sidecars(self, mm_runner, tmp_path):
        """Verify list shows a fresh bundle with its store names.

        Mutation: list ignoring sidecar manifests, or dropping the store names.
        Oracle: one seeded store 'default' backed up once.
        """
        _, data_dir = mm_runner
        _seed_store(data_dir)
        target = tmp_path / 'arch'
        invoke(mm_runner, ['backup', 'run', str(target)])
        result = invoke(mm_runner, ['backup', 'list', str(target)])
        out = json.loads(result.output)
        assert len(out['backups']) == 1
        assert out['backups'][0]['stores'] == ['default']
        assert out['backups'][0]['failed_stores'] == []

    def test_names_the_failed_stores(self, mm_runner, tmp_path):
        """Verify list names a store whose snapshot failed.

        Mutation: listing a failed store among `stores` with no sign that
            the bundle lacks it.
        Oracle: an empty store directory, which has no database to copy.
        """
        _, data_dir = mm_runner
        _seed_store(data_dir)
        _break(data_dir, 'store')
        target = tmp_path / 'arch'
        run = invoke(mm_runner, ['backup', 'run', str(target)])
        assert run.exit_code == 1
        assert json.loads(run.stdout)['failed'] == ['empty']
        result = invoke(mm_runner, ['backup', 'list', str(target)])
        out = json.loads(result.output)
        assert out['backups'][0]['failed_stores'] == ['empty']


class TestBackupStatus:
    """`backup status` reports config + schedule shape.
    """

    def test_shape(self, mm_runner, monkeypatch):
        """Verify status returns every expected key and the configured scheduler.

        Mutation: omitting a status key, or reading the scheduler from the OS
            instead of MEMMAN_SCHEDULER_KIND.
        Oracle: the literal key tuple and 'serve' set through the env.
        """
        monkeypatch.setenv('MEMMAN_SCHEDULER_KIND', 'serve')
        result = invoke(mm_runner, ['backup', 'status'])
        assert result.exit_code == 0, result.output
        out = json.loads(result.output)
        for key in ('cron', 'target', 'keep', 'last_fired',
                    'installed', 'next_run', 'scheduler'):
            assert key in out
        assert out['scheduler'] == 'serve'

    def test_latest_bundle_is_this_hosts(
            self, mm_runner, tmp_path, monkeypatch, env_file):
        """Verify status reads the newest bundle of this host alone.

        Mutation: taking the last name at the target, whose host sorts
            after this one; or leaving out the stores that bundle lacks.
        Oracle: bundles stamped by hand for hosts a and a-b.
        """
        monkeypatch.setattr(socket, 'gethostname', lambda: 'a')
        env_file('MEMMAN_BACKUP_TARGET', str(tmp_path))
        failed = {
            'queue_pending': 0,
            'stores': [{'name': 's1', 'status': 'failed', 'error': 'x'}]}
        for name in ('a-20260101T000000Z', 'a-20260102T000000Z',
                     'a-b-20260103T000000Z'):
            bundle = tmp_path / f'memman-backup-{name}.tar.gz'
            bundle.write_text('x')
            Path(f'{bundle}.manifest.json').write_text(json.dumps(
                failed if name.startswith('a-20260102') else {'stores': []}))
        result = invoke(mm_runner, ['backup', 'status'])
        out = json.loads(result.output)
        assert out['latest_bundle'] == str(
            tmp_path / 'memman-backup-a-20260102T000000Z.tar.gz')
        assert out['failed_stores'] == ['s1']


class TestBackupWorker:
    """The native-timer worker records its last successful fire.
    """

    def test_success_sets_status_last_fired(
            self, mm_runner, fake_home, monkeypatch):
        """Verify a successful worker run shows up as status last_fired.

        Mutation: the worker never stamping backup.state, so status reports
            last_fired null on every systemd and launchd host.
        Oracle: the minute keys read from the clock either side of the run.
        """
        monkeypatch.setattr(
            backup_mod, 'run_backup', lambda data_dir: _WHOLE)
        before = datetime.now().strftime('%Y-%m-%dT%H:%M')
        result = invoke(mm_runner, ['backup', 'worker'])
        after = datetime.now().strftime('%Y-%m-%dT%H:%M')
        assert result.exit_code == 0, result.output
        status = json.loads(invoke(mm_runner, ['backup', 'status']).output)
        assert status['last_fired'] in {before, after}

    def test_failure_leaves_last_fired_unset(
            self, mm_runner, fake_home, monkeypatch):
        """Verify a failed worker run does not stamp backup.state.

        Mutation: stamping before run_backup, so a failed backup reads as
            fired.
        Oracle: a stub run_backup that raises, and read_backup_state None.
        """
        def failing_run(data_dir: str) -> None:
            raise RuntimeError('target unwritable')
        monkeypatch.setattr(backup_mod, 'run_backup', failing_run)
        result = invoke(mm_runner, ['backup', 'worker'])
        assert result.exit_code != 0
        assert sched.read_backup_state() is None

    @pytest.mark.parametrize(
        ('part', 'named'), [('store', 'empty'), ('queue', 'queue.db')])
    def test_partial_bundle_fails_the_run(
            self, mm_runner, fake_home, tmp_path, env_file, part, named):
        """Verify the worker exits nonzero when the bundle lacks a part.

        Mutation: exiting 0 and stamping backup.state after a snapshot
            failure, so no unit or status report shows it.
        Oracle: a store directory with no database, and a queue.db that is
            not a database.
        """
        _, data_dir = mm_runner
        _seed_store(data_dir)
        _break(data_dir, part)
        env_file('MEMMAN_BACKUP_TARGET', str(tmp_path / 'arch'))
        result = invoke(mm_runner, ['backup', 'worker'])
        assert result.exit_code == 1
        assert named in result.output
        assert sched.read_backup_state() is None
        assert len(list((tmp_path / 'arch').glob('*.tar.gz'))) == 1


class TestBackupSchedule:
    """`backup schedule` validates cron, writes env, installs the trigger.
    """

    def test_writes_env_and_creates_target(
            self, mm_runner, tmp_path, monkeypatch):
        """Verify schedule persists cron, target, and keep, and creates the target.

        Mutation: skipping an env key, a wrong default keep, or leaving a
            missing target directory uncreated.
        Oracle: parsed env file values; keep of 7 as the default.
        """
        _, data_dir = mm_runner
        monkeypatch.setattr(
            sched, 'install_backup',
            lambda dd, cron: {'platform': 'stub'})
        target = tmp_path / 'arch_sched'
        result = invoke(
            mm_runner, ['backup', 'schedule', '0 3 * * *', str(target)])
        assert result.exit_code == 0, result.output
        assert target.is_dir()
        env = config.parse_env_file(config.env_file_path(data_dir))
        assert env[config.BACKUP_CRON] == '0 3 * * *'
        assert env[config.BACKUP_TARGET] == str(target)
        assert env[config.BACKUP_KEEP] == '7'

    def test_rejects_bad_cron(self, mm_runner, tmp_path):
        """Verify an out-of-range cron field is rejected before install.

        Mutation: installing the trigger before validating the expression.
        Oracle: nonzero exit and 'invalid cron' in the output.
        """
        result = invoke(
            mm_runner,
            ['backup', 'schedule', '99 3 * * *', str(tmp_path / 'x')])
        assert result.exit_code != 0
        assert 'invalid cron' in result.output.lower()


class TestBackupRestore:
    """`backup restore` confirms before overwriting and runs under the lock.
    """

    def test_aborts_without_yes(self, mm_runner, tmp_path):
        """Verify answering 'n' at the confirm prompt aborts the restore.

        Mutation: restoring without honoring the confirmation answer.
        Oracle: nonzero exit code after input 'n'.
        """
        runner, data_dir = mm_runner
        _seed_store(data_dir)
        bundle = json.loads(invoke(
            mm_runner, ['backup', 'run', str(tmp_path / 'arch_r')]).output
            )['bundle']
        result = runner.invoke(
            cli, ['--data-dir', data_dir, 'backup', 'restore', bundle],
            input='n\n')
        assert result.exit_code != 0

    def test_incompatible_bundle_exits_clean(self, mm_runner, tmp_path):
        """Verify a bundle with an unsupported format_version exits with a clean error.

        Mutation: letting the RuntimeError from an unsupported format escape as
            a traceback.
        Oracle: nonzero exit, exception not a RuntimeError, and
            'format_version' in the output.
        """
        staging = tmp_path / 'st'
        staging.mkdir()
        (staging / 'manifest.json').write_text(json.dumps({
            'format_version': 999, 'stores': [], 'active_store': 'default'}))
        (staging / 'env.nonsecret').write_text('\n')
        bundle = tmp_path / 'bad.tar.gz'
        with tarfile.open(bundle, 'w:gz') as tar:
            tar.add(staging, arcname='.')
        result = invoke(mm_runner, ['backup', 'restore', str(bundle), '--yes'])
        assert result.exit_code != 0
        assert not isinstance(result.exception, RuntimeError)
        assert 'format_version' in result.output

    def test_runs_with_yes(self, mm_runner, tmp_path):
        """Verify `--yes` restores the store and reports the action.

        Mutation: restore skipping the store, or reporting a different action.
        Oracle: JSON action 'restored' with 'default' among the restored
            stores.
        """
        _, data_dir = mm_runner
        _seed_store(data_dir)
        bundle = json.loads(invoke(
            mm_runner, ['backup', 'run', str(tmp_path / 'arch_r2')]).output
            )['bundle']
        result = invoke(mm_runner, ['backup', 'restore', bundle, '--yes'])
        assert result.exit_code == 0, result.output
        out = json.loads(result.output[result.output.index('{'):])
        assert out['action'] == 'restored'
        assert 'default' in out['restored']

    def test_creates_an_owner_only_data_dir(self, mm_runner, tmp_path):
        """Verify a restore into a missing data dir makes it 0700.

        Mutation: the directory created at the caller's umask, so doctor
            fails it and another user can list it.
        Oracle: mode 0700 under umask 022, and the caller's umask intact
            after the command.
        """
        runner, data_dir = mm_runner
        _seed_store(data_dir)
        bundle = json.loads(invoke(
            mm_runner, ['backup', 'run', str(tmp_path / 'arch_m')]).output
            )['bundle']
        fresh = tmp_path / 'fresh_mode'

        previous = os.umask(0o022)
        try:
            result = runner.invoke(
                cli, ['--data-dir', str(fresh), 'backup', 'restore',
                      bundle, '--yes'])
        finally:
            umask_after = os.umask(previous)

        assert result.exit_code == 0, result.output
        assert fresh.stat().st_mode & 0o777 == 0o700
        assert umask_after == 0o022


class TestBackupPermissions:
    """The worker is hidden and no backup subcommand is claude-callable.
    """

    def test_worker_hidden_from_help(self, mm_runner):
        """Verify `backup --help` does not advertise the hidden worker.

        Mutation: dropping hidden=True from the worker command.
        Oracle: the word 'worker' absent from the help text.
        """
        result = invoke(mm_runner, ['backup', '--help'])
        assert 'worker' not in result.output

    def test_backup_excluded_from_claude_permissions(self):
        """Verify no backup entry leaks into the Claude allow-list.

        Mutation: registering a backup subcommand as Claude-callable.
        Oracle: no 'backup' substring in list_claude_permissions().
        """
        assert not any('backup' in entry for entry in list_claude_permissions())


class TestMaybeFireBackup:
    """The serve-loop hook fires at most once per matching minute.
    """

    def test_fires_once_per_minute(
            self, mm_runner, fake_home, monkeypatch, env_file):
        """Verify a matching cron runs the backup once and a same-minute retry no-ops.

        Mutation: dropping the last-fired guard, so the serve loop backs up on
            every tick of the same minute.
        Oracle: a call counter after two invocations at one timestamp.
        """
        _, data_dir = mm_runner
        monkeypatch.setenv('MEMMAN_SCHEDULER_KIND', 'serve')
        env_file('MEMMAN_BACKUP_CRON', '* * * * *')
        calls: list = []

        def _record_backup(target_dir):
            calls.append(target_dir)
            return _WHOLE

        monkeypatch.setattr(backup_mod, 'run_backup', _record_backup)
        now = datetime(2026, 6, 27, 3, 0, 0)
        _maybe_fire_backup(data_dir, now)
        _maybe_fire_backup(data_dir, now)
        assert len(calls) == 1

    def test_settle_runs_before_backup(
            self, mm_runner, fake_home, monkeypatch, env_file):
        """Verify the settle hook runs before the backup when firing.

        Mutation: running the backup before the queue drain, or skipping
            settle.
        Oracle: recorded call order ['settle', 'backup'].
        """
        _, data_dir = mm_runner
        monkeypatch.setenv('MEMMAN_SCHEDULER_KIND', 'serve')
        env_file('MEMMAN_BACKUP_CRON', '* * * * *')
        order: list = []

        def _record_backup(target_dir):
            order.append('backup')
            return _WHOLE

        monkeypatch.setattr(backup_mod, 'run_backup', _record_backup)
        _maybe_fire_backup(
            data_dir, datetime(2026, 6, 27, 3, 0, 0),
            settle=lambda: order.append('settle'))
        assert order == ['settle', 'backup']

    def test_defers_to_native_timer(self, mm_runner, monkeypatch, env_file):
        """Verify the hook no-ops on a systemd host where the native timer owns backups.

        Mutation: firing from the serve loop while a native timer also fires.
        Oracle: an empty call list under a stubbed systemd scheduler.
        """
        _, data_dir = mm_runner
        monkeypatch.setattr(sched, 'detect_scheduler', lambda: 'systemd')
        env_file('MEMMAN_BACKUP_CRON', '* * * * *')
        calls: list = []
        monkeypatch.setattr(
            backup_mod, 'run_backup', calls.append)
        _maybe_fire_backup(data_dir, datetime(2026, 6, 27, 3, 0, 0))
        assert calls == []

    @pytest.mark.parametrize(
        ('cron', 'pass_times', 'fails', 'expected'), [
            ('0 3 * * *', ['02:58:20', '03:03:27', '03:08:31'], False, 1),
            ('0 3 * * *', ['02:58:20', '03:03:27', '03:08:31'], True, 1),
            ('0 3 * * *', ['02:59:20', '03:03:27'], False, 1),
            ('0 3 * * *', ['02:59:50', '03:00:10'], False, 1),
            ('0 3 * * *', ['03:00:10', '03:00:50'], True, 1),
            ('* * * * *', ['02:58:20', '03:03:27', '03:08:31'], False, 3),
            ])
    def test_serve_runs_one_backup_per_cron_time_between_passes(
            self, mm_runner, fake_home, monkeypatch, env_file, cron,
            pass_times, fails, expected):
        """Verify serve runs a cron time that falls between two passes, once.

        Mutation: testing the cron against the current minute alone, which
            misses 03:00; dropping either end of the window; retrying a
            failed backup on the next pass; or running one backup per missed
            minute.
        Oracle: a call count per clock script, worked out by hand.
        """
        _, data_dir = mm_runner
        monkeypatch.setenv('MEMMAN_SCHEDULER_KIND', 'serve')
        env_file('MEMMAN_BACKUP_CRON', cron)
        clock = [
            datetime.fromisoformat(f'2026-06-27T{at}') for at in pass_times]

        class ScriptedClock(datetime):
            """datetime whose now() steps through the pass times."""

            @classmethod
            def now(cls, tz=None):
                if len(clock) == 1:
                    cli_mod._request_stop()
                return clock.pop(0)

        calls: list = []

        def _record_backup(target_dir):
            calls.append(target_dir)
            if fails:
                raise OSError('target is gone')
            return _WHOLE

        monkeypatch.setattr(cli_mod, 'datetime', ScriptedClock)
        monkeypatch.setattr(
            cli_mod, '_drain_queue', lambda *args, **kwargs: {'claimed': 0})
        monkeypatch.setattr(backup_mod, 'run_backup', _record_backup)

        result = invoke(mm_runner, ['scheduler', 'serve', '--interval', '0'])

        assert result.exit_code == 0, result.output
        assert clock == []
        assert len(calls) == expected

    def test_partial_bundle_is_an_error_and_leaves_the_minute_unstamped(
            self, mm_runner, fake_home, monkeypatch, env_file, caplog):
        """Verify serve reports a bundle that lacks a store.

        Mutation: stamping backup.state after a partial bundle, so status
            reports a good run.
        Oracle: a stub result naming store s1, one ERROR record naming it,
            and no stamp.
        """
        _, data_dir = mm_runner
        monkeypatch.setenv('MEMMAN_SCHEDULER_KIND', 'serve')
        env_file('MEMMAN_BACKUP_CRON', '* * * * *')
        monkeypatch.setattr(
            backup_mod, 'run_backup',
            lambda dd: {'failed': ['s1'], 'queue_failed': False})
        _maybe_fire_backup(data_dir, datetime(2026, 6, 27, 3, 0, 0))
        errors = [
            r.getMessage() for r in caplog.records
            if r.levelno == logging.ERROR]
        assert len(errors) == 1
        assert 's1' in errors[0]
        assert sched.read_backup_state() is None
