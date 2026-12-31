"""Background-scheduler setup for the memman drain worker.

Detects platform (systemd on Linux, launchd on macOS) and writes the
appropriate user-scope unit / plist that runs `memman scheduler drain
--timeout N` once per interval, 60 s by default. Units handle
sleep/power-off catch-up natively.

Every `INSTALLABLE_KEYS` value present in `os.environ` at install time
is persisted to `<MEMMAN_DATA_DIR>/env` at mode 600. memman reads that
file itself; no shell ever sources it, so a value such as
`~anthropic/claude-haiku-latest` reaches memman unexpanded.
"""

import fcntl
import logging
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from memman import config
from memman.setup._atomic import atomic_write_secure

SYSTEMD_TIMER_NAME = 'memman-enrich.timer'
SYSTEMD_SERVICE_NAME = 'memman-enrich.service'
LAUNCHD_LABEL = 'com.memman.enrich'
SYSTEMD_BACKUP_TIMER_NAME = 'memman-backup.timer'
SYSTEMD_BACKUP_SERVICE_NAME = 'memman-backup.service'
LAUNCHD_BACKUP_LABEL = 'com.memman.backup'
BACKUP_STATE_FILENAME = 'backup.state'
STATE_FILENAME = 'scheduler.state'
SERVE_INTERVAL_FILENAME = 'scheduler.serve_interval'
SCHEDULER_KIND_SERVE = 'serve'
DEBUG_STATE_FILENAME = 'debug.state'

STATE_STARTED = 'started'
STATE_STOPPED = 'stopped'

DEBUG_ON = 'on'
DEBUG_OFF = 'off'
VALID_DEBUG_STATES = (DEBUG_ON, DEBUG_OFF)


def _state_file_path() -> Path:
    """Return ~/.memman/scheduler.state. Per-host; never synced.
    """
    return Path.home() / '.memman' / STATE_FILENAME


def _enforce_data_dir_perms(data_dir: str) -> None:
    """Tighten ~/.memman, ~/.memman/logs, ~/.memman/data to 0700.
    """
    base = Path(data_dir)
    base.mkdir(parents=True, exist_ok=True)
    base.chmod(0o700)
    for sub in ('logs', 'data'):
        d = base / sub
        d.mkdir(parents=True, exist_ok=True)
        d.chmod(0o700)


def read_state() -> str:
    """Return STATE_STARTED iff state file says 'started', else STATE_STOPPED.
    """
    path = _state_file_path()
    try:
        value = path.read_text().strip()
    except OSError:
        return STATE_STOPPED
    return STATE_STARTED if value == STATE_STARTED else STATE_STOPPED


def write_state(state: str) -> None:
    """Atomically persist the scheduler intent state.
    """
    if state not in {STATE_STARTED, STATE_STOPPED}:
        raise ValueError(f'invalid scheduler state {state!r}')
    atomic_write_secure(_state_file_path(), state + '\n')


def clear_state() -> None:
    """Remove the state file if present (used on uninstall).
    """
    path = _state_file_path()
    if path.exists():
        path.unlink()


def _backup_state_path() -> Path:
    """Return ~/.memman/backup.state. Per-host; never synced.
    """
    return Path.home() / '.memman' / BACKUP_STATE_FILENAME


def read_backup_state() -> str | None:
    """Return the last-fired minute key ('YYYY-MM-DDTHH:MM') or None.
    """
    try:
        return _backup_state_path().read_text().strip() or None
    except OSError:
        return None


def write_backup_state(minute_key: str) -> None:
    """Persist the last-fired minute key for the serve-loop backup guard.
    """
    atomic_write_secure(_backup_state_path(), minute_key + '\n')


def clear_backup_state() -> None:
    """Remove the backup-state file if present (used on uninstall).
    """
    path = _backup_state_path()
    if path.exists():
        path.unlink()


def _serve_interval_path() -> Path:
    """Return ~/.memman/scheduler.serve_interval. Per-host; never synced.
    """
    return Path.home() / '.memman' / SERVE_INTERVAL_FILENAME


def write_serve_interval(seconds: int) -> None:
    """Persist the active serve loop's interval for status/doctor reads.
    """
    atomic_write_secure(_serve_interval_path(), f'{int(seconds)}\n')


def read_serve_interval() -> int | None:
    """Read the persisted serve interval, or None if absent/unreadable.
    """
    path = _serve_interval_path()
    try:
        raw = path.read_text().strip()
    except OSError:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def clear_serve_interval() -> None:
    """Remove the serve interval file if present.
    """
    path = _serve_interval_path()
    if path.exists():
        path.unlink()


def _debug_state_file_path() -> Path:
    """Return ~/.memman/debug.state. Per-host; never synced.
    """
    return Path.home() / '.memman' / DEBUG_STATE_FILENAME


def read_debug_state() -> str:
    """Read the persistent debug-trace state. Missing file -> 'off'.
    """
    path = _debug_state_file_path()
    try:
        value = path.read_text().strip()
    except OSError:
        return DEBUG_OFF
    return value if value in VALID_DEBUG_STATES else DEBUG_OFF


def write_debug_state(state: str) -> None:
    """Atomically persist the debug-trace state.
    """
    if state not in VALID_DEBUG_STATES:
        raise ValueError(f'invalid debug state {state!r}')
    atomic_write_secure(_debug_state_file_path(), state + '\n')


def clear_debug_state() -> None:
    """Remove the debug-state file (used on uninstall).
    """
    path = _debug_state_file_path()
    if path.exists():
        path.unlink()


def set_debug(on: bool) -> list[str]:
    """Toggle the persistent debug-trace flag in ~/.memman/debug.state.
    """
    value = DEBUG_ON if on else DEBUG_OFF
    write_debug_state(value)
    return [f'wrote {_debug_state_file_path()} = {value} (mode 600, atomic)']


def get_debug() -> bool:
    """Return True if ~/.memman/debug.state says 'on'.
    """
    return read_debug_state() == DEBUG_ON


def detect_scheduler() -> str:
    """Return 'systemd', 'launchd', or 'serve' for this host.

    Resolution order:
    1. `MEMMAN_SCHEDULER_KIND=serve` -> 'serve' (explicit opt-in for
       containers and any host that runs `memman scheduler serve` itself).
    2. macOS -> 'launchd'.
    3. Linux with systemctl + /run/systemd/system -> 'systemd'.

    Returns
    -------
    str
        The scheduler kind.

    Raises
    ------
    RuntimeError
        The host matches none of the above. Set
        `MEMMAN_SCHEDULER_KIND=serve` and run `memman scheduler serve`,
        or install systemd/launchd integration.
    """
    if os.environ.get(config.SCHEDULER_KIND) == SCHEDULER_KIND_SERVE:
        return SCHEDULER_KIND_SERVE
    system = platform.system()
    if system == 'Darwin':
        return 'launchd'
    if system == 'Linux':
        if shutil.which('systemctl') and Path('/run/systemd/system').exists():
            return 'systemd'
    raise RuntimeError(
        'no scheduler available on this host'
        f' (platform={system!r});'
        f' set {config.SCHEDULER_KIND}=serve and run'
        ' `memman scheduler serve`, or install systemd / launchd')


def memman_binary_path() -> str:
    """Return the absolute path to the running memman binary.

    Returns
    -------
    str
        The console-script sibling of the current Python interpreter
        (`sys.executable`), so the result does not depend on `$PATH`
        order when several installs coexist (pipx plus a Poetry venv).
        Falls back to `shutil.which` when the sibling does not exist,
        as with system `python3` plus `pip install --user`.

    Raises
    ------
    RuntimeError
        Neither the sibling nor `$PATH` holds a memman binary.
    """
    sibling = Path(sys.executable).with_name('memman')
    if sibling.exists() and os.access(sibling, os.X_OK):
        return str(sibling)
    path = shutil.which('memman')
    if not path:
        raise RuntimeError(
            'memman binary not on PATH; install with pipx')
    return path


def check_interval(value: str | int, kind: str,
                   from_key: bool = False) -> int:
    """Seconds between drains, once value is legal for the scheduler.

    Parameters
    ----------
    value : str | int
        Interval in seconds. Zero, for a loop with no pause, is legal
        under serve alone.
    kind : str
        Scheduler kind, as `detect_scheduler` returns it.
    from_key : bool, default False
        The value is the stored `MEMMAN_INTERVAL`, so the error names
        that key and the command that resets it.

    Returns
    -------
    int
        The interval in seconds.

    Raises
    ------
    RuntimeError
        value is not an integer, is negative, or is under 60 on systemd
        or launchd.
    """
    try:
        seconds = int(value)
    except ValueError:
        problem = f'interval {value!r} is not an integer'
    else:
        if seconds < 0:
            problem = f'interval {seconds}s is negative; must be >= 0'
        elif kind in {'systemd', 'launchd'} and seconds < 60:
            problem = (
                f'interval {seconds}s is too short for {kind};'
                ' minimum is 60s. To use sub-minute intervals, set'
                ' MEMMAN_SCHEDULER_KIND=serve and run'
                ' `memman scheduler serve --interval N`.')
        else:
            return seconds
    if from_key:
        problem = (f'{config.INTERVAL}: {problem}\n'
                   f'Run: memman config set {config.INTERVAL} 60')
    raise RuntimeError(problem)


def install(data_dir: str, knobs: dict[str, str]) -> dict:
    """Install the scheduler trigger for the current environment.

    Writes every key in `knobs` to <data_dir>/env at mode 600 (merging
    with any existing keys) and installs the trigger that runs
    `memman scheduler drain` every `MEMMAN_INTERVAL` seconds.

    Trigger by environment:
      - systemd (Linux host) -> user timer + service
      - launchd (Mac host) -> launch agent plist
      - serve (`MEMMAN_SCHEDULER_KIND=serve`) -> records the configured
        interval and expects the operator to run `memman scheduler serve`
        themselves (typically as PID 1 in a container).

    Parameters
    ----------
    data_dir : str
        Data directory holding the env file.
    knobs : dict[str, str]
        Install-time values of `INSTALLABLE_KEYS`, as
        `config.collect_install_knobs` returns them. The caller omits
        empty values. `MEMMAN_INTERVAL` is required.

    Returns
    -------
    dict
        Platform result with `state` (always STATE_STARTED, so install
        never leaves an installed-but-stopped state) and `env_actions`.

    Raises
    ------
    RuntimeError
        The host has no scheduler or no memman binary, `MEMMAN_INTERVAL`
        is illegal for the scheduler, or the new timer does not start.
        Only the last comes after a write.
    """
    binary = memman_binary_path()
    kind = detect_scheduler()
    interval_seconds = check_interval(
        knobs[config.INTERVAL], kind, from_key=True)

    _enforce_data_dir_perms(data_dir)
    env_actions = _write_env_keys(knobs, data_dir=data_dir)

    if kind == 'systemd':
        result = _install_systemd(binary, data_dir, interval_seconds)
    elif kind == 'launchd':
        result = _install_launchd(binary, data_dir, interval_seconds)
    elif kind == SCHEDULER_KIND_SERVE:
        result = _install_serve(interval_seconds)

    write_state(STATE_STARTED)
    result['state'] = STATE_STARTED
    result['env_actions'] = env_actions
    return result


def _install_serve(interval_seconds: int) -> dict:
    """Record the configured interval for serve-mode hosts.

    Serve mode has no installable artifact - the user runs
    `memman scheduler serve` themselves (typically as PID 1 of a
    container). Install just records the interval so `status` and
    `doctor` can report it.
    """
    write_serve_interval(interval_seconds)
    return {
        'platform': SCHEDULER_KIND_SERVE,
        'interval_seconds': interval_seconds,
        'actions': [
            f'wrote {_serve_interval_path()} (mode 600)',
            ('start `memman scheduler serve` to run the drain loop'
             ' (typically as PID 1 in a container)'),
            ],
        }


def _write_env_keys(updates: dict[str, str],
                    removes: set[str] | None = None,
                    data_dir: str | None = None) -> list[str]:
    """Merge updates into <data_dir>/env, atomically, at mode 600.

    Parameters
    ----------
    updates : dict[str, str]
        Keys to set.
    removes : set[str] | None
        Keys to drop. Keys in neither `updates` nor `removes` are kept.
    data_dir : str | None
        Data directory holding the env file.

    Returns
    -------
    list[str]
        Human-readable actions taken.
    """
    path = config.env_file_path(data_dir)
    existing = config.parse_env_file(path)
    for k in (removes or ()):
        existing.pop(k, None)
    existing.update(updates)
    contents = '\n'.join(f'{k}={v}' for k, v in existing.items()) + '\n'
    atomic_write_secure(path, contents)
    config.reset_file_cache()
    return [f'wrote {path} (mode 600, atomic)']


def _write_env_keys_with_flock(
        updates: dict[str, str],
        removes: set[str] | None = None,
        data_dir: str | None = None) -> list[str]:
    """`_write_env_keys` guarded by an `fcntl.flock` on a sibling lock file.

    Serializes concurrent processes racing to write the same per-store
    key. Single-machine only: flock semantics on NFS or other shared
    filesystems are not guaranteed.

    Parameters
    ----------
    updates : dict[str, str]
        Keys to set.
    removes : set[str] | None
        Keys to drop.
    data_dir : str | None
        Data directory holding the env file.

    Returns
    -------
    list[str]
        Human-readable actions taken.
    """
    path = config.env_file_path(data_dir)
    lock_path = path.with_suffix(path.suffix + '.lock')
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('w') as fd:
        fcntl.flock(fd.fileno(), fcntl.LOCK_EX)
        try:
            return _write_env_keys(updates, removes=removes, data_dir=data_dir)
        finally:
            fcntl.flock(fd.fileno(), fcntl.LOCK_UN)


def uninstall(data_dir: str | None = None) -> dict:
    """Remove the scheduler trigger, clear state, strip secrets.

    Removes systemd units, launchd plist, or serve marker - whichever
    is present. Clears scheduler.state and debug.state. Strips secret
    keys from the env file but keeps non-secret settings so a later
    re-install resurrects model/provider preferences without the user
    having to re-export them.

    Parameters
    ----------
    data_dir : str | None
        Locates the env file. When omitted, falls back to
        `MEMMAN_DATA_DIR` then `~/.memman`.

    Returns
    -------
    dict
        Platform result with `env_actions`.
    """
    clear_state()
    clear_debug_state()
    env_actions = _strip_secrets_from_env_file(data_dir)
    kind = detect_scheduler()
    if kind == 'systemd':
        result = _uninstall_systemd()
    elif kind == 'launchd':
        result = _uninstall_launchd()
    else:
        clear_serve_interval()
        result = {
            'platform': SCHEDULER_KIND_SERVE,
            'actions': [f'removed {_serve_interval_path()}'],
            }
    result['env_actions'] = env_actions
    return result


def _strip_secrets_from_env_file(data_dir: str | None) -> list[str]:
    """Remove secret keys from the env file, keep non-secret settings.
    """
    path = config.env_file_path(data_dir)
    if not path.exists():
        return []
    return _write_env_keys(
        {}, removes=set(config.SECRET_VARS), data_dir=data_dir)


def _systemd_stop_disable(timer_name: str) -> None:
    """Stop and disable a user systemd timer, ignoring failures.
    """
    # Separate stop and disable calls rather than `disable --now`: some
    # systemd versions print a benign dbus error
    # (`DisableUnitFilesWithFlagsAndInstallInfo`) from the combined
    # path. Captured stderr keeps that chatter from the user.
    subprocess.run(
        ['systemctl', '--user', 'stop', timer_name],
        check=False, capture_output=True)
    subprocess.run(
        ['systemctl', '--user', 'disable', timer_name],
        check=False, capture_output=True)


def _require_installed(unit_path: Path) -> None:
    """Raise FileNotFoundError when no scheduler unit sits at `unit_path`.
    """
    if not unit_path.exists():
        raise FileNotFoundError(
            f'scheduler unit not installed at {unit_path};'
            " run 'memman install' first")


def start() -> dict:
    """Activate the scheduler trigger. Idempotent.

    systemd: `systemctl --user enable --now`. launchd: `launchctl load -w`.
    serve: no-op beyond writing the state file.

    Raises
    ------
    FileNotFoundError
        The trigger is not installed (run `memman install` first).
    """
    kind = detect_scheduler()
    if kind == 'systemd':
        timer_path = _systemd_unit_dir() / SYSTEMD_TIMER_NAME
        _require_installed(timer_path)
        subprocess.run(
            ['systemctl', '--user', 'enable', '--now',
             SYSTEMD_TIMER_NAME], check=False)
        _verify_systemd_active()
        write_state(STATE_STARTED)
        return {
            'platform': 'systemd',
            'state': STATE_STARTED,
            'actions': [
                'systemctl --user enable --now memman-enrich.timer'],
            }
    if kind == 'launchd':
        plist_path = _launchd_agent_dir() / f'{LAUNCHD_LABEL}.plist'
        _require_installed(plist_path)
        subprocess.run(
            ['launchctl', 'load', '-w', str(plist_path)], check=False)
        _verify_launchd_loaded()
        write_state(STATE_STARTED)
        return {
            'platform': 'launchd',
            'state': STATE_STARTED,
            'actions': [f'launchctl load -w {plist_path}'],
            }
    write_state(STATE_STARTED)
    return {
        'platform': SCHEDULER_KIND_SERVE,
        'state': STATE_STARTED,
        'actions': [
            f'wrote {_state_file_path()} = {STATE_STARTED}',
            'start `memman scheduler serve` if it is not already running',
            ],
        }


def stop() -> dict:
    """Deactivate the scheduler trigger. Trigger files stay on disk.

    systemd: stop + disable timer (unit file kept). launchd: unload
    plist (plist kept). serve: no-op beyond writing the state file.
    Use `uninstall` to remove trigger files.
    """
    kind = detect_scheduler()
    if kind == 'systemd':
        timer_path = _systemd_unit_dir() / SYSTEMD_TIMER_NAME
        _require_installed(timer_path)
        _systemd_stop_disable(SYSTEMD_TIMER_NAME)
        write_state(STATE_STOPPED)
        return {
            'platform': 'systemd',
            'state': STATE_STOPPED,
            'actions': [
                'systemctl --user stop memman-enrich.timer',
                'systemctl --user disable memman-enrich.timer'],
            }
    if kind == 'launchd':
        plist_path = _launchd_agent_dir() / f'{LAUNCHD_LABEL}.plist'
        _require_installed(plist_path)
        subprocess.run(
            ['launchctl', 'unload', '-w', str(plist_path)], check=False)
        write_state(STATE_STOPPED)
        return {
            'platform': 'launchd',
            'state': STATE_STOPPED,
            'actions': [f'launchctl unload -w {plist_path}'],
            }
    write_state(STATE_STOPPED)
    return {
        'platform': SCHEDULER_KIND_SERVE,
        'state': STATE_STOPPED,
        'actions': [
            f'wrote {_state_file_path()} = {STATE_STOPPED}',
            ('the running serve loop polls this state and will exit'
             ' on its next iteration (within ~`--interval` seconds)'),
            ],
        }


def trigger() -> dict:
    """Dispatch one worker run. The call returns before that run ends.

    Returns
    -------
    dict
        `platform` and the `actions` taken, plus a `note` reporting
        either that the run was dispatched or that one was already in
        progress. The run may still be queued: poll the unit or read
        `memman log worker` for the drain's outcome.

    Raises
    ------
    RuntimeError
        Serve mode, which drains on its own cadence (`scheduler serve
        --once` runs a single drain there), or a failed start command.
    FileNotFoundError
        The unit is not installed.
    """
    kind = detect_scheduler()
    if kind == SCHEDULER_KIND_SERVE:
        raise RuntimeError(
            'scheduler trigger is not applicable in serve mode;'
            ' the serve loop drains on its own cadence.'
            ' Use `memman scheduler serve --once` to run a single drain.')
    if kind == 'systemd':
        service_path = _systemd_unit_dir() / SYSTEMD_SERVICE_NAME
        _require_installed(service_path)
        cmd = ['systemctl', '--user', 'start', '--no-block',
               SYSTEMD_SERVICE_NAME]
        out = subprocess.run(
            cmd, capture_output=True, text=True, check=False)
        if out.returncode != 0:
            stderr = (out.stderr or '').lower()
            if 'already' in stderr:
                return {
                    'platform': 'systemd',
                    'actions': [' '.join(cmd)],
                    'note': 'a scheduled run is already in progress;'
                            ' see `memman log worker`',
                    }
            raise RuntimeError(
                f'systemctl start failed (rc={out.returncode}):'
                f' {out.stderr.strip() or out.stdout.strip()}')
        return {
            'platform': 'systemd',
            'actions': [' '.join(cmd)],
            'note': 'dispatched; see `memman log worker`',
            }
    plist_path = _launchd_agent_dir() / f'{LAUNCHD_LABEL}.plist'
    _require_installed(plist_path)
    cmd = ['launchctl', 'start', LAUNCHD_LABEL]
    out = subprocess.run(
        cmd, capture_output=True, text=True, check=False)
    if out.returncode != 0:
        raise RuntimeError(
            f'launchctl start failed (rc={out.returncode}):'
            f' {out.stderr.strip() or out.stdout.strip()}')
    return {
        'platform': 'launchd',
        'actions': [' '.join(cmd)],
        'note': 'dispatched; see `memman log worker`',
        }


def _verify_systemd_active() -> None:
    """Poll systemctl is-active; raise if the timer isn't active.
    """
    try:
        out = subprocess.run(
            ['systemctl', '--user', 'is-active', SYSTEMD_TIMER_NAME],
            capture_output=True, text=True, check=False, timeout=5)
        state = out.stdout.strip()
    except (subprocess.TimeoutExpired, FileNotFoundError) as exc:
        raise RuntimeError(
            f'could not verify systemd timer state: {exc}') from exc
    if state != 'active':
        raise RuntimeError(
            f'systemd timer is {state!r} after enable;'
            ' check `journalctl --user -u memman-enrich` and confirm'
            ' `loginctl enable-linger` if this is a headless session')


def _verify_launchd_loaded() -> None:
    """Check launchctl list; raise if the job isn't loaded.
    """
    try:
        out = subprocess.run(
            ['launchctl', 'list', LAUNCHD_LABEL],
            capture_output=True, text=True, check=False, timeout=5)
    except (subprocess.TimeoutExpired, FileNotFoundError) as exc:
        raise RuntimeError(
            f'could not verify launchd state: {exc}') from exc
    if out.returncode != 0:
        raise RuntimeError(
            f'launchd job {LAUNCHD_LABEL} is not loaded after'
            ' launchctl load; check ~/.memman/logs/enrich.err')


def _systemd_unit_dir() -> Path:
    """Return the user systemd unit directory.
    """
    return Path.home() / '.config' / 'systemd' / 'user'


def _launchd_agent_dir() -> Path:
    """Return the user launchd agent directory.
    """
    return Path.home() / 'Library' / 'LaunchAgents'


def _install_systemd(binary: str, data_dir: str,
                     interval_seconds: int) -> dict:
    """Write systemd timer+service units and enable the timer.
    """
    unit_dir = _systemd_unit_dir()
    timer_path = unit_dir / SYSTEMD_TIMER_NAME
    service_path = unit_dir / SYSTEMD_SERVICE_NAME
    exec_timeout = max(60, interval_seconds - 20)

    timer_contents = (
        '[Unit]\n'
        'Description=MemMan background enrichment timer\n\n'
        '[Timer]\n'
        'OnBootSec=2min\n'
        f'OnActiveSec={interval_seconds}s\n'
        f'OnUnitActiveSec={interval_seconds}s\n'
        'Persistent=true\n\n'
        '[Install]\n'
        'WantedBy=timers.target\n')

    env_file = config.env_file_path(data_dir)
    service_contents = (
        '[Unit]\n'
        'Description=MemMan enrichment worker\n\n'
        '[Service]\n'
        'Type=oneshot\n'
        'UMask=0077\n'
        f'Environment="MEMMAN_DATA_DIR={data_dir}"\n'
        'Environment=MEMMAN_WORKER=1\n'
        f'EnvironmentFile={env_file}\n'
        f'ExecStartPre=/bin/mkdir -p {Path.home()}/.memman/logs\n'
        f'ExecStart={binary} scheduler drain --timeout {exec_timeout}\n'
        'StandardOutput=append:%h/.memman/logs/enrich.log\n'
        'StandardError=append:%h/.memman/logs/enrich.err\n')

    unit_dir.mkdir(parents=True, exist_ok=True)
    timer_path.write_text(timer_contents)
    service_path.write_text(service_contents)
    actions = [f'wrote {timer_path}', f'wrote {service_path}']
    # daemon-reload, enable, then restart rather than `enable --now`:
    # `enable --now` is a no-op on a running timer, which would keep
    # the pre-reload schedule when re-installing over an active unit.
    subprocess.run(
        ['systemctl', '--user', 'daemon-reload'], check=False)
    subprocess.run(
        ['systemctl', '--user', 'enable', SYSTEMD_TIMER_NAME],
        check=False, capture_output=True)
    actions.append('systemctl --user enable memman-enrich.timer')
    subprocess.run(
        ['systemctl', '--user', 'restart', SYSTEMD_TIMER_NAME],
        check=False, capture_output=True)
    actions.append('systemctl --user restart memman-enrich.timer')
    _verify_systemd_active()

    return {
        'platform': 'systemd',
        'timer_path': str(timer_path),
        'service_path': str(service_path),
        'interval_seconds': interval_seconds,
        'actions': actions,
        }


def _uninstall_systemd() -> dict:
    """Stop the timer, disable the unit, and remove unit files.
    """
    unit_dir = _systemd_unit_dir()
    timer_path = unit_dir / SYSTEMD_TIMER_NAME
    service_path = unit_dir / SYSTEMD_SERVICE_NAME
    actions = []
    _systemd_stop_disable(SYSTEMD_TIMER_NAME)
    actions.extend((
        'systemctl --user stop memman-enrich.timer',
        'systemctl --user disable memman-enrich.timer',
        ))
    for p in (timer_path, service_path):
        if p.exists():
            p.unlink()
            actions.append(f'removed {p}')
    subprocess.run(
        ['systemctl', '--user', 'daemon-reload'],
        check=False, capture_output=True)
    return {'platform': 'systemd', 'actions': actions}


def _install_launchd(binary: str, data_dir: str,
                     interval_seconds: int) -> dict:
    """Write launchd plist and load it.
    """
    agent_dir = _launchd_agent_dir()
    plist_path = agent_dir / f'{LAUNCHD_LABEL}.plist'
    wrapper_path = Path.home() / '.memman' / 'bin' / 'memman-enrich-wrapper.sh'
    exec_timeout = max(60, interval_seconds - 20)

    data_dir_q = shlex.quote(data_dir)
    binary_q = shlex.quote(binary)
    logs_dir = Path.home() / '.memman' / 'logs'
    logs_dir_q = shlex.quote(str(logs_dir))
    wrapper_contents = (
        '#!/bin/sh\n'
        f'mkdir -p {logs_dir_q}\n'
        f'export MEMMAN_DATA_DIR={data_dir_q}\n'
        'export MEMMAN_WORKER=1\n'
        f'exec {binary_q} scheduler drain --timeout {exec_timeout}\n')

    log_path = logs_dir / 'enrich.log'
    err_path = logs_dir / 'enrich.err'
    plist_contents = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"'
        ' "http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
        '<plist version="1.0"><dict>\n'
        f'  <key>Label</key><string>{LAUNCHD_LABEL}</string>\n'
        '  <key>ProgramArguments</key>\n'
        '  <array>\n'
        f'    <string>{wrapper_path}</string>\n'
        '  </array>\n'
        f'  <key>StartInterval</key><integer>{interval_seconds}</integer>\n'
        '  <key>RunAtLoad</key><true/>\n'
        '  <key>Umask</key><integer>63</integer>\n'
        f'  <key>StandardOutPath</key><string>{log_path}</string>\n'
        f'  <key>StandardErrorPath</key><string>{err_path}</string>\n'
        '</dict></plist>\n')

    agent_dir.mkdir(parents=True, exist_ok=True)
    wrapper_path.parent.mkdir(parents=True, exist_ok=True)
    wrapper_path.write_text(wrapper_contents)
    wrapper_path.chmod(0o755)
    plist_path.write_text(plist_contents)
    actions = [
        f'wrote {wrapper_path} (mode 755)', f'wrote {plist_path}']
    subprocess.run(
        ['launchctl', 'unload', str(plist_path)], check=False)
    subprocess.run(
        ['launchctl', 'load', '-w', str(plist_path)], check=False)
    actions.append(f'launchctl load -w {plist_path}')
    _verify_launchd_loaded()

    return {
        'platform': 'launchd',
        'plist_path': str(plist_path),
        'wrapper_path': str(wrapper_path),
        'interval_seconds': interval_seconds,
        'actions': actions,
        }


def _uninstall_launchd() -> dict:
    """Unload plist and remove files.
    """
    agent_dir = _launchd_agent_dir()
    plist_path = agent_dir / f'{LAUNCHD_LABEL}.plist'
    wrapper_path = Path.home() / '.memman' / 'bin' / 'memman-enrich-wrapper.sh'
    actions = []
    if plist_path.exists():
        subprocess.run(
            ['launchctl', 'unload', str(plist_path)], check=False)
        plist_path.unlink()
        actions.append(f'removed {plist_path}')
    if wrapper_path.exists():
        wrapper_path.unlink()
        actions.append(f'removed {wrapper_path}')
    return {'platform': 'launchd', 'actions': actions}


def install_backup(data_dir: str, cron_expr: str) -> dict:
    """Install the trigger that fires `memman backup worker` on `cron_expr`.

    Translates one cron string to the host's native calendar
    scheduler: systemd `OnCalendar=` (+`Persistent=true`), launchd
    `StartCalendarInterval`, or a serve-mode note (the serve loop
    fires backups in-process from `MEMMAN_BACKUP_CRON`). Re-running
    rewrites the unit so a changed cron applies immediately.

    Parameters
    ----------
    data_dir : str
        Data directory holding the env file.
    cron_expr : str
        Five-field cron expression.

    Returns
    -------
    dict
        Platform result with the actions taken.
    """
    from memman.backup.cron import cron_to_launchd, cron_to_oncalendar

    binary = memman_binary_path()
    _enforce_data_dir_perms(data_dir)
    kind = detect_scheduler()
    if kind == 'systemd':
        return _install_systemd_backup(
            binary, data_dir, cron_to_oncalendar(cron_expr))
    if kind == 'launchd':
        return _install_launchd_backup(
            binary, data_dir, cron_to_launchd(cron_expr))
    return {
        'platform': SCHEDULER_KIND_SERVE,
        'note': ('serve loop fires backup in-process from'
                 ' MEMMAN_BACKUP_CRON'),
        }


def uninstall_backup() -> dict:
    """Remove the backup trigger and clear backup.state. Keeps env keys.

    Non-secret env keys (`MEMMAN_BACKUP_*`) are intentionally left in
    place so a later `memman backup schedule` re-install resurrects the
    configuration without re-entry.
    """
    kind = detect_scheduler()
    if kind == 'systemd':
        result = _uninstall_systemd_backup()
    elif kind == 'launchd':
        result = _uninstall_launchd_backup()
    else:
        result = {'platform': SCHEDULER_KIND_SERVE, 'actions': []}
    clear_backup_state()
    return result


def _verify_systemd_backup_active() -> None:
    """Poll systemctl is-active; raise if the backup timer isn't active.
    """
    try:
        out = subprocess.run(
            ['systemctl', '--user', 'is-active', SYSTEMD_BACKUP_TIMER_NAME],
            capture_output=True, text=True, check=False, timeout=5)
        state = out.stdout.strip()
    except (subprocess.TimeoutExpired, FileNotFoundError) as exc:
        raise RuntimeError(
            f'could not verify systemd backup timer state: {exc}') from exc
    if state != 'active':
        raise RuntimeError(
            f'systemd backup timer is {state!r} after enable;'
            ' check `journalctl --user -u memman-backup` and confirm'
            ' `loginctl enable-linger` if this is a headless session')


def _verify_launchd_backup_loaded() -> None:
    """Check launchctl list; raise if the backup job isn't loaded.
    """
    try:
        out = subprocess.run(
            ['launchctl', 'list', LAUNCHD_BACKUP_LABEL],
            capture_output=True, text=True, check=False, timeout=5)
    except (subprocess.TimeoutExpired, FileNotFoundError) as exc:
        raise RuntimeError(
            f'could not verify launchd backup state: {exc}') from exc
    if out.returncode != 0:
        raise RuntimeError(
            f'launchd job {LAUNCHD_BACKUP_LABEL} is not loaded after'
            ' launchctl load; check ~/.memman/logs/backup.err')


def _install_systemd_backup(binary: str, data_dir: str,
                            oncalendar: str) -> dict:
    """Write systemd backup timer+service and (re)start the timer.

    Mirrors `_install_systemd` but uses a calendar trigger
    (`OnCalendar=` + `Persistent=true` for sleep/power-off catch-up)
    and runs `backup worker` instead of `scheduler drain`.
    """
    unit_dir = _systemd_unit_dir()
    timer_path = unit_dir / SYSTEMD_BACKUP_TIMER_NAME
    service_path = unit_dir / SYSTEMD_BACKUP_SERVICE_NAME

    timer_contents = (
        '[Unit]\n'
        'Description=MemMan backup timer\n\n'
        '[Timer]\n'
        f'OnCalendar={oncalendar}\n'
        'Persistent=true\n\n'
        '[Install]\n'
        'WantedBy=timers.target\n')

    env_file = config.env_file_path(data_dir)
    logs_dir = Path.home() / '.memman' / 'logs'
    # pg_dump may sit in a user directory that systemd's PATH lacks.
    install_path = os.environ.get('PATH', os.defpath)
    service_contents = (
        '[Unit]\n'
        'Description=MemMan backup worker\n\n'
        '[Service]\n'
        'Type=oneshot\n'
        'UMask=0077\n'
        f'Environment="MEMMAN_DATA_DIR={data_dir}"\n'
        f'Environment="PATH={install_path}"\n'
        'Environment=MEMMAN_WORKER=1\n'
        f'EnvironmentFile={env_file}\n'
        f'ExecStartPre=/bin/mkdir -p {logs_dir}\n'
        f'ExecStart={binary} backup worker\n'
        'StandardOutput=append:%h/.memman/logs/backup.log\n'
        'StandardError=append:%h/.memman/logs/backup.err\n')

    unit_dir.mkdir(parents=True, exist_ok=True)
    timer_path.write_text(timer_contents)
    service_path.write_text(service_contents)
    actions = [f'wrote {timer_path}', f'wrote {service_path}']
    subprocess.run(['systemctl', '--user', 'daemon-reload'], check=False)
    subprocess.run(
        ['systemctl', '--user', 'enable', SYSTEMD_BACKUP_TIMER_NAME],
        check=False, capture_output=True)
    actions.append('systemctl --user enable memman-backup.timer')
    subprocess.run(
        ['systemctl', '--user', 'restart', SYSTEMD_BACKUP_TIMER_NAME],
        check=False, capture_output=True)
    actions.append('systemctl --user restart memman-backup.timer')
    _verify_systemd_backup_active()
    return {
        'platform': 'systemd',
        'timer_path': str(timer_path),
        'service_path': str(service_path),
        'oncalendar': oncalendar,
        'actions': actions,
        }


def _uninstall_systemd_backup() -> dict:
    """Stop+disable the backup timer and remove its unit files.
    """
    unit_dir = _systemd_unit_dir()
    timer_path = unit_dir / SYSTEMD_BACKUP_TIMER_NAME
    service_path = unit_dir / SYSTEMD_BACKUP_SERVICE_NAME
    actions = []
    _systemd_stop_disable(SYSTEMD_BACKUP_TIMER_NAME)
    actions.extend((
        'systemctl --user stop memman-backup.timer',
        'systemctl --user disable memman-backup.timer',
        ))
    for p in (timer_path, service_path):
        if p.exists():
            p.unlink()
            actions.append(f'removed {p}')
    subprocess.run(
        ['systemctl', '--user', 'daemon-reload'],
        check=False, capture_output=True)
    return {'platform': 'systemd', 'actions': actions}


def _render_launchd_calendar(
        calendar: dict[str, int] | list[dict[str, int]]) -> str:
    """Render a StartCalendarInterval dict or list of dicts into plist XML.
    """
    def _one(entry: dict) -> str:
        inner = ''.join(
            f'<key>{key}</key><integer>{value}</integer>'
            for key, value in entry.items())
        return f'<dict>{inner}</dict>'

    if isinstance(calendar, list):
        body = ''.join(_one(entry) for entry in calendar)
        return (f'  <key>StartCalendarInterval</key>\n'
                f'  <array>{body}</array>\n')
    return (f'  <key>StartCalendarInterval</key>\n'
            f'  {_one(calendar)}\n')


def _install_launchd_backup(
        binary: str, data_dir: str,
        calendar: dict[str, int] | list[dict[str, int]]) -> dict:
    """Write launchd backup plist + wrapper and load the agent.

    Diverges from `_install_launchd` in three ways: a calendar trigger
    (`StartCalendarInterval`) instead of `StartInterval`, `RunAtLoad`
    false (no backup on every reload), and `backup worker` as the
    wrapped command.
    """
    agent_dir = _launchd_agent_dir()
    plist_path = agent_dir / f'{LAUNCHD_BACKUP_LABEL}.plist'
    wrapper_path = (
        Path.home() / '.memman' / 'bin' / 'memman-backup-wrapper.sh')

    data_dir_q = shlex.quote(data_dir)
    binary_q = shlex.quote(binary)
    # pg_dump may sit in a user directory that launchd's PATH lacks.
    path_q = shlex.quote(os.environ.get('PATH', os.defpath))
    logs_dir = Path.home() / '.memman' / 'logs'
    logs_dir_q = shlex.quote(str(logs_dir))
    wrapper_contents = (
        '#!/bin/sh\n'
        f'mkdir -p {logs_dir_q}\n'
        f'export MEMMAN_DATA_DIR={data_dir_q}\n'
        f'export PATH={path_q}\n'
        'export MEMMAN_WORKER=1\n'
        f'exec {binary_q} backup worker\n')

    log_path = logs_dir / 'backup.log'
    err_path = logs_dir / 'backup.err'
    plist_contents = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"'
        ' "http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
        '<plist version="1.0"><dict>\n'
        f'  <key>Label</key><string>{LAUNCHD_BACKUP_LABEL}</string>\n'
        '  <key>ProgramArguments</key>\n'
        '  <array>\n'
        f'    <string>{wrapper_path}</string>\n'
        '  </array>\n'
        + _render_launchd_calendar(calendar)
        + '  <key>RunAtLoad</key><false/>\n'
        '  <key>Umask</key><integer>63</integer>\n'
        f'  <key>StandardOutPath</key><string>{log_path}</string>\n'
        f'  <key>StandardErrorPath</key><string>{err_path}</string>\n'
        '</dict></plist>\n')

    agent_dir.mkdir(parents=True, exist_ok=True)
    wrapper_path.parent.mkdir(parents=True, exist_ok=True)
    wrapper_path.write_text(wrapper_contents)
    wrapper_path.chmod(0o755)
    plist_path.write_text(plist_contents)
    actions = [
        f'wrote {wrapper_path} (mode 755)', f'wrote {plist_path}']
    subprocess.run(
        ['launchctl', 'unload', str(plist_path)], check=False)
    subprocess.run(
        ['launchctl', 'load', '-w', str(plist_path)], check=False)
    actions.append(f'launchctl load -w {plist_path}')
    _verify_launchd_backup_loaded()
    return {
        'platform': 'launchd',
        'plist_path': str(plist_path),
        'wrapper_path': str(wrapper_path),
        'actions': actions,
        }


def _uninstall_launchd_backup() -> dict:
    """Unload the backup plist and remove its files.
    """
    agent_dir = _launchd_agent_dir()
    plist_path = agent_dir / f'{LAUNCHD_BACKUP_LABEL}.plist'
    wrapper_path = (
        Path.home() / '.memman' / 'bin' / 'memman-backup-wrapper.sh')
    actions = []
    if plist_path.exists():
        subprocess.run(
            ['launchctl', 'unload', str(plist_path)], check=False)
        plist_path.unlink()
        actions.append(f'removed {plist_path}')
    if wrapper_path.exists():
        wrapper_path.unlink()
        actions.append(f'removed {wrapper_path}')
    return {'platform': 'launchd', 'actions': actions}


def change_interval(data_dir: str, new_seconds: int) -> dict:
    """Store a new interval and apply it to the trigger. Preserves state.

    Every kind stores the value as `MEMMAN_INTERVAL`, which a reinstall
    keeps.
    systemd/launchd: rewrite unit file with new interval (min 60s).
    serve: write the requested interval to the serve interval file
    (any value >= 0; 0 means continuous mode). A running serve loop
    keeps its interval until `memman scheduler serve` restarts without
    `--interval`.

    Parameters
    ----------
    data_dir : str
        Data directory holding the env file.
    new_seconds : int
        New interval in seconds.

    Returns
    -------
    dict
        Platform result with the actions taken.

    Raises
    ------
    RuntimeError
        `new_seconds` is negative, or under 60 on systemd or launchd;
        there is no memman binary; or the timer does not start. Only the
        last comes after a write.
    """
    prior_state = read_state()
    kind = detect_scheduler()
    check_interval(new_seconds, kind)
    binary = memman_binary_path()
    _write_env_keys_with_flock(
        {config.INTERVAL: str(new_seconds)}, data_dir=data_dir)
    if kind == SCHEDULER_KIND_SERVE and (
            _systemd_is_enabled() or _launchd_is_loaded()):
        logging.getLogger('memman').warning(
            'MEMMAN_SCHEDULER_KIND=serve is set but a systemd/launchd'
            ' unit is still active. Drains may run from both. Run'
            ' `memman uninstall` to remove the OS timer if you intend'
            ' to use serve mode exclusively.')
    if kind == 'systemd':
        result = _install_systemd(binary, data_dir, new_seconds)
        if prior_state == STATE_STOPPED:
            _systemd_stop_disable(SYSTEMD_TIMER_NAME)
            result['actions'].append(
                'systemctl --user stop+disable memman-enrich.timer'
                ' (restored prior stopped state)')
            write_state(STATE_STOPPED)
        else:
            write_state(STATE_STARTED)
        return result
    if kind == 'launchd':
        result = _install_launchd(binary, data_dir, new_seconds)
        if prior_state == STATE_STOPPED:
            plist_path = _launchd_agent_dir() / f'{LAUNCHD_LABEL}.plist'
            subprocess.run(
                ['launchctl', 'unload', '-w', str(plist_path)], check=False)
            result['actions'].append(
                f'launchctl unload -w {plist_path}'
                ' (restored prior stopped state)')
            write_state(STATE_STOPPED)
        else:
            write_state(STATE_STARTED)
        return result
    write_serve_interval(new_seconds)
    return {
        'platform': SCHEDULER_KIND_SERVE,
        'interval_seconds': new_seconds,
        'actions': [
            f'wrote {_serve_interval_path()} = {new_seconds}',
            ('a running serve loop keeps its interval; restart'
             ' `memman scheduler serve` without --interval to apply'),
            ],
        }


def _systemd_is_enabled() -> bool:
    """True if the systemd timer is currently enabled.
    """
    try:
        out = subprocess.run(
            ['systemctl', '--user', 'is-enabled', SYSTEMD_TIMER_NAME],
            capture_output=True, text=True, check=False, timeout=5)
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False
    return out.returncode == 0 and out.stdout.strip() == 'enabled'


def _launchd_is_loaded() -> bool:
    """True if the launchd agent is currently loaded.
    """
    try:
        out = subprocess.run(
            ['launchctl', 'list', LAUNCHD_LABEL],
            capture_output=True, text=True, check=False, timeout=5)
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False
    return out.returncode == 0


def _parse_interval_from_systemd_timer(path: Path) -> int | None:
    """Extract OnUnitActiveSec from the systemd timer file.
    """
    if not path.exists():
        return None
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if line.startswith('OnUnitActiveSec='):
            value = line.split('=', 1)[1].strip()
            value = value.removesuffix('s')
            try:
                return int(value)
            except ValueError:
                return None
    return None


def _parse_interval_from_launchd_plist(path: Path) -> int | None:
    """Extract StartInterval from the launchd plist file.
    """
    if not path.exists():
        return None
    text = path.read_text()
    m = re.search(
        r'<key>StartInterval</key>\s*<integer>(\d+)</integer>', text)
    if m:
        return int(m.group(1))
    return None


def _systemd_status() -> dict:
    """Collect systemd timer status.
    """
    unit_dir = _systemd_unit_dir()
    timer_path = unit_dir / SYSTEMD_TIMER_NAME
    service_path = unit_dir / SYSTEMD_SERVICE_NAME
    result = {
        'platform': 'systemd',
        'timer_path': str(timer_path),
        'service_path': str(service_path),
        'installed': timer_path.exists() and service_path.exists(),
        'enabled': False,
        'active': False,
        'next_run': None,
        'interval_seconds': _parse_interval_from_systemd_timer(timer_path),
        }
    if not result['installed']:
        return result

    def _run(args: list[str]) -> str:
        try:
            out = subprocess.run(
                args, capture_output=True, text=True, check=False, timeout=5)
            return out.stdout.strip()
        except (subprocess.TimeoutExpired, FileNotFoundError):
            return ''

    enabled = _run(
        ['systemctl', '--user', 'is-enabled', SYSTEMD_TIMER_NAME])
    result['enabled'] = (enabled == 'enabled')
    active = _run(
        ['systemctl', '--user', 'is-active', SYSTEMD_TIMER_NAME])
    result['active'] = (active == 'active')
    last = _run([
        'systemctl', '--user', 'show',
        '--property=LastTriggerUSec', '--value',
        SYSTEMD_TIMER_NAME])
    if last and last != 'n/a' and result['interval_seconds']:
        last_dt = _parse_systemd_timestamp(last)
        if last_dt is not None:
            next_dt = last_dt + timedelta(
                seconds=result['interval_seconds'])
            result['next_run'] = next_dt.astimezone(
                timezone.utc).isoformat()
    return result


def _parse_systemd_timestamp(raw: str) -> datetime | None:
    """Parse a systemd wall-clock string like `Fri 2026-04-24 14:18:58 EDT`.

    Returns a timezone-aware datetime (system local tz) or None.
    """
    match = re.match(
        r'\S+\s+(\d{4}-\d{2}-\d{2})\s+(\d{2}:\d{2}:\d{2})\s+\S+',
        raw.strip())
    if not match:
        return None
    date_str, time_str = match.groups()
    try:
        naive = datetime.fromisoformat(f'{date_str}T{time_str}')
    except ValueError:
        return None
    return naive.astimezone()


def _launchd_status() -> dict:
    """Collect launchd agent status.
    """
    plist_path = _launchd_agent_dir() / f'{LAUNCHD_LABEL}.plist'
    result = {
        'platform': 'launchd',
        'plist_path': str(plist_path),
        'installed': plist_path.exists(),
        'enabled': False,
        'active': False,
        'next_run': None,
        'interval_seconds': _parse_interval_from_launchd_plist(plist_path),
        }
    if not result['installed']:
        return result
    try:
        out = subprocess.run(
            ['launchctl', 'list', LAUNCHD_LABEL],
            capture_output=True, text=True, check=False, timeout=5)
        result['enabled'] = (out.returncode == 0)
        result['active'] = (out.returncode == 0)
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass

    log_path = Path.home() / '.memman' / 'logs' / 'enrich.log'
    if (result['active']
            and result['interval_seconds']
            and log_path.exists()):
        try:
            log_mtime = log_path.stat().st_mtime
            next_dt = datetime.fromtimestamp(
                log_mtime + result['interval_seconds'], tz=timezone.utc)
            result['next_run'] = next_dt.isoformat()
        except OSError:
            pass
    return result


def status() -> dict:
    """Return the scheduler's current status.

    Returns
    -------
    dict
        Keys:

        - platform - 'systemd' | 'launchd' | 'serve'
        - installed - True iff the trigger file/marker exists
        - active - True iff the trigger is currently active (timer
          running on systemd/launchd; STATE_STARTED for serve)
        - next_run - best-effort next-fire timestamp (systemd/launchd
          only)
        - interval_seconds - configured interval (read from
          ~/.memman/scheduler.serve_interval for serve mode)
        - state - persisted user intent ('started' | 'stopped'). It is
          the pause/resume gate: `memman scheduler stop` sets STOPPED
          and `memman scheduler start` sets STARTED. The serve loop
          exits, and writes are rejected, while it reads STOPPED.
    """
    kind = detect_scheduler()
    if kind == 'systemd':
        result = _systemd_status()
    elif kind == 'launchd':
        result = _launchd_status()
    else:
        interval = read_serve_interval()
        result = {
            'platform': SCHEDULER_KIND_SERVE,
            'installed': interval is not None,
            'active': read_state() == STATE_STARTED,
            'next_run': None,
            'interval_seconds': interval,
            }
    result['state'] = read_state()
    return result
