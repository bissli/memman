"""JSON configuration management with JSON5 support.
"""

import json
import os
import re
import stat
from pathlib import Path
from typing import Any

from memman.setup._atomic import atomic_write_secure


def strip_json5(s: str) -> str:
    r"""Strip JSON5 affordances down to plain JSON.

    Handles: `//` line comments, `/* */` block comments, double-quoted
    and single-quoted strings (both pass through unchanged, with escape
    handling so `\\'` or `\\"` inside a string does not end it), and
    trailing commas before `]`, `}`, `)`.

    Parameters
    ----------
    s : str
        JSON5 text.

    Returns
    -------
    str
        Plain JSON text.
    """
    result = []
    in_string: str | None = None
    escaped = False
    i = 0
    while i < len(s):
        ch = s[i]
        if escaped:
            result.append(ch)
            escaped = False
            i += 1
            continue
        if in_string is not None:
            if ch == '\\':
                escaped = True
            elif ch == in_string:
                in_string = None
            result.append(ch)
            i += 1
            continue
        if ch in {'"', "'"}:
            in_string = ch
            result.append(ch)
            i += 1
            continue
        if ch == '/' and i + 1 < len(s) and s[i + 1] == '/':
            while i < len(s) and s[i] != '\n':
                i += 1
            continue
        if ch == '/' and i + 1 < len(s) and s[i + 1] == '*':
            i += 2
            while i + 1 < len(s) and not (s[i] == '*' and s[i + 1] == '/'):
                i += 1
            i += 2
            continue
        if ch == ',':
            j = i + 1
            while j < len(s) and s[j] in ' \t\n\r':
                j += 1
            if j < len(s) and s[j] in ']})':
                i += 1
                continue
        result.append(ch)
        i += 1
    return ''.join(result)


def read_json_file(path: str) -> dict:
    """Read a JSON5 file into a dict.

    Parameters
    ----------
    path : str
        File to read.

    Returns
    -------
    dict
        The parsed object, or an empty dict for a missing or empty file.

    Raises
    ------
    OSError
        The file exists and cannot be read.
    ValueError
        The text is not valid UTF-8 or JSON5, or its top level is not an
        object.
    """
    try:
        contents = Path(path).read_text()
    except FileNotFoundError:
        return {}
    if not contents:
        return {}
    data = json.loads(strip_json5(contents))
    if not isinstance(data, dict):
        raise ValueError(
            f'expected a JSON object, found {type(data).__name__}')
    return data


def write_json_file(path: str, data: dict) -> None:
    """Write a dict to a JSON file atomically, keeping its mode and link.

    Parameters
    ----------
    path : str
        File to write. A symlink stays, and its target takes the text. A
        file that does not exist yet is created at mode 0600.
    data : dict
        JSON-serializable settings.

    Raises
    ------
    OSError
        The file cannot be written, and keeps its prior content.
    """
    target = Path(path).resolve()
    try:
        mode = stat.S_IMODE(target.stat().st_mode)
    except FileNotFoundError:
        mode = 0o600
    atomic_write_secure(target, json.dumps(data, indent=2) + '\n', mode)


def write_or_remove_json_file(path: str, data: dict) -> None:
    """Write the settings, or remove the file if the dict is empty.

    Parameters
    ----------
    path : str
        File to write or remove. A symlink is never removed: its target
        is emptied to `{}`, and a missing target stays missing.
    data : dict
        JSON-serializable settings.

    Raises
    ------
    OSError
        The file cannot be written or removed.
    """
    if not data and not Path(path).is_symlink():
        Path(path).unlink(missing_ok=True)
    elif data or Path(path).exists():
        write_json_file(path, data)


def _contains_memman(v: Any) -> bool:
    """True when any string inside v mentions memman.
    """
    if isinstance(v, str):
        return 'memman' in v
    if isinstance(v, dict):
        return any(_contains_memman(val) for val in v.values())
    if isinstance(v, list):
        return any(_contains_memman(item) for item in v)
    return False


def _is_memman_hook(hook: Any) -> bool:
    """True for a hook whose command runs a script in a memman hooks dir.
    """
    return isinstance(hook, dict) \
        and isinstance(hook.get('command'), str) \
        and '/hooks/memman/' in hook['command']


def memman_hook_triples(data: dict) -> set[tuple[str, str, str]]:
    """Collect one triple per memman-owned hook command.

    Parameters
    ----------
    data : dict
        Parsed Claude Code settings.

    Returns
    -------
    set[tuple[str, str, str]]
        `(event, matcher, command)` per memman command, the matcher
        empty where the entry has none. A command is memman's when it
        runs a script under a `hooks/memman/` directory; any other
        command, even one whose path names memman, is foreign.
    """
    triples: set[tuple[str, str, str]] = set()
    hooks = data.get('hooks')
    if not isinstance(hooks, dict):
        return triples
    for event, arr in hooks.items():
        if not isinstance(arr, list):
            continue
        for entry in arr:
            if not isinstance(entry, dict) \
                    or not isinstance(entry.get('hooks'), list):
                continue
            matcher = str(entry.get('matcher', ''))
            triples.update(
                (event, matcher, hook['command'])
                for hook in entry['hooks'] if _is_memman_hook(hook))
    return triples


def remove_claude_hooks(
        data: dict,
        keep: frozenset[tuple[str, str, str]] = frozenset()) -> None:
    """Remove memman hooks from Claude Code settings, one hook at a time.

    Parameters
    ----------
    data : dict
        Parsed settings, mutated in place. Every event is walked. A
        foreign hook, and the order of entries and hooks, is kept. An
        entry is dropped only when its last hook was memman's, and an
        event or `hooks` only when emptied.
    keep : frozenset[tuple[str, str, str]], default empty
        `(event, matcher, command)` triples, as `memman_hook_triples`
        gives them, to leave in place.
    """
    hooks = data.get('hooks')
    if not isinstance(hooks, dict):
        return
    for event in list(hooks):
        arr = hooks[event]
        if not isinstance(arr, list):
            continue
        entries = []
        for entry in arr:
            if not isinstance(entry, dict) \
                    or not isinstance(entry.get('hooks'), list):
                entries.append(entry)
                continue
            matcher = str(entry.get('matcher', ''))
            kept = [
                hook for hook in entry['hooks']
                if not _is_memman_hook(hook)
                or (event, matcher, hook['command']) in keep
                ]
            if len(kept) == len(entry['hooks']):
                entries.append(entry)
            elif kept:
                entry['hooks'] = kept
                entries.append(entry)
        if entries:
            hooks[event] = entries
        else:
            hooks.pop(event)
    if not hooks:
        data.pop('hooks', None)


def check_settings_types(data: dict) -> None:
    """Refuse settings whose values the install cannot add entries to.

    Parameters
    ----------
    data : dict
        Parsed Claude Code settings. A missing key passes, and a null
        value does not.

    Raises
    ------
    ValueError
        `hooks` or `permissions` is not an object, or
        `permissions.allow` or the value of a hook event memman
        registers is not a list. The message names the first such key.
    """
    for section, keys in (
            ('hooks', ('SessionStart', 'UserPromptSubmit', 'PreToolUse')),
            ('permissions', ('allow',))):
        values = data.get(section, {})
        if not isinstance(values, dict):
            raise ValueError(
                f'{section}: expected an object, found {type(values).__name__}')
        for key in keys:
            value = values.get(key, [])
            if not isinstance(value, list):
                raise ValueError(
                    f'{section}.{key}: expected a list,'
                    f' found {type(value).__name__}')


def add_claude_hooks_selective(
        data: dict, hooks_dir: str,
        remind: bool = False,
        task_recall: bool = False) -> None:
    """Idempotently set memman hooks in Claude Code settings.

    Parameters
    ----------
    data : dict
        Parsed settings, mutated in place. A memman hook already
        registered as wanted stays where it is, a memman hook no
        longer wanted is removed, and a missing one is appended as its
        own entry. Foreign hooks and entry order are kept, so a rerun
        leaves the settings unchanged.
    hooks_dir : str
        Directory holding the hook scripts.
    remind, task_recall : bool
        Also register the user-prompt and task-recall hooks. The
        session-start prime hook is always set.
    """
    home = str(Path.home())
    registrations = [
        (True, 'SessionStart', 'prime.sh', None),
        (remind, 'UserPromptSubmit', 'user_prompt.sh', None),
        (task_recall, 'PreToolUse', 'task_recall.sh', 'Agent|Task'),
        ]
    wanted = []
    for enabled, event, script, matcher in registrations:
        if not enabled:
            continue
        command = os.path.join(hooks_dir, script)
        if command.startswith(home + os.sep):
            command = '~' + command[len(home):]
        wanted.append((event, matcher or '', command))

    remove_claude_hooks(data, keep=frozenset(wanted))
    present = memman_hook_triples(data)
    hooks = data.setdefault('hooks', {})
    for event, matcher, command in wanted:
        if (event, matcher, command) in present:
            continue
        entry = {
            'hooks': [
                {
                    'type': 'command',
                    'command': command,
                    },
                ],
            }
        if matcher:
            entry['matcher'] = matcher
        hooks.setdefault(event, []).append(entry)


_PERMISSION_SECTIONS = ('allow', 'deny', 'ask')


def add_memman_permission(data: dict, entries: list[str]) -> None:
    """Append entries to permissions.allow, skipping any already there.

    Parameters
    ----------
    data : dict
        Parsed settings, mutated in place.
    entries : list[str]
        Allow strings, as `memman.cli.list_claude_permissions` returns.
    """
    perms = data.setdefault('permissions', {})
    allow = perms.setdefault('allow', [])
    for entry in entries:
        if entry not in allow:
            allow.append(entry)


def remove_memman_permission(data: dict) -> None:
    """Drop every rule that runs the memman CLI from allow/deny/ask.

    Parameters
    ----------
    data : dict
        Parsed settings, mutated in place. A rule is memman's when it
        matches `Bash(memman` followed by a space, `:`, or `)`, hand-added
        rules included. A rule that only names a memman path, such as
        `Read(~/code/memman/**)`, is kept. An emptied list, and an
        emptied `permissions`, are removed.
    """
    perms = data.get('permissions')
    if not isinstance(perms, dict):
        return
    for key in _PERMISSION_SECTIONS:
        arr = perms.get(key)
        if not isinstance(arr, list):
            continue
        filtered = [
            item for item in arr
            if not (isinstance(item, str)
                    and re.match(r'Bash\(memman[ :)]', item))
            ]
        if not filtered:
            perms.pop(key, None)
        else:
            perms[key] = filtered
    if not perms:
        data.pop('permissions', None)


_REMOVE_IF_EMPTY_ROOTS = frozenset({
    '.claude',
    })
_REMOVE_IF_EMPTY_LEAVES = frozenset({
    'hooks', 'skills',
    })


def remove_if_empty(dir_path: str) -> None:
    """Remove a directory only if it exists and is empty.

    Parameters
    ----------
    dir_path : str
        Directory whose basename is an agent-config root (`.claude`)
        or a known leaf inside one (`hooks`, `skills`).

    Raises
    ------
    ValueError
        The basename is outside the allowlist, which guards against a
        caller passing a path like `/tmp/x` or `/`.
    """
    p = Path(dir_path)
    basename = p.name
    if basename not in _REMOVE_IF_EMPTY_ROOTS \
            and basename not in _REMOVE_IF_EMPTY_LEAVES:
        raise ValueError(
            f'remove_if_empty refused path {dir_path!r}: basename'
            f' must be one of {sorted(_REMOVE_IF_EMPTY_ROOTS | _REMOVE_IF_EMPTY_LEAVES)}')
    try:
        entries = os.listdir(dir_path)
        if not entries:
            p.rmdir()
    except OSError:
        pass
