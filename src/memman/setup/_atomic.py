"""Atomic secure-write helper for setup files holding sensitive data.

Used by the scheduler state, env, and settings.json writers. Creates
the .tmp at mode 0o600 from the start (no race window where another
process could observe a more permissive mode), sets the final mode on
the open descriptor with fchmod, then atomically renames into place.
"""

import os
from pathlib import Path


def atomic_write_secure(path: Path, contents: str, mode: int = 0o600) -> None:
    """Atomically write contents to path at the given mode.

    Parameters
    ----------
    path : Path
        Destination. Missing parent directories are created. A symlink
        is replaced by a regular file.
    contents : str
        Text to write.
    mode : int, default 0o600
        Permission bits of the written file, whatever the umask.

    Raises
    ------
    OSError
        The temp file cannot be created, written, or renamed; the temp
        file is removed and `path` keeps its prior content.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, 'w') as f:
            f.write(contents)
        tmp.replace(path)
    except Exception:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
