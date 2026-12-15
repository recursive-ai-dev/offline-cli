"""Durable atomic file writing and backup helpers."""

import os
import stat
import tempfile
from pathlib import Path
from typing import Callable, Optional


def get_backup_path(path: Path) -> Path:
    """Return the hidden backup path paired with a session/config file."""
    return path.with_name(f".{path.name}.bak")


def _fsync_dir(directory: Path) -> None:
    """Best-effort fsync on a directory after atomic rename."""
    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    try:
        dir_fd = os.open(directory, flags)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def atomic_write_text(
    path: Path,
    content: str,
    *,
    encoding: str = "utf-8",
    backup: bool = False,
    validate_backup_fn: Optional[Callable[[str], bool]] = None,
) -> None:
    """
    Atomically write text to ``path`` using temp-file + fsync + os.replace.

    Cleans up any temporary file on BaseException (including KeyboardInterrupt)
    so the original target file is never truncated or corrupted.
    When ``backup=True`` and ``path`` already contains valid data, updates a
    paired backup file atomically before replacing ``path``.
    """
    # Follow a symlinked target (e.g. a dotfiles-managed config) instead of
    # replacing the link itself with a regular file and stranding the target.
    if path.is_symlink():
        path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    # Preserve an existing file's mode across the replace (temp files are
    # created 0600, which would silently strip +x / group-read on rewrite).
    preserve_mode: Optional[int] = None
    try:
        preserve_mode = stat.S_IMODE(path.stat().st_mode)
    except OSError:
        preserve_mode = None

    if backup and path.is_file():
        try:
            existing = path.read_text(encoding=encoding)
        except (OSError, UnicodeError):
            existing = ""
        if existing.strip() and (validate_backup_fn is None or validate_backup_fn(existing)):
            atomic_write_text(
                get_backup_path(path),
                existing,
                encoding=encoding,
                backup=False,
            )

    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding=encoding,
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(content)
            tmp.flush()
            os.fsync(tmp.fileno())
            if preserve_mode is not None:
                try:
                    os.fchmod(tmp.fileno(), preserve_mode)
                except OSError:
                    pass
        os.replace(tmp_path, path)
        _fsync_dir(path.parent)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
