"""clichat - Local LLM chat CLI for GGUF models."""

import os as _os
import sys as _sys

# Hard-lock ML/data libraries to offline mode before any of them can be
# imported (see _platform), and stop writing .pyc files on the target
# filesystem unless the user explicitly opts back in with
# CLICHAT_WRITE_BYTECODE=1.  Both are stdlib-only and best-effort.
from ._platform import apply_offline_env_defaults as _apply_offline_env_defaults

_apply_offline_env_defaults()
if _os.environ.get("CLICHAT_WRITE_BYTECODE") != "1":
    _sys.dont_write_bytecode = True

def _resolve_version() -> str:
    """Single-source the version from package metadata (pyproject.toml),
    falling back to the literal for bare source-tree runs."""
    try:
        from importlib.metadata import version as _pkg_version

        return _pkg_version("clichat")
    except Exception:
        return "0.1.0"


__version__ = _resolve_version()

__all__ = ["__version__"]
