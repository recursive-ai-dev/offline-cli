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

__version__ = "0.1.0"

__all__ = ["__version__"]
