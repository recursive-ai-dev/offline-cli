"""Stdlib-only platform helpers: offline env lock, CPU count, memory release.

This module must stay dependency-free (stdlib only, no sockets, no
``multiprocessing``) so it can be imported from ``clichat/__init__`` before any
inference library loads.  Everything here is best-effort: on kernels without
``/proc``, affinity syscalls, or glibc ``malloc_trim`` (e.g. ``CONFIG_NET=n`` /
``CONFIG_MODULES=n`` targets, musl, non-Linux) callers get a sane fallback
instead of an exception.
"""

import gc
import os
import sys
from typing import Dict, Mapping, MutableMapping, Optional

# ML/data libraries that would otherwise try DNS/HTTP version checks or asset
# downloads.  clichat only ever loads local GGUF files, so force them offline.
_OFFLINE_ENV_DEFAULTS: Dict[str, str] = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "SENTENCE_TRANSFORMERS_OFFLINE": "1",
    "NO_PROXY": "*",
    "no_proxy": "*",
    "PYTHONDONTWRITEBYTECODE": "1",
}


def apply_offline_env_defaults(environ: Optional[MutableMapping[str, str]] = None) -> Dict[str, str]:
    """Set offline-mode env vars (``setdefault`` semantics) and return applied pairs.

    Explicit user settings always win: a variable already present in
    ``environ`` is left untouched.  Defaults to ``os.environ``.
    """
    target: MutableMapping[str, str] = os.environ if environ is None else environ
    applied: Dict[str, str] = {}
    for key, value in _OFFLINE_ENV_DEFAULTS.items():
        if key not in target:
            target[key] = value
            applied[key] = value
    return applied


def available_cpu_count() -> int:
    """Return a usable CPU count (>= 1) without sockets or multiprocessing.

    Prefers the affinity mask (``os.sched_getaffinity``) so cgroup/taskset
    constrained rigs are honoured, falls back to ``os.cpu_count()``, then 1.
    Never raises and never returns None/0.
    """
    try:
        affinity = getattr(os, "sched_getaffinity", None)
        if callable(affinity):
            count = len(affinity(0))
            if count and count > 0:
                return int(count)
    except (OSError, RuntimeError, ValueError):
        pass
    try:
        count = os.cpu_count()
    except Exception:
        count = None
    if count and count > 0:
        return int(count)
    return 1


def release_unused_memory() -> None:
    """Best-effort return of freed heap pages to the OS after model unload.

    Runs ``gc.collect()`` plus glibc ``malloc_trim(0)`` when available (Linux
    glibc only; musl/non-Linux simply skip it).  Never raises.
    """
    try:
        gc.collect()
    except Exception:
        pass
    if not sys.platform.startswith("linux"):
        return
    try:
        import ctypes

        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        malloc_trim = getattr(libc, "malloc_trim", None)
        if malloc_trim is not None:
            malloc_trim(0)
    except Exception:
        pass


def sanitized_subprocess_env(
    environ: Optional[Mapping[str, str]] = None,
    *,
    drop_names=(),
    drop_prefixes=(),
) -> Dict[str, str]:
    """Copy ``environ`` minus blocked names/prefixes, with offline defaults applied.

    Used for ``run_command`` children so proxy variables (which would invite
    network egress via a proxy) and loader-injection variables cannot leak
    from clichat's own environment into model-driven commands.
    """
    source: Mapping[str, str] = os.environ if environ is None else environ
    drop = {str(n).upper() for n in drop_names}
    # Prefix matching is case-insensitive too (env names are case-insensitive
    # on some platforms; "ld_Library_path" must not slip past an "LD_" drop).
    prefixes = tuple(str(p).upper() for p in drop_prefixes)
    cleaned: Dict[str, str] = {}
    for key, value in source.items():
        upper = key.upper()
        if upper in drop or any(upper.startswith(p) for p in prefixes):
            continue
        cleaned[key] = value
    apply_offline_env_defaults(cleaned)
    return cleaned
