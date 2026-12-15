"""Runtime session settings: validation/normalization for KV cache, NUMA, and ctx policy.

Extracted from ``chat.py`` so that session-loading and model-reload code can share
the canonical validation without importing the (much larger) chat module.

``KV_TYPES`` / ``NUMA_MODES`` resolve llama.cpp enum values lazily (PEP 562)
on first access: merely importing this module — e.g. for config-file parsing
or string validation — must not load the native llama.cpp library.
"""

import math
from typing import Any, Dict, Optional, Union

CTX_POLICIES = ("error", "trim", "compact")

_KV_TYPE_NAMES = frozenset({"f16", "q8_0", "q4_0"})
_NUMA_MODE_NAMES = ("disabled", "distribute", "isolate", "numactl", "mirror")


def _build_kv_types() -> Dict[str, Optional[int]]:
    from ._llama_compat import get_kv_type_enum

    return {
        "f16": get_kv_type_enum("f16"),
        "q8_0": get_kv_type_enum("q8_0"),
        "q4_0": get_kv_type_enum("q4_0"),
    }


def _build_numa_modes() -> Dict[str, Any]:
    from ._llama_compat import get_numa_value

    return {
        "disabled": get_numa_value("disabled"),
        "distribute": get_numa_value("distribute"),
        "isolate": get_numa_value("isolate"),
        "numactl": get_numa_value("numactl"),
        "mirror": get_numa_value("mirror"),
    }


def __getattr__(name: str) -> Any:
    if name == "KV_TYPES":
        value = _build_kv_types()
        globals()["KV_TYPES"] = value
        return value
    if name == "NUMA_MODES":
        value = _build_numa_modes()
        globals()["NUMA_MODES"] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _is_strict_int(value: Any) -> bool:
    """Return True if value is an int and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    """Return True if value is a finite int or float (excluding bool)."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _normalize_kv_type(value: str) -> str:
    """Validate and normalize KV cache type."""
    if not isinstance(value, str):
        raise ValueError(f"Unsupported kv_type '{value}'. Choose from: f16, q8_0, q4_0")
    cleaned = value.strip().lower()
    if cleaned not in _KV_TYPE_NAMES:
        raise ValueError(f"Unsupported kv_type '{value}'. Choose from: f16, q8_0, q4_0")
    return cleaned


def _normalize_ctx_policy(value: str) -> str:
    """Validate and normalize context overflow policy."""
    if not isinstance(value, str):
        raise ValueError(
            f"Unsupported ctx_policy '{value}'. Choose from: error, trim, compact"
        )
    cleaned = value.strip().lower()
    if cleaned not in CTX_POLICIES:
        raise ValueError(
            f"Unsupported ctx_policy '{value}'. Choose from: error, trim, compact"
        )
    return cleaned


def _normalize_numa(value: Union[str, bool]) -> str:
    """Validate and normalize NUMA strategy string."""
    if isinstance(value, bool):
        return "distribute" if value else "disabled"
    cleaned = str(value).strip().lower()
    if cleaned in ("false", "0", "off", "none", "no", ""):
        return "disabled"
    if cleaned in ("true", "1", "on", "yes"):
        return "distribute"
    if cleaned not in _NUMA_MODE_NAMES:
        modes = ", ".join(_NUMA_MODE_NAMES)
        raise ValueError(f"Unsupported numa mode '{value}'. Choose from: {modes}")
    return cleaned


def _resolve_flash_attn(kv_type: str, flash_attn_override: Optional[bool]) -> bool:
    """Resolve effective flash_attn flag, ensuring quantized KV caches are supported."""
    if kv_type != "f16":
        if flash_attn_override is False:
            raise ValueError(
                f"Quantized KV cache ('{kv_type}') requires flash attention; "
                "enable --flash-attn or use --kv-type f16"
            )
        return True
    return bool(flash_attn_override) if flash_attn_override is not None else False
