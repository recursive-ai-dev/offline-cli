"""Runtime session settings: validation/normalization for KV cache, NUMA, and ctx policy.

Extracted from ``chat.py`` so that session-loading and model-reload code can share
the canonical validation without importing the (much larger) chat module.
"""

import math
from typing import Any, Dict, Optional, Union

from ._llama_compat import get_kv_type_enum, get_numa_value

CTX_POLICIES = ("error", "trim", "compact")

KV_TYPES: Dict[str, Optional[int]] = {
    "f16": get_kv_type_enum("f16"),
    "q8_0": get_kv_type_enum("q8_0"),
    "q4_0": get_kv_type_enum("q4_0"),
}

NUMA_MODES: Dict[str, Any] = {
    "disabled": get_numa_value("disabled"),
    "distribute": get_numa_value("distribute"),
    "isolate": get_numa_value("isolate"),
    "numactl": get_numa_value("numactl"),
    "mirror": get_numa_value("mirror"),
}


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
    cleaned = value.strip().lower()
    if cleaned not in KV_TYPES:
        raise ValueError(f"Unsupported kv_type '{value}'. Choose from: f16, q8_0, q4_0")
    return cleaned


def _normalize_ctx_policy(value: str) -> str:
    """Validate and normalize context overflow policy."""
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
    if cleaned not in NUMA_MODES:
        modes = ", ".join(NUMA_MODES.keys())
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
