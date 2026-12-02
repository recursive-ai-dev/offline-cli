"""GGUF metadata inspection and CPU memory estimation via vocab_only loading."""

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import llama_cpp
from llama_cpp import Llama
from llama_cpp._utils import suppress_stdout_stderr

_REAL_LLAMA_CLS = Llama

KV_CACHE_BYTES_PER_ELEMENT: Dict[str, float] = {
    "f16": 2.0,
    "q8_0": 34.0 / 32.0,
    "q4_0": 18.0 / 32.0,
}

_FILENAME_QUANT_RE = re.compile(
    r"(?<![A-Za-z0-9])(IQ[1-4]_[A-Z0-9_]+|TQ[12]_[0-9]+|Q[1-8]_[A-Z0-9_]+|MXFP4(?:_MOE)?|NVFP4|BF16|F16|F32)(?![A-Za-z0-9])",
    re.IGNORECASE,
)


def _build_ftype_map() -> Dict[int, str]:
    """Build integer file_type -> human-readable quantization name map from llama_cpp."""
    mapping: Dict[int, str] = {}
    for attr in dir(llama_cpp):
        if not attr.startswith("LLAMA_FTYPE_"):
            continue
        val = getattr(llama_cpp, attr, None)
        if not isinstance(val, int) or isinstance(val, bool):
            continue
        short = attr.removeprefix("LLAMA_FTYPE_")
        if short == "ALL_F32":
            label = "F32"
        elif short == "GUESSED":
            label = "GUESSED"
        else:
            label = short.removeprefix("MOSTLY_")
        mapping[val] = label
    return mapping


GGUF_FILE_TYPES: Dict[int, str] = _build_ftype_map()


def _strict_pos_int(value: Any) -> Optional[int]:
    """Return value as int if it is a strict positive integer (not bool/mock)."""
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


def _meta_int(metadata: Dict[str, Any], *keys: str) -> Optional[int]:
    """Read a positive integer metadata value across candidate keys."""
    for key in keys:
        if key not in metadata:
            continue
        raw = metadata[key]
        if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
            return raw
        if isinstance(raw, str) and raw.strip().isdigit():
            parsed = int(raw.strip())
            if parsed > 0:
                return parsed
    return None


def _infer_quantization(metadata: Dict[str, Any], model_path: Path) -> str:
    """Resolve GGUF quantization label from metadata general.file_type or filename."""
    raw_ftype = metadata.get("general.file_type")
    ftype_int: Optional[int] = None
    if isinstance(raw_ftype, int) and not isinstance(raw_ftype, bool):
        ftype_int = raw_ftype
    elif isinstance(raw_ftype, str) and raw_ftype.strip().isdigit():
        ftype_int = int(raw_ftype.strip())

    if ftype_int is not None and ftype_int in GGUF_FILE_TYPES:
        label = GGUF_FILE_TYPES[ftype_int]
        if label != "GUESSED":
            return label

    match = _FILENAME_QUANT_RE.search(model_path.stem)
    if match:
        return match.group(1).upper()

    if ftype_int is not None:
        return f"ftype:{ftype_int}"
    return "unknown"


def _call_int_method(obj: Any, method_name: str) -> Optional[int]:
    """Safely invoke a zero-arg int method on Llama or LlamaModel."""
    if obj is None:
        return None
    fn = getattr(obj, method_name, None)
    if not callable(fn):
        return None
    try:
        return _strict_pos_int(fn())
    except Exception:
        return None


def format_bytes(num_bytes: Optional[int]) -> str:
    """Format byte count in human-readable binary units."""
    if num_bytes is None or num_bytes < 0:
        return "unknown"
    value = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024.0 or unit == "TiB":
            if unit == "B":
                return f"{int(value)} B"
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


def format_params(n_params: Optional[int]) -> str:
    """Format parameter count concisely (e.g. 3.08B or 82.0M)."""
    if n_params is None or n_params <= 0:
        return "unknown"
    if n_params >= 1_000_000_000:
        return f"{n_params / 1_000_000_000:.2f}B"
    if n_params >= 1_000_000:
        return f"{n_params / 1_000_000:.1f}M"
    if n_params >= 1_000:
        return f"{n_params / 1_000:.1f}K"
    return str(n_params)


def estimate_kv_cache_bytes(
    *,
    target_ctx: int,
    kv_type: str,
    n_layers: Optional[int],
    n_heads_kv: Optional[int],
    head_dim_k: Optional[int],
    head_dim_v: Optional[int],
) -> Optional[int]:
    """Estimate KV cache RAM footprint in bytes for a target context length and KV type."""
    if target_ctx <= 0:
        return None
    norm_kv = kv_type.strip().lower()
    if norm_kv not in KV_CACHE_BYTES_PER_ELEMENT:
        raise ValueError(f"Unsupported kv_type '{kv_type}'. Choose from: f16, q8_0, q4_0")
    if not (n_layers and n_heads_kv and head_dim_k and head_dim_v):
        return None
    bytes_per_elem = KV_CACHE_BYTES_PER_ELEMENT[norm_kv]
    total_elems = target_ctx * n_layers * n_heads_kv * (head_dim_k + head_dim_v)
    return int(round(total_elems * bytes_per_elem))


def extract_model_info(
    llm: Any,
    model_path: Path,
    *,
    target_ctx: int = 4096,
    kv_type: str = "f16",
) -> Dict[str, Any]:
    """Extract GGUF metadata, architecture, chat template, and RAM estimate from a Llama handle."""
    if target_ctx <= 0:
        raise ValueError("Target context size must be positive")
    norm_kv = kv_type.strip().lower()
    if norm_kv not in KV_CACHE_BYTES_PER_ELEMENT:
        raise ValueError(f"Unsupported kv_type '{kv_type}'. Choose from: f16, q8_0, q4_0")

    raw_metadata = getattr(llm, "metadata", None)
    metadata: Dict[str, Any] = raw_metadata if isinstance(raw_metadata, dict) else {}
    model_obj = getattr(llm, "_model", None)

    arch_raw = metadata.get("general.architecture")
    arch = str(arch_raw).strip() if isinstance(arch_raw, str) and arch_raw.strip() else "unknown"

    name_raw = metadata.get("general.name") or metadata.get("general.basename")
    name = str(name_raw).strip() if isinstance(name_raw, str) and name_raw.strip() else model_path.stem

    size_label_raw = metadata.get("general.size_label")
    size_label = (
        str(size_label_raw).strip()
        if isinstance(size_label_raw, str) and size_label_raw.strip()
        else None
    )

    file_size_bytes = model_path.stat().st_size if model_path.is_file() else 0
    model_size_bytes = _call_int_method(model_obj, "size") or file_size_bytes
    n_params = _call_int_method(model_obj, "n_params")

    n_ctx_train = (
        _meta_int(metadata, f"{arch}.context_length")
        or _call_int_method(model_obj, "n_ctx_train")
        or _call_int_method(llm, "n_ctx")
    )

    n_layers = _meta_int(metadata, f"{arch}.block_count")
    n_embd = _meta_int(metadata, f"{arch}.embedding_length") or _call_int_method(model_obj, "n_embd")
    n_heads = _meta_int(metadata, f"{arch}.attention.head_count")
    n_heads_kv = _meta_int(metadata, f"{arch}.attention.head_count_kv") or n_heads
    head_dim_k = _meta_int(metadata, f"{arch}.attention.key_length")
    if head_dim_k is None and n_embd and n_heads:
        head_dim_k = max(1, n_embd // n_heads)
    head_dim_v = _meta_int(metadata, f"{arch}.attention.value_length") or head_dim_k
    vocab_size = _meta_int(metadata, f"{arch}.vocab_size") or _call_int_method(model_obj, "n_vocab")
    sliding_window = _meta_int(metadata, f"{arch}.attention.sliding_window")

    chat_template_raw = metadata.get("tokenizer.chat_template")
    chat_template = (
        chat_template_raw if isinstance(chat_template_raw, str) and chat_template_raw else None
    )
    variants: List[str] = sorted(
        k.removeprefix("tokenizer.chat_template.")
        for k, v in metadata.items()
        if k.startswith("tokenizer.chat_template.") and isinstance(v, str) and v
    )

    chat_format_raw = getattr(llm, "chat_format", None)
    chat_format = (
        chat_format_raw if isinstance(chat_format_raw, str) and chat_format_raw else None
    )

    estimated_kv_bytes = estimate_kv_cache_bytes(
        target_ctx=target_ctx,
        kv_type=norm_kv,
        n_layers=n_layers,
        n_heads_kv=n_heads_kv,
        head_dim_k=head_dim_k,
        head_dim_v=head_dim_v,
    )
    compute_overhead = max(64 * 1024 * 1024, int(model_size_bytes * 0.05)) if model_size_bytes else 0
    estimated_total_bytes: Optional[int] = None
    if model_size_bytes > 0:
        estimated_total_bytes = model_size_bytes + (estimated_kv_bytes or 0) + compute_overhead

    return {
        "file_name": model_path.name,
        "file_path": str(model_path),
        "file_size_bytes": file_size_bytes,
        "model_size_bytes": model_size_bytes,
        "name": name,
        "architecture": arch,
        "size_label": size_label,
        "quantization": _infer_quantization(metadata, model_path),
        "n_params": n_params,
        "n_ctx_train": n_ctx_train,
        "vocab_size": vocab_size,
        "n_layers": n_layers,
        "n_embd": n_embd,
        "n_heads": n_heads,
        "n_heads_kv": n_heads_kv,
        "sliding_window": sliding_window,
        "chat_format": chat_format,
        "has_chat_template": bool(chat_template or variants),
        "chat_template": chat_template,
        "chat_template_variants": variants,
        "target_ctx": target_ctx,
        "kv_type": norm_kv,
        "estimated_kv_bytes": estimated_kv_bytes,
        "estimated_total_bytes": estimated_total_bytes,
    }


def inspect_gguf(
    model_path: Path,
    *,
    target_ctx: int = 4096,
    kv_type: str = "f16",
) -> Dict[str, Any]:
    """Inspect a GGUF file without loading model weights (vocab_only=True)."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not model_path.is_file():
        raise IsADirectoryError(f"Not a file: {model_path}")

    llm: Any = None
    try:
        if Llama is _REAL_LLAMA_CLS:
            with suppress_stdout_stderr(disable=False):
                llm = Llama(
                    model_path=str(model_path),
                    vocab_only=True,
                    n_ctx=1,
                    n_gpu_layers=0,
                    verbose=False,
                )
        else:
            llm = Llama(
                model_path=str(model_path),
                vocab_only=True,
                n_ctx=1,
                n_gpu_layers=0,
                verbose=False,
            )
        return extract_model_info(llm, model_path, target_ctx=target_ctx, kv_type=kv_type)
    finally:
        if llm is not None and hasattr(llm, "close"):
            try:
                llm.close()
            except Exception:
                pass
