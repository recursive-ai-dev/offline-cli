"""Compatibility shims across supported llama-cpp-python / llama.cpp versions.

``llama_cpp`` is imported lazily (see :func:`_llama_cpp`) so light modules
(config validation, GGUF header probing, ``--help``) never pay the native
library load cost, and a missing/broken native build degrades to ``None``
instead of crashing importers that only need pure-Python fallbacks.
"""

import contextlib
import inspect
import re
import threading
from typing import Any, Dict, List, Optional

# Guard probe_llama_load_error with a lock to prevent concurrent mutation of
# process-global llama_cpp.llama_log_set C callbacks.
_LOG_PROBE_LOCK = threading.Lock()

_llama_cpp_cache: List[Any] = []
_UNSET = object()
_real_suppress_cache: Any = _UNSET


def _llama_cpp() -> Any:
    """Return the real ``llama_cpp`` module, importing it on first use (or None)."""
    if "llama_cpp" in globals():
        return globals()["llama_cpp"]
    if _llama_cpp_cache:
        return _llama_cpp_cache[0]
    try:
        import llama_cpp as _mod
    except Exception:  # ImportError/OSError: missing or unloadable native lib
        _mod = None  # type: ignore[assignment]
    _llama_cpp_cache.append(_mod)
    globals()["llama_cpp"] = _mod
    return _mod


def __getattr__(name: str) -> Any:
    # PEP 562: `clichat._llama_compat.llama_cpp` loads the native module lazily.
    if name == "llama_cpp":
        return _llama_cpp()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def suppress_stdout_stderr(disable: bool = False):
    """Return llama_cpp stdout/stderr suppressor or a no-op context manager."""
    global _real_suppress_cache
    if _real_suppress_cache is _UNSET:
        _real_suppress_cache = None
        mod = _llama_cpp()
        if mod is not None:
            try:
                from llama_cpp._utils import (
                    suppress_stdout_stderr as _real,
                )

                _real_suppress_cache = _real
            except Exception:  # pragma: no cover - older/custom builds
                _real_suppress_cache = None
    if _real_suppress_cache is not None:
        return _real_suppress_cache(disable=disable)
    return contextlib.nullcontext()


def is_mock_object(obj: Any) -> bool:
    """Return True if obj appears to be a unittest.mock object."""
    return hasattr(obj, "assert_called") or type(obj).__module__.startswith("unittest.mock")


def get_kv_type_enum(kv_type: str) -> Optional[int]:
    """Resolve GGML KV cache enum value safely across llama_cpp versions."""
    llama_cpp = _llama_cpp()
    mapping = {
        "f16": getattr(llama_cpp, "GGML_TYPE_F16", 1),
        "q8_0": getattr(llama_cpp, "GGML_TYPE_Q8_0", None),
        "q4_0": getattr(llama_cpp, "GGML_TYPE_Q4_0", None),
    }
    return mapping.get(kv_type)


def get_numa_value(numa_mode: str) -> Any:
    """Resolve NUMA argument compatible with the installed llama_cpp version."""
    attr_map = {
        "disabled": "GGML_NUMA_STRATEGY_DISABLED",
        "distribute": "GGML_NUMA_STRATEGY_DISTRIBUTE",
        "isolate": "GGML_NUMA_STRATEGY_ISOLATE",
        "numactl": "GGML_NUMA_STRATEGY_NUMACTL",
        "mirror": "GGML_NUMA_STRATEGY_MIRROR",
    }
    llama_cpp = _llama_cpp()
    attr = attr_map.get(numa_mode)
    if attr and hasattr(llama_cpp, attr):
        return getattr(llama_cpp, attr)
    return numa_mode != "disabled"


def get_default_seed() -> int:
    """Return LLAMA_DEFAULT_SEED across llama_cpp versions."""
    seed = getattr(_llama_cpp(), "LLAMA_DEFAULT_SEED", 0xFFFFFFFF)
    return int(seed) if isinstance(seed, int) and not isinstance(seed, bool) else 0xFFFFFFFF


def get_pooling_type_mean() -> Optional[int]:
    """Return LLAMA_POOLING_TYPE_MEAN when supported by installed llama_cpp."""
    val = getattr(_llama_cpp(), "LLAMA_POOLING_TYPE_MEAN", None)
    return int(val) if isinstance(val, int) and not isinstance(val, bool) else None


def get_context_ptr(llm: Any) -> Any:
    """Safely obtain raw C llama_context pointer across 0.2.x and 0.3.x bindings."""
    if llm is None:
        return None
    ctx = getattr(llm, "ctx", None)
    if ctx is not None:
        return ctx
    ctx_wrapper = getattr(llm, "_ctx", None)
    return getattr(ctx_wrapper, "ctx", None) if ctx_wrapper is not None else None


def _llama_init_param_info(llama_cls: Any) -> tuple[Optional[set[str]], bool]:
    """Inspect Llama.__init__ parameter names and whether **kwargs is accepted."""
    if is_mock_object(llama_cls):
        return None, True
    try:
        sig = inspect.signature(llama_cls.__init__)
    except (TypeError, ValueError):
        return None, True
    params = set(sig.parameters.keys())
    has_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    return params, has_var_kw


_OPTIONAL_LLAMA_KWARGS = {
    "n_threads_batch",
    "n_ubatch",
    "flash_attn",
    "numa",
    "type_k",
    "type_v",
    "pooling_type",
    "use_mlock",
    "use_mmap",
    "chat_format",
    "vocab_only",
}
_UNEXPECTED_KW_RE = re.compile(r"unexpected keyword argument ['\"]([^'\"]+)['\"]")


def probe_llama_load_error(llama_cls: Any, model_path: str) -> Optional[str]:
    """
    Attempt a lightweight vocab_only verbose load while capturing llama.cpp log lines
    to surface the real C++ failure reason (e.g. 'unknown model architecture: aion').

    Guarded by _LOG_PROBE_LOCK to prevent concurrent mutation of process-global
    llama_cpp.llama_log_set C callbacks.
    """
    with _LOG_PROBE_LOCK:
        if is_mock_object(llama_cls) or not model_path:
            return None
        llama_cpp = _llama_cpp()
        log_cb_factory = getattr(llama_cpp, "llama_log_callback", None)
        log_set = getattr(llama_cpp, "llama_log_set", None)
        log_get = getattr(llama_cpp, "llama_log_get", None)
        if not callable(log_cb_factory) or not callable(log_set):
            return None

        captured: List[str] = []

        @log_cb_factory
        def _capture(_level: int, text: bytes, _user_data: Any) -> None:
            if text:
                line = text.decode("utf-8", errors="replace").strip()
                if line:
                    captured.append(line)

        prev_cb = None
        prev_ud = None
        if callable(log_get):
            try:
                import ctypes

                cb_val = log_cb_factory()
                ud_val = ctypes.c_void_p()
                log_get(ctypes.byref(cb_val), ctypes.byref(ud_val))
                prev_cb, prev_ud = cb_val, ud_val
            except Exception:
                prev_cb = None

        try:
            log_set(_capture, None)
            try:
                tmp = llama_cls(
                    model_path=model_path,
                    vocab_only=True,
                    n_ctx=128,
                    n_gpu_layers=0,
                    verbose=True,
                )
                if hasattr(tmp, "close"):
                    tmp.close()
            except Exception:
                pass
        finally:
            try:
                if prev_cb is not None:
                    log_set(prev_cb, prev_ud)
                else:
                    log_set(log_cb_factory(), None)
            except Exception:
                pass

        for line in captured:
            low = line.lower()
            if "unknown model architecture" in low or "error loading model" in low or "failed to load" in low:
                # Strip noisy C function prefix if present
                if ":" in line and line.startswith("llama_"):
                    return line.split(":", 1)[1].strip()
                return line
        return captured[-1] if captured else None


def create_llama_instance(
    llama_cls: Any,
    kwargs: Dict[str, Any],
    *,
    require_kv_quant: bool = False,
    require_flash_attn: bool = False,
) -> Any:
    """
    Instantiate Llama(**kwargs) safely across llama-cpp-python >= 0.2.70 versions.

    Raises RuntimeError with a clear message if the user explicitly requested a
    feature (quantized KV cache or flash attention) unsupported by the installed
    llama-cpp-python version, while gracefully adapting optional default parameters.
    """
    if is_mock_object(llama_cls):
        return llama_cls(**kwargs)

    llama_cpp = _llama_cpp()
    call_kwargs = dict(kwargs)
    params, has_var_kw = _llama_init_param_info(llama_cls)

    if params is not None:
        if require_kv_quant and ("type_k" not in params or "type_v" not in params):
            raise RuntimeError(
                "Installed llama-cpp-python does not support quantized KV cache "
                "(type_k/type_v); upgrade llama-cpp-python or use --kv-type f16"
            )
        if require_flash_attn and "flash_attn" not in params:
            raise RuntimeError(
                "Installed llama-cpp-python does not support --flash-attn; "
                "upgrade llama-cpp-python or disable flash attention"
            )
        if "numa" in call_kwargs:
            numa_param = inspect.signature(llama_cls.__init__).parameters.get("numa")
            numa_bool_only = (
                numa_param is not None and numa_param.annotation is bool
            ) or not hasattr(llama_cpp, "GGML_NUMA_STRATEGY_DISTRIBUTE")
            if numa_bool_only:
                disabled_val = getattr(llama_cpp, "GGML_NUMA_STRATEGY_DISABLED", 0)
                val = call_kwargs["numa"]
                call_kwargs["numa"] = bool(val) if isinstance(val, bool) else (val != disabled_val)
        if not has_var_kw:
            for key in list(call_kwargs.keys()):
                if key not in params and key in _OPTIONAL_LLAMA_KWARGS:
                    call_kwargs.pop(key)

    while True:
        try:
            return llama_cls(**call_kwargs)
        except TypeError as exc:
            msg = str(exc)
            match = _UNEXPECTED_KW_RE.search(msg)
            if not match:
                raise
            bad_key = match.group(1)
            if bad_key in ("type_k", "type_v") and require_kv_quant:
                raise RuntimeError(
                    "Installed llama-cpp-python does not support quantized KV cache"
                ) from exc
            if bad_key == "flash_attn" and require_flash_attn:
                raise RuntimeError(
                    "Installed llama-cpp-python does not support --flash-attn"
                ) from exc
            if bad_key in _OPTIONAL_LLAMA_KWARGS and bad_key in call_kwargs:
                call_kwargs.pop(bad_key)
                continue
            raise
        except ValueError as exc:
            msg = str(exc)
            if "Failed to load model from file" in msg and not call_kwargs.get("vocab_only"):
                reason = probe_llama_load_error(llama_cls, str(call_kwargs.get("model_path") or ""))
                if reason:
                    hint = ""
                    if "unknown model architecture" in reason.lower():
                        hint = (
                            f" (installed llama-cpp-python {getattr(llama_cpp, '__version__', 'unknown')} "
                            "does not support this architecture)"
                        )
                    raise ValueError(f"{msg} — {reason}{hint}") from exc
            raise


def safe_tokenize(
    llm: Any,
    text_bytes: bytes,
    *,
    add_bos: bool = True,
    special: bool = False,
) -> Optional[List[int]]:
    """Call llm.tokenize across llama-cpp-python versions with/without `special`."""
    if llm is None or not hasattr(llm, "tokenize"):
        return None
    try:
        tokens = llm.tokenize(text_bytes, add_bos=add_bos, special=special)
        return tokens if isinstance(tokens, list) else None
    except TypeError:
        pass
    except Exception:
        return None

    for args, kw in (
        ((text_bytes,), {"add_bos": add_bos}),
        ((text_bytes,), {}),
    ):
        try:
            tokens = llm.tokenize(*args, **kw)
            return tokens if isinstance(tokens, list) else None
        except TypeError:
            continue
        except Exception:
            return None
    return None


def safe_detokenize(
    llm: Any,
    tokens: List[int],
    *,
    special: bool = False,
) -> Optional[bytes]:
    """Call llm.detokenize across llama-cpp-python versions with/without `special`."""
    if llm is None or not hasattr(llm, "detokenize"):
        return None
    if special:
        try:
            raw = llm.detokenize(tokens, special=True)
            return raw if isinstance(raw, bytes) else None
        except TypeError:
            pass
        except Exception:
            return None
    try:
        raw = llm.detokenize(tokens)
        return raw if isinstance(raw, bytes) else None
    except Exception:
        return None


def safe_embed(llm: Any, texts: List[str]) -> Any:
    """Invoke llm.embed across 0.2.70+ (single str, no kwargs) through 0.3.x+."""
    if not texts:
        return []
    for kwargs in (
        {"normalize": True, "truncate": True},
        {"normalize": True},
        {},
    ):
        try:
            res = llm.embed(texts, **kwargs)
            if (
                len(texts) > 1
                and isinstance(res, list)
                and (len(res) != len(texts) or (res and isinstance(res[0], (int, float))))
            ):
                break
            return res
        except TypeError:
            continue
        except AttributeError:
            # 0.2.70 single-string embed calls text.encode() and raises AttributeError on list[str].
            break

    # Legacy 0.2.x fallback where embed() accepts a single str only.
    results: List[Any] = []
    for item in texts:
        try:
            results.append(llm.embed(item))
        except (TypeError, AttributeError):
            results.append(None)
    return results


def reset_perf_timings(llm: Any) -> bool:
    """Reset native llama.cpp context timings across 0.2.x and 0.3.x+ bindings."""
    llama_cpp = _llama_cpp()
    ctx_ptr = get_context_ptr(llm)
    if ctx_ptr is not None:
        if hasattr(llama_cpp, "llama_perf_context_reset"):
            try:
                llama_cpp.llama_perf_context_reset(ctx_ptr)
                return True
            except Exception:
                pass
        if hasattr(llama_cpp, "llama_reset_timings"):
            try:
                llama_cpp.llama_reset_timings(ctx_ptr)
                return True
            except Exception:
                pass
    ctx_obj = getattr(llm, "_ctx", None)
    if ctx_obj is not None and hasattr(ctx_obj, "reset_timings"):
        try:
            ctx_obj.reset_timings()
            return True
        except Exception:
            pass
    return False


def read_perf_timings(llm: Any) -> Optional[Dict[str, float]]:
    """Read native prompt/decode timings across llama_perf_context and legacy llama_get_timings."""
    ctx_ptr = get_context_ptr(llm)
    if ctx_ptr is None:
        return None

    perf = None
    for fn_name in ("llama_perf_context", "llama_get_timings"):
        fn = getattr(_llama_cpp(), fn_name, None)
        if callable(fn):
            try:
                perf = fn(ctx_ptr)
                break
            except Exception:
                perf = None
    if perf is None:
        return None

    try:
        return {
            "n_p_eval": float(getattr(perf, "n_p_eval", 0)),
            "t_p_eval_ms": float(getattr(perf, "t_p_eval_ms", 0.0)),
            "n_eval": float(getattr(perf, "n_eval", 0)),
            "t_eval_ms": float(getattr(perf, "t_eval_ms", 0.0)),
        }
    except Exception:
        return None


def set_context_threads(llm: Any, n_threads: int, n_threads_batch: int) -> None:
    """Update thread counts on an active llama.cpp context safely across versions."""
    ctx_ptr = get_context_ptr(llm)
    fn = getattr(_llama_cpp(), "llama_set_n_threads", None)
    if ctx_ptr is not None and callable(fn):
        fn(ctx_ptr, n_threads, n_threads_batch)
        return
    ctx_obj = getattr(llm, "_ctx", None)
    if ctx_obj is not None and hasattr(ctx_obj, "set_n_threads"):
        ctx_obj.set_n_threads(n_threads, n_threads_batch)


def grammar_from_string(grammar_cls: Any, grammar_text: str) -> Any:
    """Compile a GBNF grammar across llama-cpp-python versions."""
    try:
        return grammar_cls.from_string(grammar_text, verbose=False)
    except TypeError:
        return grammar_cls.from_string(grammar_text)


def grammar_from_json_schema(grammar_cls: Any, schema_text: str) -> Any:
    """Compile a JSON schema grammar across llama-cpp-python versions."""
    try:
        return grammar_cls.from_json_schema(schema_text, verbose=False)
    except TypeError:
        return grammar_cls.from_json_schema(schema_text)
