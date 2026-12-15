"""Offline CPU benchmarking (clichat bench) and reproducible batch evaluation (clichat batch)."""

import csv
import io
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

try:
    import resource
except ImportError:  # pragma: no cover - non-POSIX platforms
    resource = None  # type: ignore[assignment]

from ._llama_compat import read_perf_timings, reset_perf_timings, safe_detokenize, safe_tokenize
from .chat import _REAL_LLAMA_CLS, ChatSession

# Dataset safety caps: a batch file is user-supplied local data, but an
# accidental multi-GB paste should fail cleanly instead of OOM-ing.
_MAX_DATASET_BYTES = 128 * 1024 * 1024
_MAX_DATASET_ROWS = 50_000


def read_memory_metrics() -> Dict[str, int]:
    """Read current RSS and peak RSS (HWM) in bytes on the local machine."""
    current_rss = 0
    peak_rss = 0

    proc_status = Path("/proc/self/status")
    if proc_status.is_file():
        try:
            for line in proc_status.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        current_rss = int(parts[1]) * 1024
                elif line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        peak_rss = int(parts[1]) * 1024
        except OSError:
            pass

    if peak_rss <= 0 and resource is not None:
        try:
            ru_max = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            peak_rss = int(ru_max if sys.platform == "darwin" else ru_max * 1024)
        except Exception:
            peak_rss = 0
    # No /proc (unmounted procfs / CONFIG_MODULES=n kernels) and no rusage:
    # report zeros rather than crashing bench/startup diagnostics.
    if current_rss <= 0:
        current_rss = peak_rss

    return {"current_rss_bytes": current_rss, "peak_rss_bytes": peak_rss}


def _build_synthetic_prompt(session: ChatSession, target_tokens: int) -> str:
    """Build a deterministic prompt close to target_tokens using the active tokenizer."""
    unit = "Local CPU inference benchmark token sequence for measurement. "
    if session.llm is not None and hasattr(session.llm, "tokenize"):
        try:
            unit_toks = safe_tokenize(session.llm, unit.encode("utf-8"), add_bos=False)
            if isinstance(unit_toks, list) and len(unit_toks) > 0:
                repeats = max(1, (target_tokens + len(unit_toks) - 1) // len(unit_toks))
                text = unit * repeats
                toks = safe_tokenize(session.llm, text.encode("utf-8"), add_bos=False)
                if isinstance(toks, list) and len(toks) > target_tokens and hasattr(session.llm, "detokenize"):
                    trimmed = safe_detokenize(session.llm, toks[:target_tokens])
                    if isinstance(trimmed, bytes):
                        decoded = trimmed.decode("utf-8", errors="ignore").strip()
                        if decoded:
                            return decoded
                return text.strip()
        except Exception:
            pass

    # Word-count fallback (~1.3 tokens/word)
    word_unit = "benchmark local cpu token sequence "
    words_needed = max(1, int(target_tokens * 0.75))
    reps = max(1, (words_needed + 4) // 5)
    return (word_unit * reps).strip()


def run_model_benchmark(
    *,
    model_paths: List[Path],
    threads_list: List[int],
    ctx_list: List[int],
    prompt_tokens: int = 128,
    gen_tokens: int = 64,
    repeats: int = 1,
    kv_type: str = "f16",
    batch_size: int = 512,
    ubatch_size: int = 512,
    mlock: bool = False,
    flash_attn: Optional[bool] = None,
    numa: str = "disabled",
    threads_batch: int = 0,
    on_progress: Optional[Callable[[str], None]] = None,
) -> List[Dict[str, Any]]:
    """Benchmark pp tok/s, tg tok/s, TTFT, load time, and peak RAM across configs."""
    if prompt_tokens <= 0 or gen_tokens <= 0 or repeats <= 0:
        raise ValueError("prompt_tokens, gen_tokens, and repeats must be positive integers")

    results: List[Dict[str, Any]] = []
    for model_path in model_paths:
        for ctx_size in ctx_list:
            for threads in threads_list:
                if on_progress is not None:
                    on_progress(
                        f"Benchmarking {model_path.name} (ctx={ctx_size}, threads={threads or 'auto'})..."
                    )
                mem_before = read_memory_metrics()
                t_load_start = time.perf_counter()
                try:
                    session = ChatSession(
                        model_path=str(model_path),
                        ctx_size=ctx_size,
                        threads=threads,
                        threads_batch=threads_batch,
                        batch_size=batch_size,
                        ubatch_size=ubatch_size,
                        mlock=mlock,
                        flash_attn=flash_attn,
                        numa=numa,
                        kv_type=kv_type,
                        temperature=0.0,
                        seed=42,
                        ctx_policy="trim",
                    )
                except Exception as e:
                    # One unloadable model/config must not abort the whole
                    # sweep and discard earlier rows: record an error row
                    # (same schema) and continue with the next config.
                    load_s = time.perf_counter() - t_load_start
                    mem_after = read_memory_metrics()
                    results.append({
                        "model": model_path.name,
                        "model_path": str(model_path),
                        "ctx_size": ctx_size,
                        "threads": threads,
                        "kv_type": kv_type,
                        "load_s": load_s,
                        "prompt_tokens": 0,
                        "gen_tokens": 0,
                        "pp_tok_s": 0.0,
                        "tg_tok_s": 0.0,
                        "ttft_s": 0.0,
                        "rss_delta_bytes": 0,
                        "peak_rss_bytes": mem_after["peak_rss_bytes"],
                        "process_peak_rss_bytes": mem_after["peak_rss_bytes"],
                        "error": str(e),
                    })
                    continue
                load_s = time.perf_counter() - t_load_start

                pp_speeds: List[float] = []
                tg_speeds: List[float] = []
                ttfts: List[float] = []
                gen_counts: List[int] = []
                prompt_counts: List[int] = []
                error_msg: Optional[str] = None

                try:
                    prompt_text = _build_synthetic_prompt(session, prompt_tokens)
                    for _ in range(repeats):
                        use_native_perf = (
                            session.llm is not None
                            and isinstance(session.llm, _REAL_LLAMA_CLS)
                        )
                        if use_native_perf:
                            reset_perf_timings(session.llm)

                        list(session.complete(prompt_text, max_tokens=gen_tokens))
                        stats = session.last_stats or {}
                        ttft_s = float(stats.get("ttft_s", 0.0))
                        comp_tok = int(stats.get("completion_tokens", 0))
                        decode_s = float(stats.get("decode_s", 0.0))
                        total_s = float(stats.get("total_time_s", 0.0))

                        pp_tok_s = 0.0
                        tg_tok_s = 0.0
                        n_prompt_eval = prompt_tokens

                        if use_native_perf:
                            perf = read_perf_timings(session.llm)
                            if perf is not None:
                                if perf["n_p_eval"] > 0 and perf["t_p_eval_ms"] > 0:
                                    n_prompt_eval = int(perf["n_p_eval"])
                                    pp_tok_s = perf["n_p_eval"] / (perf["t_p_eval_ms"] / 1000.0)
                                if perf["n_eval"] > 0 and perf["t_eval_ms"] > 0:
                                    comp_tok = int(perf["n_eval"])
                                    tg_tok_s = perf["n_eval"] / (perf["t_eval_ms"] / 1000.0)

                        if pp_tok_s <= 0.0:
                            est_prompt = session._count_text_tokens(prompt_text) or prompt_tokens
                            n_prompt_eval = est_prompt
                            pp_tok_s = est_prompt / max(ttft_s, 1e-6)
                        if tg_tok_s <= 0.0:
                            if comp_tok > 1 and decode_s > 0:
                                tg_tok_s = (comp_tok - 1) / decode_s
                            else:
                                tg_tok_s = comp_tok / max(total_s, 1e-6)

                        pp_speeds.append(pp_tok_s)
                        tg_speeds.append(tg_tok_s)
                        ttfts.append(ttft_s)
                        gen_counts.append(comp_tok)
                        prompt_counts.append(n_prompt_eval)
                except Exception as e:
                    error_msg = str(e)
                finally:
                    mem_after = read_memory_metrics()
                    session.close()

                results.append({
                    "model": model_path.name,
                    "model_path": str(model_path),
                    "ctx_size": ctx_size,
                    "threads": threads,
                    "kv_type": kv_type,
                    "load_s": load_s,
                    "prompt_tokens": round(sum(prompt_counts) / len(prompt_counts)) if prompt_counts else 0,
                    "gen_tokens": round(sum(gen_counts) / len(gen_counts)) if gen_counts else 0,
                    "pp_tok_s": sum(pp_speeds) / len(pp_speeds) if pp_speeds else 0.0,
                    "tg_tok_s": sum(tg_speeds) / len(tg_speeds) if tg_speeds else 0.0,
                    "ttft_s": sum(ttfts) / len(ttfts) if ttfts else 0.0,
                    "rss_delta_bytes": max(0, mem_after["current_rss_bytes"] - mem_before["current_rss_bytes"]),
                    # VmHWM is the *process* high-water mark (never decreases);
                    # keep peak_rss_bytes for compat, label it honestly.
                    "peak_rss_bytes": mem_after["peak_rss_bytes"],
                    "process_peak_rss_bytes": mem_after["peak_rss_bytes"],
                    "error": error_msg,
                })

    return results


def load_batch_dataset(input_path: Path) -> List[Dict[str, Any]]:
    """Load prompt evaluation rows from a local .jsonl or .csv dataset file."""
    expanded = input_path.expanduser()
    if not expanded.is_file():
        raise FileNotFoundError(f"Dataset file not found: {expanded}")
    if expanded.stat().st_size > _MAX_DATASET_BYTES:
        raise ValueError(
            f"Dataset exceeds {_MAX_DATASET_BYTES // (1024 * 1024)} MiB size limit: {expanded.name}"
        )

    suffix = expanded.suffix.lower()
    rows: List[Dict[str, Any]] = []

    def _append_row(row: Dict[str, Any]) -> None:
        if len(rows) >= _MAX_DATASET_ROWS:
            raise ValueError(
                f"Dataset exceeds maximum of {_MAX_DATASET_ROWS} rows: {expanded.name}"
            )
        rows.append(row)

    if suffix == ".jsonl":
        with expanded.open("r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, 1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                except Exception as e:
                    raise ValueError(f"Invalid JSON on line {line_no} of {expanded.name}: {e}") from e
                if (
                    not isinstance(obj, dict)
                    or not isinstance(obj.get("prompt"), str)
                    or not obj["prompt"].strip()
                ):
                    raise ValueError(
                        f"Line {line_no} must be a JSON object with a non-empty string 'prompt'"
                    )
                for opt_key in ("system", "char"):
                    if obj.get(opt_key) is not None and not isinstance(obj.get(opt_key), str):
                        raise ValueError(f"Line {line_no}: '{opt_key}' must be a string")
                row_max: Optional[int] = None
                if obj.get("max_tokens") is not None:
                    raw_max_obj = obj["max_tokens"]
                    if (
                        not isinstance(raw_max_obj, int)
                        or isinstance(raw_max_obj, bool)
                        or raw_max_obj <= 0
                    ):
                        raise ValueError(
                            f"Line {line_no}: 'max_tokens' must be a positive integer"
                        )
                    row_max = int(raw_max_obj)
                _append_row({
                    "id": str(obj.get("id") if obj.get("id") is not None else len(rows) + 1),
                    "prompt": obj["prompt"],
                    "system": obj.get("system"),
                    "char": obj.get("char"),
                    "max_tokens": row_max,
                    "expected": str(obj["expected"]) if obj.get("expected") is not None else "",
                })
    elif suffix == ".csv":
        with expanded.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames or "prompt" not in reader.fieldnames:
                raise ValueError("CSV dataset must include a 'prompt' column")
            for idx, row in enumerate(reader, 1):
                prompt_val = (row.get("prompt") or "").strip()
                if not prompt_val:
                    continue
                raw_max = (row.get("max_tokens") or "").strip()
                row_max = int(raw_max) if raw_max.isascii() and raw_max.isdigit() and int(raw_max) > 0 else None
                _append_row({
                    "id": (row.get("id") or "").strip() or str(idx),
                    "prompt": prompt_val,
                    "system": (row.get("system") or "").strip() or None,
                    "char": (row.get("char") or "").strip() or None,
                    "max_tokens": row_max,
                    "expected": (row.get("expected") or "").strip(),
                })
    else:
        raise ValueError("Unsupported dataset format. Use .jsonl or .csv")

    if not rows:
        raise ValueError(f"Dataset '{expanded.name}' contains no prompts")
    return rows


def run_batch_evaluation(
    *,
    dataset: List[Dict[str, Any]],
    model_paths: List[Path],
    settings: Dict[str, Any],
    flash_attn_override: Optional[bool],
    stop: Optional[List[str]] = None,
    response_format: Optional[dict] = None,
    grammar: Any = None,
    on_progress: Optional[Callable[[int, int, Dict[str, Any]], None]] = None,
) -> List[Dict[str, Any]]:
    """Run reproducible batch inference across one or more models and dataset rows."""
    fixed_seed = settings["seed"] if settings.get("seed", -1) >= 0 else 42
    total_runs = len(model_paths) * len(dataset)
    completed = 0
    results: List[Dict[str, Any]] = []

    base_system = settings.get("system")
    base_char = settings.get("char")

    for model_path in model_paths:
        try:
            session = ChatSession(
                model_path=str(model_path),
                ctx_size=settings["ctx_size"],
                threads=settings["threads"],
                threads_batch=settings["threads_batch"],
                batch_size=settings["batch_size"],
                ubatch_size=settings["ubatch_size"],
                mlock=settings["mlock"],
                flash_attn=flash_attn_override,
                numa=settings["numa"],
                kv_type=settings["kv_type"],
                temperature=settings["temperature"],
                top_p=settings["top_p"],
                top_k=settings["top_k"],
                min_p=settings["min_p"],
                repeat_penalty=settings["repeat_penalty"],
                max_tokens=settings["max_tokens"],
                seed=fixed_seed,
                system_prompt=base_system,
                char_prompt=base_char,
                chat_format=settings.get("chat_format"),
                ctx_policy=settings["ctx_policy"],
            )
        except Exception as e:
            # One unloadable model must not discard records already produced
            # for earlier models: emit a schema-compatible error record per
            # dataset row, report progress, and move on to the next model.
            for row in dataset:
                record = {
                    "id": row["id"],
                    "model": model_path.name,
                    "seed": fixed_seed,
                    "prompt": row["prompt"],
                    "expected": row["expected"],
                    "response": "",
                    "completion_tokens": 0,
                    "ttft_s": 0.0,
                    "tokens_per_sec": 0.0,
                    "total_time_s": 0.0,
                    "error": str(e),
                }
                results.append(record)
                completed += 1
                if on_progress is not None:
                    on_progress(completed, total_runs, record)
            continue
        try:
            for row in dataset:
                row_system = row["system"] if row["system"] is not None else base_system
                row_char = row["char"] if row["char"] is not None else base_char
                session.set_system_prompt(row_system)
                session.set_char_prompt(row_char)
                session.last_stats = None

                record: Dict[str, Any] = {
                    "id": row["id"],
                    "model": model_path.name,
                    "seed": fixed_seed,
                    "prompt": row["prompt"],
                    "expected": row["expected"],
                    "response": "",
                    "completion_tokens": 0,
                    "ttft_s": 0.0,
                    "tokens_per_sec": 0.0,
                    "total_time_s": 0.0,
                    "error": None,
                }
                try:
                    chunks = list(
                        session.complete(
                            row["prompt"],
                            max_tokens=row["max_tokens"],
                            stop=stop,
                            response_format=response_format,
                            grammar=grammar,
                        )
                    )
                    record["response"] = "".join(chunks)
                    if session.last_stats:
                        record["completion_tokens"] = int(session.last_stats["completion_tokens"])
                        record["ttft_s"] = round(float(session.last_stats["ttft_s"]), 4)
                        record["tokens_per_sec"] = round(float(session.last_stats["tokens_per_sec"]), 2)
                        record["total_time_s"] = round(float(session.last_stats["total_time_s"]), 4)
                except Exception as e:
                    record["error"] = str(e)

                results.append(record)
                completed += 1
                if on_progress is not None:
                    on_progress(completed, total_runs, record)
        finally:
            session.close()

    return results


def format_batch_records(records: List[Dict[str, Any]], *, fmt: str = "jsonl") -> str:
    """Serialize batch evaluation records as JSONL or CSV text."""
    norm = fmt.strip().lower()
    if norm == "jsonl":
        return "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + ("\n" if records else "")
    if norm == "csv":
        buf = io.StringIO()
        fieldnames = [
            "id",
            "model",
            "seed",
            "prompt",
            "response",
            "expected",
            "completion_tokens",
            "ttft_s",
            "tokens_per_sec",
            "total_time_s",
            "error",
        ]
        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow({k: r.get(k, "") for k in fieldnames})
        return buf.getvalue()
    raise ValueError(f"Unsupported batch output format '{fmt}'. Choose jsonl or csv")
