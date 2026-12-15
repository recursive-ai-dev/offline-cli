"""Offline local RAG: llama.cpp embedding + SQLite FTS5 hybrid indexing and retrieval."""

import array
import math
import os
import re
import secrets
import sqlite3
import stat
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import quote as _url_quote

from ._atomic import _fsync_dir
from ._llama_compat import (
    create_llama_instance,
    get_pooling_type_mean,
    safe_embed,
    suppress_stdout_stderr,
)
from ._paths import indexes_dir as _default_indexes_dir
from .tools import _open_sandbox_fd, sanitize_untrusted_tool_output


# ``Llama`` is imported lazily so listing/removing FTS-only indexes (and the
# CLI fast paths that import this module) never load the native library.
# ``patch("clichat.rag.Llama")`` still intercepts embedding-model creation.
def _rag_llama_cls() -> Any:
    cls = globals().get("Llama")
    if cls is not None:
        return cls
    if "Llama" in globals():
        return None  # explicitly unavailable (patched to None / import failed)
    try:
        from llama_cpp import Llama as _cls
    except Exception:  # pragma: no cover - missing/unloadable native lib
        globals()["Llama"] = None
        return None
    globals()["Llama"] = _cls
    globals().setdefault("_REAL_LLAMA_CLS", _cls)
    return _cls


def __getattr__(name: str) -> Any:
    if name == "Llama":
        return _rag_llama_cls()
    if name == "_REAL_LLAMA_CLS":
        cls = _rag_llama_cls()
        globals().setdefault("_REAL_LLAMA_CLS", cls)
        return globals()["_REAL_LLAMA_CLS"]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


INDEX_DIR = _default_indexes_dir()

INDEXABLE_EXTENSIONS = {
    ".md",
    ".markdown",
    ".txt",
    ".rst",
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".mjs",
    ".cjs",
    ".rs",
    ".go",
    ".c",
    ".cpp",
    ".cc",
    ".h",
    ".hpp",
    ".java",
    ".kt",
    ".rb",
    ".php",
    ".sh",
    ".bash",
    ".zsh",
    ".toml",
    ".yaml",
    ".yml",
    ".json",
    ".sql",
    ".html",
    ".css",
    ".ini",
    ".cfg",
}

_SKIP_DIR_NAMES = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "dist",
    "build",
    "target",
}

_RAG_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "been",
    "being",
    "but",
    "by",
    "can",
    "could",
    "did",
    "do",
    "does",
    "for",
    "from",
    "had",
    "has",
    "have",
    "how",
    "i",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "me",
    "my",
    "no",
    "not",
    "of",
    "on",
    "or",
    "our",
    "shall",
    "should",
    "so",
    "some",
    "such",
    "than",
    "that",
    "the",
    "their",
    "them",
    "then",
    "there",
    "these",
    "they",
    "this",
    "those",
    "to",
    "was",
    "we",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "whom",
    "why",
    "will",
    "with",
    "would",
    "you",
    "your",
}

_INDEX_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_FTS_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_CAMEL_SPLIT_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[0-9]+|[A-Z]+")
_MAX_FILE_BYTES = 2 * 1024 * 1024


def get_index_dir(index_dir: Optional[Path] = None) -> Path:
    """Return active RAG index directory, honoring CLICHAT_INDEX_DIR if set."""
    if index_dir is not None:
        return index_dir.expanduser()
    env_dir = os.environ.get("CLICHAT_INDEX_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    return INDEX_DIR


def _validate_index_name(name: str) -> str:
    """Validate and normalize an index name."""
    cleaned = name.strip()
    if not cleaned or not _INDEX_NAME_RE.match(cleaned):
        raise ValueError(
            "Index name must start with a letter/digit and use only A-Z, a-z, 0-9, '.', '_', '-'"
        )
    return cleaned


def resolve_index_path(name: str, index_dir: Optional[Path] = None) -> Path:
    """Resolve an index name to its SQLite database file path."""
    root = get_index_dir(index_dir)
    valid = _validate_index_name(name)
    return root / f"{valid}.sqlite3"


def list_indexes(index_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """List built local RAG indexes and their metadata."""
    root = get_index_dir(index_dir)
    if not root.is_dir():
        return []

    records: List[Dict[str, Any]] = []
    for db_path in sorted(root.glob("*.sqlite3"), key=lambda p: p.stem.lower()):
        meta = get_index_metadata(db_path)
        if meta is not None:
            meta["db_path"] = str(db_path)
            meta.setdefault("name", db_path.stem)
            records.append(meta)
    return records


def get_index_metadata(db_path: Path) -> Optional[Dict[str, Any]]:
    """Read metadata dictionary from an index SQLite database."""
    if not db_path.is_file():
        return None
    try:
        uri_path = _url_quote(str(db_path), safe="/:\\")
        conn = sqlite3.connect(f"file:{uri_path}?mode=ro", uri=True, timeout=5.0)
    except sqlite3.Error:
        return None
    try:
        rows = conn.execute("SELECT key, value FROM meta").fetchall()
        return {str(k): str(v) for k, v in rows}
    except sqlite3.Error:
        return None
    finally:
        conn.close()


def _collect_indexable_files(source_dir: Path) -> List[Path]:
    """Recursively gather readable indexable files strictly inside source_dir (no symlink escapes)."""
    root = source_dir.expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Directory not found: {source_dir}")
    if not root.is_dir():
        raise NotADirectoryError(f"Not a directory: {source_dir}")

    files: List[Path] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(
            d for d in dirnames if not d.startswith(".") and d not in _SKIP_DIR_NAMES
        )
        for fname in sorted(filenames):
            if fname.startswith("."):
                continue
            fpath = Path(dirpath) / fname
            if fpath.is_symlink():
                continue
            try:
                if not fpath.resolve().is_relative_to(root):
                    continue
                if fpath.suffix.lower() not in INDEXABLE_EXTENSIONS:
                    continue
                if fpath.stat().st_size > _MAX_FILE_BYTES:
                    continue
            except OSError:
                continue
            files.append(fpath)
    return files


def _read_indexed_file_bytes(resolved_source: Path, fpath: Path) -> Optional[bytes]:
    """Read an indexable file via dir_fd + O_NOFOLLOW so symlink races cannot escape source_dir."""
    rel = str(fpath.relative_to(resolved_source))
    try:
        if os.open in os.supports_dir_fd and hasattr(os, "O_NOFOLLOW"):
            fd, _, _ = _open_sandbox_fd(resolved_source, rel, expect_dir=False)
            fd_owned = True
            try:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode) or st.st_size > _MAX_FILE_BYTES:
                    return None
                fd_owned = False
                with os.fdopen(fd, "rb") as fh:
                    raw = fh.read(_MAX_FILE_BYTES + 1)
                return raw if len(raw) <= _MAX_FILE_BYTES else None
            except BaseException:
                return None
            finally:
                if fd_owned:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
        return fpath.read_bytes()
    except (OSError, PermissionError):
        return None


def chunk_text_with_lines(
    text: str,
    *,
    max_chars: int = 1100,
    overlap_chars: int = 180,
) -> List[Tuple[int, int, str]]:
    """Split text into line-bounded chunks returning exact 1-based (start_line, end_line, content)."""
    lines = text.splitlines()
    if not lines:
        return []

    chunks: List[Tuple[int, int, str]] = []
    emitted_ranges: set = set()
    start_idx = 0
    total = len(lines)
    while start_idx < total:
        cur_chars = 0
        end_idx = start_idx
        while end_idx < total:
            line_len = len(lines[end_idx]) + 1
            if end_idx > start_idx and (cur_chars + line_len) > max_chars:
                break
            cur_chars += line_len
            end_idx += 1

        # Trim leading/trailing blank lines so start_line/end_line match the exact slice.
        actual_start = start_idx
        actual_end = end_idx
        while actual_start < actual_end and not lines[actual_start].strip():
            actual_start += 1
        while actual_end > actual_start and not lines[actual_end - 1].strip():
            actual_end -= 1

        if actual_start < actual_end:
            chunk_body = "\n".join(lines[actual_start:actual_end]).rstrip()
            # Blank-line trimming can shrink a window to a range an earlier
            # (overlapping) window already emitted verbatim; storing/embed-
            # ding that exact duplicate wastes index space and yields
            # duplicate citations, so skip identical ranges.
            if chunk_body and (actual_start, actual_end) not in emitted_ranges:
                emitted_ranges.add((actual_start, actual_end))
                chunks.append((actual_start + 1, actual_end, chunk_body))

        if end_idx >= total:
            break

        # Walk back overlap_chars lines for sliding window continuity.
        back_chars = 0
        next_start = end_idx
        while next_start > start_idx + 1 and back_chars < overlap_chars:
            next_start -= 1
            back_chars += len(lines[next_start]) + 1
        start_idx = next_start if next_start > start_idx else end_idx

    return chunks


def _l2_normalize(vec: Iterable[float]) -> List[float]:
    """L2-normalize a vector safely."""
    vals = [float(x) for x in vec]
    norm = math.sqrt(sum(v * v for v in vals))
    if norm <= 0.0:
        return vals
    return [v / norm for v in vals]


def _coerce_single_embedding(raw: Any) -> Optional[List[float]]:
    """Normalize Llama.embed() output (1D vector or 2D per-token vectors) to 1D L2 vector."""
    if not isinstance(raw, list) or not raw:
        return None
    first = raw[0]
    if isinstance(first, (int, float)) and not isinstance(first, bool):
        return _l2_normalize(raw)
    if isinstance(first, list) and first:
        dim = len(first)
        if not all(isinstance(row, list) and len(row) == dim for row in raw):
            return None
        accum = [0.0] * dim
        for row in raw:
            for idx, val in enumerate(row):
                accum[idx] += float(val)
        inv = 1.0 / len(raw)
        return _l2_normalize(v * inv for v in accum)
    return None


def _pack_vector(vec: List[float]) -> bytes:
    """Pack float list into compact float32 bytes."""
    return array.array("f", vec).tobytes()


def _unpack_vector(blob: bytes) -> array.array:
    """Unpack float32 bytes into an array.array('f'), validating the blob.

    Raises ValueError/TypeError on corrupt rows (non-bytes or a byte length
    that is not a whole number of float32s) so callers can skip the row and
    degrade to FTS instead of crashing the whole query.
    """
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise TypeError(f"vector blob must be bytes, got {type(blob).__name__}")
    arr = array.array("f")
    if len(blob) % arr.itemsize != 0:
        raise ValueError("vector blob length is not a multiple of float32 size")
    arr.frombytes(bytes(blob))
    return arr


def _cosine_dot(vec_a: List[float], vec_b: array.array) -> float:
    """Compute dot product between two normalized vectors."""
    if len(vec_a) != len(vec_b):
        return 0.0
    return sum(a * b for a, b in zip(vec_a, vec_b, strict=True))


def _open_embed_llama(model_path: str, *, batch_size: int = 512) -> Any:
    """Open a CPU-only Llama instance in embedding=True mode across llama-cpp-python versions."""
    Llama = _rag_llama_cls()
    if Llama is None:
        raise RuntimeError(
            "llama-cpp-python is not available; embedding-based RAG retrieval is "
            "unavailable (FTS5-only search still works where supported)"
        )
    kwargs: Dict[str, Any] = {
        "model_path": str(model_path),
        "embedding": True,
        "n_ctx": max(512, batch_size),
        "n_batch": batch_size,
        "n_ubatch": batch_size,
        "n_gpu_layers": 0,
        "verbose": False,
        "use_mmap": True,
    }
    pooling_mean = get_pooling_type_mean()
    if pooling_mean is not None:
        kwargs["pooling_type"] = pooling_mean

    if Llama is globals().get("_REAL_LLAMA_CLS", Llama):
        with suppress_stdout_stderr(disable=False):
            return create_llama_instance(Llama, kwargs)
    return create_llama_instance(Llama, kwargs)


def _embed_texts(
    model_path: str,
    texts: List[str],
    *,
    batch_size: int = 16,
) -> Tuple[List[Optional[List[float]]], Optional[int]]:
    """Compute normalized local embeddings for a list of strings using llama.cpp."""
    if not texts:
        return [], None

    llm = _open_embed_llama(model_path)
    vectors: List[Optional[List[float]]] = []
    dim: Optional[int] = None
    try:
        def _embed_batch_aligned(batch: List[str]) -> List[Optional[List[float]]]:
            """Embed one batch, bisecting on failure so one bad text yields
            a single None instead of discarding every vector in the batch."""
            nonlocal dim
            try:
                raw_out = safe_embed(llm, batch)
            except Exception:
                if len(batch) > 1:
                    mid = len(batch) // 2
                    return _embed_batch_aligned(batch[:mid]) + _embed_batch_aligned(batch[mid:])
                return [None]
            if (
                len(batch) == 1
                and isinstance(raw_out, list)
                and raw_out
                and isinstance(raw_out[0], (int, float))
            ):
                batch_items = [raw_out]
            elif isinstance(raw_out, list):
                batch_items = raw_out
            else:
                batch_items = [None] * len(batch)
            aligned: List[Optional[List[float]]] = []
            for item in batch_items[: len(batch)]:
                vec = _coerce_single_embedding(item)
                if vec is not None and dim is None:
                    dim = len(vec)
                aligned.append(vec)
            # Short backend output must not misalign texts/vectors.
            aligned.extend([None] * (len(batch) - len(aligned)))
            return aligned

        for i in range(0, len(texts), batch_size):
            vectors.extend(_embed_batch_aligned(texts[i : i + batch_size]))
    finally:
        if hasattr(llm, "close"):
            try:
                llm.close()
            except Exception:
                pass

    return vectors, dim


def build_index(
    source_dir: Path,
    *,
    name: Optional[str] = None,
    embed_model_path: Optional[str] = None,
    index_dir: Optional[Path] = None,
    chunk_chars: int = 1100,
    overlap_chars: int = 180,
) -> Dict[str, Any]:
    """
    Build (or rebuild) a local hybrid SQLite FTS5 + embedding index for a directory.

    If ``embed_model_path`` is provided, computes local embeddings using
    ``Llama(..., embedding=True)``. Falls back cleanly to FTS5-only if embedding
    fails on an incompatible GGUF.
    """
    resolved_source = source_dir.expanduser().resolve()
    index_name = _validate_index_name(name or resolved_source.name)
    db_path = resolve_index_path(index_name, index_dir)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    files = _collect_indexable_files(resolved_source)
    chunk_rows: List[Tuple[str, int, int, str]] = []
    indexed_files = 0
    for fpath in files:
        raw_bytes = _read_indexed_file_bytes(resolved_source, fpath)
        if raw_bytes is None or b"\x00" in raw_bytes:
            continue
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            continue
        rel = str(fpath.relative_to(resolved_source))
        file_chunks = chunk_text_with_lines(
            text, max_chars=chunk_chars, overlap_chars=overlap_chars
        )
        if not file_chunks:
            continue
        indexed_files += 1
        for start_line, end_line, body in file_chunks:
            chunk_rows.append((rel, start_line, end_line, body))

    vectors: List[Optional[List[float]]] = [None] * len(chunk_rows)
    embedding_dim: Optional[int] = None
    embedding_error: Optional[str] = None
    if embed_model_path and chunk_rows:
        try:
            vectors, embedding_dim = _embed_texts(
                embed_model_path, [c[3] for c in chunk_rows]
            )
        except Exception as e:
            embedding_error = str(e)
            vectors = [None] * len(chunk_rows)
            embedding_dim = None

    tmp_db = db_path.with_name(f".{db_path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    if tmp_db.exists():
        tmp_db.unlink()

    conn = sqlite3.connect(str(tmp_db))
    try:
        conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        conn.execute(
            "CREATE TABLE chunks ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "rel_path TEXT NOT NULL, "
            "start_line INTEGER NOT NULL, "
            "end_line INTEGER NOT NULL, "
            "content TEXT NOT NULL, "
            "vector BLOB"
            ")"
        )
        conn.execute(
            "CREATE VIRTUAL TABLE chunks_fts USING fts5("
            "rel_path, content, content='chunks', content_rowid='id'"
            ")"
        )

        for idx, (rel, start_line, end_line, body) in enumerate(chunk_rows):
            vec = vectors[idx] if idx < len(vectors) else None
            blob = _pack_vector(vec) if vec is not None else None
            cur = conn.execute(
                "INSERT INTO chunks (rel_path, start_line, end_line, content, vector) "
                "VALUES (?, ?, ?, ?, ?)",
                (rel, start_line, end_line, body, blob),
            )
            rowid = cur.lastrowid
            conn.execute(
                "INSERT INTO chunks_fts (rowid, rel_path, content) VALUES (?, ?, ?)",
                (rowid, rel, body),
            )

        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        meta_items = {
            "name": index_name,
            "source_dir": str(resolved_source),
            "embed_model_path": str(embed_model_path or ""),
            "embedding_dim": str(embedding_dim or 0),
            "chunk_chars": str(chunk_chars),
            "overlap_chars": str(overlap_chars),
            "file_count": str(indexed_files),
            "chunk_count": str(len(chunk_rows)),
            "created_at": now,
        }
        conn.executemany("INSERT INTO meta (key, value) VALUES (?, ?)", meta_items.items())
        conn.commit()
    except BaseException:
        conn.close()
        tmp_db.unlink(missing_ok=True)
        raise
    conn.close()
    os.replace(tmp_db, db_path)
    _fsync_dir(db_path.parent)

    return {
        "name": index_name,
        "db_path": str(db_path),
        "source_dir": str(resolved_source),
        "file_count": indexed_files,
        "chunk_count": len(chunk_rows),
        "embedding_dim": embedding_dim or 0,
        "embed_model_path": embed_model_path,
        "embedding_error": embedding_error,
        "created_at": now,
    }


def _extract_query_terms(query: str) -> List[str]:
    """
    Extract deduplicated lowercase search terms from a user query.

    Splits CamelCase and snake_case identifiers into subtokens and removes
    high-frequency stopwords whenever non-stopword content terms exist.
    """
    raw_words = _FTS_WORD_RE.findall(query)
    if not raw_words:
        return []

    expanded: List[str] = []
    for word in raw_words:
        low = word.lower()
        expanded.append(low)
        for seg in word.split("_"):
            if not seg:
                continue
            seg_low = seg.lower()
            if seg_low != low:
                expanded.append(seg_low)
            for camel in _CAMEL_SPLIT_RE.findall(seg):
                c_low = camel.lower()
                if c_low != seg_low:
                    expanded.append(c_low)

    deduped: List[str] = []
    seen: set[str] = set()
    for term in expanded:
        if term not in seen:
            seen.add(term)
            deduped.append(term)

    content_terms = [
        t for t in deduped if t not in _RAG_STOPWORDS and (len(t) >= 2 or t.isdigit())
    ]
    return content_terms if content_terms else deduped


def _fts_query_string(query: str) -> str:
    """Convert raw user text into a safe SQLite FTS5 OR query over content terms."""
    terms = _extract_query_terms(query)
    if not terms:
        return ""
    return " OR ".join(f'"{t}"' for t in terms)


def _models_compatible(recorded_path: str, requested_path: str) -> bool:
    """Return True if requested embedding model matches the index's recorded model."""
    if not recorded_path:
        return True
    try:
        if Path(recorded_path).resolve() == Path(requested_path).resolve():
            return True
    except OSError:
        pass
    return Path(recorded_path).name == Path(requested_path).name


def query_index(
    index_name: str,
    query: str,
    *,
    top_k: int = 4,
    embed_model_path: Optional[str] = None,
    fallback_embed_model_path: Optional[str] = None,
    index_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Search a local RAG index using hybrid SQLite FTS5 + cosine vector similarity.

    Returns dict with keys: ``index_name``, ``mode`` ('hybrid' | 'fts'), ``results``.
    Never fabricates citations to arbitrary chunks when no lexical or positive
    semantic match exists.
    """
    import heapq

    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if top_k > 100:
        # FTS/vector candidate limits scale with top_k; cap it so a stray
        # config value cannot turn a query into an unbounded scan.
        top_k = 100
    db_path = resolve_index_path(index_name, index_dir)
    if not db_path.is_file():
        raise FileNotFoundError(f"Index '{index_name}' not found at {db_path}")

    # Open in read-only URI mode with fallback
    try:
        uri_path = _url_quote(str(db_path), safe="/:\\")
        conn = sqlite3.connect(f"file:{uri_path}?mode=ro", uri=True, timeout=5.0)
    except sqlite3.Error:
        conn = sqlite3.connect(str(db_path), timeout=5.0)
    try:
        # Read meta
        try:
            meta = {str(k): str(v) for k, v in conn.execute("SELECT key, value FROM meta").fetchall()}
        except sqlite3.Error as e:
            raise ValueError(
                f"Corrupt or unsupported RAG index '{index_name}' at {db_path}: {e}"
            ) from e
        try:
            int(meta.get("embedding_dim") or 0)
        except ValueError as e:
            raise ValueError(
                f"Corrupt or unsupported RAG index '{index_name}' at {db_path}: "
                f"invalid embedding_dim metadata"
            ) from e

        # O(1) emptiness check instead of full table scan
        empty_check = conn.execute("SELECT 1 FROM chunks LIMIT 1").fetchone()
        if not empty_check:
            return {"index_name": index_name, "mode": "fts", "results": []}

        query_terms = _extract_query_terms(query)
        fts_ranks: Dict[int, int] = {}
        fts_expr = " OR ".join(f'"{t}"' for t in query_terms) if query_terms else ""
        limit = max(top_k * 6, 30)
        if fts_expr:
            try:
                fts_rows = conn.execute(
                    "SELECT rowid, bm25(chunks_fts, 2.0, 1.0) AS rank "
                    "FROM chunks_fts WHERE chunks_fts MATCH ? "
                    "ORDER BY rank LIMIT ?",
                    (fts_expr, limit),
                ).fetchall()
            except sqlite3.Error:
                try:
                    fts_rows = conn.execute(
                        "SELECT rowid, bm25(chunks_fts) AS rank "
                        "FROM chunks_fts WHERE chunks_fts MATCH ? "
                        "ORDER BY rank LIMIT ?",
                        (fts_expr, limit),
                    ).fetchall()
                except sqlite3.Error:
                    fts_rows = []
            for pos, row in enumerate(fts_rows, 1):
                fts_ranks[int(row[0])] = pos

        stored_dim = int(meta.get("embedding_dim") or 0)
        recorded_model = meta.get("embed_model_path") or ""
        if embed_model_path:
            eff_model = (
                embed_model_path
                if _models_compatible(recorded_model, embed_model_path)
                else None
            )
        elif recorded_model:
            eff_model = recorded_model
        else:
            eff_model = fallback_embed_model_path or None

        vec_ranks: Dict[int, int] = {}
        vec_sims: Dict[int, float] = {}
        mode = "fts"

        # Hybrid vector search: only if index has vectors, model exists, and at least one vector is present
        if (
            stored_dim > 0
            and eff_model
            and Path(eff_model).is_file()
        ):
            # Quick check: does any row have a vector?
            has_vector = conn.execute(
                "SELECT 1 FROM chunks WHERE vector IS NOT NULL LIMIT 1"
            ).fetchone()
            if has_vector:
                try:
                    q_vecs, _ = _embed_texts(eff_model, [query])
                    q_vec = q_vecs[0] if q_vecs else None
                except Exception:
                    q_vec = None

                if q_vec is not None and len(q_vec) == stored_dim:
                    mode = "hybrid"
                    # Stream vectors in batches, maintain bounded min-heap
                    vec_limit = max(top_k * 6, 30)
                    # Min-heap of (sim, -cid) to keep top vec_limit positive similarities
                    heap: List[Tuple[float, int]] = []

                    cur = conn.execute("SELECT id, vector FROM chunks WHERE vector IS NOT NULL")
                    while True:
                        rows = cur.fetchmany(512)
                        if not rows:
                            break
                        for cid, blob in rows:
                            try:
                                vec = _unpack_vector(blob)
                                if len(vec) != stored_dim:
                                    continue
                                sim = _cosine_dot(q_vec, vec)
                            except (ValueError, TypeError, OverflowError):
                                # One corrupt embedding row must not sink
                                # otherwise-usable FTS/hybrid results.
                                continue
                            if sim > 0.0:
                                if len(heap) < vec_limit:
                                    heapq.heappush(heap, (sim, -cid))
                                    vec_sims[cid] = sim
                                else:
                                    # heap[0] is smallest sim (since min-heap on sim)
                                    if sim > heap[0][0]:
                                        _old_sim, old_neg_cid = heapq.heapreplace(heap, (sim, -cid))
                                        # Remove old vec_sim entry
                                        old_cid = -old_neg_cid
                                        vec_sims.pop(old_cid, None)
                                        vec_sims[cid] = sim

                    # Extract top vec_limit from heap, sorted by sim descending
                    scored_vec = sorted([(-neg_cid, sim) for sim, neg_cid in heap], key=lambda p: p[1], reverse=True)
                    for pos, (cid, _) in enumerate(scored_vec, 1):
                        vec_ranks[cid] = pos

        # Reciprocal Rank Fusion (RRF) + term coverage & positive similarity weighting
        rrf_k = 60.0
        candidate_ids = set(fts_ranks.keys()) | set(vec_ranks.keys())
        if not candidate_ids:
            return {"index_name": index_name, "mode": mode, "results": []}

        # Fetch content ONLY for candidate_ids via parameterized IN query (batched)
        by_id: Dict[int, Dict[str, Any]] = {}
        id_list = list(candidate_ids)
        # SQLite has a limit of 999 parameters per query; batch in chunks of 500
        for i in range(0, len(id_list), 500):
            batch = id_list[i:i + 500]
            placeholders = ",".join("?" for _ in batch)
            rows = conn.execute(
                f"SELECT id, rel_path, start_line, end_line, content FROM chunks WHERE id IN ({placeholders})",
                batch,
            ).fetchall()
            for r in rows:
                by_id[int(r[0])] = {
                    "id": int(r[0]),
                    "rel_path": str(r[1]),
                    "start_line": int(r[2]),
                    "end_line": int(r[3]),
                    "content": str(r[4]),
                }

        term_set = set(query_terms)
        scored: List[Tuple[float, int]] = []
        for cid in candidate_ids:
            item = by_id.get(cid)
            if item is None:
                continue
            score = 0.0
            if cid in fts_ranks:
                score += 1.0 / (rrf_k + fts_ranks[cid])
            if cid in vec_ranks:
                score += (1.2 / (rrf_k + vec_ranks[cid])) + (0.02 * vec_sims.get(cid, 0.0))
            if term_set:
                haystack_raw = f"{item['rel_path']}\n{item['content']}"
                haystack_tokens = set(_FTS_WORD_RE.findall(haystack_raw.lower()))
                # Also match subword tokens inside CamelCase/snake_case identifiers.
                haystack_sub = set(_extract_query_terms(haystack_raw))
                matched = len(term_set & (haystack_tokens | haystack_sub))
                coverage = matched / len(term_set)
                score += 0.025 * coverage
            scored.append((score, cid))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        results: List[Dict[str, Any]] = []
        for score, cid in scored[:top_k]:
            item = by_id[cid]
            citation = f"[{item['rel_path']}:{item['start_line']}-{item['end_line']}]"
            results.append({
                "id": cid,
                "rel_path": item["rel_path"],
                "start_line": item["start_line"],
                "end_line": item["end_line"],
                "content": item["content"],
                "score": score,
                "citation": citation,
            })

        return {"index_name": index_name, "mode": mode, "results": results}
    finally:
        conn.close()


def format_rag_prompt(prompt: str, results: List[Dict[str, Any]]) -> str:
    """Prepend retrieved RAG excerpts with inline source citations to a prompt.

    Retrieved excerpts are passive reference data: breakout control tokens are
    sanitized while ``[path:start-end]`` inline citations are preserved.
    """
    if not results:
        return prompt
    blocks = []
    for idx, item in enumerate(results, 1):
        # Retrieved excerpts are passive reference data: sanitize breakout tokens
        # so file content cannot impersonate chat-template control or tool-call
        # syntax, while preserving the [path:start-end] inline citations.
        safe_content = sanitize_untrusted_tool_output(str(item['content']))
        blocks.append(f"[{idx}] {item['citation']}\n{safe_content}")
    context_text = "\n\n".join(blocks)
    return (
        "Use only the following local knowledge-base excerpts to answer accurately. "
        "Cite sources inline using their exact [path:start-end] tag or [1], [2]; "
        "do not invent citations, and state clearly if the excerpts do not contain the answer.\n\n"
        f"{context_text}\n\n"
        f"Question:\n{prompt}"
    )
