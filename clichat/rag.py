"""Offline local RAG: llama.cpp embedding + SQLite FTS5 hybrid indexing and retrieval."""

import array
import math
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import llama_cpp
from llama_cpp import Llama
from llama_cpp._utils import suppress_stdout_stderr

_REAL_LLAMA_CLS = Llama

INDEX_DIR = Path.home() / ".local" / "share" / "clichat" / "indexes"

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

_INDEX_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_FTS_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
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
        conn = sqlite3.connect(str(db_path))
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
    """Recursively gather readable UTF-8 text/source files in source_dir."""
    root = source_dir.expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Directory not found: {source_dir}")
    if not root.is_dir():
        raise NotADirectoryError(f"Not a directory: {source_dir}")

    files: List[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if not d.startswith(".") and d not in _SKIP_DIR_NAMES
        )
        for fname in sorted(filenames):
            if fname.startswith("."):
                continue
            fpath = Path(dirpath) / fname
            if fpath.suffix.lower() not in INDEXABLE_EXTENSIONS:
                continue
            try:
                if fpath.stat().st_size > _MAX_FILE_BYTES:
                    continue
            except OSError:
                continue
            files.append(fpath)
    return files


def chunk_text_with_lines(
    text: str,
    *,
    max_chars: int = 1100,
    overlap_chars: int = 180,
) -> List[Tuple[int, int, str]]:
    """Split text into line-bounded chunks returning (start_line, end_line, content)."""
    lines = text.splitlines()
    if not lines:
        return []

    chunks: List[Tuple[int, int, str]] = []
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

        chunk_body = "\n".join(lines[start_idx:end_idx]).strip()
        if chunk_body:
            chunks.append((start_idx + 1, end_idx, chunk_body))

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
    """Unpack float32 bytes into an array.array('f')."""
    arr = array.array("f")
    arr.frombytes(blob)
    return arr


def _cosine_dot(vec_a: List[float], vec_b: array.array) -> float:
    """Compute dot product between two normalized vectors."""
    if len(vec_a) != len(vec_b):
        return 0.0
    return sum(a * b for a, b in zip(vec_a, vec_b))


def _open_embed_llama(model_path: str, *, batch_size: int = 512) -> Any:
    """Open a CPU-only Llama instance in embedding=True mode."""
    kwargs: Dict[str, Any] = {
        "model_path": str(model_path),
        "embedding": True,
        "n_ctx": max(512, batch_size),
        "n_batch": batch_size,
        "n_ubatch": batch_size,
        "n_gpu_layers": 0,
        "pooling_type": llama_cpp.LLAMA_POOLING_TYPE_MEAN,
        "verbose": False,
        "use_mmap": True,
    }
    if Llama is _REAL_LLAMA_CLS:
        with suppress_stdout_stderr(disable=False):
            return Llama(**kwargs)
    return Llama(**kwargs)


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
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            raw_out = llm.embed(batch, normalize=True, truncate=True)
            # Handle both batch list-of-vectors and single-item edge returns
            if len(batch) == 1 and isinstance(raw_out, list) and raw_out and isinstance(raw_out[0], (int, float)):
                batch_items = [raw_out]
            elif isinstance(raw_out, list):
                batch_items = raw_out
            else:
                batch_items = [None] * len(batch)

            for item in batch_items:
                vec = _coerce_single_embedding(item)
                if vec is not None and dim is None:
                    dim = len(vec)
                vectors.append(vec)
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
        try:
            raw_bytes = fpath.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw_bytes:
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

    tmp_db = db_path.with_suffix(".sqlite3.tmp")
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
    except Exception:
        conn.close()
        tmp_db.unlink(missing_ok=True)
        raise
    conn.close()
    os.replace(tmp_db, db_path)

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


def _fts_query_string(query: str) -> str:
    """Convert raw user text into a safe SQLite FTS5 OR query."""
    words = _FTS_WORD_RE.findall(query)
    if not words:
        return ""
    seen: set[str] = set()
    terms: List[str] = []
    for w in words:
        low = w.lower()
        if low not in seen:
            seen.add(low)
            terms.append(f'"{low}"')
    return " OR ".join(terms)


def query_index(
    index_name: str,
    query: str,
    *,
    top_k: int = 4,
    embed_model_path: Optional[str] = None,
    index_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Search a local RAG index using hybrid SQLite FTS5 + cosine vector similarity.

    Returns dict with keys: ``index_name``, ``mode`` ('hybrid' | 'fts'), ``results``.
    """
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    db_path = resolve_index_path(index_name, index_dir)
    if not db_path.is_file():
        raise FileNotFoundError(f"Index '{index_name}' not found at {db_path}")

    conn = sqlite3.connect(str(db_path))
    try:
        meta = {str(k): str(v) for k, v in conn.execute("SELECT key, value FROM meta").fetchall()}
        all_rows = conn.execute(
            "SELECT id, rel_path, start_line, end_line, content, vector FROM chunks"
        ).fetchall()
        if not all_rows:
            return {"index_name": index_name, "mode": "fts", "results": []}

        by_id: Dict[int, Dict[str, Any]] = {
            int(r[0]): {
                "id": int(r[0]),
                "rel_path": str(r[1]),
                "start_line": int(r[2]),
                "end_line": int(r[3]),
                "content": str(r[4]),
                "vector": r[5],
            }
            for r in all_rows
        }

        fts_ranks: Dict[int, int] = {}
        fts_expr = _fts_query_string(query)
        if fts_expr:
            try:
                fts_rows = conn.execute(
                    "SELECT rowid, bm25(chunks_fts) AS rank "
                    "FROM chunks_fts WHERE chunks_fts MATCH ? "
                    "ORDER BY rank LIMIT ?",
                    (fts_expr, max(top_k * 4, 20)),
                ).fetchall()
                for pos, row in enumerate(fts_rows, 1):
                    fts_ranks[int(row[0])] = pos
            except sqlite3.Error:
                pass

        stored_dim = int(meta.get("embedding_dim") or 0)
        eff_model = embed_model_path or meta.get("embed_model_path") or None
        vec_ranks: Dict[int, int] = {}
        mode = "fts"

        if (
            stored_dim > 0
            and eff_model
            and Path(eff_model).is_file()
            and any(item["vector"] is not None for item in by_id.values())
        ):
            try:
                q_vecs, _ = _embed_texts(eff_model, [query])
                q_vec = q_vecs[0] if q_vecs else None
            except Exception:
                q_vec = None

            if q_vec is not None and len(q_vec) == stored_dim:
                mode = "hybrid"
                scored_vec: List[Tuple[float, int]] = []
                for cid, item in by_id.items():
                    blob = item["vector"]
                    if blob is None:
                        continue
                    sim = _cosine_dot(q_vec, _unpack_vector(blob))
                    scored_vec.append((sim, cid))
                scored_vec.sort(key=lambda pair: pair[0], reverse=True)
                for pos, (_, cid) in enumerate(scored_vec[: max(top_k * 4, 20)], 1):
                    vec_ranks[cid] = pos

        # Reciprocal Rank Fusion (RRF) across FTS5 and dense vector ranks
        rrf_k = 60.0
        candidate_ids = set(fts_ranks.keys()) | set(vec_ranks.keys())
        if not candidate_ids:
            # Fallback to first top_k chunks when query has no punctuation/keywords and no vectors
            candidate_ids = set(list(by_id.keys())[:top_k])

        scored: List[Tuple[float, int]] = []
        for cid in candidate_ids:
            score = 0.0
            if cid in fts_ranks:
                score += 1.0 / (rrf_k + fts_ranks[cid])
            if cid in vec_ranks:
                score += 1.2 / (rrf_k + vec_ranks[cid])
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
    """Prepend retrieved RAG excerpts with inline source citations to a prompt."""
    if not results:
        return prompt
    blocks = []
    for idx, item in enumerate(results, 1):
        blocks.append(
            f"[{idx}] {item['citation']}\n{item['content']}"
        )
    context_text = "\n\n".join(blocks)
    return (
        "Use the following local knowledge-base excerpts to answer accurately, and cite "
        "relevant sources inline using [path:start-end] or [1], [2].\n\n"
        f"{context_text}\n\n"
        f"Question:\n{prompt}"
    )
