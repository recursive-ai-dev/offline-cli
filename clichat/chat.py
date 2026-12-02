"""Chat session using llama-cpp-python for CPU-only GGUF inference."""

import json
import math
import multiprocessing
import os
import re
import secrets
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Generator, Iterable, List, Optional, Tuple, Union

import llama_cpp
from llama_cpp import Llama
from llama_cpp.llama_chat_format import Jinja2ChatFormatter

from .rag import format_rag_prompt, query_index
from .tools import (
    TOOL_SCHEMAS,
    build_tool_fallback_instructions,
    collect_response_with_tool_calls,
    execute_local_tool,
    model_supports_native_tools,
)

_REAL_LLAMA_CLS = Llama
_UNSET = object()

CTX_POLICIES = ("error", "trim", "compact")

KV_TYPES: Dict[str, int] = {
    "f16": llama_cpp.GGML_TYPE_F16,
    "q8_0": llama_cpp.GGML_TYPE_Q8_0,
    "q4_0": llama_cpp.GGML_TYPE_Q4_0,
}

NUMA_MODES: Dict[str, int] = {
    "disabled": llama_cpp.GGML_NUMA_STRATEGY_DISABLED,
    "distribute": llama_cpp.GGML_NUMA_STRATEGY_DISTRIBUTE,
    "isolate": llama_cpp.GGML_NUMA_STRATEGY_ISOLATE,
    "numactl": llama_cpp.GGML_NUMA_STRATEGY_NUMACTL,
    "mirror": llama_cpp.GGML_NUMA_STRATEGY_MIRROR,
}


class ContextOverflowError(ValueError):
    """Raised when prompt tokens exceed the active context window policy."""


_BRANCH_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 seconds precision."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _validate_branch_name(name: str) -> str:
    """Validate and normalize a conversation branch name."""
    cleaned = name.strip()
    if not cleaned or not _BRANCH_NAME_RE.match(cleaned):
        raise ValueError(
            "Branch name must start with a letter/digit and use only A-Z, a-z, 0-9, '.', '_', '-'"
        )
    return cleaned


def _normalize_tags(tags: Iterable[str]) -> List[str]:
    """Normalize and deduplicate tag names preserving order."""
    seen: set[str] = set()
    result: List[str] = []
    for raw in tags:
        cleaned = str(raw).strip().lower().lstrip("#")
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result


def inspect_session_file(path: Path) -> Optional[Dict[str, Any]]:
    """Read session JSON metadata and short preview without loading a model."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("messages"), list):
        return None

    messages = [
        m
        for m in data["messages"]
        if isinstance(m, dict) and "role" in m and "content" in m
    ]
    non_system = [m for m in messages if m.get("role") != "system"]
    preview_src = ""
    if non_system:
        first_msg = str(non_system[0].get("content", "")).strip()
        preview_src = " ".join(first_msg.split())
    if len(preview_src) > 64:
        preview_src = preview_src[:61] + "..."

    model_path_raw = data.get("model_path")
    model_name = (
        str(data.get("model_name")).strip()
        if isinstance(data.get("model_name"), str) and data.get("model_name").strip()
        else (Path(model_path_raw).name if isinstance(model_path_raw, str) and model_path_raw else "unknown")
    )
    tags = (
        _normalize_tags(t for t in data["tags"] if isinstance(t, str))
        if isinstance(data.get("tags"), list)
        else []
    )
    raw_branches = data.get("branches")
    branch_names = (
        list(raw_branches.keys())
        if isinstance(raw_branches, dict) and raw_branches
        else [str(data.get("current_branch") or "main")]
    )
    updated_at = str(data.get("updated_at") or "")
    created_at = str(data.get("created_at") or "")
    if not updated_at and path.exists():
        updated_at = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat(
            timespec="seconds"
        )

    all_text_parts = [path.stem, model_name, *tags, *branch_names]
    for m in messages:
        all_text_parts.append(str(m.get("content", "")))
    if isinstance(raw_branches, dict):
        for b_data in raw_branches.values():
            if isinstance(b_data, dict) and isinstance(b_data.get("messages"), list):
                for m in b_data["messages"]:
                    if isinstance(m, dict):
                        all_text_parts.append(str(m.get("content", "")))

    return {
        "stem": path.stem,
        "path": path,
        "model_name": model_name,
        "created_at": created_at,
        "updated_at": updated_at,
        "tags": tags,
        "current_branch": str(data.get("current_branch") or "main"),
        "branch_names": branch_names,
        "message_count": len(messages),
        "preview": preview_src or "(empty)",
        "searchable": "\n".join(all_text_parts).lower(),
    }


def filter_sessions(sessions: List[Dict[str, Any]], query: str) -> List[Dict[str, Any]]:
    """Filter inspected session records by query (supports ``tag:<t>`` and ``model:<m>``)."""
    cleaned = query.strip().lower()
    if not cleaned:
        return sessions

    terms = cleaned.split()
    matched: List[Dict[str, Any]] = []
    for sess in sessions:
        ok = True
        for term in terms:
            if term.startswith("tag:"):
                wanted_tag = term[4:].lstrip("#")
                if wanted_tag and wanted_tag not in sess["tags"]:
                    ok = False
                    break
            elif term.startswith("model:"):
                wanted_model = term[6:]
                if wanted_model and wanted_model not in sess["model_name"].lower():
                    ok = False
                    break
            elif term not in sess["searchable"]:
                ok = False
                break
        if ok:
            matched.append(sess)
    return matched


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
    if cleaned in ("false", "0", "off", "none", ""):
        return "disabled"
    if cleaned in ("true", "1", "on"):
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


class ChatSession:
    """Manages a chat session with a GGUF model using llama.cpp (CPU only)."""

    def __init__(
        self,
        model_path: str,
        ctx_size: int = 4096,
        threads: int = 0,
        temperature: float = 0.7,
        top_p: float = 0.95,
        top_k: int = 40,
        min_p: float = 0.05,
        repeat_penalty: float = 1.1,
        max_tokens: Optional[int] = None,
        seed: int = -1,
        system_prompt: Optional[str] = None,
        char_prompt: Optional[str] = None,
        chat_format: Optional[str] = None,
        threads_batch: int = 0,
        batch_size: int = 512,
        ubatch_size: int = 512,
        mlock: bool = False,
        flash_attn: Optional[bool] = None,
        numa: Union[str, bool] = "disabled",
        kv_type: str = "f16",
        ctx_policy: str = "trim",
        markdown: bool = False,
    ) -> None:
        """
        Initialize chat session.

        Args:
            model_path: Path to GGUF model file
            ctx_size: Context window size (n_ctx)
            threads: Number of CPU threads (0 = auto)
            temperature: Sampling temperature
            top_p: Top-p sampling
            top_k: Top-k sampling
            min_p: Min-p sampling
            repeat_penalty: Repeat penalty
            max_tokens: Maximum tokens to generate (None = unlimited)
            seed: Random seed (-1 = random)
            system_prompt: Optional system prompt
            char_prompt: Optional character prompt prepended to the latest user message
            chat_format: Optional llama.cpp chat format override (None = auto from GGUF)
            threads_batch: CPU threads for batch/prompt processing (0 = auto)
            batch_size: Logical prompt-processing batch size (n_batch)
            ubatch_size: Physical batch size (n_ubatch)
            mlock: Lock model weights in RAM
            flash_attn: Enable flash attention (None = auto-enable for quantized KV cache)
            numa: NUMA memory policy ('disabled', 'distribute', 'isolate', 'numactl', 'mirror')
            kv_type: KV cache quantization type ('f16', 'q8_0', 'q4_0')
            ctx_policy: Pre-flight overflow policy ('error', 'trim', 'compact')
            markdown: Render assistant replies as live Rich Markdown in interactive chat
        """
        if ctx_size <= 0:
            raise ValueError("Context size must be a positive integer")
        if threads < 0:
            raise ValueError("Threads must be 0 (auto) or positive")
        if threads_batch < 0:
            raise ValueError("Batch threads must be 0 (auto) or positive")
        if batch_size <= 0:
            raise ValueError("Batch size must be a positive integer")
        if ubatch_size <= 0:
            raise ValueError("Micro-batch size must be a positive integer")
        if flash_attn is not None and not isinstance(flash_attn, bool):
            raise ValueError("flash_attn must be a boolean or None")

        self.model_path = str(model_path)
        self.ctx_size = ctx_size
        self.threads = threads
        self.threads_batch = int(threads_batch)
        self.batch_size = int(batch_size)
        self.ubatch_size = int(ubatch_size)
        self.mlock = bool(mlock)
        self.kv_type = _normalize_kv_type(kv_type)
        self._flash_attn_override: Optional[bool] = flash_attn
        self.flash_attn = _resolve_flash_attn(self.kv_type, self._flash_attn_override)
        self.numa = _normalize_numa(numa)
        self.ctx_policy = _normalize_ctx_policy(ctx_policy)
        self.markdown = bool(markdown)

        self.temperature = 0.7
        self.top_p = 0.95
        self.top_k = 40
        self.min_p = 0.05
        self.repeat_penalty = 1.1
        self.max_tokens: Optional[int] = None
        self.seed = -1
        self.set_temperature(temperature)
        self.set_top_p(top_p)
        self.set_top_k(top_k)
        self.set_min_p(min_p)
        self.set_repeat_penalty(repeat_penalty)
        self.set_max_tokens(max_tokens)
        self.seed = seed if seed >= 0 else -1
        cleaned_fmt = chat_format.strip() if isinstance(chat_format, str) else ""
        self.chat_format: Optional[str] = cleaned_fmt or None

        self.system_prompt: Optional[str] = None
        self.char_prompt: Optional[str] = None
        self.show_speed: bool = False
        self.last_stats: Optional[dict] = None
        self.last_context_notice: Optional[str] = None
        self.active_preset: Optional[str] = None
        self.total_completion_tokens: int = 0
        self.total_gen_time_s: float = 0.0
        self.total_turns: int = 0

        self.llm: Optional[Llama] = None
        self._apply_model(ctx_size)

        # Chat history in OpenAI chat format
        self.messages: List[dict] = []
        now = _utc_now_iso()
        self.created_at: str = now
        self.updated_at: str = now
        self.tags: List[str] = []
        self.pending_attachments: List[Dict[str, Any]] = []
        self.rag_index: Optional[str] = None
        self.rag_enabled: bool = False
        self.rag_top_k: int = 4
        self.rag_embed_model: Optional[str] = None
        self.last_rag_sources: List[Dict[str, Any]] = []
        self._turn_rag_prompt: Optional[str] = None
        self.tools_enabled: bool = False
        self.tools_root: Path = Path.cwd()
        self.current_branch: str = "main"
        self.branches: Dict[str, Dict[str, Any]] = {}
        self.set_system_prompt(system_prompt)
        self.set_char_prompt(char_prompt)
        self.branches["main"] = self._make_branch_record(
            messages=self.messages,
            system_prompt=self.system_prompt,
            char_prompt=self.char_prompt,
            parent=None,
            created_at=now,
            updated_at=now,
        )

    def __enter__(self) -> "ChatSession":
        """Enter context manager."""
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        """Release model resources on context exit."""
        self.close()

    def close(self) -> None:
        """Explicitly free the loaded model and context from memory."""
        self._close_llm()

    def _effective_seed(self) -> int:
        """Return explicit seed or generate a fresh random 32-bit seed when set to -1."""
        if self.seed != -1:
            return self.seed
        return secrets.randbelow(2**32)

    def _apply_model(self, requested_ctx: int) -> None:
        """Load the model and sync ctx_size with the actual allocated llama.cpp context."""
        llm = self._load_model(requested_ctx)
        actual_ctx = llm.n_ctx() if hasattr(llm, "n_ctx") else None
        self.llm = llm
        # Use actual n_ctx when llama.cpp rounds/clamps it (skip non-int mocks in tests).
        self.ctx_size = (
            actual_ctx
            if _is_strict_int(actual_ctx) and actual_ctx > 0
            else requested_ctx
        )

    def _load_model(self, ctx_size: int) -> Llama:
        """Load the GGUF model with CPU-only settings for the given context size."""
        # Initialize llama.cpp - CPU only, memory-mapped local file access
        kwargs: dict[str, Any] = {
            "model_path": self.model_path,
            "n_ctx": ctx_size,
            "n_threads": self.threads if self.threads > 0 else None,
            "n_threads_batch": self.threads_batch if self.threads_batch > 0 else None,
            "n_batch": self.batch_size,
            "n_ubatch": self.ubatch_size,
            "n_gpu_layers": 0,  # CPU only - critical for "no GPU" requirement
            "seed": self.seed if self.seed > 0 else llama_cpp.LLAMA_DEFAULT_SEED,
            "verbose": False,
            "use_mmap": True,
            "use_mlock": self.mlock,
            "flash_attn": self.flash_attn,
        }
        if self.numa != "disabled":
            kwargs["numa"] = NUMA_MODES[self.numa]
        if self.kv_type != "f16":
            kv_enum = KV_TYPES[self.kv_type]
            kwargs["type_k"] = kv_enum
            kwargs["type_v"] = kv_enum
        if self.chat_format is not None:
            kwargs["chat_format"] = self.chat_format
        return Llama(**kwargs)

    def _close_llm(self) -> None:
        """Explicitly free the loaded model and context from memory."""
        llm = getattr(self, "llm", None)
        if llm is not None:
            if hasattr(llm, "close"):
                llm.close()
            self.llm = None

    def _reload(
        self,
        model_path: str,
        ctx_size: int,
        chat_format: Any = _UNSET,
        kv_type: Any = _UNSET,
        flash_attn_override: Any = _UNSET,
        batch_size: Any = _UNSET,
        ubatch_size: Any = _UNSET,
        mlock: Any = _UNSET,
        numa: Any = _UNSET,
    ) -> None:
        """Reload model/runtime parameters, recovering previous state on failure."""
        old_state = {
            "model_path": self.model_path,
            "ctx_size": self.ctx_size,
            "chat_format": self.chat_format,
            "threads": self.threads,
            "threads_batch": self.threads_batch,
            "kv_type": self.kv_type,
            "flash_attn_override": self._flash_attn_override,
            "flash_attn": self.flash_attn,
            "batch_size": self.batch_size,
            "ubatch_size": self.ubatch_size,
            "mlock": self.mlock,
            "numa": self.numa,
        }
        new_kv_type = self.kv_type if kv_type is _UNSET else _normalize_kv_type(kv_type)
        new_fa_override = (
            self._flash_attn_override if flash_attn_override is _UNSET else flash_attn_override
        )
        new_flash_attn = _resolve_flash_attn(new_kv_type, new_fa_override)
        new_batch = self.batch_size if batch_size is _UNSET else int(batch_size)
        new_ubatch = self.ubatch_size if ubatch_size is _UNSET else int(ubatch_size)
        new_mlock = self.mlock if mlock is _UNSET else bool(mlock)
        new_numa = self.numa if numa is _UNSET else _normalize_numa(numa)

        self._close_llm()
        self.model_path = str(model_path)
        if chat_format is not _UNSET:
            self.chat_format = chat_format
        self.kv_type = new_kv_type
        self._flash_attn_override = new_fa_override
        self.flash_attn = new_flash_attn
        self.batch_size = new_batch
        self.ubatch_size = new_ubatch
        self.mlock = new_mlock
        self.numa = new_numa

        try:
            self._apply_model(ctx_size)
        except Exception:
            self.model_path = old_state["model_path"]
            self.chat_format = old_state["chat_format"]
            self.threads = old_state["threads"]
            self.threads_batch = old_state["threads_batch"]
            self.kv_type = old_state["kv_type"]
            self._flash_attn_override = old_state["flash_attn_override"]
            self.flash_attn = old_state["flash_attn"]
            self.batch_size = old_state["batch_size"]
            self.ubatch_size = old_state["ubatch_size"]
            self.mlock = old_state["mlock"]
            self.numa = old_state["numa"]
            try:
                self._apply_model(old_state["ctx_size"])
            except Exception:
                self.llm = None
            raise

    def set_context_size(self, ctx_size: int) -> None:
        """
        Update context window size and reload the model, preserving chat history.

        Args:
            ctx_size: New context window size (must be positive)
        """
        if ctx_size <= 0:
            raise ValueError("Context size must be a positive integer")
        self._reload(self.model_path, ctx_size)

    def set_model(self, model_path: str) -> None:
        """Hot-swap the loaded GGUF model while preserving conversation history."""
        self._reload(str(model_path), self.ctx_size)

    def set_chat_format(self, chat_format: Optional[str]) -> Optional[str]:
        """Set or clear the chat_format override and reload the model."""
        cleaned = chat_format.strip() if isinstance(chat_format, str) else ""
        target = cleaned or None
        if target != self.chat_format:
            self._reload(self.model_path, self.ctx_size, chat_format=target)
        return self.chat_format

    def set_kv_type(self, kv_type: str) -> str:
        """Set KV cache quantization type ('f16', 'q8_0', 'q4_0') and reload the model."""
        target = _normalize_kv_type(kv_type)
        # Validate flash attention compatibility before closing active model.
        _resolve_flash_attn(target, self._flash_attn_override)
        if target != self.kv_type:
            self._reload(self.model_path, self.ctx_size, kv_type=target)
        return self.kv_type

    def set_ctx_policy(self, policy: str) -> str:
        """Set context overflow policy ('error', 'trim', 'compact')."""
        self.ctx_policy = _normalize_ctx_policy(policy)
        return self.ctx_policy

    def apply_preset(self, preset_values: Dict[str, Any], name: Optional[str] = None) -> Dict[str, Any]:
        """Apply a dictionary of sampling settings from a named preset."""
        applied: Dict[str, Any] = {}
        if "temperature" in preset_values:
            applied["temperature"] = self.set_temperature(float(preset_values["temperature"]))
        if "top_p" in preset_values:
            applied["top_p"] = self.set_top_p(float(preset_values["top_p"]))
        if "top_k" in preset_values:
            applied["top_k"] = self.set_top_k(int(preset_values["top_k"]))
        if "min_p" in preset_values:
            applied["min_p"] = self.set_min_p(float(preset_values["min_p"]))
        if "repeat_penalty" in preset_values:
            applied["repeat_penalty"] = self.set_repeat_penalty(
                float(preset_values["repeat_penalty"])
            )
        if "max_tokens" in preset_values:
            applied["max_tokens"] = self.set_max_tokens(preset_values["max_tokens"])
        if "seed" in preset_values:
            applied["seed"] = self.set_seed(int(preset_values["seed"]))
        if name is not None:
            self.active_preset = name.strip().lower() or None
        return applied

    @staticmethod
    def _make_branch_record(
        *,
        messages: List[dict],
        system_prompt: Optional[str],
        char_prompt: Optional[str],
        parent: Optional[str],
        created_at: str,
        updated_at: str,
    ) -> Dict[str, Any]:
        """Create a normalized branch snapshot dict."""
        return {
            "messages": [dict(m) for m in messages],
            "system_prompt": system_prompt,
            "char_prompt": char_prompt,
            "parent": parent,
            "created_at": created_at,
            "updated_at": updated_at,
        }

    def _sync_active_branch(self, *, touch: bool = False) -> None:
        """Persist current messages/prompts into the active branch entry."""
        if not hasattr(self, "branches"):
            return
        now = _utc_now_iso()
        if touch:
            self.updated_at = now
        existing = self.branches.get(self.current_branch, {})
        self.branches[self.current_branch] = self._make_branch_record(
            messages=self.messages,
            system_prompt=self.system_prompt,
            char_prompt=self.char_prompt,
            parent=existing.get("parent"),
            created_at=str(existing.get("created_at") or self.created_at),
            updated_at=now if touch else str(existing.get("updated_at") or self.updated_at),
        )

    def set_tags(self, tags: Iterable[str]) -> List[str]:
        """Replace session tags with normalized, deduplicated tags."""
        self.tags = _normalize_tags(tags)
        self.updated_at = _utc_now_iso()
        return list(self.tags)

    def add_tags(self, tags: Iterable[str]) -> List[str]:
        """Add normalized tags to the session."""
        self.tags = _normalize_tags([*self.tags, *tags])
        self.updated_at = _utc_now_iso()
        return list(self.tags)

    def remove_tags(self, tags: Iterable[str]) -> List[str]:
        """Remove specified tags from the session."""
        to_remove = set(_normalize_tags(tags))
        self.tags = [t for t in self.tags if t not in to_remove]
        self.updated_at = _utc_now_iso()
        return list(self.tags)

    def fork_branch(self, name: str) -> str:
        """Fork the current conversation thread into a new branch and switch to it."""
        target = _validate_branch_name(name)
        self._sync_active_branch()
        if target in self.branches:
            raise ValueError(f"Branch '{target}' already exists")
        now = _utc_now_iso()
        parent = self.current_branch
        self.branches[target] = self._make_branch_record(
            messages=self.messages,
            system_prompt=self.system_prompt,
            char_prompt=self.char_prompt,
            parent=parent,
            created_at=now,
            updated_at=now,
        )
        self.current_branch = target
        self.updated_at = now
        return target

    def switch_branch(self, name: str) -> Dict[str, Any]:
        """Switch active conversation thread to another saved branch."""
        target = _validate_branch_name(name)
        self._sync_active_branch()
        if target not in self.branches:
            available = ", ".join(self.branches.keys())
            raise ValueError(f"Branch '{target}' not found. Available: {available}")

        if target != self.current_branch:
            branch_data = self.branches[target]
            self.current_branch = target
            self.messages = [dict(m) for m in branch_data.get("messages", [])]
            self.system_prompt = branch_data.get("system_prompt")
            self.char_prompt = branch_data.get("char_prompt")
            self.last_context_notice = None
            self.last_stats = None
            self.pending_attachments.clear()

        return {
            "branch": self.current_branch,
            "messages": len(self.messages),
            "system_prompt": self.system_prompt,
            "char_prompt": self.char_prompt,
        }

    def list_branches(self) -> List[Dict[str, Any]]:
        """List all branches in this session with metadata and preview."""
        self._sync_active_branch()
        items: List[Dict[str, Any]] = []
        for name, data in self.branches.items():
            msgs = data.get("messages", [])
            non_sys = [m for m in msgs if m.get("role") != "system"]
            preview = ""
            if non_sys:
                preview = " ".join(str(non_sys[-1].get("content", "")).split())
                if len(preview) > 60:
                    preview = preview[:57] + "..."
            items.append({
                "name": name,
                "active": name == self.current_branch,
                "message_count": len(msgs),
                "parent": data.get("parent"),
                "created_at": data.get("created_at", ""),
                "updated_at": data.get("updated_at", ""),
                "preview": preview or "(empty)",
            })
        return items

    def set_system_prompt(self, prompt: Optional[str]) -> None:
        """Set or clear the top-level system prompt in conversation history."""
        cleaned = prompt.strip() if prompt is not None else ""
        self.system_prompt = cleaned if cleaned else None
        if not hasattr(self, "messages"):
            return

        if self.system_prompt:
            if self.messages and self.messages[0].get("role") == "system":
                self.messages[0]["content"] = self.system_prompt
            else:
                self.messages.insert(0, {"role": "system", "content": self.system_prompt})
        elif self.messages and self.messages[0].get("role") == "system":
            self.messages.pop(0)
        self._sync_active_branch(touch=bool(self.branches))

    def set_char_prompt(self, prompt: Optional[str]) -> None:
        """Set or clear the prompt prepended to the latest user message."""
        cleaned = prompt.strip() if prompt is not None else ""
        self.char_prompt = cleaned if cleaned else None
        self._sync_active_branch(touch=bool(getattr(self, "branches", None)))

    def _build_messages(self, source_messages: Optional[List[dict]] = None) -> List[dict]:
        """Return messages for completion with char_prompt and active RAG excerpts on latest user turn."""
        base = self.messages if source_messages is None else source_messages
        turn_rag = getattr(self, "_turn_rag_prompt", None) if source_messages is None else None
        if not self.char_prompt and not turn_rag:
            return base

        built = list(base)
        for idx in range(len(built) - 1, -1, -1):
            if built[idx].get("role") == "user":
                user_msg = built[idx]
                content = turn_rag if turn_rag else user_msg["content"]
                if self.char_prompt:
                    content = f"{self.char_prompt}\n\n{content}"
                built[idx] = {**user_msg, "content": content}
                break
        return built

    def _count_text_tokens(
        self, text: str, *, add_bos: bool = False, special: bool = False
    ) -> Optional[int]:
        """Tokenize text via the loaded model when real tokenize() is available."""
        if self.llm is None or not hasattr(self.llm, "tokenize"):
            return None
        try:
            tokens = self.llm.tokenize(text.encode("utf-8"), add_bos=add_bos, special=special)
        except Exception:
            return None
        if isinstance(tokens, list):
            return len(tokens)
        return None

    def _record_stats(
        self,
        assistant_content: str,
        chunk_count: int,
        t_start: float,
        t_first: Optional[float],
        t_end: float,
    ) -> None:
        """Record timing and throughput stats for the completed response."""
        token_count = self._count_text_tokens(assistant_content, add_bos=False)
        completion_tokens = token_count if token_count is not None else chunk_count
        total_time_s = max(t_end - t_start, 1e-9)
        ttft_s = (t_first - t_start) if t_first is not None else total_time_s
        decode_s = max(t_end - t_first, 0.0) if t_first is not None else 0.0
        if completion_tokens > 1 and decode_s > 0:
            tokens_per_sec = (completion_tokens - 1) / decode_s
        else:
            tokens_per_sec = completion_tokens / total_time_s

        self.last_stats = {
            "completion_tokens": completion_tokens,
            "ttft_s": ttft_s,
            "total_time_s": total_time_s,
            "decode_s": decode_s,
            "tokens_per_sec": tokens_per_sec,
        }
        self.total_completion_tokens += completion_tokens
        self.total_gen_time_s += total_time_s
        self.total_turns += 1

    def _create_chat_stream(
        self,
        messages: List[dict],
        *,
        max_tokens: Optional[int],
        temperature: Optional[float] = None,
        stop: Optional[List[str]] = None,
        response_format: Optional[dict] = None,
        grammar: Any = None,
    ) -> Any:
        """Start a streaming chat completion using current sampling settings."""
        assert self.llm is not None
        kwargs: Dict[str, Any] = {
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p,
            "repeat_penalty": self.repeat_penalty,
            "max_tokens": max_tokens,
            "seed": self._effective_seed(),
            "stream": True,
        }
        if stop:
            kwargs["stop"] = list(stop)
        if response_format is not None:
            kwargs["response_format"] = response_format
        if grammar is not None:
            kwargs["grammar"] = grammar
        return self.llm.create_chat_completion(**kwargs)

    def _stream_completion(
        self,
        messages: List[dict],
        *,
        max_tokens: Optional[int],
        on_commit: Optional[Callable[[str], None]] = None,
        on_empty: Optional[Callable[[], None]] = None,
        record_stats: bool = True,
        temperature: Optional[float] = None,
        stop: Optional[List[str]] = None,
        response_format: Optional[dict] = None,
        grammar: Any = None,
    ) -> Generator[str, None, None]:
        """Stream completion tokens, record stats, and invoke commit/empty hooks."""
        assistant_content = ""
        chunk_count = 0
        t_start = time.perf_counter()
        t_first: Optional[float] = None
        stream: Any = None

        def _finalize() -> None:
            if assistant_content:
                t_end = time.perf_counter()
                if on_commit is not None:
                    on_commit(assistant_content)
                if record_stats:
                    self._record_stats(assistant_content, chunk_count, t_start, t_first, t_end)
            elif on_empty is not None:
                on_empty()

        try:
            stream = self._create_chat_stream(
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                stop=stop,
                response_format=response_format,
                grammar=grammar,
            )
            if isinstance(stream, dict):
                choices = stream.get("choices") or []
                content = ""
                if choices:
                    msg = choices[0].get("message") or {}
                    content = msg.get("content") or choices[0].get("text") or ""
                if content:
                    t_first = time.perf_counter()
                    chunk_count = 1
                    assistant_content = content
                    yield content
            else:
                for chunk in stream:
                    choices = chunk.get("choices") if isinstance(chunk, dict) else None
                    if choices:
                        delta = choices[0].get("delta", {})
                        content = delta.get("content") or ""
                        if content:
                            if t_first is None:
                                t_first = time.perf_counter()
                            chunk_count += 1
                            assistant_content += content
                            yield content
        except BaseException:
            _finalize()
            raise
        else:
            _finalize()
        finally:
            if stream is not None and hasattr(stream, "close"):
                try:
                    stream.close()
                except Exception:
                    pass

    def _output_headroom(self) -> int:
        """Return token headroom reserved for assistant generation."""
        if self.max_tokens is not None and self.max_tokens > 0:
            if self.max_tokens < self.ctx_size:
                return self.max_tokens
            return max(1, self.ctx_size // 4)
        return min(512, max(1, self.ctx_size // 4))

    def _prompt_budget(self) -> int:
        """Return target prompt token budget leaving room for assistant output."""
        return max(1, self.ctx_size - self._output_headroom())

    def _summarize_messages_local(
        self,
        messages_to_summarize: List[dict],
        *,
        instructions: Optional[str] = None,
    ) -> str:
        """Summarize earlier turns locally using the active loaded model."""
        if self.llm is None:
            raise RuntimeError("Model is not loaded. Use /context <size> to reload.")

        summary_max_tokens = min(384, max(64, self.ctx_size // 4))
        chunk_budget = max(64, self.ctx_size - summary_max_tokens - 96)
        sys_msg = {
            "role": "system",
            "content": (
                "Summarize the conversation concisely into factual bullet points. "
                "Preserve user goals, constraints, decisions, names, and code/file details."
            ),
        }

        def _format_block(items: List[dict]) -> str:
            return "\n\n".join(
                f"{m.get('role', 'user').capitalize()}: {m.get('content', '')}" for m in items
            )

        def _run_summary_call(transcript_text: str) -> str:
            extra = f"\nFocus instructions: {instructions.strip()}" if instructions and instructions.strip() else ""
            prompt_msgs = [
                sys_msg,
                {
                    "role": "user",
                    "content": (
                        f"Summarize the following conversation turns concisely:{extra}\n\n"
                        f"{transcript_text}"
                    ),
                },
            ]
            chunks = list(
                self._stream_completion(
                    prompt_msgs,
                    max_tokens=summary_max_tokens,
                    record_stats=False,
                    temperature=0.2,
                )
            )
            return "".join(chunks).strip()

        # Chunk messages from oldest to newest so summarization itself fits inside ctx_size.
        chunks: List[List[dict]] = []
        current_chunk: List[dict] = []
        for msg in messages_to_summarize:
            candidate = current_chunk + [msg]
            candidate_msgs = [sys_msg, {"role": "user", "content": _format_block(candidate)}]
            est_tokens = self._count_messages_tokens(candidate_msgs)["used"]
            if current_chunk and est_tokens > chunk_budget:
                chunks.append(current_chunk)
                current_chunk = [msg]
            else:
                current_chunk = candidate
        if current_chunk:
            chunks.append(current_chunk)

        running_summary = ""
        for chunk in chunks:
            text_block = _format_block(chunk)
            if running_summary:
                text_block = f"Previous summary:\n{running_summary}\n\nNext turns:\n{text_block}"
            result = _run_summary_call(text_block)
            if result:
                running_summary = result

        if not running_summary:
            raise RuntimeError("Local compaction produced an empty summary")
        return running_summary

    def compact_history(
        self,
        instructions: Optional[str] = None,
        *,
        keep_recent_turns: int = 1,
        exclude_trailing_user: bool = False,
    ) -> Optional[dict]:
        """
        Summarize earlier non-system turns locally into a condensed context block.

        Args:
            instructions: Optional focus instructions for summarization
            keep_recent_turns: Number of recent user/assistant turns to keep verbatim
            exclude_trailing_user: Keep an unpaired trailing user prompt verbatim (pre-flight)
        """
        if self.llm is None:
            raise RuntimeError("Model is not loaded. Use /context <size> to reload.")

        start_idx = 1 if (self.messages and self.messages[0].get("role") == "system") else 0
        non_system = list(self.messages[start_idx:])
        if not non_system:
            return None

        tail: List[dict] = []
        if exclude_trailing_user and non_system and non_system[-1].get("role") == "user":
            tail.insert(0, non_system.pop())

        keep_msgs = max(0, keep_recent_turns) * 2
        if keep_msgs > 0 and len(non_system) > keep_msgs:
            kept = non_system[-keep_msgs:]
            to_compact = non_system[:-keep_msgs]
        elif exclude_trailing_user:
            kept = []
            to_compact = non_system
        elif len(non_system) >= 2:
            kept = []
            to_compact = non_system
        else:
            return None

        if not to_compact:
            return None
        if (
            exclude_trailing_user
            and len(to_compact) == 2
            and str(to_compact[0].get("content", "")).startswith("[Summary]\n")
        ):
            return None

        tokens_before = self.count_tokens()["used"]
        summary = self._summarize_messages_local(to_compact, instructions=instructions)

        system_prefix = [self.messages[0]] if start_idx == 1 else []
        compacted_pair = [
            {
                "role": "user",
                "content": f"[Summary]\n{summary}",
            },
            {
                "role": "assistant",
                "content": "Understood.",
            },
        ]
        self.messages = system_prefix + compacted_pair + kept + tail
        self._sync_active_branch(touch=True)
        tokens_after = self.count_tokens()["used"]
        return {
            "summarized_messages": len(to_compact),
            "tokens_before": tokens_before,
            "tokens_after": tokens_after,
            "summary": summary,
        }

    def _drop_oldest_turn(self, *, protect_last: int = 1) -> bool:
        """Drop the oldest non-system turn without touching system prompt or protected tail."""
        start_idx = 1 if (self.messages and self.messages[0].get("role") == "system") else 0
        limit = len(self.messages) - max(0, protect_last)
        if limit <= start_idx:
            return False

        first_role = self.messages[start_idx].get("role")
        if (
            first_role == "user"
            and start_idx + 1 < limit
            and self.messages[start_idx + 1].get("role") == "assistant"
        ):
            del self.messages[start_idx : start_idx + 2]
        else:
            del self.messages[start_idx]
        return True

    def _prepare_context_for_chat(self) -> None:
        """Enforce ctx_policy before inference when prompt tokens exceed headroom."""
        self.last_context_notice = None
        info = self.count_tokens()
        used = info["used"]
        budget = self._prompt_budget()

        if used <= budget:
            return

        if self.ctx_policy == "error":
            raise ContextOverflowError(
                f"Prompt uses {used} tokens, exceeding budget of {budget} "
                f"(ctx_size={self.ctx_size}, reserve={self.ctx_size - budget})"
            )

        actions: List[str] = []
        if self.ctx_policy == "compact":
            compacted = None
            try:
                compacted = self.compact_history(
                    keep_recent_turns=1,
                    exclude_trailing_user=True,
                )
            except Exception:
                compacted = None
            if compacted is not None:
                actions.append(f"compacted {compacted['summarized_messages']} earlier msgs")
                info = self.count_tokens()
                used = info["used"]

            # If kept recent turns still overflow budget, compact all pre-prompt turns too.
            if used > budget:
                try:
                    compacted_all = self.compact_history(
                        keep_recent_turns=0,
                        exclude_trailing_user=True,
                    )
                except Exception:
                    compacted_all = None
                if compacted_all is not None:
                    actions.append(
                        f"compacted {compacted_all['summarized_messages']} remaining msgs"
                    )
                    info = self.count_tokens()
                    used = info["used"]

        dropped_turns = 0
        while used > budget and self._drop_oldest_turn(protect_last=1):
            dropped_turns += 1
            info = self.count_tokens()
            used = info["used"]

        if dropped_turns > 0:
            label = "turn" if dropped_turns == 1 else "turns"
            actions.append(f"trimmed {dropped_turns} older {label}")

        if used >= self.ctx_size:
            raise ContextOverflowError(
                f"Prompt uses {used} tokens, exceeding context window of {self.ctx_size} tokens"
            )

        if actions:
            joined = "; ".join(actions)
            self.last_context_notice = (
                f"Context {joined} ({used}/{self.ctx_size} tokens)"
            )

    def _stream_current_messages(
        self,
        *,
        pop_user_on_empty_error: bool,
        rollback_assistant: Optional[dict] = None,
    ) -> Generator[str, None, None]:
        """Stream completion for self.messages with context protection and rollback safety."""
        if self.llm is None:
            raise RuntimeError("Model is not loaded. Use /context <size> to reload.")

        saved_messages = [dict(m) for m in self.messages]
        self.last_rag_sources = []
        self._turn_rag_prompt = None
        try:
            if self.rag_enabled and self.rag_index:
                latest_user = next(
                    (m.get("content", "") for m in reversed(self.messages) if m.get("role") == "user"),
                    "",
                )
                if latest_user:
                    rag_hit = query_index(
                        self.rag_index,
                        str(latest_user),
                        top_k=self.rag_top_k,
                        embed_model_path=self.rag_embed_model or self.model_path,
                    )
                    self.last_rag_sources = rag_hit.get("results", [])
                    if self.last_rag_sources:
                        self._turn_rag_prompt = format_rag_prompt(
                            str(latest_user), self.last_rag_sources
                        )
            self._prepare_context_for_chat()
        except Exception:
            # Restore pre-flight history on overflow/error before dropping dangling user turn.
            self._turn_rag_prompt = None
            self.messages = saved_messages
            if rollback_assistant is not None:
                self.messages.append(rollback_assistant)
            elif (
                pop_user_on_empty_error
                and self.messages
                and self.messages[-1].get("role") == "user"
            ):
                self.messages.pop()
            raise

        def _on_commit(reply: str) -> None:
            self.messages.append({"role": "assistant", "content": reply})
            self._sync_active_branch(touch=True)

        def _on_empty() -> None:
            if rollback_assistant is not None:
                self.messages.append(rollback_assistant)
            elif (
                pop_user_on_empty_error
                and self.messages
                and self.messages[-1].get("role") == "user"
            ):
                self.messages.pop()
            self._sync_active_branch()

        try:
            yield from self._stream_completion(
                self._build_messages(),
                max_tokens=self.max_tokens,
                on_commit=_on_commit,
                on_empty=_on_empty,
            )
        finally:
            self._turn_rag_prompt = None

    def stream_chat(self, user_message: str) -> Generator[str, None, None]:
        """
        Stream chat response token by token.

        Args:
            user_message: User input message

        Yields:
            Response tokens as strings
        """
        if self.llm is None:
            raise RuntimeError("Model is not loaded. Use /context <size> to reload.")

        self.messages.append({"role": "user", "content": user_message})
        yield from self._stream_current_messages(pop_user_on_empty_error=True)

    def regenerate_last(self) -> Generator[str, None, None]:
        """Drop the last assistant response and regenerate from the last user message."""
        if self.llm is None:
            raise RuntimeError("Model is not loaded. Use /context <size> to reload.")

        start_idx = 1 if (self.messages and self.messages[0].get("role") == "system") else 0
        if len(self.messages) <= start_idx:
            raise ValueError("No conversation turn to regenerate")

        rollback_assistant: Optional[dict] = None
        if self.messages[-1].get("role") == "assistant":
            if len(self.messages) - 1 <= start_idx or self.messages[-2].get("role") != "user":
                raise ValueError("No user message to regenerate from")
            rollback_assistant = self.messages.pop()
        elif self.messages[-1].get("role") != "user":
            raise ValueError("No user message to regenerate from")

        return self._stream_current_messages(
            pop_user_on_empty_error=False,
            rollback_assistant=rollback_assistant,
        )

    def undo_turns(self, count: int = 1) -> int:
        """Remove up to `count` trailing turns without touching the system prompt."""
        if count <= 0:
            raise ValueError("Undo count must be a positive integer")

        start_idx = 1 if (self.messages and self.messages[0].get("role") == "system") else 0
        removed = 0
        for _ in range(count):
            if len(self.messages) <= start_idx:
                break
            if self.messages[-1].get("role") == "assistant":
                self.messages.pop()
                if len(self.messages) > start_idx and self.messages[-1].get("role") == "user":
                    self.messages.pop()
            else:
                self.messages.pop()
            removed += 1
        if removed:
            self._sync_active_branch(touch=True)
        return removed

    def prepare_edit(
        self,
        index: int,
        new_content: str,
        *,
        replay_downstream: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Revise a 1-based message entry and prepare downstream turn regeneration/replay.

        Args:
            index: 1-based index into ``self.messages`` (matching ``/history``)
            new_content: Replacement message text
            replay_downstream: Override whether trailing user turns are replayed

        Returns:
            Action dictionary with ``mode`` ('updated', 'regenerate', or 'replay'),
            ``role``, ``rollback_messages``, and ``replay_prompts``.
        """
        if not self.messages:
            raise ValueError("Conversation history is empty")
        if index < 1 or index > len(self.messages):
            raise ValueError(f"Message index must be between 1 and {len(self.messages)}")
        cleaned = new_content.strip()
        if not cleaned:
            raise ValueError("Edited message content cannot be empty")

        pos = index - 1
        role = str(self.messages[pos].get("role", ""))
        rollback_messages = [dict(m) for m in self.messages]

        if role == "system":
            self.set_system_prompt(cleaned)
            return {
                "mode": "updated",
                "role": "system",
                "rollback_messages": rollback_messages,
                "replay_prompts": [],
            }

        if role == "user":
            if self.llm is None:
                raise RuntimeError("Model is not loaded. Use /context <size> to reload.")
            do_replay = bool(replay_downstream) if replay_downstream is not None else False
            downstream = (
                [
                    str(m.get("content", ""))
                    for m in self.messages[pos + 1 :]
                    if m.get("role") == "user"
                ]
                if do_replay
                else []
            )
            self.messages = [dict(m) for m in self.messages[: pos + 1]]
            self.messages[pos]["content"] = cleaned
            self._sync_active_branch(touch=True)
            return {
                "mode": "regenerate",
                "role": "user",
                "rollback_messages": rollback_messages,
                "replay_prompts": downstream,
            }

        if role == "assistant":
            do_replay = True if replay_downstream is None else bool(replay_downstream)
            downstream = (
                [
                    str(m.get("content", ""))
                    for m in self.messages[pos + 1 :]
                    if m.get("role") == "user"
                ]
                if do_replay
                else []
            )
            self.messages = [dict(m) for m in self.messages[: pos + 1]]
            self.messages[pos]["content"] = cleaned
            self._sync_active_branch(touch=True)
            if downstream and self.llm is None:
                self.messages = rollback_messages
                self._sync_active_branch()
                raise RuntimeError("Model is not loaded. Use /context <size> to reload.")
            return {
                "mode": "replay" if downstream else "updated",
                "role": "assistant",
                "rollback_messages": rollback_messages,
                "replay_prompts": downstream,
            }

        raise ValueError(f"Unsupported message role for edit: {role}")

    def _get_special_tokens(self) -> Tuple[str, str]:
        """Return (bos_token, eos_token) strings from the loaded model when available."""
        if self.llm is None:
            return "", ""

        def _token_text(method_name: str) -> str:
            method = getattr(self.llm, method_name, None)
            if not callable(method):
                return ""
            try:
                token_id = method()
            except Exception:
                return ""
            if not _is_strict_int(token_id) or token_id < 0:
                return ""

            model_obj = getattr(self.llm, "_model", None)
            if model_obj is not None and hasattr(model_obj, "token_get_text"):
                try:
                    text = model_obj.token_get_text(token_id)
                    if isinstance(text, str):
                        return text
                except Exception:
                    pass

            if hasattr(self.llm, "detokenize"):
                try:
                    raw = self.llm.detokenize([token_id], special=True)
                    if isinstance(raw, bytes):
                        return raw.decode("utf-8", errors="replace")
                except Exception:
                    pass
            return ""

        return _token_text("token_bos"), _token_text("token_eos")

    def _resolve_chat_template(self, metadata: dict) -> Optional[str]:
        """Look up the active Jinja2 chat template in GGUF metadata."""
        chat_format = self.chat_format or getattr(self.llm, "chat_format", None)
        candidates: List[str] = []
        if isinstance(chat_format, str) and chat_format:
            if chat_format == "chat_template.default":
                candidates.append("tokenizer.chat_template")
            elif chat_format.startswith("chat_template."):
                candidates.append(f"tokenizer.{chat_format}")
            else:
                candidates.append(f"tokenizer.chat_template.{chat_format}")
        candidates.append("tokenizer.chat_template")

        for key in candidates:
            template = metadata.get(key)
            if isinstance(template, str) and template:
                return template
        return None

    def _count_messages_tokens(self, messages: List[dict]) -> dict:
        """Count tokens for a given message list against ctx_size."""
        if self.llm is None:
            raise RuntimeError("Model is not loaded. Use /context <size> to reload.")

        if not messages:
            return {
                "used": 0,
                "ctx_size": self.ctx_size,
                "remaining": self.ctx_size,
                "exact": True,
            }

        formatted_prompt: Optional[str] = None
        exact = False
        metadata = getattr(self.llm, "metadata", None)
        if isinstance(metadata, dict):
            template = self._resolve_chat_template(metadata)
            if template:
                bos_token, eos_token = self._get_special_tokens()
                try:
                    formatter = Jinja2ChatFormatter(
                        template=template,
                        eos_token=eos_token,
                        bos_token=bos_token,
                        add_generation_prompt=True,
                    )
                    formatted_prompt = formatter(messages=messages).prompt
                    exact = True
                except Exception:
                    formatted_prompt = None

        if formatted_prompt is None:
            formatted_prompt = "\n".join(
                f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages
            )

        # Jinja2ChatFormatter renders BOS/special tokens itself (added_special=True).
        token_count = self._count_text_tokens(
            formatted_prompt,
            add_bos=not exact,
            special=exact,
        )
        if token_count is None:
            token_count = max(1, (len(formatted_prompt) + 3) // 4)
            exact = False

        return {
            "used": token_count,
            "ctx_size": self.ctx_size,
            "remaining": max(0, self.ctx_size - token_count),
            "exact": exact,
        }

    def count_tokens(self) -> dict:
        """Count tokens currently in the active prompt against ctx_size."""
        return self._count_messages_tokens(self._build_messages())

    def clear_history(self) -> None:
        """Clear conversation history, keeping system prompt if set."""
        if self.system_prompt:
            self.messages = [{"role": "system", "content": self.system_prompt}]
        else:
            self.messages = []
        self.last_context_notice = None
        self.pending_attachments.clear()
        self._sync_active_branch(touch=True)

    def get_params(self) -> dict:
        """Get current sampling and session parameters."""
        active_chat_format = self.chat_format
        if active_chat_format is None and self.llm is not None:
            detected = getattr(self.llm, "chat_format", None)
            if isinstance(detected, str) and detected:
                active_chat_format = detected

        return {
            "model": Path(self.model_path).name,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p,
            "repeat_penalty": self.repeat_penalty,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
            "threads": self.threads,
            "threads_batch": self.threads_batch,
            "batch_size": self.batch_size,
            "ubatch_size": self.ubatch_size,
            "kv_type": self.kv_type,
            "mlock": self.mlock,
            "flash_attn": self.flash_attn,
            "numa": self.numa,
            "ctx_size": self.ctx_size,
            "ctx_policy": self.ctx_policy,
            "chat_format": active_chat_format,
            "system_prompt": self.system_prompt,
            "char_prompt": self.char_prompt,
            "show_speed": self.show_speed,
            "markdown": self.markdown,
            "preset": self.active_preset,
            "branch": self.current_branch,
            "tags": list(self.tags),
            "rag_index": self.rag_index,
            "rag_enabled": self.rag_enabled,
            "tools_enabled": self.tools_enabled,
        }

    def set_temperature(self, value: float) -> float:
        """Set temperature (clamped to [0.0, 2.0])."""
        if not _is_finite_number(value):
            raise ValueError("Temperature must be a finite number")
        self.temperature = max(0.0, min(2.0, float(value)))
        return self.temperature

    def set_top_p(self, value: float) -> float:
        """Set top_p (clamped to [0.0, 1.0])."""
        if not _is_finite_number(value):
            raise ValueError("top_p must be a finite number")
        self.top_p = max(0.0, min(1.0, float(value)))
        return self.top_p

    def set_top_k(self, value: int) -> int:
        """Set top_k (clamped to >= 0)."""
        self.top_k = max(0, int(value))
        return self.top_k

    def set_min_p(self, value: float) -> float:
        """Set min_p (clamped to [0.0, 1.0])."""
        if not _is_finite_number(value):
            raise ValueError("min_p must be a finite number")
        self.min_p = max(0.0, min(1.0, float(value)))
        return self.min_p

    def set_repeat_penalty(self, value: float) -> float:
        """Set repeat penalty (clamped to >= 0.0)."""
        if not _is_finite_number(value):
            raise ValueError("repeat_penalty must be a finite number")
        self.repeat_penalty = max(0.0, float(value))
        return self.repeat_penalty

    def set_max_tokens(self, value: Optional[int]) -> Optional[int]:
        """Set max tokens per response (None or <= 0 means unlimited)."""
        if value is None or value <= 0:
            self.max_tokens = None
        else:
            self.max_tokens = int(value)
        return self.max_tokens

    def set_seed(self, value: int) -> int:
        """Set random seed (-1 = random)."""
        self.seed = int(value) if value >= 0 else -1
        if self.llm is not None and hasattr(self.llm, "set_seed"):
            self.llm.set_seed(self.seed if self.seed >= 0 else llama_cpp.LLAMA_DEFAULT_SEED)
        return self.seed

    def _apply_runtime_threads(self) -> None:
        """Update llama.cpp thread counts on an active native context when applicable."""
        if self.llm is not None and isinstance(self.llm, _REAL_LLAMA_CLS):
            n_threads = self.threads or max(multiprocessing.cpu_count() // 2, 1)
            n_threads_batch = self.threads_batch or (self.threads or multiprocessing.cpu_count())
            llama_cpp.llama_set_n_threads(self.llm.ctx, n_threads, n_threads_batch)

    def set_threads(self, value: int) -> int:
        """Set CPU thread count (0 = auto) and update live context when supported."""
        if value < 0:
            raise ValueError("Threads must be 0 (auto) or positive")
        self.threads = int(value)
        self._apply_runtime_threads()
        return self.threads

    def set_threads_batch(self, value: int) -> int:
        """Set CPU batch thread count (0 = auto) and update live context when supported."""
        if value < 0:
            raise ValueError("Batch threads must be 0 (auto) or positive")
        self.threads_batch = int(value)
        self._apply_runtime_threads()
        return self.threads_batch

    def to_dict(self) -> dict:
        """Serialize session state to a JSON-compatible dictionary."""
        self._sync_active_branch()
        return {
            "version": 2,
            "model_name": Path(self.model_path).name,
            "model_path": self.model_path,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "tags": list(self.tags),
            "current_branch": self.current_branch,
            "ctx_size": self.ctx_size,
            "ctx_policy": self.ctx_policy,
            "threads": self.threads,
            "threads_batch": self.threads_batch,
            "batch_size": self.batch_size,
            "ubatch_size": self.ubatch_size,
            "kv_type": self.kv_type,
            "mlock": self.mlock,
            "flash_attn": self.flash_attn,
            "numa": self.numa,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p,
            "repeat_penalty": self.repeat_penalty,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
            "chat_format": self.chat_format,
            "show_speed": self.show_speed,
            "markdown": self.markdown,
            "preset": self.active_preset,
            "system_prompt": self.system_prompt,
            "char_prompt": self.char_prompt,
            "stats": {
                "total_turns": self.total_turns,
                "total_completion_tokens": self.total_completion_tokens,
                "total_gen_time_s": self.total_gen_time_s,
            },
            "messages": [dict(m) for m in self.messages],
            "branches": {
                name: {
                    "messages": [dict(m) for m in b.get("messages", [])],
                    "system_prompt": b.get("system_prompt"),
                    "char_prompt": b.get("char_prompt"),
                    "parent": b.get("parent"),
                    "created_at": b.get("created_at", self.created_at),
                    "updated_at": b.get("updated_at", self.updated_at),
                }
                for name, b in self.branches.items()
            },
        }

    def to_markdown(self) -> str:
        """Format conversation history as readable Markdown."""
        lines = [
            f"# clichat Session ({Path(self.model_path).name})",
            "",
            f"- Context Size: {self.ctx_size}",
            f"- Branch: {self.current_branch}",
        ]
        if self.tags:
            lines.append(f"- Tags: {', '.join(self.tags)}")
        if self.system_prompt:
            lines.append(f"- System Prompt: {self.system_prompt}")
        if self.char_prompt:
            lines.append(f"- Character Prompt: {self.char_prompt}")
        lines.append("")

        for msg in self.messages:
            role = msg.get("role", "unknown").capitalize()
            content = msg.get("content", "")
            lines.append(f"## {role}")
            lines.append("")
            lines.append(content)
            lines.append("")
        return "\n".join(lines)

    def save_session(self, path: Path) -> None:
        """Save session to JSON, or export transcript to Markdown if suffix is .md."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = (
            self.to_markdown()
            if path.suffix.lower() == ".md"
            else json.dumps(self.to_dict(), indent=2, ensure_ascii=False)
        )
        tmp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                tmp.write(payload)
                tmp_path = Path(tmp.name)
            os.replace(tmp_path, path)
        except Exception:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    def load_session(self, path: Path) -> dict:
        """Load session state from a JSON file, reloading model/ctx/runtime settings if needed."""
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("messages"), list):
            raise ValueError("Invalid session file format")

        validated_messages: List[dict] = []
        for item in data["messages"]:
            if not isinstance(item, dict) or "role" not in item or "content" not in item:
                raise ValueError("Invalid message entry in session file")
            validated_messages.append({"role": str(item["role"]), "content": str(item["content"])})

        saved_model = data.get("model_path")
        saved_ctx = data.get("ctx_size")
        model_missing: Optional[str] = None

        target_model = self.model_path
        if isinstance(saved_model, str) and saved_model:
            if Path(saved_model).is_file():
                target_model = saved_model
            else:
                model_missing = saved_model

        target_ctx = (
            saved_ctx
            if _is_strict_int(saved_ctx) and saved_ctx > 0
            else self.ctx_size
        )

        target_chat_format = self.chat_format
        if "chat_format" in data:
            raw_fmt = data["chat_format"]
            if raw_fmt is None:
                target_chat_format = None
            elif isinstance(raw_fmt, str):
                target_chat_format = raw_fmt.strip() or None

        target_kv_type = self.kv_type
        if isinstance(data.get("kv_type"), str) and data["kv_type"].strip().lower() in KV_TYPES:
            target_kv_type = data["kv_type"].strip().lower()

        target_batch = (
            data["batch_size"]
            if _is_strict_int(data.get("batch_size")) and data["batch_size"] > 0
            else self.batch_size
        )
        target_ubatch = (
            data["ubatch_size"]
            if _is_strict_int(data.get("ubatch_size")) and data["ubatch_size"] > 0
            else self.ubatch_size
        )
        target_mlock = (
            data["mlock"] if isinstance(data.get("mlock"), bool) else self.mlock
        )
        target_numa = self.numa
        if isinstance(data.get("numa"), (str, bool)):
            try:
                target_numa = _normalize_numa(data["numa"])
            except ValueError:
                target_numa = self.numa

        target_fa_override = self._flash_attn_override
        if isinstance(data.get("flash_attn"), bool):
            target_fa_override = data["flash_attn"]
        if target_kv_type != "f16" and target_fa_override is False:
            target_fa_override = None
        target_flash_attn = _resolve_flash_attn(target_kv_type, target_fa_override)

        old_threads = self.threads
        old_threads_batch = self.threads_batch
        new_threads = (
            data["threads"]
            if "threads" in data and _is_strict_int(data["threads"]) and data["threads"] >= 0
            else old_threads
        )
        new_threads_batch = (
            data["threads_batch"]
            if "threads_batch" in data
            and _is_strict_int(data["threads_batch"])
            and data["threads_batch"] >= 0
            else old_threads_batch
        )

        model_switched = target_model != self.model_path
        ctx_changed = target_ctx != self.ctx_size
        chat_format_changed = target_chat_format != self.chat_format
        runtime_changed = (
            target_kv_type != self.kv_type
            or target_batch != self.batch_size
            or target_ubatch != self.ubatch_size
            or target_mlock != self.mlock
            or target_numa != self.numa
            or target_flash_attn != self.flash_attn
        )

        self.threads = new_threads
        self.threads_batch = new_threads_batch
        try:
            if model_switched or ctx_changed or chat_format_changed or runtime_changed:
                self._reload(
                    target_model,
                    target_ctx,
                    chat_format=target_chat_format,
                    kv_type=target_kv_type,
                    flash_attn_override=target_fa_override,
                    batch_size=target_batch,
                    ubatch_size=target_ubatch,
                    mlock=target_mlock,
                    numa=target_numa,
                )
            elif "threads" in data or "threads_batch" in data:
                self._apply_runtime_threads()
        except Exception:
            self.threads = old_threads
            self.threads_batch = old_threads_batch
            raise

        if "temperature" in data and _is_finite_number(data["temperature"]):
            self.set_temperature(float(data["temperature"]))
        if "top_p" in data and _is_finite_number(data["top_p"]):
            self.set_top_p(float(data["top_p"]))
        if "top_k" in data and _is_strict_int(data["top_k"]):
            self.set_top_k(data["top_k"])
        if "min_p" in data and _is_finite_number(data["min_p"]):
            self.set_min_p(float(data["min_p"]))
        if "repeat_penalty" in data and _is_finite_number(data["repeat_penalty"]):
            self.set_repeat_penalty(float(data["repeat_penalty"]))
        if "max_tokens" in data:
            max_tok = data["max_tokens"]
            self.set_max_tokens(max_tok if _is_strict_int(max_tok) else None)
        if "seed" in data and _is_strict_int(data["seed"]):
            self.set_seed(data["seed"])
        if "show_speed" in data and isinstance(data["show_speed"], bool):
            self.show_speed = data["show_speed"]
        if "markdown" in data and isinstance(data["markdown"], bool):
            self.markdown = data["markdown"]
        if isinstance(data.get("ctx_policy"), str) and data["ctx_policy"].strip().lower() in CTX_POLICIES:
            self.ctx_policy = data["ctx_policy"].strip().lower()
        self.active_preset = data["preset"] if isinstance(data.get("preset"), str) else None

        self.last_stats = None
        self.last_context_notice = None
        stats = data.get("stats")
        if isinstance(stats, dict):
            turns = stats.get("total_turns", 0)
            comp_tokens = stats.get("total_completion_tokens", 0)
            gen_time = stats.get("total_gen_time_s", 0.0)
            self.total_turns = turns if _is_strict_int(turns) and turns >= 0 else 0
            self.total_completion_tokens = (
                comp_tokens if _is_strict_int(comp_tokens) and comp_tokens >= 0 else 0
            )
            self.total_gen_time_s = (
                float(gen_time) if _is_finite_number(gen_time) and float(gen_time) >= 0.0 else 0.0
            )
        else:
            self.total_turns = 0
            self.total_completion_tokens = 0
            self.total_gen_time_s = 0.0

        self.messages = validated_messages
        if validated_messages and validated_messages[0].get("role") == "system":
            self.system_prompt = validated_messages[0]["content"]
        else:
            sys_prompt = data.get("system_prompt")
            self.set_system_prompt(sys_prompt if isinstance(sys_prompt, str) else None)

        char_prompt = data.get("char_prompt")
        self.set_char_prompt(char_prompt if isinstance(char_prompt, str) else None)

        now = _utc_now_iso()
        self.created_at = (
            str(data["created_at"])
            if isinstance(data.get("created_at"), str) and data["created_at"]
            else now
        )
        self.updated_at = (
            str(data["updated_at"])
            if isinstance(data.get("updated_at"), str) and data["updated_at"]
            else self.created_at
        )
        raw_tags = data.get("tags")
        self.tags = (
            _normalize_tags(t for t in raw_tags if isinstance(t, str))
            if isinstance(raw_tags, list)
            else []
        )

        loaded_branches: Dict[str, Dict[str, Any]] = {}
        raw_branches = data.get("branches")
        if isinstance(raw_branches, dict):
            for b_name, b_val in raw_branches.items():
                if not isinstance(b_name, str) or not isinstance(b_val, dict):
                    continue
                b_msgs_raw = b_val.get("messages")
                if not isinstance(b_msgs_raw, list):
                    continue
                b_msgs = [
                    {"role": str(m["role"]), "content": str(m["content"])}
                    for m in b_msgs_raw
                    if isinstance(m, dict) and "role" in m and "content" in m
                ]
                b_sys = b_val.get("system_prompt")
                b_char = b_val.get("char_prompt")
                b_parent = b_val.get("parent")
                loaded_branches[b_name] = self._make_branch_record(
                    messages=b_msgs,
                    system_prompt=str(b_sys) if isinstance(b_sys, str) and b_sys else None,
                    char_prompt=str(b_char) if isinstance(b_char, str) and b_char else None,
                    parent=str(b_parent) if isinstance(b_parent, str) and b_parent else None,
                    created_at=str(b_val.get("created_at") or self.created_at),
                    updated_at=str(b_val.get("updated_at") or self.updated_at),
                )

        target_branch = (
            str(data["current_branch"])
            if isinstance(data.get("current_branch"), str) and data["current_branch"]
            else "main"
        )
        if not loaded_branches:
            loaded_branches[target_branch] = self._make_branch_record(
                messages=self.messages,
                system_prompt=self.system_prompt,
                char_prompt=self.char_prompt,
                parent=None,
                created_at=self.created_at,
                updated_at=self.updated_at,
            )
        elif target_branch not in loaded_branches:
            target_branch = next(iter(loaded_branches))

        self.current_branch = target_branch
        self.branches = loaded_branches
        self._sync_active_branch()

        return {
            "model_switched": model_switched,
            "ctx_changed": ctx_changed,
            "chat_format_changed": chat_format_changed,
            "runtime_changed": runtime_changed,
            "model_missing": model_missing,
        }

    def complete(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        *,
        stop: Optional[List[str]] = None,
        response_format: Optional[dict] = None,
        grammar: Any = None,
    ) -> Generator[str, None, None]:
        """
        Single-shot chat completion respecting system_prompt, char_prompt, and sampling params.

        Args:
            prompt: Input prompt
            max_tokens: Maximum tokens to generate (defaults to self.max_tokens if None)
            stop: Optional list of stop sequences
            response_format: Optional response_format dict (e.g. {'type': 'json_object'})
            grammar: Optional LlamaGrammar constraint instance

        Yields:
            Response tokens as strings
        """
        if self.llm is None:
            raise RuntimeError("Model is not loaded.")

        effective_max_tokens = (
            self.max_tokens
            if max_tokens is None
            else (max_tokens if max_tokens > 0 else None)
        )
        messages: List[dict] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        content = f"{self.char_prompt}\n\n{prompt}" if self.char_prompt else prompt
        messages.append({"role": "user", "content": content})

        token_info = self._count_messages_tokens(messages)
        if token_info["used"] >= self.ctx_size:
            raise ContextOverflowError(
                f"Prompt uses {token_info['used']} tokens, exceeding context window of "
                f"{self.ctx_size} tokens"
            )
        if self.ctx_policy == "error":
            budget = max(
                1,
                self.ctx_size
                - (
                    effective_max_tokens
                    if effective_max_tokens and effective_max_tokens < self.ctx_size
                    else min(512, max(1, self.ctx_size // 4))
                ),
            )
            if token_info["used"] > budget:
                raise ContextOverflowError(
                    f"Prompt uses {token_info['used']} tokens, exceeding budget of {budget} "
                    f"(ctx_size={self.ctx_size})"
                )

        yield from self._stream_completion(
            messages,
            max_tokens=effective_max_tokens,
            stop=stop,
            response_format=response_format,
            grammar=grammar,
        )

    def _run_tool_loop(
        self,
        working_messages: List[dict],
        *,
        max_tokens: Optional[int],
        approval_fn: Callable[[str, Dict[str, Any]], bool],
        tools_root: Optional[Path] = None,
        on_tool_result: Optional[Callable[[str, bool, str], None]] = None,
        stop: Optional[List[str]] = None,
        response_format: Optional[dict] = None,
        grammar: Any = None,
        max_rounds: int = 6,
    ) -> str:
        """Run a multi-turn local tool-calling loop with explicit per-call user approval."""
        assert self.llm is not None
        native_tools = model_supports_native_tools(self.llm)
        sandbox_root = (tools_root or self.tools_root).expanduser().resolve()
        convo = [dict(m) for m in working_messages]

        if not native_tools:
            tool_note = build_tool_fallback_instructions()
            if convo and convo[0].get("role") == "system":
                convo[0] = {**convo[0], "content": f"{convo[0]['content']}\n\n{tool_note}"}
            else:
                convo.insert(0, {"role": "system", "content": tool_note})

        t_start = time.perf_counter()
        final_text = ""

        for _ in range(max_rounds):
            kwargs: Dict[str, Any] = {
                "messages": convo,
                "temperature": self.temperature,
                "top_p": self.top_p,
                "top_k": self.top_k,
                "min_p": self.min_p,
                "repeat_penalty": self.repeat_penalty,
                "max_tokens": max_tokens,
                "seed": self._effective_seed(),
                "stream": True,
            }
            if stop:
                kwargs["stop"] = list(stop)
            if response_format is not None:
                kwargs["response_format"] = response_format
            if grammar is not None:
                kwargs["grammar"] = grammar
            if native_tools:
                kwargs["tools"] = TOOL_SCHEMAS
                kwargs["tool_choice"] = "auto"

            raw_resp = self.llm.create_chat_completion(**kwargs)
            text, calls = collect_response_with_tool_calls(raw_resp)

            if not calls:
                final_text = text
                break

            if native_tools:
                convo.append({
                    "role": "assistant",
                    "content": text or None,
                    "tool_calls": [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": json.dumps(tc["arguments"]),
                            },
                        }
                        for tc in calls
                    ],
                })
            else:
                call_summary = "\n".join(
                    f"<tool_call>{json.dumps({'name': tc['name'], 'arguments': tc['arguments']})}</tool_call>"
                    for tc in calls
                )
                convo.append({"role": "assistant", "content": call_summary})

            for tc in calls:
                name = tc["name"]
                args = tc["arguments"]
                approved = bool(approval_fn(name, args))
                if approved:
                    try:
                        output = execute_local_tool(name, args, root=sandbox_root)
                    except Exception as e:
                        output = f"Tool error: {e}"
                else:
                    output = "Tool execution denied by user."

                if on_tool_result is not None:
                    on_tool_result(name, approved, output)

                if native_tools:
                    convo.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": name,
                        "content": output,
                    })
                else:
                    convo.append({
                        "role": "user",
                        "content": f"[Tool result: {name}]\n{output}\n\nContinue answering based on this result.",
                    })

        if final_text:
            t_end = time.perf_counter()
            self._record_stats(final_text, max(1, len(final_text) // 4), t_start, t_end, t_end)
        return final_text

    def chat_with_tools(
        self,
        user_message: str,
        *,
        approval_fn: Callable[[str, Dict[str, Any]], bool],
        tools_root: Optional[Path] = None,
        on_tool_result: Optional[Callable[[str, bool, str], None]] = None,
    ) -> str:
        """Execute an interactive chat turn with opt-in, approval-gated local tools."""
        if self.llm is None:
            raise RuntimeError("Model is not loaded. Use /context <size> to reload.")

        saved_messages = [dict(m) for m in self.messages]
        self.last_rag_sources = []
        self._turn_rag_prompt = None
        self.messages.append({"role": "user", "content": user_message})
        try:
            if self.rag_enabled and self.rag_index:
                rag_hit = query_index(
                    self.rag_index,
                    user_message,
                    top_k=self.rag_top_k,
                    embed_model_path=self.rag_embed_model or self.model_path,
                )
                self.last_rag_sources = rag_hit.get("results", [])
                if self.last_rag_sources:
                    self._turn_rag_prompt = format_rag_prompt(
                        user_message, self.last_rag_sources
                    )
            self._prepare_context_for_chat()
            reply = self._run_tool_loop(
                self._build_messages(),
                max_tokens=self.max_tokens,
                approval_fn=approval_fn,
                tools_root=tools_root,
                on_tool_result=on_tool_result,
            )
        except Exception:
            self.messages = saved_messages
            self._sync_active_branch()
            raise
        finally:
            self._turn_rag_prompt = None

        if reply:
            self.messages.append({"role": "assistant", "content": reply})
            self._sync_active_branch(touch=True)
        else:
            self.messages = saved_messages
            self._sync_active_branch()
        return reply

    def complete_with_tools(
        self,
        prompt: str,
        *,
        max_tokens: Optional[int] = None,
        approval_fn: Callable[[str, Dict[str, Any]], bool],
        tools_root: Optional[Path] = None,
        on_tool_result: Optional[Callable[[str, bool, str], None]] = None,
        stop: Optional[List[str]] = None,
        response_format: Optional[dict] = None,
        grammar: Any = None,
    ) -> str:
        """Execute single-shot completion with opt-in, approval-gated local tools."""
        if self.llm is None:
            raise RuntimeError("Model is not loaded.")

        effective_max_tokens = (
            self.max_tokens
            if max_tokens is None
            else (max_tokens if max_tokens > 0 else None)
        )
        messages: List[dict] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        content = f"{self.char_prompt}\n\n{prompt}" if self.char_prompt else prompt
        messages.append({"role": "user", "content": content})

        token_info = self._count_messages_tokens(messages)
        if token_info["used"] >= self.ctx_size:
            raise ContextOverflowError(
                f"Prompt uses {token_info['used']} tokens, exceeding context window of "
                f"{self.ctx_size} tokens"
            )

        return self._run_tool_loop(
            messages,
            max_tokens=effective_max_tokens,
            approval_fn=approval_fn,
            tools_root=tools_root,
            on_tool_result=on_tool_result,
            stop=stop,
            response_format=response_format,
            grammar=grammar,
        )

    def __del__(self) -> None:
        """Cleanup."""
        self._close_llm()
