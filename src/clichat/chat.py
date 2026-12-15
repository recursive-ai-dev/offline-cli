"""Chat session using llama-cpp-python for CPU-only GGUF inference.

Decomposition notes (H1):
- ``runtime_settings.py``  — KV/NUMA/ctx-policy validation & normalization
- ``session_store.py``     — session serialization, branches, ``load_session``
- ``chat_templates.py``    — template resolution, outbound message preparation
- ``context_window.py``    — budgets, compaction, turn trimming
- ``tool_loop.py``         — approval-gated tool rounds (``ToolLoopMixin``)

``Llama``, ``execute_local_tool``, ``ContextOverflowError``, ``filter_sessions``,
``inspect_session_file``, and ``_REAL_LLAMA_CLS`` remain importable from this
module; ``Llama`` and ``execute_local_tool`` must stay as module globals because
tests patch them via ``clichat.chat.*``.
"""

import copy
import secrets
import time
from pathlib import Path
from typing import Any, Callable, Dict, Generator, Iterable, List, Optional, Tuple, Union

from llama_cpp import Llama

from ._llama_compat import (
    create_llama_instance,
    get_default_seed,
    safe_detokenize,
    safe_tokenize,
    set_context_threads,
)
from ._platform import available_cpu_count, release_unused_memory
from .chat_templates import ChatTemplateMixin
from .context_window import ContextOverflowError, ContextWindowMixin
from .rag import format_rag_prompt, query_index
from .runtime_settings import (
    CTX_POLICIES as CTX_POLICIES,  # re-exported for backward compat (read by main.py)
)
from .runtime_settings import (
    KV_TYPES,
    NUMA_MODES,
    _is_finite_number,
    _is_strict_int,
    _normalize_ctx_policy,
    _normalize_kv_type,
    _normalize_numa,
    _resolve_flash_attn,
)
from .session_store import (
    SessionStoreMixin,
    _normalize_tags,
    _utc_now_iso,
)
from .session_store import filter_sessions as filter_sessions
from .session_store import inspect_session_file as inspect_session_file
from .tool_loop import ToolLoopMixin
from .tools import execute_local_tool

_REAL_LLAMA_CLS = Llama
_UNSET = object()


class ChatSession(SessionStoreMixin, ChatTemplateMixin, ContextWindowMixin, ToolLoopMixin):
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
        """Initialize chat session."""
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
        self.ctx_warn_pct = 85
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
        self.last_prompt_notice: Optional[str] = None
        self.active_preset: Optional[str] = None
        self.total_completion_tokens: int = 0
        self.total_gen_time_s: float = 0.0
        self.total_turns: int = 0
        self._sys_support_cache: Dict[Tuple[int, Optional[str]], Tuple[bool, Optional[str]]] = {}
        self._tool_support_cache: Dict[Tuple[int, Optional[str]], Tuple[bool, Optional[str]]] = {}
        self._tool_nonce: str = secrets.token_hex(6)

        self.llm: Optional[Llama] = None
        self._apply_model(ctx_size)

        # Chat history in OpenAI chat format
        self.messages: List[dict] = []
        now = _utc_now_iso()
        self.created_at: str = now
        self.updated_at: str = now
        self.tags: List[str] = []
        self.pinned: bool = False
        self.pending_attachments: List[Dict[str, Any]] = []
        self.rag_index: Optional[str] = None
        self.rag_enabled: bool = False
        self.rag_top_k: int = 4
        self.rag_embed_model: Optional[str] = None
        self.last_rag_sources: List[Dict[str, Any]] = []
        self._turn_rag_prompt: Optional[str] = None
        self._turn_rag_query: Optional[str] = None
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
            pending_attachments=self.pending_attachments,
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
        # Return freed heap pages to the OS so long-lived REPL/TUI processes do
        # not accumulate fragmentation across model swaps (best-effort).
        release_unused_memory()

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
        self._sys_support_cache.clear()
        self._tool_support_cache.clear()
        if hasattr(self, "_msg_token_cache"):
            self._msg_token_cache.clear()
        if hasattr(self, "_jinja_formatter_cache"):
            self._jinja_formatter_cache.clear()
        if hasattr(self, "_special_tokens_cache"):
            self._special_tokens_cache.clear()
        self.ctx_size = (
            actual_ctx
            if _is_strict_int(actual_ctx) and actual_ctx > 0
            else requested_ctx
        )

    def _load_model(self, ctx_size: int) -> Llama:
        """Load the GGUF model with CPU-only settings for the given context size."""
        kwargs: dict[str, Any] = {
            "model_path": self.model_path,
            "n_ctx": ctx_size,
            "n_threads": self.threads if self.threads > 0 else None,
            "n_threads_batch": self.threads_batch if self.threads_batch > 0 else None,
            "n_batch": self.batch_size,
            "n_ubatch": self.ubatch_size,
            "n_gpu_layers": 0,  # CPU only - critical for "no GPU" requirement
            "seed": self.seed if self.seed >= 0 else get_default_seed(),
            "verbose": False,
            "use_mmap": True,
            "use_mlock": self.mlock,
            "flash_attn": self.flash_attn,
        }
        if self.numa != "disabled":
            kwargs["numa"] = NUMA_MODES[self.numa]
        if self.kv_type != "f16":
            kv_enum = KV_TYPES[self.kv_type]
            if kv_enum is None:
                raise RuntimeError(
                    f"Installed llama-cpp-python does not define GGML enum for kv_type '{self.kv_type}'"
                )
            kwargs["type_k"] = kv_enum
            kwargs["type_v"] = kv_enum
        if self.chat_format is not None:
            kwargs["chat_format"] = self.chat_format
        return create_llama_instance(
            Llama,
            kwargs,
            require_kv_quant=(self.kv_type != "f16"),
            require_flash_attn=(self._flash_attn_override is True),
        )

    def _close_llm(self) -> None:
        """Explicitly free the loaded model and context from memory."""
        llm = getattr(self, "llm", None)
        if llm is not None:
            if hasattr(llm, "close"):
                try:
                    llm.close()
                except Exception:
                    pass
            # Always drop the reference even if close() raised, so a failing
            # native close cannot wedge the session as loaded.
            self.llm = None
        if hasattr(self, "_sys_support_cache"):
            self._sys_support_cache.clear()
        if hasattr(self, "_tool_support_cache"):
            self._tool_support_cache.clear()
        if hasattr(self, "_msg_token_cache"):
            self._msg_token_cache.clear()
        if hasattr(self, "_jinja_formatter_cache"):
            self._jinja_formatter_cache.clear()
        if hasattr(self, "_special_tokens_cache"):
            self._special_tokens_cache.clear()

    def _reset_native_kv_cache(self) -> None:
        """Reset llama.cpp KV/recurrent memory state when switching branches or clearing."""
        if self.llm is not None and isinstance(self.llm, _REAL_LLAMA_CLS) and hasattr(self.llm, "reset"):
            try:
                self.llm.reset()
            except Exception:
                pass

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
        """Update context window size and reload the model, preserving chat history."""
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
        _resolve_flash_attn(target, self._flash_attn_override)
        if target != self.kv_type:
            self._reload(self.model_path, self.ctx_size, kv_type=target)
        return self.kv_type

    def set_ctx_policy(self, policy: str) -> str:
        """Set context overflow policy ('error', 'trim', 'compact')."""
        self.ctx_policy = _normalize_ctx_policy(policy)
        return self.ctx_policy

    def set_ctx_warn_pct(self, value: int) -> int:
        """Set context warning watermark percentage (1-100)."""
        if isinstance(value, bool) or not isinstance(value, int) or not (1 <= value <= 100):
            raise ValueError("ctx_warn_pct must be an integer between 1 and 100")
        self.ctx_warn_pct = value
        return self.ctx_warn_pct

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

    def _ensure_system_message(self) -> None:
        """Ensure self.system_prompt and self.messages[0] remain consistent."""
        if not hasattr(self, "messages"):
            return
        if self.system_prompt:
            if self.messages and self.messages[0].get("role") == "system":
                self.messages[0] = {"role": "system", "content": self.system_prompt}
            else:
                self.messages.insert(0, {"role": "system", "content": self.system_prompt})
        elif self.messages and self.messages[0].get("role") == "system":
            lead = str(self.messages[0].get("content", "")).strip()
            if lead:
                self.system_prompt = lead
            else:
                self.messages.pop(0)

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
        if source_messages is None:
            self._ensure_system_message()
            base = self.messages
        else:
            base = source_messages
        turn_rag = getattr(self, "_turn_rag_prompt", None) if source_messages is None else None
        if not self.char_prompt and not turn_rag:
            return base

        built = [dict(m) for m in base]
        for idx in range(len(built) - 1, -1, -1):
            if built[idx].get("role") == "user":
                user_msg = built[idx]
                content = turn_rag if turn_rag else user_msg["content"]
                if self.char_prompt:
                    content = f"{self.char_prompt}\n\n{content}"
                built[idx] = {**user_msg, "content": content}
                break
        return built

    def _effective_chat_format(self) -> Optional[str]:
        """Return effective chat_format name from override or active Llama handle."""
        if self.chat_format:
            return self.chat_format
        if self.llm is not None:
            fmt = getattr(self.llm, "chat_format", None)
            if isinstance(fmt, str) and fmt.strip():
                return fmt.strip()
        return None

    def _count_text_tokens(
        self, text: str, *, add_bos: bool = False, special: bool = False
    ) -> Optional[int]:
        """Tokenize text via the loaded model when real tokenize() is available."""
        return (
            len(tokens)
            if (tokens := safe_tokenize(self.llm, text.encode("utf-8"), add_bos=add_bos, special=special))
            is not None
            else None
        )

    def _record_stats(
        self,
        assistant_content: str,
        chunk_count: int,
        t_start: float,
        t_first: Optional[float],
        t_end: float,
        *,
        prompt_tokens: Optional[int] = None,
    ) -> None:
        """Record timing, prompt size, and throughput stats for the completed response."""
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
            "prompt_tokens": prompt_tokens,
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
        if self.llm is None:
            raise RuntimeError("Cannot generate: no model is loaded")
        outbound = self._prepare_outbound_messages(messages, record_notice=True)
        kwargs: Dict[str, Any] = {
            "messages": outbound,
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
        prompt_tokens_hint: Any = _UNSET,
    ) -> Generator[str, None, None]:
        """Stream completion tokens, record stats, and invoke commit/empty hooks.

        ``prompt_tokens_hint`` lets callers that already counted the prompt
        (context preparation / ``complete``) pass the value through instead
        of paying a second full tokenization. Without a hint, the prompt is
        counted only when stats will actually be recorded.
        """
        assistant_content = ""
        chunk_count = 0
        t_start = time.perf_counter()
        t_first: Optional[float] = None
        stream: Any = None
        prompt_tokens: Optional[int] = None
        if prompt_tokens_hint is not _UNSET:
            prompt_tokens = prompt_tokens_hint
        elif record_stats and self.llm is not None and messages:
            try:
                prompt_tokens = self._count_messages_tokens(messages)["used"]
            except Exception:
                prompt_tokens = None

        def _finalize() -> None:
            if assistant_content:
                t_end = time.perf_counter()
                if on_commit is not None:
                    on_commit(assistant_content)
                if record_stats:
                    self._record_stats(
                        assistant_content,
                        chunk_count,
                        t_start,
                        t_first,
                        t_end,
                        prompt_tokens=prompt_tokens,
                    )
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

    def _stream_current_messages(
        self,
        *,
        pop_user_on_empty_error: bool,
        rollback_assistant: Optional[dict] = None,
        rollback_tail: Optional[List[dict]] = None,
    ) -> Generator[str, None, None]:
        """Stream completion for self.messages with context protection and rollback safety."""
        if self.llm is None:
            raise RuntimeError("Model is not loaded. Use /context <size> to reload.")

        saved_messages = copy.deepcopy([dict(m) for m in self.messages])
        self.last_rag_sources = []
        self._turn_rag_prompt = None
        prompt_tokens_hint: Optional[int] = None
        try:
            if self.rag_enabled and self.rag_index:
                latest_user = next(
                    (m.get("content", "") for m in reversed(self.messages) if m.get("role") == "user"),
                    "",
                )
                query_text = self._turn_rag_query or str(latest_user)
                if query_text.strip():
                    rag_hit = query_index(
                        self.rag_index,
                        query_text,
                        top_k=self.rag_top_k,
                        embed_model_path=self.rag_embed_model,
                        fallback_embed_model_path=self.model_path,
                    )
                    self.last_rag_sources = rag_hit.get("results", [])
                    if self.last_rag_sources:
                        self._turn_rag_prompt = format_rag_prompt(
                            str(latest_user), self.last_rag_sources
                        )
            prompt_tokens_hint = self._prepare_context_for_chat()
        except Exception:
            self._turn_rag_prompt = None
            self._turn_rag_query = None
            self.messages = saved_messages
            if rollback_tail:
                self.messages.extend(copy.deepcopy(rollback_tail))
            elif rollback_assistant is not None:
                self.messages.append(rollback_assistant)
            elif (
                pop_user_on_empty_error
                and self.messages
                and self.messages[-1].get("role") == "user"
            ):
                self.messages.pop()
            self._sync_active_branch()
            raise

        def _on_commit(reply: str) -> None:
            self.messages.append({"role": "assistant", "content": reply})
            self._sync_active_branch(touch=True)

        def _on_empty() -> None:
            if rollback_tail:
                self.messages.extend(copy.deepcopy(rollback_tail))
            elif rollback_assistant is not None:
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
                prompt_tokens_hint=prompt_tokens_hint,
            )
        finally:
            self._turn_rag_prompt = None
            self._turn_rag_query = None

    def stream_chat(
        self,
        user_message: str,
        *,
        rag_query: Optional[str] = None,
    ) -> Generator[str, None, None]:
        """Stream chat response token by token."""
        if self.llm is None:
            raise RuntimeError("Model is not loaded. Use /context <size> to reload.")

        self._turn_rag_query = rag_query
        self.messages.append({"role": "user", "content": user_message})
        yield from self._stream_current_messages(pop_user_on_empty_error=True)

    def regenerate_last(self) -> Generator[str, None, None]:
        """Drop the last assistant response and regenerate from the last user message."""
        if self.llm is None:
            raise RuntimeError("Model is not loaded. Use /context <size> to reload.")

        self._ensure_system_message()
        start_idx = 1 if (self.messages and self.messages[0].get("role") == "system") else 0
        if len(self.messages) <= start_idx:
            raise ValueError("No conversation turn to regenerate")

        # Locate the user prompt owning the trailing turn without mutating
        # history, so a failed regeneration leaves messages intact. Trailing
        # persisted tool exchanges / trim tombstones after that prompt are
        # dropped before regenerating.
        prompt_idx: Optional[int] = None
        for idx in range(len(self.messages) - 1, start_idx - 1, -1):
            entry = self.messages[idx]
            role = entry.get("role")
            if role == "user" and not str(entry.get("content") or "").startswith(
                "[Context trimmed:"
            ):
                prompt_idx = idx
                break
            if role in ("assistant", "tool"):
                continue
            break
        if prompt_idx is None:
            raise ValueError("No user message to regenerate from")
        rollback_tail = copy.deepcopy([dict(m) for m in self.messages[prompt_idx + 1 :]])
        del self.messages[prompt_idx + 1 :]

        return self._stream_current_messages(
            pop_user_on_empty_error=False,
            rollback_tail=rollback_tail or None,
        )

    def undo_turns(self, count: int = 1) -> int:
        """Remove up to `count` trailing turns without touching the system prompt."""
        if count <= 0:
            raise ValueError("Undo count must be a positive integer")

        self._ensure_system_message()
        start_idx = 1 if (self.messages and self.messages[0].get("role") == "system") else 0
        removed = 0
        for _ in range(count):
            if len(self.messages) <= start_idx:
                break
            removed_any = False
            # Trailing assistant/tool run: final reply plus any persisted
            # tool exchanges belonging to this turn.
            while (
                len(self.messages) > start_idx
                and self.messages[-1].get("role") in ("assistant", "tool")
            ):
                self.messages.pop()
                removed_any = True
            if (
                len(self.messages) > start_idx
                and self.messages[-1].get("role") == "user"
                and str(self.messages[-1].get("content") or "").startswith(
                    "[Context trimmed:"
                )
            ):
                self.messages.pop()
                removed_any = True
            if len(self.messages) > start_idx and self.messages[-1].get("role") == "user":
                self.messages.pop()
                removed_any = True
            if not removed_any:
                break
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
        """Revise a 1-based message entry and prepare downstream turn regeneration/replay."""
        if not self.messages:
            raise ValueError("Conversation history is empty")
        if index < 1 or index > len(self.messages):
            raise ValueError(f"Message index must be between 1 and {len(self.messages)}")
        cleaned = new_content.strip()
        if not cleaned:
            raise ValueError("Edited message content cannot be empty")

        pos = index - 1
        role = str(self.messages[pos].get("role", ""))
        rollback_messages = copy.deepcopy([dict(m) for m in self.messages])

        if role == "system":
            self.set_system_prompt(cleaned)
            return {
                "mode": "updated",
                "role": "system",
                "rollback_messages": rollback_messages,
                "replay_prompts": [],
            }

        if role == "tool" or self.messages[pos].get("tool_calls"):
            raise ValueError(
                "Cannot edit a tool-call message; edit the preceding user prompt instead"
            )

        if role == "user":
            if self.llm is None:
                raise RuntimeError("Model is not loaded. Use /context <size> to reload.")
            do_replay = bool(replay_downstream) if replay_downstream is not None else False
            downstream = (
                [
                    str(m.get("content", ""))
                    for m in self.messages[pos + 1 :]
                    if m.get("role") == "user"
                    and not str(m.get("content") or "").startswith("[Context trimmed:")
                ]
                if do_replay
                else []
            )
            self.messages = copy.deepcopy([dict(m) for m in self.messages[: pos + 1]])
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
                    and not str(m.get("content") or "").startswith("[Context trimmed:")
                ]
                if do_replay
                else []
            )
            self.messages = copy.deepcopy([dict(m) for m in self.messages[: pos + 1]])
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

        cache = getattr(self, "_special_tokens_cache", None)
        if cache is None:
            cache = {}
            self._special_tokens_cache = cache
        llm_id = id(self.llm)
        if llm_id in cache:
            return cache[llm_id]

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

            raw = safe_detokenize(self.llm, [token_id], special=True)
            if isinstance(raw, bytes):
                return raw.decode("utf-8", errors="replace")
            return ""

        result = (_token_text("token_bos"), _token_text("token_eos"))
        cache[llm_id] = result
        return result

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

        prepared = self._prepare_outbound_messages(
            messages, for_counting=True, record_notice=False
        )
        formatted_prompt, exact, _ = self._format_messages_with_active_template(prepared)

        if formatted_prompt is None:
            formatted_prompt = "\n".join(
                f"{m.get('role', 'user')}: {m.get('content', '')}" for m in prepared
            )
            exact = False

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
        self._ensure_system_message()
        return self._count_messages_tokens(self._build_messages())

    def clear_history(self) -> None:
        """Clear conversation history, keeping system prompt if set."""
        if self.system_prompt:
            self.messages = [{"role": "system", "content": self.system_prompt}]
        else:
            self.messages = []
        self.last_context_notice = None
        self.last_prompt_notice = None
        self.last_stats = None
        self.last_rag_sources = []
        self._turn_rag_prompt = None
        self._turn_rag_query = None
        self.pending_attachments.clear()
        self._reset_native_kv_cache()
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
            "ctx_warn_pct": self.ctx_warn_pct,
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
            self.llm.set_seed(self.seed if self.seed >= 0 else get_default_seed())
        return self.seed

    def _apply_runtime_threads(self) -> None:
        """Update llama.cpp thread counts on an active native context when applicable."""
        if self.llm is not None and isinstance(self.llm, _REAL_LLAMA_CLS):
            cpu = available_cpu_count()
            n_threads = self.threads or max(cpu // 2, 1)
            n_threads_batch = self.threads_batch or (self.threads or cpu)
            set_context_threads(self.llm, n_threads, n_threads_batch)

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

    def set_batch_size(self, value: int) -> int:
        """Set prompt batch size (n_batch) and reload the model when it changes."""
        if value <= 0:
            raise ValueError("Batch size must be a positive integer")
        target = int(value)
        if target != self.batch_size:
            self._reload(self.model_path, self.ctx_size, batch_size=target)
        return self.batch_size

    def set_ubatch_size(self, value: int) -> int:
        """Set physical micro-batch size (n_ubatch) and reload the model when it changes."""
        if value <= 0:
            raise ValueError("Micro-batch size must be a positive integer")
        target = int(value)
        if target != self.ubatch_size:
            self._reload(self.model_path, self.ctx_size, ubatch_size=target)
        return self.ubatch_size

    def set_mlock(self, value: bool) -> bool:
        """Set model-weight RAM locking and reload the model when it changes."""
        target = bool(value)
        if target != self.mlock:
            self._reload(self.model_path, self.ctx_size, mlock=target)
        return self.mlock

    def set_numa(self, value: str) -> str:
        """Set the NUMA policy and reload the model when it changes."""
        target = _normalize_numa(value)
        if target != self.numa:
            self._reload(self.model_path, self.ctx_size, numa=target)
        return self.numa

    def complete(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        *,
        stop: Optional[List[str]] = None,
        response_format: Optional[dict] = None,
        grammar: Any = None,
    ) -> Generator[str, None, None]:
        """Single-shot chat completion respecting system_prompt, char_prompt, and sampling params."""
        if self.llm is None:
            raise RuntimeError("Model is not loaded.")

        self.last_prompt_notice = None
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
            budget = self._prompt_budget(effective_max_tokens)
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
            prompt_tokens_hint=token_info["used"],
        )

    def _execute_local_tool(self, name: str, arguments: Dict[str, Any], root: Path) -> str:
        """Execute a local sandbox tool (approval handled by the caller).

        Kept as a thin bridge on ``ChatSession`` so ``clichat.chat.execute_local_tool``
        remains the single executable name that tests can patch.
        """
        return execute_local_tool(name, arguments, root=root)

    def __del__(self) -> None:
        """Cleanup."""
        self._close_llm()
