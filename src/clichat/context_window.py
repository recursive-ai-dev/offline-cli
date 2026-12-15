"""Context window management (ContextWindowMixin).

Extracted from ``chat.py``: context overflow exception, prompt headroom/budget
calculation, local summarization/compaction, oldest-turn trimming, context
preparation for chat, and tool-loop context trimming.
"""

import hashlib
import json
import re
from typing import List, Optional

from .parsers import (
    CONTINUE_NUDGE,
    TOOL_TRANSCRIPT_SCAFFOLD_KEY,
    _is_transcript_scaffold,
)


class ContextOverflowError(ValueError):
    """Raised when prompt tokens exceed the active context window policy."""

class ContextWindowMixin:
    """Mixin with context headroom/budget, local compaction, and turn trimming."""

    def _output_headroom(self) -> int:
        """Return token headroom reserved for assistant generation."""
        if self.max_tokens is not None and self.max_tokens > 0:
            if self.max_tokens < self.ctx_size:
                return self.max_tokens
            return max(1, self.ctx_size // 4)
        return min(512, max(1, self.ctx_size // 4))

    def _prompt_budget(self, max_tokens_override: Optional[int] = None) -> int:
        """Return target prompt token budget leaving room for assistant output."""
        if max_tokens_override is not None and max_tokens_override > 0:
            headroom = (
                max_tokens_override
                if max_tokens_override < self.ctx_size
                else max(1, self.ctx_size // 4)
            )
        else:
            headroom = self._output_headroom()
        return max(1, self.ctx_size - headroom)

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
            parts: List[str] = []
            for m in items:
                text = str(m.get("content") or "")
                if m.get("tool_calls"):
                    rendered = json.dumps(m["tool_calls"], default=str)[:2000]
                    text = f"{text}\n{rendered}" if text else rendered
                parts.append(f"{m.get('role', 'user').capitalize()}: {text}")
            return "\n\n".join(parts)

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

        chunks: List[List[dict]] = []
        current_chunk: List[dict] = []
        for msg in messages_to_summarize:
            candidate = [*current_chunk, msg]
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
        """Summarize earlier non-system turns locally into a condensed context block."""
        if self.llm is None:
            raise RuntimeError("Model is not loaded. Use /context <size> to reload.")

        self._ensure_system_message()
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
        elif exclude_trailing_user or len(non_system) >= 2:
            kept = []
            to_compact = non_system
        else:
            return None

        if not to_compact:
            return None

        # A kept tail sliced mid-turn must not start with orphan tool/assistant
        # messages whose user prompt was compacted away; move them into
        # to_compact so nothing is silently lost and role alternation stays valid.
        while kept and (
            kept[0].get("role") != "user"
            or str(kept[0].get("content") or "").startswith("[Context trimmed:")
        ):
            to_compact.append(kept.pop(0))

        if (
            exclude_trailing_user
            and len(to_compact) == 2
            and str(to_compact[0].get("content", "")).startswith("[Summary]\n")
        ):
            return None

        tokens_before = self.count_tokens()["used"]
        summary = self._summarize_messages_local(to_compact, instructions=instructions)

        system_prefix = [dict(self.messages[0])] if start_idx == 1 else []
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
        self._ensure_system_message()
        self._sync_active_branch(touch=True)
        tokens_after = self.count_tokens()["used"]
        return {
            "summarized_messages": len(to_compact),
            "tokens_before": tokens_before,
            "tokens_after": tokens_after,
            "summary": summary,
        }

    def _drop_oldest_turn(self, *, protect_last: int = 1) -> bool:
        """Drop the oldest non-system turn without touching system prompt or protected tail.

        Exchange-aware: a turn is the leading user prompt plus every
        following assistant/tool message (persisted tool exchanges, trim
        tombstones, final reply) up to the next user prompt, so dropping a
        tool turn never orphans its tool results.
        """
        self._ensure_system_message()
        start_idx = 1 if (self.messages and self.messages[0].get("role") == "system") else 0
        if len(self.messages) - max(0, protect_last) <= start_idx:
            return False

        del self.messages[start_idx]
        while start_idx < len(self.messages) - max(0, protect_last):
            nxt = self.messages[start_idx]
            role = nxt.get("role")
            if role in ("assistant", "tool"):
                del self.messages[start_idx]
                continue
            if role == "user" and str(nxt.get("content") or "").startswith(
                "[Context trimmed:"
            ):
                del self.messages[start_idx]
                continue
            break
        return True

    def _prepare_context_for_chat(self) -> int:
        """Enforce ctx_policy before inference when prompt tokens exceed headroom.

        Returns the final prompt token count so streaming callers can reuse
        it for stats instead of re-tokenizing the whole prompt.
        """
        self.last_context_notice = None
        self.last_prompt_notice = None
        self._ensure_system_message()
        info = self.count_tokens()
        used = info["used"]
        budget = self._prompt_budget()

        if used <= budget:
            warn_pct = getattr(self, "ctx_warn_pct", 85)
            try:
                warn_pct = max(1, min(100, int(warn_pct)))
            except (TypeError, ValueError):
                warn_pct = 85
            if used >= (budget * warn_pct) // 100:
                self.last_context_notice = (
                    f"Context near limit ({used}/{self.ctx_size} tokens; "
                    f"{self.ctx_size - used} remaining for generation)"
                )
            return used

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
        elif used > budget:
            self.last_context_notice = (
                f"Context near limit ({used}/{self.ctx_size} tokens; "
                f"{self.ctx_size - used} remaining for generation)"
            )
        return used

    def _estimate_message_tokens(self, msg: dict) -> int:
        """Approximate token count for one message, cached per session.

        Used only to decide how many exchanges to drop during tool-loop
        trimming; exact template-aware counting still gates the result.
        """
        cache = getattr(self, "_msg_token_cache", None)
        if cache is None:
            cache = {}
            self._msg_token_cache = cache
        elif len(cache) > 5000:
            cache.clear()
        content = msg.get("content")
        parts = [str(msg.get("role", "")), content if isinstance(content, str) else ""]
        if msg.get("tool_calls"):
            parts.append(json.dumps(msg["tool_calls"], sort_keys=True, default=str))
        key_text = "\n".join(parts)
        key = hashlib.sha256(key_text.encode("utf-8", errors="ignore")).hexdigest()
        cached = cache.get(key)
        if cached is not None:
            return cached
        count = self._count_text_tokens(key_text, add_bos=False, special=False)
        if count is None:
            count = max(1, (len(key_text) + 3) // 4)
        cache[key] = count
        return count

    def _trim_tool_loop_context(self, convo: List[dict], budget: int) -> None:
        """
        Keep tool-loop messages inside budget without ever dropping system or initial user prompt.

        Trims oldest intermediate assistant(tool_call) + tool/user(tool result) exchanges,
        leaving a tombstone note so the model knows earlier exchanges were omitted
        (instead of silently re-reading files it already saw). Token accounting is
        estimate-guided with cached per-message counts, with exact template-aware
        recounts only at the end (and correction passes if estimates undershot).
        The final exact count is stashed on ``self._last_trim_token_count`` for callers.
        """
        sys_prefix = 1 if (convo and convo[0].get("role") == "system") else 0
        # Locate the active turn's user prompt (tagged by tool loops, or the
        # last non-scaffold user message for direct callers). In multi-turn
        # chats, earlier turns before active_user_idx are trimmed whole first so
        # the current turn's user prompt is never dropped before older turns.
        active_user_idx: Optional[int] = None
        for idx in range(len(convo) - 1, sys_prefix - 1, -1):
            if convo[idx].get("_clichat_turn_start"):
                active_user_idx = idx
                break
        if active_user_idx is None:
            for idx in range(len(convo) - 1, sys_prefix - 1, -1):
                entry = convo[idx]
                if entry.get("role") == "user" and not _is_transcript_scaffold(entry):
                    active_user_idx = idx
                    break

        protected_prefix = (active_user_idx + 1) if active_user_idx is not None else sys_prefix
        # An existing tombstone from an earlier trim round is protected too.
        tombstone_idx: Optional[int] = None
        if protected_prefix < len(convo):
            first = convo[protected_prefix]
            if str(first.get("content", "")).startswith("[Context trimmed:"):
                tombstone_idx = protected_prefix
                protected_prefix += 1

        def is_exchange_tail(entry: dict) -> bool:
            role = entry.get("role")
            if role == "tool":
                return True
            if role == "user":
                content = str(entry.get("content", ""))
                return content.startswith("[Tool result:") or content == CONTINUE_NUDGE
            return False

        def drop_oldest_prior_turn() -> int:
            """Drop the oldest prior conversation turn before active_user_idx."""
            nonlocal active_user_idx, tombstone_idx, protected_prefix
            if active_user_idx is None or active_user_idx <= sys_prefix:
                return 0
            freed = self._estimate_message_tokens(convo[sys_prefix])
            del convo[sys_prefix]
            removed = 1
            while sys_prefix < active_user_idx - removed:
                nxt = convo[sys_prefix]
                role = nxt.get("role")
                if role in ("assistant", "tool") or (
                    role == "user" and _is_transcript_scaffold(nxt)
                ):
                    freed += self._estimate_message_tokens(nxt)
                    del convo[sys_prefix]
                    removed += 1
                    continue
                break
            active_user_idx -= removed
            protected_prefix -= removed
            if tombstone_idx is not None:
                tombstone_idx -= removed
            return freed

        def drop_oldest_exchange() -> int:
            """Delete the exchange at protected_prefix; return estimated tokens freed (0 if none)."""
            if len(convo) <= protected_prefix:
                return 0
            freed = self._estimate_message_tokens(convo[protected_prefix])
            del convo[protected_prefix]
            while protected_prefix < len(convo) and is_exchange_tail(convo[protected_prefix]):
                freed += self._estimate_message_tokens(convo[protected_prefix])
                del convo[protected_prefix]
            return freed

        def set_tombstone(total: int) -> None:
            nonlocal tombstone_idx, protected_prefix
            text = (
                f"[Context trimmed: {total} earlier tool exchange(s) "
                f"omitted to fit the context window.]"
            )
            if tombstone_idx is not None:
                convo[tombstone_idx] = {
                    **convo[tombstone_idx],
                    "content": text,
                    TOOL_TRANSCRIPT_SCAFFOLD_KEY: True,
                }
            else:
                convo.insert(
                    protected_prefix,
                    {
                        "role": "user",
                        "content": text,
                        TOOL_TRANSCRIPT_SCAFFOLD_KEY: True,
                    },
                )
                tombstone_idx = protected_prefix
                protected_prefix += 1

        exact_used = self._count_messages_tokens(convo)["used"]
        self._last_trim_token_count = exact_used
        if exact_used <= budget:
            return
        if self.ctx_policy == "error":
            raise ContextOverflowError(
                f"Tool loop uses {exact_used} tokens, exceeding budget of {budget} "
                f"(ctx_size={self.ctx_size})"
            )

        total_dropped = 0
        if tombstone_idx is not None:
            m = re.search(r"(\d+) earlier", str(convo[tombstone_idx].get("content", "")))
            if m:
                total_dropped = int(m.group(1))

        # Estimate-guided pass: drop prior turns first, then intra-turn exchanges
        # (reserving ~24 tokens for the tombstone note when first created).
        estimated = exact_used
        while estimated > budget:
            freed_prior = drop_oldest_prior_turn()
            if freed_prior:
                estimated -= freed_prior
                continue
            freed = drop_oldest_exchange()
            if not freed:
                break
            total_dropped += 1
            estimated -= freed
            if total_dropped == 1 and tombstone_idx is None:
                estimated += 24

        if total_dropped:
            set_tombstone(total_dropped)

        # Exact correction passes (estimates ignore template overhead).
        exact_used = self._count_messages_tokens(convo)["used"]
        while exact_used > budget:
            if drop_oldest_prior_turn():
                exact_used = self._count_messages_tokens(convo)["used"]
                continue
            freed = drop_oldest_exchange()
            if not freed:
                break
            total_dropped += 1
            set_tombstone(total_dropped)
            exact_used = self._count_messages_tokens(convo)["used"]

        # Last-resort safeguard: if dropping all prior turns and exchanges still
        # leaves exact_used >= ctx_size solely because of the tombstone note,
        # remove the tombstone and recount before failing the turn.
        if exact_used >= self.ctx_size and tombstone_idx is not None:
            del convo[tombstone_idx]
            tombstone_idx = None
            protected_prefix -= 1
            exact_used = self._count_messages_tokens(convo)["used"]

        self._last_trim_token_count = exact_used
        if exact_used >= self.ctx_size or (
            self.ctx_policy == "error" and exact_used > budget
        ):
            raise ContextOverflowError(
                f"Prompt uses {exact_used} tokens, exceeding context window of "
                f"{self.ctx_size} tokens"
            )
