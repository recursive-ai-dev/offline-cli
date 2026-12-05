"""Context window management (ContextWindowMixin).

Extracted from ``chat.py``: context overflow exception, prompt headroom/budget
calculation, local summarization/compaction, oldest-turn trimming, context
preparation for chat, and tool-loop context trimming.
"""

from typing import List, Optional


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
        """Drop the oldest non-system turn without touching system prompt or protected tail."""
        self._ensure_system_message()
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

    def _trim_tool_loop_context(self, convo: List[dict], budget: int) -> None:
        """
        Keep tool-loop messages inside budget without ever dropping system or initial user prompt.

        Trims oldest intermediate assistant(tool_call) + tool/user(tool result) exchanges.
        """
        protected_prefix = 1 if (convo and convo[0].get("role") == "system") else 0
        # Also protect the initial user prompt right after system.
        if protected_prefix < len(convo) and convo[protected_prefix].get("role") == "user":
            protected_prefix += 1

        while len(convo) > protected_prefix + 2:
            info = self._count_messages_tokens(convo)
            if info["used"] <= budget:
                return
            if self.ctx_policy == "error":
                raise ContextOverflowError(
                    f"Tool loop uses {info['used']} tokens, exceeding budget of {budget} "
                    f"(ctx_size={self.ctx_size})"
                )
            # Drop oldest intermediate assistant + following tool/user result entries.
            del convo[protected_prefix]
            while protected_prefix < len(convo):
                entry = convo[protected_prefix]
                role = entry.get("role")
                if role != "tool" and not (
                    role == "user"
                    and str(entry.get("content", "")).startswith("[Tool result:")
                ):
                    break
                del convo[protected_prefix]

        final_info = self._count_messages_tokens(convo)
        if final_info["used"] >= self.ctx_size or (
            self.ctx_policy == "error" and final_info["used"] > budget
        ):
            raise ContextOverflowError(
                f"Prompt uses {final_info['used']} tokens, exceeding context window of "
                f"{self.ctx_size} tokens"
            )
