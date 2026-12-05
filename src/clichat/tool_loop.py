"""Tool-calling loop (ToolLoopMixin).

Extracted from ``chat.py``: multi-round local tool execution with per-call
approval, RAG-assisted chat turns, and single-shot tool completion.

``_run_tool_loop`` invokes ``self._execute_local_tool(...)`` (defined on
``ChatSession`` in ``chat.py``) rather than importing ``execute_local_tool``
directly. This keeps the module free of a circular ``chat`` import while still
resolving the tool executor through the ``clichat.chat`` module namespace, so
``@patch("clichat.chat.execute_local_tool")`` continues to intercept execution.
"""

import copy
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Optional

from .context_window import ContextOverflowError
from .parsers import CONTINUE_NUDGE, ToolLoopDetector, looks_unfinished
from .rag import format_rag_prompt, query_index
from .tools import (
    TOOL_NAMES,
    TOOL_SCHEMAS,
    build_tool_fallback_instructions,
    collect_response_with_tool_calls,
    model_supports_native_tools,
    sanitize_untrusted_tool_output,
)


class ToolLoopMixin:
    """Mixin with approval-gated local tool loops on top of ChatSession state."""

    # -- internal execution bridge (implemented by ChatSession) ---------------

    def _execute_local_tool(self, name: str, arguments: Dict[str, Any], root: Path) -> str:
        """Execute a local sandbox tool. Provided by ChatSession so the loop
        can resolve the executor through the ``clichat.chat`` namespace."""
        raise NotImplementedError

    # -- core loop ------------------------------------------------------------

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
        max_rounds: int = 50,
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
        budget = self._prompt_budget(max_tokens)
        last_prompt_tokens: Optional[int] = None

        # Tool loop detector (H4a)
        loop_detector = ToolLoopDetector()

        nudges = 0
        for _ in range(max_rounds):
            self._trim_tool_loop_context(convo, budget)
            outbound = self._prepare_outbound_messages(convo, record_notice=True)
            try:
                last_prompt_tokens = self._count_messages_tokens(convo)["used"]
            except Exception:
                last_prompt_tokens = None
            kwargs: Dict[str, Any] = {
                "messages": outbound,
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
                if (len(convo) > len(working_messages) and nudges < 3
                        and (not text.strip() or looks_unfinished(text))):
                    nudges += 1
                    if text.strip():
                        convo.append({"role": "assistant", "content": text})
                    convo.append({"role": "user", "content": CONTINUE_NUDGE})
                    continue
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

            round_call_sigs: List[str] = []
            for tc in calls:
                name = str(tc.get("name") or "").strip()
                args = tc.get("arguments") if isinstance(tc.get("arguments"), dict) else {}
                if name not in TOOL_NAMES:
                    approved = False
                    output = f"Tool error: Unknown local tool: {name}"
                else:
                    approved = False
                    if callable(approval_fn):
                        try:
                            approved = approval_fn(name, copy.deepcopy(args)) is True
                        except KeyboardInterrupt:
                            raise
                        except Exception:
                            approved = False
                    if approved:
                        try:
                            output = self._execute_local_tool(name, args, root=sandbox_root)
                        except Exception as e:
                            output = f"Tool error: {e}"
                    else:
                        output = "Tool execution denied by user."

                if on_tool_result is not None:
                    on_tool_result(name, approved, output)

                # Record call for loop detection (H4a)
                call_sig = f"{name}:{json.dumps(args, sort_keys=True, default=str)}"
                outcome_hash = hashlib.md5(output.encode()).hexdigest()[:16]
                round_call_sigs.append(call_sig)
                loop_detector.record_call(call_sig, outcome_hash)

                # Stage 1: Warning
                warning = loop_detector.check_warning()
                if warning:
                    output = f"{output}\n\n{warning}"

                # Stage 2: Circuit breaker
                if loop_detector.check_circuit_breaker():
                    output = (
                        f"{output}\n\n[Loop detected: circuit breaker triggered. "
                        f"Stopping tool execution and summarizing progress.]"
                    )
                    final_text = output
                    break

                convo.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "name": name,
                    "content": sanitize_untrusted_tool_output(output),
                })

            # Record round signature for cycle detection
            if round_call_sigs:
                loop_detector.record_round(tuple(round_call_sigs))

            if final_text:
                break

        if not final_text and len(convo) > len(working_messages):
            # Finalize cleanly without tools if max_rounds ended on tool output.
            self._trim_tool_loop_context(convo, budget)
            convo.append({
                "role": "user",
                "content": "Provide your final answer now using only the tool results gathered above.",
            })
            outbound = self._prepare_outbound_messages(convo, record_notice=True)
            try:
                last_prompt_tokens = self._count_messages_tokens(convo)["used"]
            except Exception:
                last_prompt_tokens = None
            final_kwargs: Dict[str, Any] = {
                "messages": outbound,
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
                final_kwargs["stop"] = list(stop)
            if response_format is not None:
                final_kwargs["response_format"] = response_format
            if grammar is not None:
                final_kwargs["grammar"] = grammar
            raw_final = self.llm.create_chat_completion(**final_kwargs)
            final_text, _ = collect_response_with_tool_calls(raw_final)

        if final_text:
            t_end = time.perf_counter()
            self._record_stats(
                final_text,
                max(1, len(final_text) // 4),
                t_start,
                t_end,
                t_end,
                prompt_tokens=last_prompt_tokens,
            )
        return final_text

    # -- public entry points ---------------------------------------------------

    def chat_with_tools(
        self,
        user_message: str,
        *,
        approval_fn: Callable[[str, Dict[str, Any]], bool],
        tools_root: Optional[Path] = None,
        on_tool_result: Optional[Callable[[str, bool, str], None]] = None,
        rag_query: Optional[str] = None,
    ) -> str:
        """Execute an interactive chat turn with opt-in, approval-gated local tools."""
        if self.llm is None:
            raise RuntimeError("Model is not loaded. Use /context <size> to reload.")

        saved_messages = copy.deepcopy([dict(m) for m in self.messages])
        self.last_rag_sources = []
        self._turn_rag_prompt = None
        self._turn_rag_query = rag_query
        self.messages.append({"role": "user", "content": user_message})
        try:
            if self.rag_enabled and self.rag_index:
                query_text = self._turn_rag_query or user_message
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
            self._turn_rag_query = None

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