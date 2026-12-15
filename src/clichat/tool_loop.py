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
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .context_window import ContextOverflowError
from .parsers import (
    CONTINUE_NUDGE,
    TOOL_OUTPUT_CHAR_LIMIT,
    TOOL_TRANSCRIPT_SCAFFOLD_KEY,
    ToolLoopDetector,
    cap_tool_output,
    collect_streamed_tool_response,
    extract_retained_tool_transcript,
    looks_unfinished,
    template_opens_thinking,
    validate_tool_arguments,
)
from .rag import format_rag_prompt, query_index
from .tools import (
    TOOL_NAMES,
    TOOL_SCHEMAS,
    build_tool_fallback_instructions,
    model_supports_native_tools,
    parse_tool_calls_from_text,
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
        cancel_event: Optional[threading.Event] = None,
        time_budget_s: Optional[float] = None,
        on_thinking_delta: Optional[Callable[[str], None]] = None,
        on_content_delta: Optional[Callable[[str], None]] = None,
        transcript_out: Optional[List[dict]] = None,
    ) -> str:
        """Run a multi-turn local tool-calling loop with explicit per-call user approval.

        When ``transcript_out`` (a list) is supplied, the bounded persisted
        tool-exchange slice of this turn is extended into it just before
        returning, so interactive callers can retain what the tools did in
        session history; single-shot callers leave it ``None``.

        Mirrors the TUI agent loop: shared streaming collector (reasoning
        split + native tool-call assembly), ``args_error``/schema-validation
        feedback instead of empty-args execution, per-result output capping,
        loop-detector circuit-breaker with a clean finalize pass, optional
        cancellation/time budget, and partial-commit (stop note) on mid-turn
        context overflow rather than rolling back the whole turn.
        """
        if self.llm is None:
            raise RuntimeError("Cannot run tool loop: no model is loaded")
        native_tools = model_supports_native_tools(self.llm)
        sandbox_root = (tools_root or self.tools_root).expanduser().resolve()
        convo = [dict(m) for m in working_messages]

        if not native_tools:
            tool_note = build_tool_fallback_instructions()
            if convo and convo[0].get("role") == "system":
                convo[0] = {**convo[0], "content": f"{convo[0]['content']}\n\n{tool_note}"}
            else:
                convo.insert(0, {"role": "system", "content": tool_note})

        metadata = getattr(self.llm, "metadata", None)
        tmpl = self._resolve_chat_template(metadata) if isinstance(metadata, dict) else None
        opens_thinking = template_opens_thinking(tmpl)

        # Mark the current turn's user prompt so transcript_start stays exact
        # even if _trim_tool_loop_context drops earlier turns from convo.
        turn_user_idx = next(
            (i for i in range(len(convo) - 1, -1, -1) if convo[i].get("role") == "user"),
            None,
        )
        if turn_user_idx is not None:
            convo[turn_user_idx] = {**convo[turn_user_idx], "_clichat_turn_start": True}
        initial_convo_len = len(convo)

        t_start = time.perf_counter()
        deadline = t_start + time_budget_s if time_budget_s else None
        t_first: Optional[float] = None
        final_text = ""
        budget = self._prompt_budget(max_tokens)
        last_prompt_tokens: Optional[int] = None

        # Tool loop detector (H4a)
        loop_detector = ToolLoopDetector()

        nudges = 0
        halt_reason: Optional[str] = None
        overflowed = False
        for _ in range(max_rounds):
            if cancel_event is not None and cancel_event.is_set():
                break
            if deadline is not None and time.perf_counter() >= deadline:
                halt_reason = "time_budget"
                break
            try:
                self._trim_tool_loop_context(convo, budget)
            except ContextOverflowError as exc:
                overflowed = True
                final_text = f"[Stopped: context limit reached during tool execution. {exc}]"
                break
            last_prompt_tokens = getattr(self, "_last_trim_token_count", None)
            if last_prompt_tokens is None:
                try:
                    last_prompt_tokens = self._count_messages_tokens(convo)["used"]
                except Exception:
                    last_prompt_tokens = None
            outbound = self._prepare_outbound_messages(convo, record_notice=True)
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
            collected = collect_streamed_tool_response(
                raw_resp,
                initial_in_thinking=opens_thinking,
                on_thinking_delta=on_thinking_delta,
                on_content_delta=on_content_delta,
                cancel_event=cancel_event,
                allowed_tool_names=TOOL_NAMES,
            )
            if collected.first_token_at is not None and t_first is None:
                t_first = collected.first_token_at
            if collected.cancelled:
                final_text = collected.visible.strip()
                break

            text = collected.visible
            calls = collected.calls
            if not calls and text:
                cleaned_text, text_calls = parse_tool_calls_from_text(text)
                if text_calls:
                    text = cleaned_text
                    calls = text_calls

            if not calls:
                if (len(convo) > len(working_messages) and nudges < 3
                        and (not text.strip() or looks_unfinished(text))):
                    nudges += 1
                    if text.strip():
                        convo.append({"role": "assistant", "content": text})
                    convo.append({
                        "role": "user", "content": CONTINUE_NUDGE,
                        TOOL_TRANSCRIPT_SCAFFOLD_KEY: True,
                    })
                    continue
                final_text = text.strip()
                break

            if native_tools:
                convo.append({
                    "role": "assistant",
                    "content": text.strip() or None,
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

                if halt_reason is not None:
                    approved = False
                    output = f"[Tool skipped: {halt_reason} stopped tool execution.]"
                elif cancel_event is not None and cancel_event.is_set():
                    halt_reason = "cancelled"
                    approved = False
                    output = "[Tool skipped: turn cancelled.]"
                elif deadline is not None and time.perf_counter() >= deadline:
                    halt_reason = "time_budget"
                    approved = False
                    output = "[Tool skipped: time budget exhausted.]"
                elif name not in TOOL_NAMES:
                    approved = False
                    output = f"Tool error: Unknown local tool: {name}"
                elif tc.get("args_error"):
                    approved = False
                    output = (f"Tool error: arguments for '{name}' {tc['args_error']} "
                              "Re-issue the call with valid JSON arguments.")
                elif validation_error := validate_tool_arguments(name, args, TOOL_SCHEMAS):
                    approved = False
                    output = (f"Tool error: arguments for '{name}' {validation_error}. "
                              "Re-issue the call with corrected arguments.")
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

                output = cap_tool_output(
                    output, limit=min(TOOL_OUTPUT_CHAR_LIMIT, max(1000, budget * 2))
                )

                if on_tool_result is not None:
                    on_tool_result(name, approved, output)

                # Record call for loop detection (H4a)
                call_sig = f"{name}:{json.dumps(args, sort_keys=True, default=str)}"
                outcome_hash = hashlib.sha256(
                    output.encode("utf-8", errors="replace")
                ).hexdigest()[:16]
                round_call_sigs.append(call_sig)
                loop_detector.record_call(call_sig, outcome_hash)

                # Stage 1: Warning
                warning = loop_detector.check_warning()
                if warning:
                    output = f"{output}\n\n{warning}"

                # Stage 2: Circuit breaker (finalize pass below summarizes)
                if halt_reason is None and loop_detector.check_circuit_breaker():
                    output = (
                        f"{output}\n\n[Loop detected: circuit breaker triggered. "
                        f"Stopping tool execution and summarizing progress.]"
                    )
                    halt_reason = "loop_detected"

                convo.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "name": name,
                    "content": sanitize_untrusted_tool_output(output),
                })

            # Record round signature for multi-step cycle detection (period=2/3)
            if round_call_sigs:
                loop_detector.record_round(tuple(round_call_sigs))
                if halt_reason is None:
                    if loop_detector.check_circuit_breaker():
                        if convo and convo[-1].get("role") == "tool":
                            convo[-1]["content"] = (
                                f"{convo[-1]['content']}\n\n"
                                "[Loop detected: circuit breaker triggered. "
                                "Stopping tool execution and summarizing progress.]"
                            )
                        halt_reason = "loop_detected"
                    else:
                        round_warning = loop_detector.check_warning()
                        if (
                            round_warning
                            and convo
                            and convo[-1].get("role") == "tool"
                            and "[Loop warning:" not in str(convo[-1].get("content", ""))
                        ):
                            convo[-1]["content"] = (
                                f"{convo[-1]['content']}\n\n{round_warning}"
                            )

            if halt_reason is not None:
                break

        if (
            not final_text
            and not overflowed
            and not (cancel_event is not None and cancel_event.is_set())
            and (len(convo) > initial_convo_len or halt_reason is not None)
        ):
            # Finalize cleanly without tools if max_rounds/halt ended on tool output.
            convo.append({
                "role": "user",
                "content": "Provide your final answer now using only the tool results gathered above.",
                TOOL_TRANSCRIPT_SCAFFOLD_KEY: True,
            })
            try:
                self._trim_tool_loop_context(convo, budget)
            except ContextOverflowError as exc:
                overflowed = True
                final_text = f"[Stopped: context limit reached during tool execution. {exc}]"
            if not overflowed:
                last_prompt_tokens = getattr(self, "_last_trim_token_count", None)
                outbound = self._prepare_outbound_messages(convo, record_notice=True)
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
                collected_final = collect_streamed_tool_response(
                    raw_final,
                    initial_in_thinking=opens_thinking,
                    on_thinking_delta=on_thinking_delta,
                    on_content_delta=on_content_delta,
                    cancel_event=cancel_event,
                    allowed_tool_names=TOOL_NAMES,
                )
                final_text = collected_final.visible.strip()

        if (
            not final_text
            and not overflowed
            and halt_reason != "cancelled"
            and not (cancel_event is not None and cancel_event.is_set())
            and (len(convo) > initial_convo_len or halt_reason is not None)
        ):
            # Finalize produced nothing (empty/tool-only reply): commit a
            # stop-note (mirroring agent_runner) instead of a blank reply
            # that would roll back the whole tool transcript. Cancelled
            # turns stay empty by design; halt_reason None here means the
            # round budget ran out.
            final_text = {
                "loop_detected": "Stopped: repeated tool loop detected.",
                "time_budget": "Stopped: time budget exhausted.",
                None: "Reached maximum tool rounds.",
            }.get(halt_reason, "No response produced.")

        if transcript_out is not None:
            transcript_start = next(
                (i + 1 for i in range(len(convo) - 1, -1, -1) if convo[i].get("_clichat_turn_start")),
                next(
                    (i + 1 for i in range(len(convo) - 1, -1, -1) if convo[i].get("role") == "user"),
                    len(convo),
                ),
            )
            transcript_out.extend(
                extract_retained_tool_transcript(
                    convo,
                    start_index=transcript_start,
                    max_total_chars=max(2000, budget * 2),
                )
            )

        if final_text:
            t_end = time.perf_counter()
            self._record_stats(
                final_text,
                max(1, len(final_text) // 4),
                t_start,
                t_first if t_first is not None else t_end,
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
        cancel_event: Optional[threading.Event] = None,
        time_budget_s: Optional[float] = None,
        on_thinking_delta: Optional[Callable[[str], None]] = None,
        on_content_delta: Optional[Callable[[str], None]] = None,
    ) -> str:
        """Execute an interactive chat turn with opt-in, approval-gated local tools."""
        if self.llm is None:
            raise RuntimeError("Model is not loaded. Use /context <size> to reload.")

        saved_messages = copy.deepcopy([dict(m) for m in self.messages])
        self.last_rag_sources = []
        self._turn_rag_prompt = None
        self._turn_rag_query = rag_query
        self.messages.append({"role": "user", "content": user_message})
        transcript: List[dict] = []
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
                cancel_event=cancel_event,
                time_budget_s=time_budget_s,
                on_thinking_delta=on_thinking_delta,
                on_content_delta=on_content_delta,
                transcript_out=transcript,
            )
        except BaseException:
            # KeyboardInterrupt (e.g. Ctrl-C during approval) must roll back
            # exactly like other failures; otherwise a dangling user turn is
            # left in history and pending attachments look consumed.
            self.messages = saved_messages
            self._sync_active_branch()
            raise
        finally:
            self._turn_rag_prompt = None
            self._turn_rag_query = None

        if reply:
            self.messages.extend(transcript)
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
        cancel_event: Optional[threading.Event] = None,
        time_budget_s: Optional[float] = None,
        on_thinking_delta: Optional[Callable[[str], None]] = None,
        on_content_delta: Optional[Callable[[str], None]] = None,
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
            cancel_event=cancel_event,
            time_budget_s=time_budget_s,
            on_thinking_delta=on_thinking_delta,
            on_content_delta=on_content_delta,
        )
