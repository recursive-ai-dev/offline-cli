"""Streaming offline coding-agent loop built on top of ChatSession."""

import copy
import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .agent_tools import (
    AGENT_TOOL_NAMES,
    AGENT_TOOL_SCHEMAS,
    FileChangeRecord,
    build_agent_tool_fallback_instructions,
    execute_agent_tool,
    parse_agent_tool_calls_from_text,
    preview_tool_action,
)
from .chat import ChatSession
from .parsers import (
    StreamingReasoningParser,
    split_reasoning_and_content,
    template_opens_thinking,
    ToolLoopDetector,
)
from .tools import model_supports_native_tools


def run_agent_turn(
    session: ChatSession,
    user_message: str,
    *,
    workspace_root: Path,
    approval_fn: Callable[[str, Dict[str, Any], str, str], bool],
    on_thinking_delta: Optional[Callable[[str], None]] = None,
    on_content_delta: Optional[Callable[[str], None]] = None,
    on_tool_start: Optional[Callable[[str, Dict[str, Any], str, str], None]] = None,
    on_tool_end: Optional[Callable[[str, bool, str], None]] = None,
    on_round_start: Optional[Callable[[int], None]] = None,
    undo_stack: Optional[List[FileChangeRecord]] = None,
    cancel_event: Optional[threading.Event] = None,
    max_rounds: int = 50,
) -> Dict[str, Any]:
    """
    Execute one user turn in coding-agent mode with live streaming of thinking,
    content, and approval-gated tool calls.

    Returns ``{"content": str, "thinking": str, "cancelled": bool, "rounds": int}``.
    """
    if session.llm is None:
        raise RuntimeError("No model is loaded.")

    saved_messages = copy.deepcopy([dict(m) for m in session.messages])
    session.messages.append({"role": "user", "content": user_message})

    native_tools = model_supports_native_tools(session.llm)
    metadata = getattr(session.llm, "metadata", None)
    tmpl = session._resolve_chat_template(metadata) if isinstance(metadata, dict) else None
    opens_thinking = template_opens_thinking(tmpl)

    try:
        session._prepare_context_for_chat()
        convo = [dict(m) for m in session._build_messages()]
    except Exception:
        session.messages = saved_messages
        session._sync_active_branch()
        raise

    if not native_tools:
        tool_note = build_agent_tool_fallback_instructions()
        if convo and convo[0].get("role") == "system":
            convo[0] = {**convo[0], "content": f"{convo[0]['content']}\n\n{tool_note}"}
        else:
            convo.insert(0, {"role": "system", "content": tool_note})

    budget = session._prompt_budget(session.max_tokens)
    t_start = time.perf_counter()
    t_first: Optional[float] = None
    total_thinking: List[str] = []
    final_content = ""
    cancelled = False
    rounds_run = 0
    consecutive_empty = 0

    # Tool loop detector (H4a)
    loop_detector = ToolLoopDetector()

    try:
        for round_idx in range(1, max_rounds + 1):
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            rounds_run = round_idx
            if on_round_start is not None:
                on_round_start(round_idx)

            session._trim_tool_loop_context(convo, budget)
            outbound = session._prepare_outbound_messages(convo, record_notice=True)
            kwargs: Dict[str, Any] = {
                "messages": outbound,
                "temperature": session.temperature,
                "top_p": session.top_p,
                "top_k": session.top_k,
                "min_p": session.min_p,
                "repeat_penalty": session.repeat_penalty,
                "max_tokens": session.max_tokens,
                "seed": session._effective_seed(),
                "stream": True,
            }
            if native_tools:
                kwargs["tools"] = AGENT_TOOL_SCHEMAS
                kwargs["tool_choice"] = "auto"

            raw_parts: List[str] = []
            native_calls: Dict[int, Dict[str, Any]] = {}
            reason_parser = StreamingReasoningParser(initial_in_thinking=opens_thinking)
            round_thinking: List[str] = []
            round_visible: List[str] = []
            round_call_sigs: List[str] = []

            stream = session.llm.create_chat_completion(**kwargs)
            try:
                if isinstance(stream, dict):
                    choices = stream.get("choices") or []
                    if choices:
                        msg = choices[0].get("message") or {}
                        text_val = str(msg.get("content") or choices[0].get("text") or "")
                        if text_val:
                            t_first = t_first or time.perf_counter()
                            raw_parts.append(text_val)
                            for kind, piece in reason_parser.feed(text_val) + reason_parser.flush():
                                if kind == "thinking":
                                    round_thinking.append(piece)
                                    if on_thinking_delta is not None:
                                        on_thinking_delta(piece)
                                else:
                                    round_visible.append(piece)
                                    if on_content_delta is not None:
                                        on_content_delta(piece)
                        for idx, tc in enumerate(msg.get("tool_calls") or []):
                            fn = tc.get("function") or {}
                            name = str(fn.get("name") or "").strip()
                            raw_args = fn.get("arguments") or "{}"
                            try:
                                parsed_args = (
                                    json.loads(raw_args)
                                    if isinstance(raw_args, str)
                                    else dict(raw_args)
                                )
                            except Exception:
                                parsed_args = {}
                            if name:
                                native_calls[idx] = {
                                    "id": str(tc.get("id") or f"call_{idx + 1}"),
                                    "name": name,
                                    "arguments": parsed_args if isinstance(parsed_args, dict) else {},
                                }
                else:
                    for chunk in stream:
                        if cancel_event is not None and cancel_event.is_set():
                            cancelled = True
                            break
                        if not isinstance(chunk, dict):
                            continue
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        piece_raw = delta.get("content") or ""
                        if piece_raw:
                            if t_first is None:
                                t_first = time.perf_counter()
                            raw_parts.append(str(piece_raw))
                            for kind, piece in reason_parser.feed(str(piece_raw)):
                                if kind == "thinking":
                                    round_thinking.append(piece)
                                    if on_thinking_delta is not None:
                                        on_thinking_delta(piece)
                                else:
                                    round_visible.append(piece)
                                    if on_content_delta is not None:
                                        on_content_delta(piece)
                        for tc in delta.get("tool_calls") or []:
                            idx = int(tc.get("index", 0))
                            slot = native_calls.setdefault(
                                idx,
                                {"id": tc.get("id") or f"call_{idx + 1}", "name": "", "raw_args": ""},
                            )
                            if tc.get("id"):
                                slot["id"] = str(tc["id"])
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                slot["name"] += str(fn["name"])
                            if fn.get("arguments"):
                                slot["raw_args"] += str(fn["arguments"])
                    for kind, piece in reason_parser.flush():
                        if kind == "thinking":
                            round_thinking.append(piece)
                            if on_thinking_delta is not None:
                                on_thinking_delta(piece)
                        else:
                            round_visible.append(piece)
                            if on_content_delta is not None:
                                on_content_delta(piece)
            finally:
                if hasattr(stream, "close"):
                    try:
                        stream.close()
                    except Exception:
                        pass

            if round_thinking:
                total_thinking.append("".join(round_thinking).strip())

            if cancelled:
                partial = "".join(round_visible).strip()
                if partial:
                    final_content = partial
                break

            raw_text = "".join(raw_parts)
            calls: List[Dict[str, Any]] = []
            if native_calls:
                for idx in sorted(native_calls.keys()):
                    slot = native_calls[idx]
                    if "arguments" in slot:
                        args = slot["arguments"]
                    else:
                        try:
                            args = json.loads(slot["raw_args"] or "{}")
                        except Exception:
                            args = {}
                    calls.append(
                        {
                            "id": slot["id"],
                            "name": slot["name"].strip(),
                            "arguments": args if isinstance(args, dict) else {},
                        }
                    )
                _, visible_text = split_reasoning_and_content(
                    raw_text, initial_in_thinking=opens_thinking
                )
            else:
                _, visible_raw = split_reasoning_and_content(
                    raw_text, initial_in_thinking=opens_thinking
                )
                visible_text, calls = parse_agent_tool_calls_from_text(visible_raw)

            if not calls:
                if not visible_text.strip() and round_idx < max_rounds and consecutive_empty < 2:
                    consecutive_empty += 1
                    convo.append(
                        {
                            "role": "user",
                            "content": "You didn't output a response or a tool call. Continue with the task or provide your final answer.",
                        }
                    )
                    continue
                final_content = visible_text
                break
            consecutive_empty = 0

            if native_tools:
                convo.append(
                    {
                        "role": "assistant",
                        "content": visible_text or "",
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
                    }
                )
            else:
                call_summary = "\n".join(
                    f"<tool_call>{json.dumps({'name': tc['name'], 'arguments': tc['arguments']})}</tool_call>"
                    for tc in calls
                )
                convo.append({"role": "assistant", "content": call_summary})

            for tc in calls:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break
                name = str(tc.get("name") or "").strip()
                args = tc.get("arguments") if isinstance(tc.get("arguments"), dict) else {}
                summary, preview = preview_tool_action(name, args, root=workspace_root)
                if on_tool_start is not None:
                    on_tool_start(name, args, summary, preview)

                if name not in AGENT_TOOL_NAMES:
                    approved = False
                    output = f"Tool error: Unknown tool '{name}'"
                else:
                    try:
                        approved = approval_fn(name, copy.deepcopy(args), summary, preview) is True
                    except KeyboardInterrupt:
                        raise
                    except Exception:
                        approved = False
                    if approved:
                        try:
                            output = execute_agent_tool(
                                name, args, root=workspace_root, undo_stack=undo_stack
                            )
                        except Exception as exc:
                            output = f"Tool error: {exc}"
                    else:
                        output = "Tool execution denied by user."

                if on_tool_end is not None:
                    on_tool_end(name, approved, output)

                # Record call for loop detection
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
                    cancelled = True

                if native_tools:
                    convo.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "name": name,
                            "content": output,
                        }
                    )
                else:
                    convo.append(
                        {
                            "role": "user",
                            "content": f"[Tool result: {name}]\n{output}\n\nContinue.",
                        }
                    )

            # Record round signature for cycle detection
            if round_call_sigs:
                loop_detector.record_round(tuple(round_call_sigs))

            if cancelled:
                break

        if not final_content and not cancelled:
            convo.append(
                {
                    "role": "user",
                    "content": "Maximum tool-call rounds reached. Summarize what you accomplished and any remaining steps.",
                }
            )
            session._trim_tool_loop_context(convo, budget)
            outbound = session._prepare_outbound_messages(convo, record_notice=True)
            fin_kwargs: Dict[str, Any] = {
                "messages": outbound,
                "temperature": session.temperature,
                "top_p": session.top_p,
                "top_k": session.top_k,
                "min_p": session.min_p,
                "repeat_penalty": session.repeat_penalty,
                "max_tokens": session.max_tokens,
                "seed": session._effective_seed(),
                "stream": False,
            }
            try:
                fin_resp = session.llm.create_chat_completion(**fin_kwargs)
                if isinstance(fin_resp, dict):
                    choices = fin_resp.get("choices") or []
                    if choices:
                        msg = choices[0].get("message") or {}
                        raw_fin = str(msg.get("content") or choices[0].get("text") or "")
                        _, fin_visible = split_reasoning_and_content(
                            raw_fin, initial_in_thinking=opens_thinking
                        )
                        final_content = fin_visible.strip() or raw_fin.strip()
            except Exception:
                pass
            if not final_content:
                final_content = f"Reached maximum tool rounds ({max_rounds})."
            if on_content_delta is not None:
                on_content_delta(final_content)
    except Exception:
        session.messages = saved_messages
        session._sync_active_branch()
        raise

    if final_content:
        session.messages.append({"role": "assistant", "content": final_content})
        session._sync_active_branch(touch=True)
        t_end = time.perf_counter()
        session._record_stats(
            final_content, max(1, len(final_content) // 4), t_start, t_first, t_end
        )
    else:
        session.messages = saved_messages
        session._sync_active_branch()

    return {
        "content": final_content,
        "thinking": "\n\n".join(t for t in total_thinking if t),
        "cancelled": cancelled,
        "rounds": rounds_run,
    }
