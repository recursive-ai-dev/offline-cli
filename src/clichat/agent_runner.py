"""Streaming offline coding-agent loop built on top of ChatSession.

Improvements over the previous loop:
  * Malformed tool-call JSON is reported back to the model instead of being
    silently coerced to {} (which caused confusing failures and loops).
  * The loop circuit-breaker and time budget now produce a final summary
    instead of a silent "cancelled" state; `cancelled` means user cancellation.
  * Optional wall-clock budget and read-only auto-approval for slow local rigs.
  * Cancellation is honoured during long-running commands, not just generation.
  * First-token timing includes reasoning and tool-call deltas.
  * Richer return payload: stop_reason, tool counters, activity log, duration.
"""

import copy
import hashlib
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .agent_tools import (
    AGENT_TOOL_NAMES,
    AGENT_TOOL_SCHEMAS,
    READONLY_TOOL_NAMES,
    FileChangeRecord,
    build_agent_tool_fallback_instructions,
    execute_agent_tool,
    parse_agent_tool_calls_from_text,
    preview_tool_action,
    tool_requires_explicit_approval,
)
from .chat import ChatSession, ContextOverflowError
from .parsers import (
    CONTINUE_NUDGE,
    TOOL_OUTPUT_CHAR_LIMIT,
    TOOL_TRANSCRIPT_SCAFFOLD_KEY,
    ToolLoopDetector,
    cap_tool_output,
    collect_streamed_tool_response,
    extract_retained_tool_transcript,
    looks_unfinished,
    parse_tool_arguments,
    template_opens_thinking,
    validate_tool_arguments,
)
from .tools import model_supports_native_tools, sanitize_untrusted_tool_output

DONE_MARKER = "[TASK_COMPLETE]"


@dataclass
class _RoundResult:
    thinking: str = ""
    visible: str = ""
    calls: List[Dict[str, Any]] = field(default_factory=list)
    cancelled: bool = False
    first_token: Optional[float] = None


def _parse_tool_arguments(raw: Any) -> Tuple[Dict[str, Any], Optional[str]]:
    """Return (arguments, error). Errors are fed back to the model, not swallowed."""
    return parse_tool_arguments(raw)


def _stream_round(
    session: ChatSession,
    kwargs: Dict[str, Any],
    *,
    opens_thinking: bool,
    on_thinking_delta: Optional[Callable[[str], None]],
    on_content_delta: Optional[Callable[[str], None]],
    cancel_event: Optional[threading.Event],
) -> _RoundResult:
    stream = session.llm.create_chat_completion(**kwargs)
    collected = collect_streamed_tool_response(
        stream,
        initial_in_thinking=opens_thinking,
        on_thinking_delta=on_thinking_delta,
        on_content_delta=on_content_delta,
        cancel_event=cancel_event,
        allowed_tool_names=AGENT_TOOL_NAMES,
    )
    return _RoundResult(
        thinking=collected.thinking,
        visible=collected.visible,
        calls=collected.calls,
        cancelled=collected.cancelled,
        first_token=collected.first_token_at,
    )


def _completion_kwargs(session: ChatSession) -> Dict[str, Any]:
    return {
        "temperature": session.temperature,
        "top_p": session.top_p,
        "top_k": session.top_k,
        "min_p": session.min_p,
        "repeat_penalty": session.repeat_penalty,
        "max_tokens": session.max_tokens,
        "seed": session._effective_seed(),
    }


def _append_tool_result(convo: List[Dict[str, Any]], native: bool, tc: Dict[str, Any], output: str) -> None:
    convo.append({
        "role": "tool", "tool_call_id": tc["id"],
        "name": tc["name"], "content": sanitize_untrusted_tool_output(output),
    })


def _final_summary(
    session: ChatSession, convo: List[Dict[str, Any]], budget: Any,
    opens_thinking: bool, instruction: str,
) -> str:
    convo.append(
        {"role": "user", "content": instruction, TOOL_TRANSCRIPT_SCAFFOLD_KEY: True}
    )
    session._trim_tool_loop_context(convo, budget)
    outbound = session._prepare_outbound_messages(convo, record_notice=True)
    kwargs = {**_completion_kwargs(session), "messages": outbound, "stream": False}
    try:
        resp = session.llm.create_chat_completion(**kwargs)
        if isinstance(resp, dict):
            choices = resp.get("choices") or []
            if choices:
                msg = choices[0].get("message") or {}
                raw = str(msg.get("content") or choices[0].get("text") or "")
                from .parsers import split_reasoning_and_content
                thinking, visible = split_reasoning_and_content(
                    raw, initial_in_thinking=opens_thinking
                )
                return (visible if (visible or thinking) else raw).strip()
    except Exception:
        pass
    return ""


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
    auto_approve_readonly: bool = False,
    time_budget_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Execute one user turn in coding-agent mode with live streaming.

    Returns {"content", "thinking", "cancelled", "rounds", "stop_reason",
             "tools_executed", "tools_denied", "duration_s", "activity",
             "transcript"} — transcript is the bounded tool-exchange slice
    persisted into session history between the user prompt and final reply.
    stop_reason: completed | cancelled | loop_detected | max_rounds | time_budget |
    context_overflow.
    Note: run_command always goes through approval_fn regardless of
    auto_approve_readonly; the UI should honour tool_requires_explicit_approval.
    """
    if session.llm is None:
        raise RuntimeError("No model is loaded.")
    max_rounds = max(1, int(max_rounds))
    t_start = time.perf_counter()
    deadline = t_start + time_budget_s if time_budget_s else None

    saved_messages = copy.deepcopy([dict(m) for m in session.messages])
    session.messages.append({"role": "user", "content": user_message})
    native_tools = model_supports_native_tools(session.llm)
    metadata = getattr(session.llm, "metadata", None)
    tmpl = session._resolve_chat_template(metadata) if isinstance(metadata, dict) else None
    opens_thinking = template_opens_thinking(tmpl)

    try:
        session._prepare_context_for_chat()
        convo = [dict(m) for m in session._build_messages()]
    except BaseException:
        session.messages = saved_messages
        session._sync_active_branch()
        raise

    if not native_tools:
        tool_note = build_agent_tool_fallback_instructions()
        if convo and convo[0].get("role") == "system":
            convo[0] = {**convo[0], "content": f"{convo[0]['content']}\n\n{tool_note}"}
        else:
            convo.insert(0, {"role": "system", "content": tool_note})

    autopilot_note = (
        "AUTOPILOT: Work autonomously until the whole task is done. Never stop to "
        "narrate a plan or after a single tool call; keep calling tools. Only when "
        f"everything is complete, give the final answer ending with {DONE_MARKER} on its own line."
    )
    if convo and convo[0].get("role") == "system":
        convo[0] = {**convo[0], "content": f"{convo[0]['content']}\n\n{autopilot_note}"}
    else:
        convo.insert(0, {"role": "system", "content": autopilot_note})

    # Mark the current turn's user prompt so transcript_start stays exact
    # even if _trim_tool_loop_context drops earlier turns from convo.
    turn_user_idx = next(
        (i for i in range(len(convo) - 1, -1, -1) if convo[i].get("role") == "user"),
        None,
    )
    if turn_user_idx is not None:
        convo[turn_user_idx] = {**convo[turn_user_idx], "_clichat_turn_start": True}

    budget = session._prompt_budget(session.max_tokens)
    t_first: Optional[float] = None
    total_thinking: List[str] = []
    final_content = ""
    stop_reason = "completed"
    rounds_run = 0
    consecutive_empty = 0
    consecutive_nudges = 0
    last_round_denied = False
    tools_executed = 0
    tools_denied = 0
    retained_transcript: List[Dict[str, Any]] = []
    activity: List[Dict[str, Any]] = []
    loop_detector = ToolLoopDetector()

    try:
        for round_idx in range(1, max_rounds + 1):
            if cancel_event is not None and cancel_event.is_set():
                stop_reason = "cancelled"
                break
            if deadline is not None and time.perf_counter() >= deadline:
                stop_reason = "time_budget"
                break
            rounds_run = round_idx
            if on_round_start is not None:
                on_round_start(round_idx)

            session._trim_tool_loop_context(convo, budget)
            outbound = session._prepare_outbound_messages(convo, record_notice=True)
            kwargs = {**_completion_kwargs(session), "messages": outbound, "stream": True}
            if native_tools:
                kwargs["tools"] = AGENT_TOOL_SCHEMAS
                kwargs["tool_choice"] = "auto"

            rnd = _stream_round(
                session, kwargs,
                opens_thinking=opens_thinking,
                on_thinking_delta=on_thinking_delta,
                on_content_delta=on_content_delta,
                cancel_event=cancel_event,
            )
            if rnd.first_token is not None and t_first is None:
                t_first = rnd.first_token
            if rnd.thinking:
                total_thinking.append(rnd.thinking)
            if rnd.cancelled:
                stop_reason = "cancelled"
                final_content = rnd.visible.strip()
                break

            visible_text = rnd.visible
            calls = rnd.calls
            if not calls and visible_text:
                # Parse tool calls embedded in the visible text (non-native mode)
                cleaned_text, text_calls = parse_agent_tool_calls_from_text(visible_text)
                if text_calls:
                    visible_text = cleaned_text
                    calls = text_calls
            if not calls:
                if not visible_text.strip() and round_idx < max_rounds and consecutive_empty < 2:
                    consecutive_empty += 1
                    convo.append({
                        "role": "user",
                        "content": "You didn't output a response or a tool call. "
                                   "Continue with the task or provide your final answer.",
                        TOOL_TRANSCRIPT_SCAFFOLD_KEY: True,
                    })
                    continue
                done = DONE_MARKER in visible_text
                if (not done and not last_round_denied and round_idx < max_rounds
                        and consecutive_nudges < 4
                        and (tools_executed or looks_unfinished(visible_text))):
                    consecutive_nudges += 1
                    if visible_text.strip():
                        convo.append({"role": "assistant", "content": visible_text})
                    convo.append({
                        "role": "user", "content": CONTINUE_NUDGE,
                        TOOL_TRANSCRIPT_SCAFFOLD_KEY: True,
                    })
                    continue
                final_content = visible_text.replace(DONE_MARKER, "").rstrip()
                break
            consecutive_empty = 0
            consecutive_nudges = 0

            if native_tools:
                convo.append({
                    "role": "assistant",
                    "content": visible_text or "",
                    "tool_calls": [
                        {
                            "id": tc["id"], "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": json.dumps(tc["arguments"]),
                            },
                        }
                        for tc in calls
                    ],
                })
            else:
                convo.append({
                    "role": "assistant",
                    "content": "\n".join(
                        f"<tool_call>{json.dumps({'name': tc['name'], 'arguments': tc['arguments']})}</tool_call>"
                        for tc in calls
                    ),
                })

            round_call_sigs: List[str] = []
            round_denied = 0
            halt_reason: Optional[str] = None
            for tc in calls:
                if cancel_event is not None and cancel_event.is_set():
                    stop_reason = "cancelled"
                    break
                if halt_reason is None and deadline is not None and time.perf_counter() >= deadline:
                    halt_reason = "time_budget"

                name = str(tc.get("name") or "").strip()
                args = tc.get("arguments") if isinstance(tc.get("arguments"), dict) else {}
                try:
                    summary, preview = preview_tool_action(name, args, root=workspace_root)
                except Exception as exc:
                    summary, preview = f"{name}(...)", f"(preview unavailable: {exc})"

                if halt_reason is not None:
                    # Keep the conversation well-formed for the summary pass.
                    _append_tool_result(
                        convo,
                        native_tools,
                        tc,
                        f"[Tool skipped: {halt_reason} stopped tool execution.]",
                    )
                    continue

                if on_tool_start is not None:
                    on_tool_start(name, copy.deepcopy(args), summary, preview)

                approved = False
                if name not in AGENT_TOOL_NAMES:
                    output = (f"Tool error: Unknown tool '{name}'. "
                              f"Available tools: {', '.join(sorted(AGENT_TOOL_NAMES))}")
                elif tc.get("args_error"):
                    output = (f"Tool error: arguments for '{name}' {tc['args_error']} "
                              "Re-issue the call with valid JSON arguments.")
                elif validation_error := validate_tool_arguments(name, args, AGENT_TOOL_SCHEMAS):
                    output = (f"Tool error: arguments for '{name}' {validation_error}. "
                              "Re-issue the call with corrected arguments.")
                else:
                    try:
                        if (auto_approve_readonly and name in READONLY_TOOL_NAMES
                                and not tool_requires_explicit_approval(name, args)):
                            approved = True
                        else:
                            approved = approval_fn(name, copy.deepcopy(args), summary, preview) is True
                    except KeyboardInterrupt:
                        raise
                    except Exception:
                        approved = False
                    if approved:
                        try:
                            output = execute_agent_tool(
                                name, args, root=workspace_root,
                                undo_stack=undo_stack, cancel_event=cancel_event,
                            )
                        except Exception as exc:
                            output = f"Tool error: {exc}"
                    else:
                        output = "Tool execution denied by user."

                output = cap_tool_output(
                    output, limit=min(TOOL_OUTPUT_CHAR_LIMIT, max(1000, budget * 2))
                )

                if approved:
                    tools_executed += 1
                else:
                    tools_denied += 1
                    round_denied += 1
                activity.append({
                    "round": round_idx, "name": name, "summary": summary,
                    "approved": approved,
                    "ok": approved and not output.startswith("Tool error"),
                })
                if on_tool_end is not None:
                    on_tool_end(name, approved, output)

                call_sig = f"{name}:{json.dumps(args, sort_keys=True, default=str)}"
                outcome_hash = hashlib.sha256(
                    output.encode("utf-8", errors="replace")
                ).hexdigest()[:16]
                round_call_sigs.append(call_sig)
                loop_detector.record_call(call_sig, outcome_hash)

                warning = loop_detector.check_warning()
                if warning:
                    output = f"{output}\n\n{warning}"
                if halt_reason is None and loop_detector.check_circuit_breaker():
                    output = (f"{output}\n\n[Loop detected: circuit breaker triggered. "
                              "Stopping tool execution and summarizing progress.]")
                    halt_reason = "loop_detected"

                _append_tool_result(convo, native_tools, tc, output)

            last_round_denied = bool(calls) and round_denied == len(calls)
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
                stop_reason = halt_reason
                break
            if stop_reason == "cancelled":
                break
        else:
            if not final_content:
                stop_reason = "max_rounds"

        if not final_content and stop_reason != "cancelled":
            if cancel_event is not None and cancel_event.is_set():
                stop_reason = "cancelled"
            else:
                instructions = {
                    "max_rounds": "Maximum tool-call rounds reached. Summarize what you "
                                  "accomplished and any remaining steps.",
                    "loop_detected": "Tool execution was stopped because a repeated loop was "
                                     "detected. Summarize progress so far and what remains.",
                    "time_budget": "The time budget for this turn was exhausted. Summarize "
                                   "what you accomplished and any remaining steps.",
                }
                instruction = instructions.get(
                    stop_reason, "Summarize the outcome of your work so far.")
                final_content = _final_summary(
                    session, convo, budget, opens_thinking, instruction)
                if not final_content:
                    final_content = {
                        "max_rounds": f"Reached maximum tool rounds ({max_rounds}).",
                        "loop_detected": "Stopped: repeated tool loop detected.",
                        "time_budget": "Stopped: time budget exhausted.",
                    }.get(stop_reason, "No response produced.")
                if on_content_delta is not None:
                    on_content_delta(final_content)
    except ContextOverflowError as exc:
        # Mid-turn overflow after tools ran: commit a partial transcript with
        # a stop note instead of rolling back work already done to files.
        if tools_executed or activity:
            stop_reason = "context_overflow"
            final_content = (
                "[Stopped: context limit reached during tool execution. "
                f"{tools_executed} tool call(s) had executed before stopping. "
                f"Detail: {exc}]"
            )
        else:
            session.messages = saved_messages
            session._sync_active_branch()
            raise
    except BaseException:
        # Roll back on KeyboardInterrupt too (approval Ctrl-C), not only
        # ordinary errors; ContextOverflowError above handled first.
        session.messages = saved_messages
        session._sync_active_branch()
        raise

    cancelled = stop_reason == "cancelled"
    if final_content:
        if tools_executed or activity:
            transcript_start = next(
                (i + 1 for i in range(len(convo) - 1, -1, -1) if convo[i].get("_clichat_turn_start")),
                next(
                    (i + 1 for i in range(len(convo) - 1, -1, -1) if convo[i].get("role") == "user"),
                    len(convo),
                ),
            )
            retained_transcript = extract_retained_tool_transcript(
                convo,
                start_index=transcript_start,
                max_total_chars=max(2000, budget * 2),
            )
            session.messages.extend(retained_transcript)
        session.messages.append({"role": "assistant", "content": final_content})
        session._sync_active_branch(touch=True)
        t_end = time.perf_counter()
        session._record_stats(
            final_content, max(1, len(final_content) // 4), t_start, t_first, t_end)
    else:
        session.messages = saved_messages
        session._sync_active_branch()

    return {
        "content": final_content,
        "thinking": "\n\n".join(t for t in total_thinking if t),
        "cancelled": cancelled,
        "rounds": rounds_run,
        "stop_reason": stop_reason,
        "tools_executed": tools_executed,
        "tools_denied": tools_denied,
        "duration_s": round(time.perf_counter() - t_start, 3),
        "activity": activity,
        "transcript": retained_transcript,
    }
