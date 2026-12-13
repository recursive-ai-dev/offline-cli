"""Solidification tests: shared collector, args validation/errors, output caps,
breaker finalize, overflow partial-commit, trim tombstones (Tier 1)."""

import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

from clichat.agent_runner import run_agent_turn
from clichat.chat import ChatSession
from clichat.context_window import ContextOverflowError
from clichat.parsers import (
    cap_tool_output,
    collect_streamed_tool_response,
    parse_all_tool_calls,
    validate_tool_arguments,
)
from clichat.tools import TOOL_SCHEMAS

# ------------------------------------------------------------------ parsers


def test_anchor_parser_nested_braces_and_trailing_text():
    raw = (
        '<tool_call>{"name": "write_file", "arguments": {"path": "a.py", '
        '"content": "if x { return {1: 2} }\\n```json\\n{\\"a\\": 1}\\n```"}}</tool_call>'
        " trailing"
    )
    cleaned, calls = parse_all_tool_calls(raw)
    assert len(calls) == 1
    assert calls[0]["name"] == "write_file"
    assert calls[0]["arguments"]["content"] == 'if x { return {1: 2} }\n```json\n{"a": 1}\n```'
    assert cleaned == "trailing"

    raw2 = '<|python_tag|>{"name": "calc", "arguments": {"expression": "1+1"}} done talking'
    cleaned2, calls2 = parse_all_tool_calls(raw2)
    assert calls2[0]["name"] == "calc"
    assert "done talking" in cleaned2


def test_cap_tool_output_head_tail():
    assert cap_tool_output("short") == "short"
    big = "A" * 10000 + "B" * 10000
    capped = cap_tool_output(big, limit=1000)
    assert len(capped) < 1200
    assert capped.startswith("A" * 100)
    assert capped.endswith("B" * 100)
    assert "truncated" in capped and "19000 chars omitted" in capped


def test_validate_tool_arguments():
    assert validate_tool_arguments("calc", {"expression": "1+1"}, TOOL_SCHEMAS) is None
    assert "missing required" in validate_tool_arguments("calc", {"wrong": 1}, TOOL_SCHEMAS)
    assert "must be of type string" in validate_tool_arguments(
        "calc", {"expression": 42}, TOOL_SCHEMAS
    )
    assert validate_tool_arguments("unknown_tool", {}, TOOL_SCHEMAS) is None


def test_collector_args_error_and_name_resend():
    chunks = [
        {"choices": [{"delta": {"tool_calls": [{
            "index": 0, "id": "t1",
            "function": {"name": "calc", "arguments": '{"expression": '},
        }]}}]},
        {"choices": [{"delta": {"tool_calls": [{
            "index": 0, "id": "t1",
            "function": {"name": "calc", "arguments": '"1+1"}'},
        }]}}]},
    ]
    collected = collect_streamed_tool_response(iter(chunks), allowed_tool_names={"calc"})
    assert collected.calls[0]["name"] == "calc"  # full-name resend reconciled
    assert collected.calls[0]["arguments"] == {"expression": "1+1"}
    assert collected.calls[0]["args_error"] is None

    bad = [
        {"choices": [{"delta": {"tool_calls": [{
            "index": 0, "id": "t1",
            "function": {"name": "calc", "arguments": '{"expression": '},
        }]}}]},
    ]
    collected2 = collect_streamed_tool_response(iter(bad))
    assert collected2.calls[0]["arguments"] == {}
    assert "not valid JSON" in collected2.calls[0]["args_error"]


# --------------------------------------------------------------- chat loop


def _native_tool_chunks(name, arguments, tid="tc_1"):
    return iter([{"choices": [{"delta": {"tool_calls": [{
        "index": 0, "id": tid,
        "function": {"name": name, "arguments": arguments},
    }]}}]}])


def _text_chunks(text):
    return iter([{"choices": [{"delta": {"content": text}}]}])


def _make_llm(responses):
    llm = MagicMock()
    llm.chat_format = "llama-3-tool"  # contains "tool" -> native tools path
    llm.metadata = {}
    llm.tokenize.side_effect = lambda b, add_bos=True, special=False: list(range(len(b)))
    seen = []

    def fake_completion(**kwargs):
        seen.append([dict(m) for m in kwargs.get("messages", [])])
        return responses.pop(0)

    llm.create_chat_completion.side_effect = fake_completion
    llm.seen = seen
    return llm


def _make_session(llm, **kwargs):
    kwargs.setdefault("system_prompt", "SYS")
    with patch("clichat.chat.Llama", return_value=llm):
        return ChatSession("dummy.gguf", **kwargs)


def _tool_contents(seen_round):
    return [str(m.get("content", "")) for m in seen_round if m.get("role") == "tool"]


def test_chat_loop_args_error_feedback_without_execution(tmp_path: Path):
    llm = _make_llm([
        _native_tool_chunks("calc", '{"expression": '),  # malformed JSON args
        _text_chunks("Recovered"),
    ])
    session = _make_session(llm)
    approvals = []
    reply = session.chat_with_tools(
        "Compute", approval_fn=lambda n, a: approvals.append(n) or True,
        tools_root=tmp_path,
    )
    assert reply == "Recovered"
    assert approvals == []  # never prompted/executed with empty args
    assert any("not valid JSON" in c for c in _tool_contents(llm.seen[1]))


def test_chat_loop_validation_feedback_without_execution(tmp_path: Path):
    llm = _make_llm([
        _native_tool_chunks("calc", '{"wrong": 1}'),
        _text_chunks("Recovered"),
    ])
    session = _make_session(llm)
    approvals = []
    reply = session.chat_with_tools(
        "Compute", approval_fn=lambda n, a: approvals.append(n) or True,
        tools_root=tmp_path,
    )
    assert reply == "Recovered"
    assert approvals == []
    assert any("missing required" in c for c in _tool_contents(llm.seen[1]))


def test_chat_loop_caps_huge_tool_output(tmp_path: Path):
    llm = _make_llm([
        _native_tool_chunks("calc", '{"expression": "1+1"}'),
        _text_chunks("Done"),
    ])
    session = _make_session(llm, ctx_size=32768)
    with patch("clichat.chat.execute_local_tool", return_value="x" * 50000) as mock_exec:
        reply = session.chat_with_tools(
            "Compute", approval_fn=lambda n, a: True, tools_root=tmp_path
        )
    assert reply == "Done"
    mock_exec.assert_called_once()
    contents = _tool_contents(llm.seen[1])
    assert contents and len(contents[0]) < 12500 and "truncated" in contents[0]


def test_chat_loop_circuit_breaker_finalizes_cleanly(tmp_path: Path):
    responses = [_native_tool_chunks("calc", '{"expression": "1+1"}', tid=f"tc_{i}") for i in range(5)]
    responses.append(_text_chunks("Summary done"))
    llm = _make_llm(responses)
    session = _make_session(llm)
    approvals = []
    reply = session.chat_with_tools(
        "Loop please", approval_fn=lambda n, a: approvals.append(n) or True,
        tools_root=tmp_path,
    )
    # Finalize pass summarizes; the reply is not raw tool output / breaker text.
    assert reply == "Summary done"
    assert len(approvals) == 5
    assert len(llm.seen) == 6  # 5 tool rounds + 1 finalize


def test_chat_loop_overflow_partial_commit(tmp_path: Path):
    responses = [_native_tool_chunks("calc", '{"expression": "1+1"}', tid=f"tc_{i}") for i in range(4)]
    responses.append(_text_chunks("unreached"))
    llm = _make_llm(responses)
    session = _make_session(
        llm, ctx_size=900, max_tokens=50, system_prompt="SYS", ctx_policy="error"
    )
    with patch("clichat.chat.execute_local_tool", return_value="x" * 200):
        reply = session.chat_with_tools(
            "Compute values", approval_fn=lambda n, a: True, tools_root=tmp_path
        )
    assert reply.startswith("[Stopped: context limit")
    # Partial transcript committed (not rolled back to just the system prompt):
    assert any("Compute values" in str(m.get("content", "")) for m in session.messages)
    assert "[Stopped:" in str(session.messages[-1].get("content", ""))


def test_chat_loop_cancel_skips_finalize(tmp_path: Path):
    cancel = threading.Event()
    llm = _make_llm([
        _native_tool_chunks("calc", '{"expression": "1+1"}'),
        _text_chunks("should not be asked"),
    ])
    session = _make_session(llm)

    def approval(name, args):
        cancel.set()
        return True

    reply = session.chat_with_tools(
        "Compute", approval_fn=approval, tools_root=tmp_path, cancel_event=cancel
    )
    assert reply == ""
    assert len(llm.seen) == 1  # no finalize completion after cancel


def test_chat_loop_streaming_callbacks(tmp_path: Path):
    llm = _make_llm([iter([
        {"choices": [{"delta": {"content": "Hel"}}]},
        {"choices": [{"delta": {"content": "lo"}}]},
    ])])
    session = _make_session(llm)
    deltas = []
    reply = session.chat_with_tools(
        "Say hi", approval_fn=lambda n, a: True, tools_root=tmp_path,
        on_content_delta=deltas.append,
    )
    assert reply == "Hello"
    assert "".join(deltas) == "Hello"


# -------------------------------------------------------------------- trim


def test_trim_tombstone_preserves_system_and_user():
    tpl = "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}"
    llm = MagicMock()
    llm.metadata = {"tokenizer.chat_template": tpl}
    llm.tokenize.side_effect = lambda b, add_bos=True, special=False: list(range(len(b)))
    llm.chat_format = "chatml"
    session = _make_session(llm, ctx_size=100000, system_prompt="SYS_KEEP")
    convo = [
        {"role": "system", "content": "SYS_KEEP"},
        {"role": "user", "content": "the question"},
    ]
    for _ in range(3):
        convo.append({"role": "assistant", "content": "A" * 300})
        convo.append({"role": "tool", "content": "B" * 300})
    session._trim_tool_loop_context(convo, budget=400)
    assert convo[0]["content"] == "SYS_KEEP"
    assert convo[1]["content"] == "the question"
    assert str(convo[2]["content"]).startswith("[Context trimmed:")
    assert session._count_messages_tokens(convo)["used"] <= 400

    # A second trim updates the same tombstone instead of adding another.
    session._trim_tool_loop_context(convo, budget=200)
    tombstones = [m for m in convo if str(m.get("content", "")).startswith("[Context trimmed:")]
    assert len(tombstones) == 1


# ------------------------------------------------------------- agent runner


def _make_agent_session(llm):
    session = ChatSession.__new__(ChatSession)
    session.llm = llm
    session.messages = []
    session.system_prompt = "You are a coding assistant."
    session.char_prompt = None
    session.chat_format = None
    session.current_branch = "main"
    session._sys_support_cache = {}
    session.ctx_policy = "trim"
    session.ctx_size = 4096
    session.max_tokens = 256
    session.temperature = 0.0
    session.top_p = 0.9
    session.top_k = 40
    session.min_p = 0.05
    session.repeat_penalty = 1.0
    session.seed = 42
    session.rag_index = None
    session.rag_top_k = 3
    session.rag_max_chars = 1000
    session.branches = {}
    session.active_branch = "main"
    session.last_prompt_notice = None
    session.last_context_notice = None
    session.last_stats = None
    session.total_completion_tokens = 0
    session.total_gen_time_s = 0.0
    session.total_turns = 0
    session.created_at = "2026-01-01T00:00:00Z"
    session.updated_at = "2026-01-01T00:00:00Z"
    return session


class _SeqLLM:
    def __init__(self, responses):
        self.metadata = {}
        self._responses = list(responses)
        self.seen = []

    def tokenize(self, b, add_bos=False):
        return list(range(len(b)))

    def create_chat_completion(self, **kwargs):
        self.seen.append([dict(m) for m in kwargs.get("messages", [])])
        return iter(self._responses.pop(0))


def _text_resp(text):
    return [{"choices": [{"delta": {"content": text}}]}]


def test_agent_runner_validation_feedback(tmp_path: Path):
    llm = _SeqLLM([
        _text_resp('<tool_call>{"name":"calc","arguments":{"wrong":1}}</tool_call>'),
        _text_resp("Recovered gracefully. [TASK_COMPLETE]"),
    ])
    session = _make_agent_session(llm)
    approvals = []
    res = run_agent_turn(
        session, "Compute",
        workspace_root=tmp_path,
        approval_fn=lambda n, a, s, p: approvals.append(n) or True,
    )
    assert approvals == []  # validation failed before any approval prompt
    assert res["content"] == "Recovered gracefully."
    round2 = llm.seen[1]
    assert any("missing required" in str(m.get("content", "")) for m in round2)


def test_agent_runner_overflow_partial_commit(tmp_path: Path):
    llm = _SeqLLM([
        _text_resp('<tool_call>{"name":"calc","arguments":{"expression":"1+1"}}</tool_call>'),
        _text_resp("unreached"),
    ])
    session = _make_agent_session(llm)
    real_trim = session._trim_tool_loop_context
    calls = {"n": 0}

    def flaky_trim(convo, budget):
        calls["n"] += 1
        if calls["n"] >= 2:
            raise ContextOverflowError("simulated mid-turn overflow")
        return real_trim(convo, budget)

    session._trim_tool_loop_context = flaky_trim
    res = run_agent_turn(
        session, "Compute",
        workspace_root=tmp_path,
        approval_fn=lambda n, a, s, p: True,
    )
    assert res["stop_reason"] == "context_overflow"
    assert res["tools_executed"] == 1
    assert "[Stopped:" in res["content"]
    # Partial transcript committed rather than rolled back:
    assert any("Compute" in str(m.get("content", "")) for m in session.messages)
    assert session.messages[-1]["content"] == res["content"]
