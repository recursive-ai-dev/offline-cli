"""Persisted tool transcripts: intra-turn exchanges survive across turns,
save/load, undo/regen/edit, and context trimming (multiturn memory)."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from clichat.agent_runner import run_agent_turn
from clichat.chat import ChatSession
from clichat.parsers import (
    CONTINUE_NUDGE,
    TOOL_TRANSCRIPT_SCAFFOLD_KEY,
    extract_retained_tool_transcript,
)
from clichat.session_store import _normalize_persisted_message

# ------------------------------------------------------------------ extractor


def test_extract_drops_scaffolding_and_private_keys():
    convo = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "do it"},
        {"role": "user", "content": CONTINUE_NUDGE, TOOL_TRANSCRIPT_SCAFFOLD_KEY: True},
        {"role": "user", "content": "[Context trimmed: 2 earlier tool exchange(s) omitted.]"},
        {
            "role": "assistant", "content": None,
            "tool_calls": [{
                "id": "tc_1", "type": "function",
                "function": {"name": "calc", "arguments": '{"expression": "1+1"}'},
            }],
            "_clichat_extra": "drop me",
        },
        {"role": "tool", "tool_call_id": "tc_1", "name": "calc", "content": "2"},
    ]
    retained = extract_retained_tool_transcript(convo, start_index=2)
    assert [m["role"] for m in retained] == ["assistant", "tool"]
    assert retained[0]["content"] == ""
    assert retained[0]["tool_calls"][0]["function"]["name"] == "calc"
    assert all(not str(k).startswith("_clichat_") for m in retained for k in m)


def test_extract_caps_tool_output_and_total_drops_oldest_exchange():
    convo = [{"role": "user", "content": "q"}]
    for i in range(3):
        convo.append({
            "role": "assistant", "content": "",
            "tool_calls": [{
                "id": f"tc_{i}", "type": "function",
                "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'},
            }],
        })
        convo.append({"role": "tool", "tool_call_id": f"tc_{i}",
                      "name": "read_file", "content": "x" * 9000})
    retained = extract_retained_tool_transcript(
        convo, start_index=1, max_total_chars=5000
    )
    # Each tool result capped at 4000 chars, oldest exchanges dropped whole
    # (no orphan tool results), tombstone explains the omission.
    assert retained[0]["role"] == "user"
    assert retained[0]["content"].startswith("[Context trimmed:")
    roles = [m["role"] for m in retained[1:]]
    assert roles.count("tool") == roles.count("assistant")
    for m in retained:
        if m["role"] == "tool":
            assert "truncated" in m["content"] and len(m["content"]) < 4500


def test_normalize_persisted_message_preserves_tool_fields():
    msg = _normalize_persisted_message({
        "role": "assistant", "content": None,
        "tool_calls": [{
            "id": "tc_9", "type": "function",
            "function": {"name": "calc", "arguments": {"expression": "2+2"}},
        }],
        "_clichat_scaffold": True,
    })
    assert msg["content"] == ""
    assert msg["tool_calls"][0]["id"] == "tc_9"
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {
        "expression": "2+2"
    }
    assert "_clichat_scaffold" not in msg

    tool = _normalize_persisted_message({
        "role": "tool", "content": "4", "tool_call_id": "tc_9", "name": "calc",
    })
    assert tool == {
        "role": "tool", "content": "4", "tool_call_id": "tc_9", "name": "calc",
    }

    with pytest.raises(ValueError):
        _normalize_persisted_message({"role": "user"})


# ------------------------------------------------------------------ chat loop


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


def test_chat_tool_turn_persists_exchange_and_next_turn_sees_it(tmp_path: Path):
    llm = _make_llm([
        _native_tool_chunks("calc", '{"expression": "1+1"}'),
        _text_chunks("The answer is 2."),
        _text_chunks("I computed 2 earlier."),
    ])
    session = _make_session(llm)
    reply = session.chat_with_tools(
        "Compute 1+1", approval_fn=lambda n, a: True, tools_root=tmp_path,
    )
    assert reply == "The answer is 2."
    roles = [m["role"] for m in session.messages]
    assert roles == ["system", "user", "assistant", "tool", "assistant"]
    assert session.messages[2]["tool_calls"][0]["function"]["name"] == "calc"
    assert session.messages[3]["content"] == "2"
    assert session.messages[3]["tool_call_id"] == "tc_1"

    session.chat_with_tools(
        "What did you compute?", approval_fn=lambda n, a: True, tools_root=tmp_path,
    )
    # First completion of turn 2 already carries turn 1's tool exchange.
    turn2_first_seen = llm.seen[2]
    tool_msgs = [m for m in turn2_first_seen if m.get("role") == "tool"]
    assert tool_msgs and tool_msgs[0]["content"] == "2"
    assert not any(
        TOOL_TRANSCRIPT_SCAFFOLD_KEY in m for seen in llm.seen for m in seen
    )


def test_chat_tool_transcript_survives_save_load(tmp_path: Path):
    llm = _make_llm([
        _native_tool_chunks("calc", '{"expression": "3*3"}'),
        _text_chunks("9"),
    ])
    session = _make_session(llm)
    session.chat_with_tools(
        "Compute 3*3", approval_fn=lambda n, a: True, tools_root=tmp_path,
    )
    path = tmp_path / "session.json"
    session.save_session(path)

    restored = _make_session(MagicMock())
    restored.load_session(path)
    roles = [m["role"] for m in restored.messages]
    assert roles == ["system", "user", "assistant", "tool", "assistant"]
    assert restored.messages[2]["tool_calls"][0]["function"]["name"] == "calc"
    assert restored.messages[3]["tool_call_id"] == "tc_1"
    assert restored.messages[3]["name"] == "calc"


def test_undo_and_regen_with_persisted_exchange():
    llm = _make_llm([
        _native_tool_chunks("calc", '{"expression": "1+1"}', tid="tc_a"),
        _text_chunks("Done."),
        iter([{"choices": [{"delta": {"content": "Regenerated."}}]}]),
    ])
    session = _make_session(llm)
    session.chat_with_tools(
        "Compute", approval_fn=lambda n, a: True, tools_root=Path("."),
    )
    assert [m["role"] for m in session.messages] == [
        "system", "user", "assistant", "tool", "assistant",
    ]

    # Regenerate drops the whole exchange back to the user prompt.
    assert "".join(session.regenerate_last()) == "Regenerated."
    assert [m["role"] for m in session.messages] == ["system", "user", "assistant"]

    # Undo removes the remaining plain turn wholesale.
    assert session.undo_turns(1) == 1
    assert [m["role"] for m in session.messages] == ["system"]


def test_prepare_edit_rejects_tool_messages():
    llm = _make_llm([
        _native_tool_chunks("calc", '{"expression": "1+1"}', tid="tc_b"),
        _text_chunks("Done."),
    ])
    session = _make_session(llm)
    session.chat_with_tools(
        "Compute", approval_fn=lambda n, a: True, tools_root=Path("."),
    )
    with pytest.raises(ValueError, match="tool-call"):
        session.prepare_edit(3, "edited")  # assistant(tool_calls)
    with pytest.raises(ValueError, match="tool-call"):
        session.prepare_edit(4, "edited")  # role=tool


def test_drop_oldest_turn_removes_whole_tool_turn():
    llm = _make_llm([
        _native_tool_chunks("calc", '{"expression": "1+1"}', tid="tc_c"),
        _text_chunks("Done."),
    ])
    session = _make_session(llm)
    session.chat_with_tools(
        "Compute", approval_fn=lambda n, a: True, tools_root=Path("."),
    )
    session.messages.append({"role": "user", "content": "next question"})
    assert session._drop_oldest_turn(protect_last=1) is True
    assert [m["role"] for m in session.messages] == ["system", "user"]
    assert session.messages[-1]["content"] == "next question"


# ---------------------------------------------------------------- agent runner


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


def _make_agent_session(llm):
    session = ChatSession.__new__(ChatSession)
    session.llm = llm
    session.messages = []
    session.system_prompt = "You are a coding assistant."
    session.char_prompt = None
    session.chat_format = None
    session.current_branch = "main"
    session._sys_support_cache = {}
    session._tool_support_cache = {}
    try:
        session._tool_nonce = "testnonce"
    except Exception:
        pass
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


def test_agent_turn_persists_exchange_and_next_turn_sees_it(tmp_path: Path):
    llm = _SeqLLM([
        _text_resp('<tool_call>{"name":"calc","arguments":{"expression":"1+1"}}</tool_call>'),
        _text_resp("It is 2. [TASK_COMPLETE]"),
        _text_resp("You asked me to compute 1+1; it was 2. [TASK_COMPLETE]"),
    ])
    session = _make_agent_session(llm)
    res = run_agent_turn(
        session, "Compute 1+1",
        workspace_root=tmp_path,
        approval_fn=lambda n, a, s, p: True,
    )
    assert res["stop_reason"] == "completed"
    assert res["transcript"], "bounded transcript should be returned"
    assert session.messages[0]["role"] == "system"
    assert session.messages[1]["role"] == "user"
    tool_msgs = [m for m in session.messages if m.get("role") == "tool"]
    assert tool_msgs and tool_msgs[0]["content"] == "2"
    assert session.messages[-1]["content"] == "It is 2."

    run_agent_turn(
        session, "What did you compute?",
        workspace_root=tmp_path,
        approval_fn=lambda n, a, s, p: True,
    )
    # Turn 2's first model call (third overall) sees turn 1's exchange,
    # folded or native depending on template support.
    turn2_seen = llm.seen[2]
    seen_text = "\n".join(str(m.get("content") or "") for m in turn2_seen)
    assert "calc" in seen_text and "2" in seen_text
    assert not any(
        TOOL_TRANSCRIPT_SCAFFOLD_KEY in m for seen in llm.seen for m in seen
    )
