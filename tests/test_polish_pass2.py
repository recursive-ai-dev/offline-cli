"""Regression tests for the second production polish pass.

Covers: KeyboardInterrupt rollback in tool loops, malformed text tool-call
arguments surfacing as args_error, crash-checkpoint fingerprinting, prompt
token recount elimination, bounded ask stdin/grammar reads, tools_root
pre-validation, agent undo retention + .git guard, bench/batch per-model
failure isolation + dataset streaming/validation, image bounds and
non-clobbering outputs, GGUF header hardening, RAG corrupt-vector tolerance
and embedding bisection, config range validation, session semantic backup
fallback, call-time path resolution, and misc small fixes (atomic-write
mode/symlinks, ASCII digit parsing, calc flat chains, case-insensitive
GGUF discovery, deterministic prompt profiles).
"""

import io
import json
import os
import stat
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import typer
from PIL import Image
from rich.console import Console

from clichat import bench as bench_mod
from clichat import rag as rag_mod
from clichat._atomic import atomic_write_text
from clichat._platform import sanitized_subprocess_env
from clichat.agent_runner import run_agent_turn
from clichat.agent_tools import execute_agent_tool, revert_last_file_change
from clichat.chat import ChatSession
from clichat.cli_helpers import _assemble_ask_prompt, _validate_tools_root
from clichat.cli_slash_chat import _handle_tools
from clichat.config import _extract_defaults_dict, _normalize_preset_values
from clichat.image_gen import (
    ImageSession,
    _parse_size_spec,
    _resolve_output_targets,
    _save_image_atomic,
)
from clichat.info import read_gguf_header_metadata
from clichat.models import ModelManager
from clichat.parsers import parse_all_tool_calls, parse_tool_arguments
from clichat.prompts import resolve_prompt_profile
from clichat.rag import build_index, query_index
from clichat.session import _update_crash_recovery_checkpoint
from clichat.tools import safe_calc

# --------------------------------------------------------------------------- #
# helpers (mirroring test_agent_solidification fakes)
# --------------------------------------------------------------------------- #

def _fake_llm(responses):
    llm = MagicMock()
    llm.chat_format = "llama-3-tool"
    llm.metadata = {}
    llm.tokenize.side_effect = lambda b, add_bos=True, special=False: list(range(len(b)))
    seen = []

    def fake_completion(**kwargs):
        seen.append([dict(m) for m in kwargs.get("messages", [])])
        return responses.pop(0)

    llm.create_chat_completion.side_effect = fake_completion
    llm.seen = seen
    return llm


def _native_tool_chunks(name, arguments, tid="tc_1"):
    return iter([{"choices": [{"delta": {"tool_calls": [{
        "index": 0, "id": tid,
        "function": {"name": name, "arguments": arguments},
    }]}}]}])


def _text_chunks(text):
    return iter([{"choices": [{"delta": {"content": text}}]}])


def _make_session(llm=None, **kwargs):
    llm = llm or _fake_llm([_text_chunks("ok")])
    kwargs.setdefault("system_prompt", "SYS")
    with patch("clichat.chat.Llama", return_value=llm):
        return ChatSession("dummy.gguf", **kwargs)


# --------------------------------------------------------------------------- #
# parsers: malformed text tool-call arguments must surface args_error
# --------------------------------------------------------------------------- #

def test_text_tool_call_malformed_json_args_surface_error():
    _, calls = parse_all_tool_calls(
        '<tool_call>{"name":"calc","arguments":"{bad"}</tool_call>',
        allowed_names={"calc"},
    )
    assert calls[0]["arguments"] == {}
    assert "not valid JSON" in calls[0]["args_error"]


def test_text_tool_call_non_object_args_surface_error():
    _, calls = parse_all_tool_calls(
        '<tool_call>{"name":"calc","arguments":[1,2]}</tool_call>',
        allowed_names={"calc"},
    )
    assert "must be a JSON object" in calls[0]["args_error"]


def test_parse_tool_arguments_rejects_non_string_non_dict():
    args, err = parse_tool_arguments([1, 2])
    assert args == {}
    assert err is not None


def test_malformed_text_tool_call_not_executed_chat_loop(tmp_path):
    llm = _fake_llm([
        _text_chunks('<tool_call>{"name":"calc","arguments":"{bad"}</tool_call>'),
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


# --------------------------------------------------------------------------- #
# KeyboardInterrupt rollback
# --------------------------------------------------------------------------- #

def test_chat_with_tools_keyboard_interrupt_rolls_back(tmp_path):
    llm = _fake_llm([_native_tool_chunks("calc", '{"expression": "1+1"}')])
    session = _make_session(llm)
    before = [dict(m) for m in session.messages]

    def approve(_name, _args):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        session.chat_with_tools("Compute", approval_fn=approve, tools_root=tmp_path)
    assert session.messages == before


def test_run_agent_turn_keyboard_interrupt_rolls_back(tmp_path):
    llm = _fake_llm([_native_tool_chunks("calc", '{"expression": "1+1"}')])
    session = _make_session(llm)
    before = [dict(m) for m in session.messages]

    def approve(*_args):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_agent_turn(
            session, "Task", workspace_root=tmp_path, approval_fn=approve,
        )
    assert session.messages == before


# --------------------------------------------------------------------------- #
# prompt token counting: no recount when caller already counted / no stats
# --------------------------------------------------------------------------- #

def test_stream_chat_counts_prompt_tokens_once():
    llm = _fake_llm([_text_chunks("hello")])
    session = _make_session(llm)
    calls = []
    orig = session._count_messages_tokens

    def counting(messages):
        calls.append(1)
        return orig(messages)

    session._count_messages_tokens = counting
    out = "".join(session.stream_chat("Say hi"))
    assert out == "hello"
    assert len(calls) == 1
    assert session.last_stats["prompt_tokens"] >= 1


def test_complete_counts_prompt_tokens_once():
    llm = _fake_llm([_text_chunks("hi")])
    session = _make_session(llm)
    calls = []
    orig = session._count_messages_tokens

    def counting(messages):
        calls.append(1)
        return orig(messages)

    session._count_messages_tokens = counting
    out = "".join(session.complete("Say hi"))
    assert out == "hi"
    assert len(calls) == 1


# --------------------------------------------------------------------------- #
# crash-recovery checkpoint fingerprint
# --------------------------------------------------------------------------- #

def test_crash_checkpoint_skips_unchanged_saves(tmp_path, monkeypatch):
    import clichat.session as session_mod

    rec_path = tmp_path / ".recovery.json"
    monkeypatch.setattr(session_mod, "_recovery_session_path", lambda: rec_path)
    saves = []

    def fake_save(path, **_kwargs):
        saves.append(1)
        Path(path).write_text("{}", encoding="utf-8")

    stub = SimpleNamespace(
        branches={},
        messages=[{"role": "user", "content": "hello"}],
        current_branch="main",
        updated_at=None,
        tags=[],
        pinned=False,
        ctx_size=4096,
        save_session=fake_save,
    )
    _update_crash_recovery_checkpoint(stub)
    _update_crash_recovery_checkpoint(stub)
    assert len(saves) == 1
    stub.messages.append({"role": "assistant", "content": "reply"})
    _update_crash_recovery_checkpoint(stub)
    assert len(saves) == 2
    stub.messages = [{"role": "system", "content": "SYS"}]
    _update_crash_recovery_checkpoint(stub)
    assert not rec_path.exists()
    assert stub._crash_checkpoint_fingerprint is None


# --------------------------------------------------------------------------- #
# bounded ask stdin / grammar reads
# --------------------------------------------------------------------------- #

def test_ask_stdin_oversize_exits_cleanly(monkeypatch):
    big = io.StringIO("x" * (5 * 1024 * 1024))
    monkeypatch.setattr(sys, "stdin", big)
    with pytest.raises(typer.Exit):
        _assemble_ask_prompt("prompt", None, Console(quiet=True))


def test_ask_stdin_invalid_utf8_exits_cleanly(monkeypatch):
    class FakeStdin:
        def isatty(self):
            return False

        class buffer:
            @staticmethod
            def read(_n=-1):
                return b"\xff\xfe invalid"

    monkeypatch.setattr(sys, "stdin", FakeStdin())
    with pytest.raises(typer.Exit):
        _assemble_ask_prompt("prompt", None, Console(quiet=True))


# --------------------------------------------------------------------------- #
# tools_root validation
# --------------------------------------------------------------------------- #

def test_validate_tools_root_rejects_missing(tmp_path):
    with pytest.raises(typer.Exit):
        _validate_tools_root(tmp_path / "nope", Console(quiet=True))
    regular = tmp_path / "file.txt"
    regular.write_text("x", encoding="utf-8")
    with pytest.raises(typer.Exit):
        _validate_tools_root(regular, Console(quiet=True))
    assert _validate_tools_root(tmp_path, Console(quiet=True)) == tmp_path.resolve()


def test_handle_tools_rejects_invalid_root(tmp_path):
    regular = tmp_path / "file.txt"
    regular.write_text("x", encoding="utf-8")
    stub = SimpleNamespace(tools_enabled=False, tools_root=regular)
    _handle_tools(stub, "on")
    assert stub.tools_enabled is False


# --------------------------------------------------------------------------- #
# agent undo: record retained on failure, .git guard on revert
# --------------------------------------------------------------------------- #

def test_revert_retains_record_and_blocks_git_symlink(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / ".git").mkdir()
    (ws / ".git" / "config").write_text("SENTINEL", encoding="utf-8")
    (ws / "victim.txt").write_text("original", encoding="utf-8")
    undo_stack: list = []
    execute_agent_tool(
        "edit_file",
        {"path": "victim.txt", "old_string": "original", "new_string": "changed"},
        root=ws, undo_stack=undo_stack,
    )
    assert len(undo_stack) == 1
    (ws / "victim.txt").unlink()
    os.symlink(ws / ".git" / "config", ws / "victim.txt")
    with pytest.raises(PermissionError):
        revert_last_file_change(undo_stack)
    assert (ws / ".git" / "config").read_text(encoding="utf-8") == "SENTINEL"
    assert len(undo_stack) == 1  # retained for retry
    (ws / "victim.txt").unlink()
    (ws / "victim.txt").write_text("changed", encoding="utf-8")
    msg = revert_last_file_change(undo_stack)
    assert "Reverted" in msg
    assert undo_stack == []
    assert (ws / "victim.txt").read_text(encoding="utf-8") == "original"


# --------------------------------------------------------------------------- #
# bench / batch failure isolation + dataset validation
# --------------------------------------------------------------------------- #

class _StubBenchSession:
    def __init__(self, **_kwargs):
        self.llm = None
        self.last_stats = {
            "completion_tokens": 4, "ttft_s": 0.1, "decode_s": 0.1,
            "total_time_s": 0.2, "tokens_per_sec": 20.0,
        }

    def complete(self, _prompt, max_tokens=None, **_kwargs):
        yield "done"

    def _count_text_tokens(self, text):
        return len(text.split())

    def set_system_prompt(self, _v):
        pass

    def set_char_prompt(self, _v):
        pass

    def close(self):
        pass


def test_bench_continues_after_model_load_failure(tmp_path):
    good = tmp_path / "good.gguf"
    bad = tmp_path / "bad.gguf"
    good.write_bytes(b"gguf")
    bad.write_bytes(b"gguf")
    real = _StubBenchSession

    def factory(**kwargs):
        if "bad" in kwargs["model_path"]:
            raise RuntimeError("cannot load model")
        return real(**kwargs)

    with patch.object(bench_mod, "ChatSession", side_effect=factory):
        rows = bench_mod.run_model_benchmark(
            model_paths=[bad, good], threads_list=[0], ctx_list=[4096],
        )
    assert len(rows) == 2
    assert rows[0]["error"] == "cannot load model"
    assert rows[0]["peak_rss_bytes"] == rows[0]["process_peak_rss_bytes"]
    assert rows[1]["error"] is None


def test_batch_continues_after_model_load_failure(tmp_path):
    good = tmp_path / "good.gguf"
    bad = tmp_path / "bad.gguf"
    good.write_bytes(b"gguf")
    bad.write_bytes(b"gguf")
    dataset = [{"id": "1", "prompt": "hi", "system": None, "char": None,
                "max_tokens": None, "expected": ""}]
    settings = {
        "seed": 42, "ctx_size": 4096, "threads": 0, "threads_batch": 0,
        "batch_size": 512, "ubatch_size": 512, "mlock": False, "numa": "disabled",
        "kv_type": "f16", "temperature": 0.7, "top_p": 0.95, "top_k": 40,
        "min_p": 0.05, "repeat_penalty": 1.1, "max_tokens": None,
        "system": None, "char": None, "chat_format": None, "ctx_policy": "trim",
    }
    progress = []

    def factory(**kwargs):
        if "bad" in kwargs["model_path"]:
            raise RuntimeError("cannot load model")
        return _StubBenchSession(**kwargs)

    with patch.object(bench_mod, "ChatSession", side_effect=factory):
        records = bench_mod.run_batch_evaluation(
            dataset=dataset, model_paths=[bad, good], settings=settings,
            flash_attn_override=None,
            on_progress=lambda done, total, rec: progress.append(done),
        )
    assert len(records) == 2
    assert records[0]["error"] == "cannot load model"
    assert records[1]["error"] is None
    assert records[1]["response"] == "done"
    assert progress == [1, 2]


def test_batch_dataset_rejects_blank_prompt_and_bad_max_tokens(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text(json.dumps({"prompt": "  "}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty"):
        bench_mod.load_batch_dataset(p)
    p.write_text(json.dumps({"prompt": "x", "max_tokens": 0}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="positive integer"):
        bench_mod.load_batch_dataset(p)
    p.write_text(json.dumps({"prompt": "x", "system": 5}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="'system' must be a string"):
        bench_mod.load_batch_dataset(p)


def test_batch_dataset_row_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(bench_mod, "_MAX_DATASET_ROWS", 2)
    p = tmp_path / "d.jsonl"
    p.write_text("\n".join(json.dumps({"prompt": f"p{i}"}) for i in range(3)), encoding="utf-8")
    with pytest.raises(ValueError, match="maximum of 2 rows"):
        bench_mod.load_batch_dataset(p)


def test_batch_dataset_streams_valid_jsonl(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text(
        json.dumps({"id": "a", "prompt": "one", "max_tokens": 16}) + "\n\n"
        + json.dumps({"prompt": "two"}) + "\n",
        encoding="utf-8",
    )
    rows = bench_mod.load_batch_dataset(p)
    assert [r["prompt"] for r in rows] == ["one", "two"]
    assert rows[0]["max_tokens"] == 16


# --------------------------------------------------------------------------- #
# image bounds + non-clobbering outputs
# --------------------------------------------------------------------------- #

def _bare_image_session():
    sess = object.__new__(ImageSession)
    sess.steps = 20
    sess.cfg_scale = 7.0
    sess.guidance = 1.0
    sess.clip_skip = 1
    sess.batch_count = 1
    return sess


def test_image_param_upper_bounds():
    sess = _bare_image_session()
    with pytest.raises(ValueError):
        sess.set_steps(201)
    with pytest.raises(ValueError):
        sess.set_batch_count(17)
    with pytest.raises(ValueError):
        sess.set_cfg_scale(51.0)
    with pytest.raises(ValueError):
        sess.set_guidance(float("inf"))
    with pytest.raises(ValueError):
        sess.set_clip_skip(25)
    with pytest.raises(ValueError):
        sess.set_clip_skip(-2)
    assert sess.set_steps(200) == 200
    assert sess.set_clip_skip(-1) == -1


def test_image_size_bounds():
    with pytest.raises(ValueError):
        _parse_size_spec("8192x512")
    with pytest.raises(ValueError):
        _parse_size_spec("4096x4096")  # exceeds pixel cap
    assert _parse_size_spec("512x512") == (512, 512)


def test_explicit_image_output_does_not_clobber(tmp_path):
    existing = tmp_path / "fox.png"
    existing.write_bytes(b"SENTINEL")
    targets = _resolve_output_targets(
        existing, output_dir=tmp_path, batch_count=1, seed=7,
    )
    assert targets[0] != existing
    saved = _save_image_atomic(Image.new("RGB", (8, 8), (255, 0, 0)), targets[0])
    assert saved == targets[0]
    assert existing.read_bytes() == b"SENTINEL"
    assert saved.is_file()


def test_save_image_atomic_never_overwrites_race(tmp_path):
    target = tmp_path / "race.png"
    target.write_bytes(b"RACING")
    saved = _save_image_atomic(Image.new("RGB", (8, 8), (0, 255, 0)), target)
    assert saved != target
    assert target.read_bytes() == b"RACING"
    assert saved.is_file()


# --------------------------------------------------------------------------- #
# GGUF header hardening
# --------------------------------------------------------------------------- #

def _write_minimal_gguf(path: Path, tensors) -> None:
    buf = bytearray(b"GGUF")
    buf += struct.pack("<I", 3)
    buf += struct.pack("<Q", len(tensors))
    buf += struct.pack("<Q", 0)
    for name, dims in tensors:
        encoded = name.encode("utf-8")
        buf += struct.pack("<Q", len(encoded)) + encoded
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<I", 0)  # F32
        buf += struct.pack("<Q", 0)
    path.write_bytes(bytes(buf))


def test_gguf_nine_dims_rejected(tmp_path):
    p = tmp_path / "bad.gguf"
    _write_minimal_gguf(p, [("blk.0.weight", [2] * 9)])
    assert read_gguf_header_metadata(p) is None


def test_gguf_absurd_tensor_bytes_dropped_but_classified(tmp_path):
    p = tmp_path / "huge.gguf"
    _write_minimal_gguf(p, [("blk.0.attn_q.weight", [10**9, 10**9])])
    meta = read_gguf_header_metadata(p)
    assert meta is not None
    assert "__gguf_tensor_bytes__" not in meta


def test_gguf_plausible_tensor_bytes_kept(tmp_path):
    p = tmp_path / "ok.gguf"
    _write_minimal_gguf(p, [("blk.0.attn_q.weight", [4, 4])])
    # pad file so claimed bytes fit inside it
    with p.open("ab") as fh:
        fh.write(b"\x00" * 4096)
    meta = read_gguf_header_metadata(p)
    assert meta is not None
    assert meta.get("__gguf_tensor_bytes__", 0) > 0


# --------------------------------------------------------------------------- #
# RAG: corrupt vectors degrade, embedding bisection, corrupt index error
# --------------------------------------------------------------------------- #

@pytest.fixture()
def tiny_index(tmp_path):
    src = tmp_path / "docs"
    src.mkdir()
    (src / "a.md").write_text("the quick brown fox jumps", encoding="utf-8")
    (src / "b.md").write_text("lazy dogs sleep all day", encoding="utf-8")
    index_dir = tmp_path / "indexes"
    build_index(src, name="tiny", index_dir=index_dir)
    return index_dir


def test_query_survives_corrupt_vector_row(tiny_index, tmp_path):
    import sqlite3

    db = tiny_index / "tiny.sqlite3"
    embed_dummy = tmp_path / "embed.gguf"
    embed_dummy.write_bytes(b"gguf")
    conn = sqlite3.connect(str(db))
    conn.execute("UPDATE chunks SET vector = x'010203' WHERE rel_path = 'a.md'")
    conn.execute("INSERT OR REPLACE INTO meta VALUES ('embedding_dim', '4')")
    conn.execute(
        "INSERT OR REPLACE INTO meta VALUES ('embed_model_path', ?)",
        (str(embed_dummy),),
    )
    conn.commit()
    conn.close()
    with patch.object(rag_mod, "_embed_texts", return_value=([[0.1, 0.2, 0.3, 0.4]], 4)):
        hit = query_index(
            "tiny", "quick brown fox", top_k=2,
            embed_model_path=str(embed_dummy), index_dir=tiny_index,
        )
    assert hit["results"]
    assert any(r["rel_path"] == "a.md" for r in hit["results"])


def test_query_corrupt_index_raises_clear_error(tmp_path):
    index_dir = tmp_path / "indexes"
    index_dir.mkdir()
    (index_dir / "bad.sqlite3").write_text("not a database", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt or unsupported RAG index"):
        query_index("bad", "anything", index_dir=index_dir)


def test_embed_texts_bisects_around_bad_text():
    def fake_embed(_llm, batch):
        if any("BAD" in t for t in batch):
            raise RuntimeError("cannot embed")
        return [[0.1, 0.2] for _ in batch]

    with patch.object(rag_mod, "_open_embed_llama", return_value=MagicMock()), \
            patch.object(rag_mod, "safe_embed", side_effect=fake_embed):
        vectors, dim = rag_mod._embed_texts("m.gguf", ["good one", "BAD text", "good two"])
    assert dim == 2
    assert vectors[0] is not None
    assert vectors[1] is None
    assert vectors[2] is not None


# --------------------------------------------------------------------------- #
# config validation
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("bad", [
    {"temperature": float("nan")},
    {"temperature": float("inf")},
    {"temperature": 3.0},
    {"top_p": 2.0},
    {"min_p": -0.5},
    {"repeat_penalty": -1.0},
    {"ctx_size": 0},
    {"ctx_size": -5},
    {"threads": -1},
    {"batch_size": 0},
    {"top_k": -3},
    {"seed": 2**40},
    {"image_steps": 0},
    {"rag_top_k": 0},
    {"ctx_policy": "bogus"},
    {"kv_type": "bogus"},
    {"batch_size": 128, "ubatch_size": 512},
])
def test_config_rejects_invalid_values(bad):
    with pytest.raises(ValueError):
        _extract_defaults_dict(bad)


def test_config_accepts_valid_edge_values():
    out = _extract_defaults_dict({
        "temperature": 0, "top_k": 0, "seed": -1, "ctx_size": 512,
        "batch_size": 512, "ubatch_size": 512, "ctx_policy": "TRIM",
    })
    assert out["temperature"] == 0.0
    assert out["seed"] == -1
    assert out["ctx_policy"] == "trim"


def test_preset_rejects_out_of_range():
    with pytest.raises(ValueError):
        _normalize_preset_values({"temperature": float("nan")}, "x")
    with pytest.raises(ValueError):
        _normalize_preset_values({"top_p": 99}, "x")
    assert _normalize_preset_values({"temperature": 0.5}, "x")["temperature"] == 0.5


# --------------------------------------------------------------------------- #
# session semantic validation + backup fallback
# --------------------------------------------------------------------------- #

def _session_payload(session):
    return json.loads(json.dumps(session.to_dict()))


def test_load_session_falls_back_to_backup_on_semantic_corruption(tmp_path):
    from clichat._atomic import get_backup_path

    session = _make_session()
    session.messages = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi there"},
    ]
    payload = _session_payload(session)
    target = tmp_path / "sess.json"
    get_backup_path(target).write_text(json.dumps(payload), encoding="utf-8")
    target.write_text(
        json.dumps({"version": 2, "messages": [{"bogus": 1}]}), encoding="utf-8",
    )
    other = _make_session()
    info = other.load_session(target)
    assert info.get("recovered_from_backup") is True
    assert [m["content"] for m in other.messages][-1] == "hi there"


def test_load_session_rejects_unknown_version_without_mutating(tmp_path):
    session = _make_session()
    before = [dict(m) for m in session.messages]
    target = tmp_path / "sess.json"
    target.write_text(
        json.dumps({"version": 999, "messages": [{"role": "user", "content": "x"}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"(?i)unsupported session file version|semantic validation"):
        session.load_session(target)
    assert session.messages == before


def test_load_session_rejects_invalid_branch_name(tmp_path):
    session = _make_session()
    before = [dict(m) for m in session.messages]
    target = tmp_path / "sess.json"
    target.write_text(json.dumps({
        "version": 2,
        "messages": [{"role": "user", "content": "x"}],
        "branches": {"../evil": {"messages": [{"role": "user", "content": "y"}]}},
    }), encoding="utf-8")
    with pytest.raises(ValueError):
        session.load_session(target)
    assert session.messages == before


def test_load_session_accepts_structured_content_parts(tmp_path):
    session = _make_session()
    target = tmp_path / "sess.json"
    target.write_text(json.dumps({
        "version": 2,
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "hel"}, "lo"]},
        ],
    }), encoding="utf-8")
    session.load_session(target)
    assert any(m.get("content") == "hello" for m in session.messages)


def test_tool_loop_empty_finalize_falls_back_to_stop_note(tmp_path):
    responses = [_native_tool_chunks("calc", '{"expression": "1+1"}', tid=f"tc_{i}") for i in range(5)]
    responses.append(_text_chunks(""))  # finalize summary comes back empty
    llm = _fake_llm(responses)
    session = _make_session(llm)
    reply = session.chat_with_tools(
        "Loop please", approval_fn=lambda n, a: True, tools_root=tmp_path,
    )
    assert reply == "Stopped: repeated tool loop detected."
    # Transcript committed (not rolled back to just the system prompt):
    assert any("Loop please" in str(m.get("content", "")) for m in session.messages)


# --------------------------------------------------------------------------- #
# packaging invariants: bounded deps + single-sourced version
# --------------------------------------------------------------------------- #

def test_dependency_specs_are_bounded_and_consistent():
    from importlib.metadata import version as pkg_version

    import tomllib

    Requirement = pytest.importorskip("packaging.requirements").Requirement
    canonicalize_name = pytest.importorskip("packaging.utils").canonicalize_name

    root = Path(__file__).resolve().parent.parent
    data = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))

    def _specs(deps):
        out = {}
        for dep in deps:
            req = Requirement(dep)
            out[canonicalize_name(req.name)] = req
        return out

    core = _specs(data["project"]["dependencies"])
    extras = {}
    for extra_deps in data["project"]["optional-dependencies"].values():
        extras.update(_specs(extra_deps))
    build = _specs(data["build-system"]["requires"])

    for group in (core, extras, build):
        for name, req in group.items():
            assert "<" in str(req.specifier), f"{name} lacks an upper bound: {req}"
    for name, req in extras.items():
        if name in core:
            assert str(req.specifier) == str(core[name].specifier), (
                f"extra/core spec mismatch for {name}"
            )
    # Installed environment must satisfy the declared (capped) specs.
    for group in (core, extras, build):
        for name, req in group.items():
            try:
                installed = pkg_version(name)
            except Exception:
                continue
            assert req.specifier.contains(installed, prereleases=True), (
                f"installed {name}=={installed} outside declared {req.specifier}"
            )


def test_version_is_single_sourced_from_metadata():
    from importlib.metadata import version as pkg_version

    import clichat

    assert clichat.__version__ == pkg_version("clichat")


# --------------------------------------------------------------------------- #
# misc: atomic writes, calc, digits, paths, models, prompts, env, terminal
# --------------------------------------------------------------------------- #

def test_atomic_write_preserves_mode_and_follows_symlink(tmp_path):
    target = tmp_path / "real.txt"
    target.write_text("old", encoding="utf-8")
    target.chmod(0o640)
    atomic_write_text(target, "new")
    assert stat.S_IMODE(target.stat().st_mode) == 0o640
    link = tmp_path / "link.txt"
    os.symlink(target, link)
    atomic_write_text(link, "via-link")
    assert link.is_symlink()
    assert target.read_text(encoding="utf-8") == "via-link"


def test_safe_calc_flat_chain_not_depth_rejected():
    assert safe_calc("+".join(["1"] * 60)) == "60"


def test_context_size_parser_rejects_non_ascii_digits():
    from clichat.cli_slash_chat import _parse_context_size

    with pytest.raises(ValueError):
        _parse_context_size("²", 4096)
    with pytest.raises(ValueError):
        _parse_context_size("+²", 4096)


def test_call_time_path_resolution(tmp_path, monkeypatch):
    from clichat import _paths
    from clichat.config import get_config_path
    from clichat.prompts import get_prompt_dir

    monkeypatch.setenv("CLICHAT_HOME", str(tmp_path))
    assert get_config_path() == tmp_path / "config.toml"
    assert get_prompt_dir() == tmp_path / "prompts"
    monkeypatch.delenv("CLICHAT_HOME")
    monkeypatch.setenv("XDG_DATA_HOME", "relative/path")
    assert _paths.data_dir() == Path.home() / ".local" / "share" / "clichat"


def test_models_discovers_uppercase_gguf_and_symlinked_dir(tmp_path):
    real = tmp_path / "models"
    real.mkdir()
    (real / "MODEL.GGUF").write_bytes(b"gguf")
    (real / "sub").mkdir()
    (real / "sub" / "other.gguf").write_bytes(b"gguf")
    link = tmp_path / "linkdir"
    os.symlink(real, link, target_is_directory=True)
    manager = ModelManager(link)
    names = [manager.display_name(p) for p in manager.list_models()]
    assert "MODEL.GGUF" in names
    assert all(not Path(n).is_absolute() for n in names)


def test_prompt_profile_ambiguous_extensions(tmp_path):
    (tmp_path / "foo.md").write_text("md", encoding="utf-8")
    (tmp_path / "foo.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Ambiguous"):
        resolve_prompt_profile("foo", prompt_dir=tmp_path)
    assert resolve_prompt_profile("foo.md", prompt_dir=tmp_path).name == "foo.md"


def test_sanitized_env_prefix_case_insensitive():
    cleaned = sanitized_subprocess_env(
        {"ld_Library_path": "/evil", "PATH": "/bin"},
        drop_prefixes=("LD_",),
    )
    assert "ld_Library_path" not in cleaned
    assert cleaned["PATH"] == "/bin"


def test_terminal_completion_does_not_import_native_libs():
    src = Path(__file__).resolve().parent.parent / "src"
    script = (
        "import sys\n"
        "from clichat.terminal import complete_candidates\n"
        "before = set(sys.modules)\n"
        "kv = complete_candidates('/set kv_type ', '')\n"
        "numa = complete_candidates('/set numa ', '')\n"
        "cmds = complete_candidates('/mo', '/mo')\n"
        "after = set(sys.modules)\n"
        "print(kv)\n"
        "print(sorted(n for n in after - before if n in ('llama_cpp', 'clichat.image_gen', 'stable_diffusion_cpp')))\n"
        "print('disabled' in numa or numa)\n"
    )
    env = dict(os.environ, PYTHONPATH=str(src))
    res = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True,
        env=env, timeout=60, check=True,
    )
    lines = res.stdout.strip().splitlines()
    assert "f16" in lines[0] and "q8_0" in lines[0]
    assert lines[1] == "[]", res.stdout
    assert lines[2] == "True"  # 'disabled' in numa completion results
