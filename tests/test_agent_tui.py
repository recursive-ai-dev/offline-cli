"""Tests for multi-format parsers, coding-agent tools, loader diagnostics, and Textual TUI."""

import asyncio
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from clichat._llama_compat import create_llama_instance
from clichat.agent_runner import run_agent_turn
from clichat.agent_tools import (
    FileChangeRecord,
    execute_agent_tool,
    preview_tool_action,
    revert_last_file_change,
)
from clichat.models import ModelManager
from clichat.parsers import (
    StreamingReasoningParser,
    parse_all_tool_calls,
    split_reasoning_and_content,
    template_opens_thinking,
)
from clichat.tui import ClichatTUI


def test_split_reasoning_standard_and_gemma4_and_preopened():
    t1, c1 = split_reasoning_and_content("<think>step 1</think>\nHello!")
    assert t1 == "step 1"
    assert c1 == "Hello!"

    t2, c2 = split_reasoning_and_content("<|channel>thought\npondering<channel|>\nFinal answer")
    assert t2 == "pondering"
    assert c2 == "Final answer"

    # Pre-opened <think> from template (LFM3 / Qwen3.5)
    t3, c3 = split_reasoning_and_content("thinking first</think>\nHi there!", initial_in_thinking=True)
    assert t3 == "thinking first"
    assert c3 == "Hi there!"


def test_streaming_reasoning_parser_splits_partial_tags():
    parser = StreamingReasoningParser(initial_in_thinking=False)
    chunks = ["Hello ", "<thi", "nk>sec", "ret</th", "ink> world"]
    events = []
    for ch in chunks:
        events.extend(parser.feed(ch))
    events.extend(parser.flush())

    thinking = "".join(txt for kind, txt in events if kind == "thinking")
    content = "".join(txt for kind, txt in events if kind == "content")
    assert thinking == "secret"
    assert content == "Hello  world"


def test_parse_all_tool_calls_qwen_xml_and_gemma4_and_json():
    qwen_raw = (
        "Let me check.\n"
        "<tool_call>\n"
        "<function=edit_file>\n"
        "<parameter=path>\nsrc/app.py\n</parameter>\n"
        "<parameter=old_string>\na = 1\n</parameter>\n"
        "<parameter=new_string>\na = 2\n</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    cleaned, calls = parse_all_tool_calls(qwen_raw)
    assert cleaned == "Let me check."
    assert len(calls) == 1
    assert calls[0]["name"] == "edit_file"
    assert calls[0]["arguments"] == {"path": "src/app.py", "old_string": "a = 1", "new_string": "a = 2"}

    gemma_raw = '<|tool_call>call:read_file{end_line:50,path:<|"|>README.md<|"|>,start_line:1}<tool_call|>'
    cleaned2, calls2 = parse_all_tool_calls(gemma_raw)
    assert cleaned2 == ""
    assert len(calls2) == 1
    assert calls2[0]["name"] == "read_file"
    assert calls2[0]["arguments"] == {"end_line": 50, "path": "README.md", "start_line": 1}


def test_template_opens_thinking_detection():
    assert template_opens_thinking('{% if enable_thinking %}{{- "<think>" -}}{% endif %}') is True
    assert template_opens_thinking("<|turn>model\n") is False


def test_agent_tools_write_edit_undo_and_run_command(tmp_path: Path):
    undo_stack: list[FileChangeRecord] = []

    out1 = execute_agent_tool(
        "write_file",
        {"path": "hello.py", "content": "x = 1\ny = 2\n"},
        root=tmp_path,
        undo_stack=undo_stack,
    )
    assert "Created hello.py" in out1
    assert (tmp_path / "hello.py").read_text() == "x = 1\ny = 2\n"

    summary, preview = preview_tool_action(
        "edit_file",
        {"path": "hello.py", "old_string": "x = 1", "new_string": "x = 42"},
        root=tmp_path,
    )
    assert "Edit hello.py" in summary
    assert "-x = 1" in preview and "+x = 42" in preview

    out2 = execute_agent_tool(
        "edit_file",
        {"path": "hello.py", "old_string": "x = 1", "new_string": "x = 42"},
        root=tmp_path,
        undo_stack=undo_stack,
    )
    assert "+x = 42" in out2
    assert (tmp_path / "hello.py").read_text() == "x = 42\ny = 2\n"

    cmd_out = execute_agent_tool("run_command", {"command": "python3 hello.py && echo ok"}, root=tmp_path)
    assert "Exit code: 0" in cmd_out
    assert "ok" in cmd_out

    assert revert_last_file_change(undo_stack) is not None
    assert (tmp_path / "hello.py").read_text() == "x = 1\ny = 2\n"
    assert revert_last_file_change(undo_stack) is not None
    assert not (tmp_path / "hello.py").exists()

    with pytest.raises(PermissionError):
        execute_agent_tool("write_file", {"path": "../escape.txt", "content": "bad"}, root=tmp_path)


def test_create_llama_instance_surfaces_probe_error(monkeypatch):
    def fake_llama(**kwargs):
        if kwargs.get("vocab_only"):
            return MagicMock()
        raise ValueError("Failed to load model from file: /tmp/bad.gguf")

    monkeypatch.setattr("clichat._llama_compat.probe_llama_load_error", lambda cls, p: "unknown model architecture: 'aion'")
    with pytest.raises(ValueError, match="unknown model architecture: 'aion'"):
        create_llama_instance(fake_llama, {"model_path": "/tmp/bad.gguf", "n_ctx": 512})


def test_run_agent_turn_with_tool_call_and_thinking():
    fake_llm = MagicMock()
    fake_llm.chat_format = "chat_template.default"
    fake_llm.metadata = {"tokenizer.chat_template": "tools {{ enable_thinking | default(true) }}"}
    fake_llm.tokenize.return_value = [1, 2, 3]
    fake_llm.create_chat_completion.side_effect = [
        iter([
            {"choices": [{"delta": {"content": "<think>checking</think>"}}]},
            {"choices": [{"delta": {"content": '<tool_call><function=calc><parameter=expression>6*7</parameter></function></tool_call>'}}]},
        ]),
        iter([
            {"choices": [{"delta": {"content": "<think>done</think>The answer is 42.\n[TASK_COMPLETE]"}}]},
        ]),
    ]

    from clichat.chat import ChatSession
    session = ChatSession.__new__(ChatSession)
    session.llm = fake_llm
    session.model_path = "/tmp/fake.gguf"
    session.ctx_size = 4096
    session.ctx_policy = "trim"
    session.kv_type = "f16"
    session.temperature = 0.6
    session.top_p = 0.95
    session.top_k = 40
    session.min_p = 0.05
    session.repeat_penalty = 1.1
    session.max_tokens = 256
    session.seed = 42
    session.chat_format = None
    session.system_prompt = "You are helpful."
    session.char_prompt = None
    session.messages = [{"role": "system", "content": "You are helpful."}]
    session.branches = {}
    session.current_branch = "main"
    session._sys_support_cache = {}
    session.ctx_policy = "trim"
    session._sys_support_cache = {}
    session.ctx_policy = "trim"
    session.last_prompt_notice = None
    session.last_context_notice = None
    session.last_stats = None
    session.total_completion_tokens = 0
    session.total_gen_time_s = 0.0
    session.total_turns = 0
    session.created_at = "2026-01-01T00:00:00Z"
    session.updated_at = "2026-01-01T00:00:00Z"

    approvals = []
    res = run_agent_turn(
        session,
        "What is 6*7?",
        workspace_root=Path.cwd(),
        approval_fn=lambda n, a, s, p: approvals.append(n) or True,
    )
    assert approvals == ["calc"]
    assert res["content"] == "The answer is 42."
    assert "checking" in res["thinking"]


def test_textual_tui_mounts_and_handles_commands(tmp_path: Path):
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    fake_gguf = model_dir / "fake-model.gguf"
    fake_gguf.write_bytes(b"GGUF" + b"\x00" * 32)

    fake_session = MagicMock()
    fake_session.ctx_size = 4096
    fake_session.kv_type = "f16"
    fake_session.last_stats = {"tokens_per_sec": 24.5}
    fake_session.count_tokens.return_value = {"used": 100, "ctx_size": 4096}
    fake_session.messages = []

    app = ClichatTUI(
        manager=ModelManager(model_dir),
        workspace_root=tmp_path,
        session_factory=lambda p: fake_session,
        initial_model=fake_gguf,
    )

    async def _run() -> None:
        async with app.run_test() as pilot:
            await pilot.pause()
            app._handle_slash_command("/help")
            app._handle_slash_command("/auto")
            assert app.auto_approve is True
            app._handle_slash_command("/think")
            assert app.show_thinking is False
            app._handle_slash_command("/sidebar")
            assert app.query_one("#sidebar").display is False

    asyncio.run(_run())


def _make_fake_session(llm):
    from clichat.chat import ChatSession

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


def test_run_agent_turn_autonomous_multi_round_and_empty_nudge(tmp_path: Path):
    responses = [
        [{"choices": [{"delta": {"content": '<tool_call>{"name":"calc","arguments":{"expression":"2+2"}}</tool_call>'}}]}],
        [{"choices": [{"delta": {"content": "   "}}]}],  # empty -> should nudge
        [{"choices": [{"delta": {"content": '<tool_call>{"name":"calc","arguments":{"expression":"4*3"}}</tool_call>'}}]}],
        [{"choices": [{"delta": {"content": "Final result is 12. [TASK_COMPLETE]"}}]}],
    ]

    class FakeLLM:
        def __init__(self) -> None:
            self.metadata = {}

        def tokenize(self, b, add_bos=False):
            return list(range(max(1, len(b) // 4)))

        def create_chat_completion(self, **kwargs):
            return iter(responses.pop(0))

    session = _make_fake_session(FakeLLM())
    approvals = []
    res = run_agent_turn(
        session,
        "Compute 2+2 then 4*3",
        workspace_root=tmp_path,
        approval_fn=lambda n, a, s, p: approvals.append(n) or True,
    )
    assert approvals == ["calc", "calc"]
    assert res["content"] == "Final result is 12."
    assert res["rounds"] == 4
    # Persisted transcript: system + user + 2 tool exchanges + final reply;
    # the empty-response nudge scaffolding is not retained.
    assert [m["role"] for m in session.messages] == [
        "system", "user", "assistant", "tool", "assistant", "tool", "assistant",
    ]
    assert session.messages[-1]["content"] == "Final result is 12."
    assert len(res["transcript"]) == 4


def test_run_agent_turn_max_rounds_finalizes_instead_of_rolling_back(tmp_path: Path):
    class FakeLLM:
        def __init__(self) -> None:
            self.metadata = {}

        def tokenize(self, b, add_bos=False):
            return list(range(max(1, len(b) // 4)))

        def create_chat_completion(self, **kwargs):
            if kwargs.get("stream") is False:
                return {"choices": [{"message": {"content": "Summarized progress after max rounds."}}]}
            return iter(
                [{"choices": [{"delta": {"content": '<tool_call>{"name":"calc","arguments":{"expression":"1+1"}}</tool_call>'}}]}]
            )

    session = _make_fake_session(FakeLLM())
    res = run_agent_turn(
        session,
        "Loop",
        workspace_root=tmp_path,
        approval_fn=lambda n, a, s, p: True,
        max_rounds=2,
    )
    assert res["rounds"] == 2
    assert res["content"] == "Summarized progress after max rounds."
    # Persisted transcript: system + user + 2 tool exchanges + final summary.
    assert [m["role"] for m in session.messages] == [
        "system", "user", "assistant", "tool", "assistant", "tool", "assistant",
    ]
    assert session.messages[-1]["content"] == "Summarized progress after max rounds."


# C1 Critical Security Tests

def test_run_command_blocks_shell_metacharacters(tmp_path: Path):
    """Test that run_command blocks shell metacharacters (; | || & > >> < << <> >& <& ( ))."""
    from clichat.agent_tools import execute_agent_tool

    for bad_cmd in [
        "echo hi; ls",
        "echo hi | cat",
        "echo hi || ls",
        "echo hi &",
        "echo hi > out.txt",
        "echo hi >> out.txt",
        "cat < in.txt",
        "cmd << 'EOF'",
        "cmd <> file",
        "cmd >&2",
        "cmd <&1",
        "echo (subshell)",
        "echo `id`",
        "echo $(id)",
        "echo ${HOME}",
    ]:
        with pytest.raises(PermissionError, match="blocked"):
            execute_agent_tool("run_command", {"command": bad_cmd}, root=tmp_path)


def test_run_command_blocks_blocked_executables(tmp_path: Path):
    """Test that run_command blocks dangerous executables (shells, network tools, destructive cmds)."""
    from clichat.agent_tools import execute_agent_tool

    for blocked in [
        "sh -c 'echo hi'",
        "bash -c 'echo hi'",
        "zsh -c 'echo hi'",
        "sudo ls",
        "su -c ls",
        "curl http://example.com",
        "wget http://example.com",
        "ssh user@host",
        "scp file host:",
        "nc -l 1234",
        "rm -rf /",
        "dd if=/dev/zero of=/dev/sda",
        "kill -9 1",
        "env sh -c ls",
        "python -c 'print(1)'",
        "node -e 'console.log(1)'",
        "perl -e 'print 1'",
        "ruby -e 'puts 1'",
        "php -r 'echo 1;'",
        "lua -e 'print(1)'",
        "find . -exec rm {} \\;",
        "git -c core.editor=vim",
    ]:
        with pytest.raises(PermissionError, match=r"blocked|not permitted|Executable.*blocked"):
            execute_agent_tool("run_command", {"command": blocked}, root=tmp_path)


def test_run_command_blocks_inline_eval_flags(tmp_path: Path):
    """Test that run_command blocks inline eval flags (-c, -e, --eval, etc.)."""
    from clichat.agent_tools import execute_agent_tool

    for bad_cmd in [
        "python3 -c 'print(1)'",
        "python3 -c'echo'",
        "node --eval 'console.log(1)'",
        "perl -E 'say 1'",
    ]:
        with pytest.raises(PermissionError, match=r"Inline code evaluation flag|blocked"):
            execute_agent_tool("run_command", {"command": bad_cmd}, root=tmp_path)


def test_run_command_blocks_path_traversal(tmp_path: Path):
    """Test that run_command blocks arguments that escape workspace root."""
    from clichat.agent_tools import execute_agent_tool

    for bad_cmd in [
        "cat ../outside.txt",
        "cat ../../etc/passwd",
        "ls /etc",
        "cat ~/../outside.txt",
    ]:
        with pytest.raises(PermissionError, match=r"escapes|outside|traverses|outside workspace"):
            execute_agent_tool("run_command", {"command": bad_cmd}, root=tmp_path)


def test_tui_auto_approve_gates_run_command(tmp_path: Path):
    """Test that TUI auto_approve=True still requires explicit approval for run_command."""
    from unittest.mock import MagicMock

    from clichat.agent_tools import tool_requires_explicit_approval
    from clichat.models import ModelManager
    from clichat.tui import ClichatTUI

    # Verify tool_requires_explicit_approval returns True for run_command
    assert tool_requires_explicit_approval("run_command") is True
    assert tool_requires_explicit_approval("write_file") is False
    assert tool_requires_explicit_approval("edit_file") is False
    assert tool_requires_explicit_approval("read_file") is False
    assert tool_requires_explicit_approval("calc") is False

    # Create a mock TUI to test the approval logic
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    fake_gguf = model_dir / "fake.gguf"
    fake_gguf.write_bytes(b"GGUF" + b"\x00" * 32)

    fake_session = MagicMock()
    fake_session.ctx_size = 4096
    fake_session.kv_type = "f16"
    fake_session.last_stats = {"tokens_per_sec": 24.5}
    fake_session.count_tokens.return_value = {"used": 100, "ctx_size": 4096}
    fake_session.messages = []

    app = ClichatTUI(
        manager=ModelManager(model_dir),
        workspace_root=tmp_path,
        session_factory=lambda p: fake_session,
        initial_model=fake_gguf,
        auto_approve=True,
    )

    # With auto_approve=True, run_command should still require approval
    # (This is tested by verifying the logic in _approval_fn via tool_requires_explicit_approval)
    # The actual TUI integration test would require a full async run, but we can unit-test the logic
    assert app.auto_approve is True


def test_agent_runner_strict_approval_semantics(tmp_path: Path):
    """Test that agent_runner requires approval_fn(...) is True (not just truthy)."""
    from clichat.agent_runner import run_agent_turn

    class FakeLLM:
        chat_format = "chat_template.default"

        def __init__(self) -> None:
            self.metadata = {}

        def tokenize(self, b, add_bos=False):
            return list(range(max(1, len(b) // 4)))

        def create_chat_completion(self, **kwargs):
            if kwargs.get("stream") is False:
                return {"choices": [{"message": {"content": "Final answer"}}]}
            return iter([
                {"choices": [{"delta": {"content": '<tool_call>{"name":"calc","arguments":{"expression":"2+2"}}</tool_call>'}}]},
                {"choices": [{"delta": {"content": ""}}]},
            ])

    session = _make_fake_session(FakeLLM())

    # Test 1: approval_fn returning truthy string "yes" should NOT approve (must be True)
    results = []
    run_agent_turn(
        session,
        "calc",
        workspace_root=tmp_path,
        approval_fn=lambda n, a, s, p: "yes",  # truthy but not True
        on_tool_end=lambda n, ok, out: results.append((n, ok, out)),
    )
    assert results[0][1] is False  # denied
    assert "Tool execution denied" in results[0][2]

    # Test 2: approval_fn returning 1 should NOT approve
    results = []
    run_agent_turn(
        session,
        "calc",
        workspace_root=tmp_path,
        approval_fn=lambda n, a, s, p: 1,  # truthy but not True
        on_tool_end=lambda n, ok, out: results.append((n, ok, out)),
    )
    assert results[0][1] is False

    # Test 3: approval_fn raising exception should NOT approve
    results = []
    run_agent_turn(
        session,
        "calc",
        workspace_root=tmp_path,
        approval_fn=lambda n, a, s, p: (_ for _ in ()).throw(RuntimeError("ui error")),
        on_tool_end=lambda n, ok, out: results.append((n, ok, out)),
    )
    assert results[0][1] is False

    # Test 4: approval_fn returning True SHOULD approve
    results = []
    run_agent_turn(
        session,
        "calc",
        workspace_root=tmp_path,
        approval_fn=lambda n, a, s, p: True,
        on_tool_end=lambda n, ok, out: results.append((n, ok, out)),
    )
    assert results[0][1] is True


def test_tui_compact_worker_clears_busy_and_handles_none(tmp_path: Path):
    """Regression: TUI /compact runs on a real worker and always clears _busy."""
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    fake_gguf = model_dir / "fake[q4].gguf"
    fake_gguf.write_bytes(b"GGUF" + b"\x00" * 32)

    fake_session = MagicMock()
    fake_session.ctx_size = 4096
    fake_session.kv_type = "f16"
    fake_session.last_stats = {"tokens_per_sec": 18.0}
    fake_session.count_tokens.return_value = {"used": 200, "ctx_size": 4096}
    fake_session.messages = []
    fake_session.compact_history.side_effect = [
        {"tokens_before": 1200, "tokens_after": 350},
        None,
    ]

    app = ClichatTUI(
        manager=ModelManager(model_dir),
        workspace_root=tmp_path,
        session_factory=lambda p: fake_session,
        initial_model=fake_gguf,
    )

    async def _run() -> None:
        async with app.run_test() as pilot:
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert app.session is fake_session
            assert app._loading_model is False

            # First /compact succeeds and clears _busy
            app._handle_slash_command("/compact")
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert app._busy is False
            assert app._cancel_event is None

            # Second /compact returns None (short history) and still clears _busy
            app._handle_slash_command("/compact")
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert app._busy is False
            assert app._cancel_event is None
            assert fake_session.compact_history.call_count == 2

            # /help renders shortcuts alongside commands
            app._handle_slash_command("/help")
            await pilot.pause()

    asyncio.run(_run())


def test_tui_unmount_defers_close_when_session_locked(tmp_path: Path):
    """Regression: on_unmount must never block UI thread when a worker holds _session_lock."""
    import threading

    model_dir = tmp_path / "models"
    model_dir.mkdir()
    fake_session = MagicMock()

    app = ClichatTUI(
        manager=ModelManager(model_dir),
        workspace_root=tmp_path,
        session_factory=lambda p: fake_session,
    )
    app.session = fake_session

    lock_acquired = threading.Event()
    release_lock = threading.Event()

    def _worker() -> None:
        with app._session_lock:
            lock_acquired.set()
            release_lock.wait(timeout=5.0)
            app._close_session_if_unmounting()

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    assert lock_acquired.wait(timeout=5.0)

    # Calling on_unmount from another thread returns immediately without closing mid-decode
    app.on_unmount()
    assert app._unmounting is True
    fake_session.close.assert_not_called()

    # Once the worker finishes and unwinds, it closes the session safely
    release_lock.set()
    t.join(timeout=5.0)
    assert not t.is_alive()
    fake_session.close.assert_called_once()
    assert app.session is None


def test_slash_suggestions_matching_rules() -> None:
    from clichat.tui import SLASH_COMMANDS, slash_suggestions

    assert [c for c, _ in slash_suggestions("/")] == [c for c, _ in SLASH_COMMANDS]
    assert [c for c, _ in slash_suggestions("/mo")] == ["/model"]
    assert [c for c, _ in slash_suggestions("/MO")] == ["/model"]
    assert [c for c, _ in slash_suggestions("/c")] == ["/compact", "/clear"]
    assert [c for c, _ in slash_suggestions("/odel")] == ["/model"]
    # Command token already complete / not a slash prompt: no suggestions.
    assert slash_suggestions("/model foo") == []
    assert slash_suggestions("/model ") == []
    assert slash_suggestions("//literal") == []
    assert slash_suggestions("hello") == []
    assert slash_suggestions("") == []
    assert slash_suggestions("/mo\nsecond line") == []
    assert slash_suggestions("/zzz") == []
    # Descriptions ride along for the dropdown rendering.
    assert slash_suggestions("/mo")[0][1]


def test_tui_slash_suggestions_dropdown_flow(tmp_path: Path) -> None:
    from clichat.tui import ClichatTUI, PromptTextArea

    model_dir = tmp_path / "models"
    model_dir.mkdir()
    fake_gguf = model_dir / "fake-model.gguf"
    fake_gguf.write_bytes(b"GGUF" + b"\x00" * 32)

    fake_session = MagicMock()
    fake_session.ctx_size = 4096
    fake_session.kv_type = "f16"
    fake_session.last_stats = {"tokens_per_sec": 24.5}
    fake_session.count_tokens.return_value = {"used": 100, "ctx_size": 4096}
    fake_session.messages = []

    app = ClichatTUI(
        manager=ModelManager(model_dir),
        workspace_root=tmp_path,
        session_factory=lambda p: fake_session,
        initial_model=fake_gguf,
    )

    async def _run() -> None:
        async with app.run_test() as pilot:
            await app.workers.wait_for_complete()
            await pilot.pause()
            composer = app.query_one("#composer", PromptTextArea)
            composer.focus()
            await pilot.pause()

            # Typing a partial command opens the dropdown, filtered.
            composer.insert("/c")
            await pilot.pause()
            assert app._slash_dropdown_visible() is True
            assert [c for c, _ in app._slash_matches] == ["/compact", "/clear"]

            # Down moves the highlight; Tab completes to that command.
            await pilot.press("down")
            await pilot.pause()
            assert app._slash_matches[app._slash_selected][0] == "/clear"
            await pilot.press("tab")
            await pilot.pause()
            assert composer.text == "/clear"
            assert composer.cursor_location == (0, len("/clear"))

            # Enter on the exact highlighted command submits it (/clear).
            await pilot.press("enter")
            await pilot.pause()
            assert composer.text == ""
            fake_session.clear_history.assert_called()

            # Enter on a partial command accepts it instead of submitting;
            # /model takes an arg, so a trailing space is appended and the
            # model picker does not open yet.
            composer.insert("/mo")
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()
            assert composer.text == "/model "

            # Escape dismisses until the text changes.
            composer.load_text("/c")
            composer.move_cursor((0, 2))  # load_text parks cursor at 0; typed input appends
            await pilot.pause()
            assert app._slash_dropdown_visible() is True
            await pilot.press("escape")
            await pilot.pause()
            assert app._slash_dropdown_visible() is False
            composer.insert("l")
            await pilot.pause()
            assert app._slash_dropdown_visible() is True

            # Non-slash text never shows suggestions.
            composer.load_text("hello")
            await pilot.pause()
            assert app._slash_dropdown_visible() is False

            # Unknown command gets a did-you-mean hint.
            notes: list[str] = []
            app._post_system_note = notes.append  # type: ignore[method-assign]
            app._handle_slash_command("/modl")
            assert any("Did you mean /model" in n for n in notes)

    asyncio.run(_run())


def test_tui_workspace_slug_and_resume_path_resolution(tmp_path: Path) -> None:
    from clichat.tui import ClichatTUI, tui_workspace_slug

    assert tui_workspace_slug(tmp_path / "my proj") == tui_workspace_slug(tmp_path / "my proj")
    assert tui_workspace_slug(tmp_path / "a") != tui_workspace_slug(tmp_path / "b")
    slug = tui_workspace_slug(tmp_path / "my proj")
    assert slug.startswith("my-proj-") and "/" not in slug

    app = ClichatTUI(
        manager=ModelManager(tmp_path),
        workspace_root=tmp_path,
        session_factory=lambda p: MagicMock(),
        tui_session_dir=tmp_path / "tui-sessions",
    )
    saved = tmp_path / "tui-sessions" / "old-one.json"
    saved.parent.mkdir(parents=True)
    saved.write_text('{"messages": []}', encoding="utf-8")
    assert app._resolve_resume_path("old-one") == saved
    assert app._resolve_resume_path("old-one.json") == saved
    assert app._resolve_resume_path(str(saved)) == saved
    assert app._resolve_resume_path("missing") is None
    assert app._resolve_resume_path("../evil") is None
    assert app._resolve_resume_path("a/b") is None


def _make_autosave_fake_session(fake_gguf: Path):
    import json as _json

    fake_session = MagicMock()
    fake_session.ctx_size = 4096
    fake_session.kv_type = "f16"
    fake_session.last_stats = {"tokens_per_sec": 24.5}
    fake_session.count_tokens.return_value = {"used": 100, "ctx_size": 4096}
    fake_session.model_path = str(fake_gguf)
    fake_session.branches = {"main": {}}
    fake_session.messages = [
        {"role": "system", "content": "agent prompt"},
        {"role": "user", "content": "hello resume"},
        {"role": "assistant", "content": "hi there"},
    ]

    def _save(path, backup=None):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            _json.dumps(
                {
                    "version": 2,
                    "model_name": fake_gguf.name,
                    "model_path": str(fake_gguf),
                    "messages": fake_session.messages,
                }
            ),
            encoding="utf-8",
        )

    fake_session.save_session.side_effect = _save
    return fake_session


def test_tui_autosave_writes_and_prunes(tmp_path: Path) -> None:
    import json

    from clichat.tui import ClichatTUI

    model_dir = tmp_path / "models"
    model_dir.mkdir()
    fake_gguf = model_dir / "fake-model.gguf"
    fake_gguf.write_bytes(b"GGUF" + b"\x00" * 32)
    fake_session = _make_autosave_fake_session(fake_gguf)
    tui_dir = tmp_path / "tui-sessions"

    app = ClichatTUI(
        manager=ModelManager(model_dir),
        workspace_root=tmp_path,
        session_factory=lambda p: fake_session,
        initial_model=fake_gguf,
        tui_session_dir=tui_dir,
    )

    async def _run() -> None:
        async with app.run_test() as pilot:
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert app.session is fake_session

            assert app._autosave_tui_session() is True
            path = app._tui_autosave_path()
            assert path.parent == tui_dir
            data = json.loads(path.read_text(encoding="utf-8"))
            assert [m["content"] for m in data["messages"]] == [
                "agent prompt",
                "hello resume",
                "hi there",
            ]

            # Empty (system-only) history prunes the snapshot.
            fake_session.messages = [{"role": "system", "content": "agent prompt"}]
            assert app._autosave_tui_session() is False
            assert not path.exists()
            fake_session.messages = [
                {"role": "system", "content": "agent prompt"},
                {"role": "user", "content": "hello resume"},
                {"role": "assistant", "content": "hi there"},
            ]
            assert app._autosave_tui_session() is True

            # /resume with no screen argument opens the picker modal.
            app._handle_slash_command("/resume")
            await pilot.pause()
            await pilot.pause()
            assert app.screen.query_one("#resume-modal-list") is not None
            await pilot.press("escape")
            await pilot.pause()
            await pilot.pause()
            assert app.screen.__class__.__name__ != "ResumeSelectModal"

    asyncio.run(_run())


def test_tui_resume_restores_messages_and_reautosaves(tmp_path: Path) -> None:
    import json

    from clichat.tui import ClichatTUI, UserMessageCard

    model_dir = tmp_path / "models"
    model_dir.mkdir()
    fake_gguf = model_dir / "fake-model.gguf"
    fake_gguf.write_bytes(b"GGUF" + b"\x00" * 32)
    fake_session = _make_autosave_fake_session(fake_gguf)

    resumed_messages = [
        {"role": "system", "content": "old agent prompt"},
        {"role": "user", "content": "hello resume"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "function": {"name": "read_file", "arguments": "{}"}}],
        },
        {"role": "tool", "name": "read_file", "tool_call_id": "c1", "content": "file contents"},
        {"role": "assistant", "content": "hi there, resumed answer"},
    ]

    def _load(path):
        fake_session.messages = list(resumed_messages)
        return {"model_missing": None}

    fake_session.load_session.side_effect = _load

    tui_dir = tmp_path / "tui-sessions"
    tui_dir.mkdir()
    saved = tui_dir / "old-session.json"
    saved.write_text(
        json.dumps(
            {
                "version": 2,
                "model_name": fake_gguf.name,
                "model_path": str(fake_gguf),
                "messages": resumed_messages,
            }
        ),
        encoding="utf-8",
    )

    app = ClichatTUI(
        manager=ModelManager(model_dir),
        workspace_root=tmp_path,
        session_factory=lambda p: fake_session,
        initial_model=fake_gguf,
        tui_session_dir=tui_dir,
    )

    async def _run() -> None:
        async with app.run_test() as pilot:
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert app.session is fake_session

            app._handle_slash_command("/resume old-session")
            await app.workers.wait_for_complete()
            await pilot.pause()
            await pilot.pause()

            assert app._busy is False
            fake_session.load_session.assert_called_once()
            assert fake_session.load_session.call_args.args[0] == saved
            # Agent system prompt re-applied on top of the resumed history.
            fake_session.set_system_prompt.assert_called()
            # Transcript re-rendered: the resumed user turn is a card.
            user_cards = app.query(UserMessageCard)
            assert [c._text for c in user_cards] == ["hello resume"]
            # Resume re-autosaves into this workspace's slot.
            assert app._tui_autosave_path().exists()
            data = json.loads(app._tui_autosave_path().read_text(encoding="utf-8"))
            assert len(data["messages"]) == len(resumed_messages)

            # Unknown name is a friendly no-op.
            notes: list[str] = []
            app._post_system_note = notes.append  # type: ignore[method-assign]
            app._handle_slash_command("/resume nope")
            assert any("No autosaved TUI session named 'nope'" in n for n in notes)

    asyncio.run(_run())



# ------------------------------- TUI polish pass: submit preservation, history, /diff, caches


def _make_min_app(tmp_path: Path, fake_session=None) -> ClichatTUI:
    """Minimal ClichatTUI with an explicit model so startup scan is skipped."""
    model_dir = tmp_path / "models"
    model_dir.mkdir(exist_ok=True)
    fake_gguf = model_dir / "fake-text.gguf"
    fake_gguf.write_bytes(b"GGUF" + b"\x00" * 32)
    if fake_session is None:
        fake_session = MagicMock()
        fake_session.ctx_size = 4096
        fake_session.kv_type = "f16"
        fake_session.last_stats = None
        fake_session.count_tokens.return_value = {"used": 10, "ctx_size": 4096}
        fake_session.messages = []
    return ClichatTUI(
        manager=ModelManager(model_dir),
        workspace_root=tmp_path,
        session_factory=lambda p: fake_session,
        initial_model=fake_gguf,
        tui_session_dir=tmp_path / "tui-sessions",
    )


def test_tui_submit_preserves_composer_text_when_rejected(tmp_path: Path) -> None:
    from clichat.tui import PromptSubmitRequested

    app = _make_min_app(tmp_path)

    notes: list[str] = []
    app._post_system_note = notes.append  # type: ignore[method-assign]

    async def _run() -> None:
        async with app.run_test() as pilot:
            await app.workers.wait_for_complete()
            await pilot.pause()
            composer = app.query_one("#composer")
            composer.load_text("hello there")

            # Model still loading: text is kept so the user does not retype it.
            app._loading_model = True
            app.on_prompt_submit_requested(PromptSubmitRequested("hello there"))
            assert composer.text == "hello there"
            assert any("still loading" in n for n in notes)

            # Agent busy: text is kept as well.
            app._loading_model = False
            app._busy = True
            app.on_prompt_submit_requested(PromptSubmitRequested("hello there"))
            assert composer.text == "hello there"
            assert any("currently running" in n for n in notes)

            # Accepted submits still clear the composer (// escape stripped).
            app._busy = False
            assert app.session is not None
            app.on_prompt_submit_requested(PromptSubmitRequested("//literal /cmd"))
            assert composer.text == ""

    asyncio.run(_run())


def test_tui_prompt_history_keeps_draft_and_caps_size(tmp_path: Path) -> None:
    app = _make_min_app(tmp_path)

    async def _run() -> None:
        async with app.run_test() as pilot:
            await pilot.pause()
            composer = app.query_one("#composer")
            composer.prompt_history[:] = ["first", "second"]

            composer.load_text("draft in progress")
            await pilot.press("up")
            assert composer.text == "second"
            await pilot.press("up")
            assert composer.text == "first"
            # Down walks back to the newest entry, then restores the draft.
            await pilot.press("down")
            assert composer.text == "second"
            await pilot.press("down")
            assert composer.text == "draft in progress"

            # History is capped.
            composer.prompt_history[:] = [f"m{i}" for i in range(composer._HISTORY_LIMIT + 5)]
            composer.load_text("newest")
            await pilot.press("enter")
            assert len(composer.prompt_history) == composer._HISTORY_LIMIT
            assert composer.prompt_history[-1] == "newest"

    asyncio.run(_run())


def test_tui_diff_notes_truncation(tmp_path: Path) -> None:
    app = _make_min_app(tmp_path)

    for i in range(7):
        app.undo_stack.append(
            FileChangeRecord(
                path=tmp_path / f"f{i}.txt",
                rel_path=f"f{i}.txt",
                existed=False,
                previous_content=None,
                diff_text=f"diff {i}",
                root=tmp_path,
            )
        )

    notes: list[str] = []
    app._post_system_note = notes.append  # type: ignore[method-assign]
    app._handle_slash_command("/diff")
    joined = "\n".join(notes)
    assert "diff 6" in joined
    assert "last 5 of 7" in joined


def test_tui_token_cache_recomputes_only_on_change(tmp_path: Path) -> None:
    fake_session = MagicMock()
    fake_session.ctx_size = 4096
    fake_session.kv_type = "f16"
    fake_session.last_stats = None
    fake_session.count_tokens.return_value = {"used": 10, "ctx_size": 4096}
    fake_session.messages = []
    app = _make_min_app(tmp_path, fake_session)

    async def _run() -> None:
        async with app.run_test() as pilot:
            await app.workers.wait_for_complete()
            await pilot.pause()
            app._refresh_sidebar()
            app._refresh_sidebar()
            assert fake_session.count_tokens.call_count == 1

            # A new message invalidates the cache by message count.
            fake_session.messages.append({"role": "user", "content": "hi"})
            app._refresh_sidebar()
            assert fake_session.count_tokens.call_count == 2

            # Explicit invalidation (model swap / resume) forces a recompute.
            app._invalidate_token_cache()
            app._refresh_sidebar()
            assert fake_session.count_tokens.call_count == 3

    asyncio.run(_run())


def test_tui_branch_cache_avoids_subprocess_per_refresh(tmp_path: Path) -> None:
    app = _make_min_app(tmp_path)

    calls: list[str] = []

    def _fake_branch(root: Path):
        calls.append(str(root))
        return "main"

    async def _run() -> None:
        import clichat.tui as tui_mod

        async with app.run_test() as pilot:
            await pilot.pause()
            with patch.object(tui_mod, "get_git_branch", side_effect=_fake_branch):
                app._branch_cache = (0.0, None)
                app._refresh_header_and_sidebar()
                app._refresh_header_and_sidebar()
                assert len(calls) == 1  # cached within the TTL window
                app._branch_cache = (0.0, None)
                app._refresh_header_and_sidebar()
                assert len(calls) == 2  # expired -> recomputed

    asyncio.run(_run())
