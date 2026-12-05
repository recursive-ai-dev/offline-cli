"""Tests for Roadmap Horizon 1 & ask composability features."""

import io
import json
import os
import pty
import select
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import llama_cpp
from rich.console import Console
from typer.testing import CliRunner

from clichat import config as cfg_mod
from clichat import main
from clichat.chat import ChatSession, ContextOverflowError
from clichat.info import extract_model_info, format_bytes, format_params, inspect_gguf
from clichat.terminal import (
    ReadlineSession,
    complete_candidates,
    read_chat_input,
    stream_assistant_output,
)


def _make_fake_llm(reply_text: str = "ok") -> MagicMock:
    """Create a mock Llama instance with streaming chat completion and close()."""
    llm = MagicMock()
    llm.create_chat_completion.return_value = iter([
        {"choices": [{"delta": {"content": reply_text}}]}
    ])
    return llm


class ConfigAndPresetTests(unittest.TestCase):
    """Tests for config.toml parsing, presets, and CLI override precedence."""

    def test_load_missing_config_returns_builtin_presets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "nope.toml"
            loaded = cfg_mod.load_config(missing)
            self.assertFalse(loaded["exists"])
            self.assertEqual(loaded["defaults"], {})
            for name in ("precise", "balanced", "creative", "coding"):
                self.assertIn(name, loaded["presets"])

    def test_load_config_aliases_sections_and_custom_presets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg_file = tmp_dir / "config.toml"
            cfg_file.write_text(
                f"""
model_dir = "{tmp_dir}/models"
ctx = 8192
ctx_policy = "compact"
kv_type = "q8_0"
numa = true
speed = true
markdown = true
preset = "creative"

[sampling]
temp = 0.85
rp = 1.2
max_tokens = 256

[presets.story]
temperature = 1.1
top_k = 70
""",
                encoding="utf-8",
            )
            loaded = cfg_mod.load_config(cfg_file)
            self.assertTrue(loaded["exists"])
            d = loaded["defaults"]
            self.assertEqual(d["model_dir"], Path(f"{tmp_dir}/models"))
            self.assertEqual(d["ctx_size"], 8192)
            self.assertEqual(d["ctx_policy"], "compact")
            self.assertEqual(d["kv_type"], "q8_0")
            self.assertEqual(d["numa"], "distribute")
            self.assertTrue(d["show_speed"])
            self.assertTrue(d["markdown"])
            self.assertEqual(d["temperature"], 0.85)
            self.assertEqual(d["repeat_penalty"], 1.2)
            self.assertEqual(d["max_tokens"], 256)
            self.assertIn("story", loaded["presets"])
            self.assertEqual(loaded["presets"]["story"]["temperature"], 1.1)
            self.assertEqual(loaded["presets"]["story"]["top_k"], 70)

            # Precedence: CLI --preset overrides config, explicit CLI --temp overrides preset
            resolved = cfg_mod.resolve_runtime_settings(
                cli_values={"preset": "precise", "temperature": 0.42, "ctx_size": 4096},
                cli_sources={"preset": True, "temperature": True, "ctx_size": False},
                config=loaded,
            )
            self.assertEqual(resolved["ctx_size"], 8192)  # from config
            self.assertEqual(resolved["top_k"], 20)  # from precise preset
            self.assertEqual(resolved["temperature"], 0.42)  # explicit CLI beats preset

    def test_cli_config_init_and_preset_precedence_with_clirunner(self) -> None:
        captured = []

        def fake_completion(**kwargs):
            captured.append(kwargs)
            return iter([{"choices": [{"delta": {"content": "ok"}}]}])

        llm = MagicMock()
        llm.create_chat_completion.side_effect = fake_completion

        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model_dir = tmp_dir / "models"
            model_dir.mkdir()
            (model_dir / "m.gguf").write_bytes(b"gguf")
            cfg_path = tmp_dir / "clichat" / "config.toml"

            env = {"CLICHAT_CONFIG": str(cfg_path)}
            res_path = runner.invoke(main.app, ["config", "--path"], env=env)
            self.assertEqual(res_path.exit_code, 0)
            self.assertEqual(res_path.stdout.strip(), str(cfg_path))

            res_init = runner.invoke(main.app, ["config", "--init"], env=env)
            self.assertEqual(res_init.exit_code, 0)
            self.assertTrue(cfg_path.is_file())

            # Re-init without --force fails
            res_dup = runner.invoke(main.app, ["config", "--init"], env=env)
            self.assertEqual(res_dup.exit_code, 1)

            cfg_path.write_text(
                f'model_dir = "{model_dir}"\nctx_size = 2048\npreset = "creative"\n',
                encoding="utf-8",
            )
            with patch("clichat.chat.Llama", return_value=llm) as mock_llama:
                asked = runner.invoke(
                    main.app,
                    ["ask", "--temp", "0.33", "Hello"],
                    env=env,
                )
            self.assertEqual(asked.exit_code, 0, msg=asked.stderr)
            self.assertEqual(mock_llama.call_args.kwargs["n_ctx"], 2048)
            self.assertEqual(captured[0]["temperature"], 0.33)
            self.assertEqual(captured[0]["top_k"], 60)  # creative preset retained


class GgufInspectionTests(unittest.TestCase):
    """Tests for GGUF inspection via vocab_only=True and /info commands."""

    @patch("clichat.info.Llama")
    def test_inspect_gguf_extracts_metadata_and_memory_estimate(self, mock_llama_cls: MagicMock) -> None:
        llm = MagicMock()
        llm.chat_format = "chat_template.default"
        llm.metadata = {
            "general.architecture": "llama",
            "general.name": "TinyLlama",
            "general.size_label": "1.1B",
            "general.file_type": llama_cpp.LLAMA_FTYPE_MOSTLY_Q4_K_M,
            "llama.context_length": 32768,
            "llama.block_count": 22,
            "llama.embedding_length": 2048,
            "llama.attention.head_count": 32,
            "llama.attention.head_count_kv": 4,
            "llama.vocab_size": 32000,
            "tokenizer.chat_template": "{% for m in messages %}{{ m['content'] }}{% endfor %}",
        }
        llm._model.n_params.return_value = 1_100_000_000
        llm._model.size.return_value = 600_000_000
        llm._model.n_ctx_train.return_value = 0  # simulates vocab_only=True behavior
        mock_llama_cls.return_value = llm

        with tempfile.TemporaryDirectory() as tmp:
            gguf = Path(tmp) / "tiny.gguf"
            gguf.write_bytes(b"gguf")
            info_f16 = inspect_gguf(gguf, target_ctx=4096, kv_type="f16")
            info_q4 = inspect_gguf(gguf, target_ctx=4096, kv_type="q4_0")

        mock_llama_cls.assert_called()
        self.assertTrue(mock_llama_cls.call_args.kwargs["vocab_only"])
        self.assertEqual(mock_llama_cls.call_args.kwargs["n_gpu_layers"], 0)
        llm.close.assert_called()

        self.assertEqual(info_f16["architecture"], "llama")
        self.assertEqual(info_f16["quantization"], "Q4_K_M")
        self.assertEqual(info_f16["n_ctx_train"], 32768)
        self.assertEqual(info_f16["n_params"], 1_100_000_000)
        self.assertTrue(info_f16["has_chat_template"])
        self.assertGreater(info_f16["estimated_kv_bytes"], info_q4["estimated_kv_bytes"])
        self.assertEqual(format_params(1_100_000_000), "1.10B")
        self.assertIn("MiB", format_bytes(16 * 1024 * 1024))

    @patch("clichat.info.Llama")
    @patch("clichat.chat.Llama")
    def test_cli_info_and_slash_info_commands(
        self, mock_chat_llama: MagicMock, mock_info_llama: MagicMock
    ) -> None:
        llm = MagicMock()
        llm.chat_format = "chatml"
        llm.metadata = {
            "general.architecture": "qwen2",
            "general.file_type": llama_cpp.LLAMA_FTYPE_MOSTLY_Q8_0,
            "qwen2.context_length": 65536,
            "qwen2.block_count": 24,
            "qwen2.embedding_length": 1536,
            "qwen2.attention.head_count": 12,
            "qwen2.attention.head_count_kv": 2,
            "tokenizer.chat_template": "{{ messages }}",
        }
        llm._model.n_params.return_value = 1_500_000_000
        llm._model.size.return_value = 1_600_000_000
        mock_chat_llama.return_value = llm
        mock_info_llama.return_value = llm

        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model_dir = tmp_dir / "models"
            model_dir.mkdir()
            model_file = model_dir / "qwen-Q8_0.gguf"
            model_file.write_bytes(b"gguf")

            res = runner.invoke(
                main.app,
                ["info", "--model-dir", str(model_dir), "--ctx", "8192", "--kv-type", "q8_0", "--template"],
                env={"CLICHAT_CONFIG": str(tmp_dir / "none.toml")},
            )
            self.assertEqual(res.exit_code, 0, msg=res.stderr)
            self.assertIn("qwen2", res.stdout)
            self.assertIn("Q8_0", res.stdout)
            self.assertIn("65536", res.stdout)
            self.assertIn("Embedded Chat Template", res.stdout)

            # /info inside chat uses active model without calling inspect_gguf
            buf = io.StringIO()
            orig_console = main.console
            main.console = Console(file=buf, force_terminal=False, color_system=None, width=120)
            try:
                session = ChatSession(str(model_file), ctx_size=4096)
                mock_info_llama.reset_mock()
                main._handle_command(session, "/info", model_dir=model_dir)
                mock_info_llama.assert_not_called()
                self.assertIn("GGUF Model Info", buf.getvalue())
                self.assertIn("qwen2", buf.getvalue())
            finally:
                main.console = orig_console


class ContextProtectionTests(unittest.TestCase):
    """Tests for pre-flight overflow policies (error, trim, compact) and /compact."""

    @patch("clichat.chat.Llama")
    def test_ctx_policy_trim_and_error_and_recovery(self, mock_llama_cls: MagicMock) -> None:
        llm = MagicMock()
        llm.create_chat_completion.side_effect = lambda **kw: iter([
            {"choices": [{"delta": {"content": "ok"}}]}
        ])
        # Simple 1 byte = 1 token tokenizer so token math is deterministic
        llm.tokenize.side_effect = lambda b, add_bos=True, special=False: list(range(len(b)))
        mock_llama_cls.return_value = llm

        # ctx_size=200, max_tokens=50 -> prompt_budget = 150
        session = ChatSession(
            "dummy.gguf",
            ctx_size=200,
            max_tokens=50,
            system_prompt="SYS",
            ctx_policy="trim",
        )
        list(session.stream_chat("A" * 40))
        list(session.stream_chat("B" * 40))
        # Third message triggers trim of oldest turn while preserving system_prompt
        list(session.stream_chat("C" * 55))

        self.assertEqual(session.messages[0], {"role": "system", "content": "SYS"})
        contents = [m["content"] for m in session.messages]
        self.assertNotIn("A" * 40, contents)
        self.assertIn("C" * 55, contents)
        self.assertIsNotNone(session.last_context_notice)
        self.assertIn("trimmed", session.last_context_notice.lower())

        # Error policy raises ContextOverflowError and keeps history intact
        session.set_ctx_policy("error")
        before_len = len(session.messages)
        with self.assertRaises(ContextOverflowError):
            list(session.stream_chat("D" * 90))
        self.assertEqual(len(session.messages), before_len)

        # Even under trim, a single huge prompt restores prior history cleanly
        session.set_ctx_policy("trim")
        snapshot = [dict(m) for m in session.messages]
        with self.assertRaises(ContextOverflowError):
            list(session.stream_chat("E" * 300))
        self.assertEqual(session.messages, snapshot)

    @patch("clichat.chat.Llama")
    def test_compact_history_and_ctx_policy_compact(self, mock_llama_cls: MagicMock) -> None:
        def fake_completion(**kwargs):
            msgs = kwargs["messages"]
            if msgs and "Summarize the following" in msgs[-1]["content"]:
                return iter([{"choices": [{"delta": {"content": "- User likes Python."}}]}])
            return iter([{"choices": [{"delta": {"content": "Noted!"}}]}])

        llm = MagicMock()
        llm.create_chat_completion.side_effect = fake_completion
        llm.tokenize.side_effect = lambda b, add_bos=True, special=False: list(range(len(b)))
        mock_llama_cls.return_value = llm

        session = ChatSession(
            "dummy.gguf",
            ctx_size=260,
            max_tokens=40,
            system_prompt="Be helpful.",
            ctx_policy="compact",
        )
        list(session.stream_chat("Turn one details: " + ("x" * 40)))
        list(session.stream_chat("Turn two details: " + ("y" * 40)))
        # Turn 3 triggers automatic compaction
        list(session.stream_chat("Turn three question: " + ("z" * 45)))

        self.assertEqual(session.messages[0], {"role": "system", "content": "Be helpful."})
        self.assertTrue(
            any("[Summary]" in m["content"] for m in session.messages)
        )
        # Roles after system strictly alternate user / assistant
        roles = [m["role"] for m in session.messages[1:]]
        self.assertEqual(roles, ["user", "assistant"] * (len(roles) // 2))
        self.assertIsNotNone(session.last_context_notice)
        self.assertIn("compacted", session.last_context_notice.lower())

        # Manual /compact command test
        buf = io.StringIO()
        orig_console = main.console
        main.console = Console(file=buf, force_terminal=False, color_system=None, width=120)
        try:
            main._handle_command(session, "/compact")
            self.assertIn("Compacted", buf.getvalue())
        finally:
            main.console = orig_console

    @patch("clichat.chat.Llama")
    def test_chunked_compaction_and_slash_tuning_commands(self, mock_llama_cls: MagicMock) -> None:
        summary_calls = []

        def fake_completion(**kwargs):
            msgs = kwargs["messages"]
            if msgs and "Summarize the following" in msgs[-1]["content"]:
                summary_calls.append(msgs[-1]["content"])
                return iter([{"choices": [{"delta": {"content": "chunk-summary"}}]}])
            return iter([{"choices": [{"delta": {"content": "ok"}}]}])

        llm = MagicMock()
        llm.create_chat_completion.side_effect = fake_completion
        llm.tokenize.side_effect = lambda b, add_bos=True, special=False: list(range(len(b)))
        mock_llama_cls.return_value = llm

        session = ChatSession("dummy.gguf", ctx_size=320)
        # Add multiple turns whose total exceeds single summarization chunk budget
        for i in range(4):
            session.messages.append({"role": "user", "content": f"U{i}:" + ("a" * 60)})
            session.messages.append({"role": "assistant", "content": f"A{i}:" + ("b" * 60)})

        res = session.compact_history(keep_recent_turns=0)
        self.assertIsNotNone(res)
        self.assertGreater(len(summary_calls), 1)
        self.assertEqual(res["summarized_messages"], 8)

        buf = io.StringIO()
        orig_console = main.console
        main.console = Console(file=buf, force_terminal=False, color_system=None, width=120)
        try:
            main._handle_command(session, "/preset")
            self.assertIn("Sampling Presets", buf.getvalue())
            main._handle_command(session, "/preset coding")
            self.assertEqual(session.temperature, 0.15)
            self.assertEqual(session.active_preset, "coding")

            main._handle_command(session, "/markdown on")
            self.assertTrue(session.markdown)
            main._handle_command(session, "/markdown")
            self.assertFalse(session.markdown)

            main._handle_command(session, "/ctx-policy error")
            self.assertEqual(session.ctx_policy, "error")
            main._handle_command(session, "/set threads_batch 6")
            self.assertEqual(session.threads_batch, 6)
            main._handle_command(session, "/set kv_type q8_0")
            self.assertEqual(session.kv_type, "q8_0")
        finally:
            main.console = orig_console


class RuntimeTuningAndKvCacheTests(unittest.TestCase):
    """Tests for llama.cpp CPU flags, KV quantization, flash_attn, and session round-trip."""

    @patch("clichat.chat.Llama")
    def test_runtime_flags_and_quantized_kv_auto_enables_flash_attn(
        self, mock_llama_cls: MagicMock
    ) -> None:
        mock_llama_cls.return_value = _make_fake_llm()

        session = ChatSession(
            "dummy.gguf",
            ctx_size=2048,
            threads=4,
            threads_batch=8,
            batch_size=256,
            ubatch_size=128,
            mlock=True,
            numa="distribute",
            kv_type="q8_0",
        )
        kwargs = mock_llama_cls.call_args.kwargs
        self.assertEqual(kwargs["n_threads"], 4)
        self.assertEqual(kwargs["n_threads_batch"], 8)
        self.assertEqual(kwargs["n_batch"], 256)
        self.assertEqual(kwargs["n_ubatch"], 128)
        self.assertTrue(kwargs["use_mlock"])
        self.assertTrue(kwargs["flash_attn"])  # auto-enabled for q8_0
        self.assertEqual(kwargs["numa"], llama_cpp.GGML_NUMA_STRATEGY_DISTRIBUTE)
        self.assertEqual(kwargs["type_k"], llama_cpp.GGML_TYPE_Q8_0)
        self.assertEqual(kwargs["type_v"], llama_cpp.GGML_TYPE_Q8_0)

        # Explicitly disabling flash_attn with quantized KV raises clear ValueError
        with self.assertRaises(ValueError):
            ChatSession("dummy.gguf", kv_type="q4_0", flash_attn=False)

        # /set kv_type q4_0 reloads cleanly; save/load preserves runtime flags
        mock_llama_cls.reset_mock()
        mock_llama_cls.side_effect = [_make_fake_llm(), _make_fake_llm(), _make_fake_llm()]
        session.set_kv_type("q4_0")
        self.assertEqual(mock_llama_cls.call_args.kwargs["type_k"], llama_cpp.GGML_TYPE_Q4_0)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model_file = tmp_dir / "m.gguf"
            model_file.write_bytes(b"gguf")
            session.model_path = str(model_file)
            saved_path = tmp_dir / "sess.json"
            session.save_session(saved_path)

            other = ChatSession(str(model_file), ctx_size=4096)
            info = other.load_session(saved_path)
            self.assertTrue(info["runtime_changed"])
            self.assertEqual(other.kv_type, "q4_0")
            self.assertEqual(other.batch_size, 256)
            self.assertEqual(other.ubatch_size, 128)
            self.assertTrue(other.mlock)
            self.assertEqual(other.numa, "distribute")
            self.assertEqual(other.threads_batch, 8)


class TerminalPolishTests(unittest.TestCase):
    """Tests for Markdown streaming, readline completion, and multi-line input."""

    def test_markdown_streaming_renders_rich_output(self) -> None:
        buf = io.StringIO()
        console = Console(file=buf, force_terminal=False, color_system=None, width=80)
        stream_assistant_output(
            console,
            ["# Heading\n\n", "Hello **bold** world.\n"],
            markdown=True,
        )
        out = buf.getvalue()
        self.assertIn("Heading", out)
        self.assertIn("Hello bold world.", out)

    def test_tab_completion_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model_dir = tmp_dir / "models"
            sub = model_dir / "Pack"
            sub.mkdir(parents=True)
            (sub / "Llama-3.gguf").write_bytes(b"gguf")
            session_dir = tmp_dir / "sessions"
            session_dir.mkdir()
            (session_dir / "notes.json").write_text("{}", encoding="utf-8")
            (session_dir / "work.json").write_text("{}", encoding="utf-8")
            sample_file = tmp_dir / "persona.md"
            sample_file.write_text("hi", encoding="utf-8")

            self.assertIn("/model", complete_candidates("/mo", "/mo"))
            self.assertIn("threads_batch", complete_candidates("/set th", "th"))
            self.assertEqual(
                complete_candidates("/set kv_type q", "q"),
                ["q8_0", "q4_0"],
            )
            self.assertEqual(
                complete_candidates("/ctx-policy c", "c"),
                ["compact"],
            )
            self.assertEqual(
                complete_candidates("/preset c", "c", presets=["balanced", "coding", "creative"]),
                ["coding", "creative"],
            )
            self.assertEqual(
                complete_candidates("/model Ll", "Ll", model_dir=model_dir),
                ["Pack/Llama-3.gguf"],
            )
            self.assertEqual(
                complete_candidates("/load n", "n", session_dir=session_dir),
                ["notes"],
            )
            path_hits = complete_candidates(f"/charfile {tmp_dir}/p", f"{tmp_dir}/p")
            self.assertIn(str(sample_file), path_hits)

    def test_read_chat_input_backslash_and_code_fence_continuation(self) -> None:
        buf = io.StringIO()
        console = Console(file=buf, force_terminal=False, color_system=None, width=80)

        with patch("clichat.terminal.Prompt.ask", return_value="line1\\"):
            with patch.object(console, "input", side_effect=["line2\\", "line3"]):
                result = read_chat_input(console)
        self.assertEqual(result, "line1\nline2\nline3")

        with patch("clichat.terminal.Prompt.ask", return_value="```python"):
            with patch.object(console, "input", side_effect=["print(1)", "```"]):
                result_fence = read_chat_input(console)
        self.assertEqual(result_fence, "```python\nprint(1)\n```")

        with patch("clichat.terminal.Prompt.ask", return_value="```python"):
            with patch.object(console, "input", side_effect=["/cancel"]):
                cancelled = read_chat_input(console)
        self.assertEqual(cancelled, "")

    def test_readline_pty_bracketed_paste_and_alt_enter(self) -> None:
        code = (
            "from clichat.terminal import ReadlineSession\n"
            "with ReadlineSession(history_file=None, model_dir_getter=lambda: None, "
            "session_dir_getter=lambda: None, presets_getter=lambda: []):\n"
            "    val = input('P> ')\n"
            "print('RESULT:' + repr(val))\n"
        )
        master, slave = pty.openpty()
        child_env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
        proc = subprocess.Popen(
            [sys.executable, "-c", code],
            stdin=slave,
            stdout=slave,
            stderr=slave,
            env=child_env,
            close_fds=True,
        )
        os.close(slave)
        try:
            time.sleep(0.2)
            # Bracketed paste with newline + Alt+Enter + third line + Enter
            os.write(master, b"\x1b[200~first\nsecond\x1b[201~\x1b\rthird\r")
            output = b""
            deadline = time.time() + 4.0
            while time.time() < deadline:
                ready, _, _ = select.select([master], [], [], 0.2)
                if ready:
                    try:
                        chunk = os.read(master, 4096)
                        if not chunk:
                            break
                        output += chunk
                    except OSError:
                        break
                elif proc.poll() is not None:
                    break
            proc.wait(timeout=2)
        finally:
            os.close(master)

        decoded = output.decode("utf-8", errors="replace")
        self.assertIn("RESULT:'first\\nsecond\\nthird'", decoded)


class AskComposabilityTests(unittest.TestCase):
    """Tests for Unix composability features in clichat ask."""

    @patch("clichat.chat.Llama")
    def test_ask_stdin_files_constraints_and_stats(self, mock_llama_cls: MagicMock) -> None:
        captured = []

        def fake_completion(**kwargs):
            captured.append(kwargs)
            return iter([{"choices": [{"delta": {"content": '{"status":"ok"}'}}]}])

        llm = MagicMock()
        llm.create_chat_completion.side_effect = fake_completion
        llm.tokenize.return_value = [1, 2, 3]
        mock_llama_cls.return_value = llm

        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model_dir = tmp_dir / "models"
            model_dir.mkdir()
            (model_dir / "m.gguf").write_bytes(b"gguf")
            file_a = tmp_dir / "a.log"
            file_a.write_text("ERR disk full\n", encoding="utf-8")
            schema_file = tmp_dir / "schema.json"
            schema_file.write_text(
                json.dumps({
                    "type": "object",
                    "properties": {"status": {"type": "string"}},
                    "required": ["status"],
                }),
                encoding="utf-8",
            )
            gbnf_file = tmp_dir / "yesno.gbnf"
            gbnf_file.write_text('root ::= "yes" | "no"', encoding="utf-8")
            env = {"CLICHAT_CONFIG": str(tmp_dir / "none.toml")}

            # Piped stdin + --file + prompt + --stop + --json + --stats
            res1 = runner.invoke(
                main.app,
                [
                    "ask",
                    "--model-dir",
                    str(model_dir),
                    "-f",
                    str(file_a),
                    "--stop",
                    "END",
                    "--json",
                    "--stats",
                    "Summarize",
                ],
                input="stdin log line\n",
                env=env,
            )
            self.assertEqual(res1.exit_code, 0, msg=res1.stderr)
            self.assertEqual(res1.stdout, '{"status":"ok"}\n')
            self.assertIn("tok/s", res1.stderr)
            prompt_sent = captured[0]["messages"][0]["content"]
            self.assertIn("[File:", prompt_sent)
            self.assertIn("ERR disk full", prompt_sent)
            self.assertIn("[Stdin]", prompt_sent)
            self.assertIn("stdin log line", prompt_sent)
            self.assertIn("Summarize", prompt_sent)
            self.assertEqual(captured[0]["stop"], ["END"])
            self.assertEqual(captured[0]["response_format"], {"type": "json_object"})

            # Stdin alone without prompt arg + --json-schema
            res2 = runner.invoke(
                main.app,
                ["ask", "--model-dir", str(model_dir), "--json-schema", str(schema_file)],
                input="Evaluate this payload\n",
                env=env,
            )
            self.assertEqual(res2.exit_code, 0, msg=res2.stderr)
            self.assertEqual(captured[1]["messages"][0]["content"], "Evaluate this payload")
            self.assertIsNotNone(captured[1]["grammar"])

            # --grammar GBNF file
            res3 = runner.invoke(
                main.app,
                ["ask", "--model-dir", str(model_dir), "--grammar", str(gbnf_file), "Yes or no?"],
                env=env,
            )
            self.assertEqual(res3.exit_code, 0, msg=res3.stderr)
            self.assertIsNotNone(captured[2]["grammar"])

            # Mutually exclusive constraints fail with exit code 1
            res_bad = runner.invoke(
                main.app,
                ["ask", "--model-dir", str(model_dir), "--json", "--grammar", str(gbnf_file), "Hi"],
                env=env,
            )
            self.assertEqual(res_bad.exit_code, 1)

            # Missing --file fails cleanly
            res_missing_file = runner.invoke(
                main.app,
                ["ask", "--model-dir", str(model_dir), "-f", str(tmp_dir / "nope.txt"), "Hi"],
                env=env,
            )
            self.assertEqual(res_missing_file.exit_code, 1)

            # No prompt, no --file, empty stdin fails cleanly
            res_empty = runner.invoke(
                main.app,
                ["ask", "--model-dir", str(model_dir)],
                input="",
                env=env,
            )
            self.assertEqual(res_empty.exit_code, 1)


if __name__ == "__main__":
    unittest.main()
