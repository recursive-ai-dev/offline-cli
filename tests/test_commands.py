"""Tests for slash commands, ModelManager, and ChatSession behavior."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from rich.console import Console
from typer.testing import CliRunner

from clichat import main
from clichat.chat import ChatSession
from clichat.models import ModelManager


def _make_fake_llm(reply_text: str = "ok") -> MagicMock:
    """Create a mock Llama instance with streaming chat completion and close()."""
    llm = MagicMock()
    llm.create_chat_completion.return_value = iter([
        {"choices": [{"delta": {"content": reply_text}}]}
    ])
    return llm


class ChatSessionTests(unittest.TestCase):
    """Unit tests for ChatSession context reloading and character prompts."""

    @patch("clichat.chat.Llama")
    def test_set_context_size_reloads_model_and_preserves_history(self, mock_llama_cls: MagicMock) -> None:
        first_llm = _make_fake_llm("first")
        second_llm = _make_fake_llm("second")
        mock_llama_cls.side_effect = [first_llm, second_llm]

        session = ChatSession("dummy.gguf", ctx_size=4096, system_prompt="Base system")
        list(session.stream_chat("Hello"))
        self.assertEqual(
            session.messages,
            [
                {"role": "system", "content": "Base system"},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "first"},
            ],
        )

        session.set_context_size(8192)

        first_llm.close.assert_called_once()
        self.assertIs(session.llm, second_llm)
        self.assertEqual(session.ctx_size, 8192)
        self.assertEqual(session.get_params()["ctx_size"], 8192)
        self.assertEqual(mock_llama_cls.call_args_list[1].kwargs["n_ctx"], 8192)
        self.assertEqual(len(session.messages), 3)

    @patch("clichat.chat.Llama")
    def test_set_context_size_syncs_with_actual_n_ctx(self, mock_llama_cls: MagicMock) -> None:
        first_llm = _make_fake_llm()
        first_llm.n_ctx.return_value = 4096
        clamped_llm = _make_fake_llm()
        clamped_llm.n_ctx.return_value = 256
        mock_llama_cls.side_effect = [first_llm, clamped_llm]

        session = ChatSession("dummy.gguf", ctx_size=4096)
        session.set_context_size(128)
        self.assertEqual(session.ctx_size, 256)

    @patch("clichat.chat.Llama")
    def test_set_context_size_rejects_non_positive(self, mock_llama_cls: MagicMock) -> None:
        llm = _make_fake_llm()
        mock_llama_cls.return_value = llm
        session = ChatSession("dummy.gguf", ctx_size=4096)

        with self.assertRaises(ValueError):
            session.set_context_size(0)
        with self.assertRaises(ValueError):
            session.set_context_size(-512)

        llm.close.assert_not_called()
        self.assertEqual(session.ctx_size, 4096)

    @patch("clichat.chat.Llama")
    def test_set_context_size_recovers_on_reload_failure(self, mock_llama_cls: MagicMock) -> None:
        first_llm = _make_fake_llm()
        recovered_llm = _make_fake_llm()
        mock_llama_cls.side_effect = [first_llm, RuntimeError("OOM"), recovered_llm]

        session = ChatSession("dummy.gguf", ctx_size=4096)
        with self.assertRaises(RuntimeError):
            session.set_context_size(65536)

        self.assertIs(session.llm, recovered_llm)
        self.assertEqual(session.ctx_size, 4096)

    @patch("clichat.chat.Llama")
    def test_set_context_size_double_failure_marks_unloaded(self, mock_llama_cls: MagicMock) -> None:
        first_llm = _make_fake_llm()
        mock_llama_cls.side_effect = [first_llm, RuntimeError("OOM"), RuntimeError("Still OOM")]

        session = ChatSession("dummy.gguf", ctx_size=4096)
        with self.assertRaises(RuntimeError):
            session.set_context_size(65536)

        self.assertIsNone(session.llm)
        with self.assertRaises(RuntimeError):
            list(session.stream_chat("Hello"))

    @patch("clichat.chat.Llama")
    def test_char_prompt_prepends_only_to_latest_user_message(self, mock_llama_cls: MagicMock) -> None:
        captured_messages = []

        def fake_completion(**kwargs):
            # Snapshot messages at the time create_chat_completion is invoked
            captured_messages.append([dict(m) for m in kwargs["messages"]])
            return iter([{"choices": [{"delta": {"content": "Ahoy!"}}]}])

        llm = MagicMock()
        llm.create_chat_completion.side_effect = fake_completion
        mock_llama_cls.return_value = llm

        session = ChatSession("dummy.gguf", system_prompt="Base sys")
        session.set_char_prompt("Speak like a Pirate.")

        self.assertEqual("".join(session.stream_chat("Hello there")), "Ahoy!")
        self.assertEqual("".join(session.stream_chat("How are you?")), "Ahoy!")

        # History stores raw user messages cleanly
        self.assertEqual(
            session.messages,
            [
                {"role": "system", "content": "Base sys"},
                {"role": "user", "content": "Hello there"},
                {"role": "assistant", "content": "Ahoy!"},
                {"role": "user", "content": "How are you?"},
                {"role": "assistant", "content": "Ahoy!"},
            ],
        )

        # Turn 1 sent char_prompt above Turn 1 user message
        self.assertEqual(
            captured_messages[0],
            [
                {"role": "system", "content": "Base sys"},
                {"role": "user", "content": "Speak like a Pirate.\n\nHello there"},
            ],
        )
        # Turn 2 kept Turn 1 clean and placed char_prompt only on top of Turn 2 user message
        self.assertEqual(
            captured_messages[1],
            [
                {"role": "system", "content": "Base sys"},
                {"role": "user", "content": "Hello there"},
                {"role": "assistant", "content": "Ahoy!"},
                {"role": "user", "content": "Speak like a Pirate.\n\nHow are you?"},
            ],
        )

        # Clearing char prompt removes it cleanly on subsequent turns
        session.set_char_prompt(None)
        self.assertEqual("".join(session.stream_chat("Normal now")), "Ahoy!")
        self.assertEqual(captured_messages[2][-1], {"role": "user", "content": "Normal now"})

    @patch("clichat.chat.Llama")
    def test_clear_history_preserves_char_and_system_prompt(self, mock_llama_cls: MagicMock) -> None:
        mock_llama_cls.return_value = _make_fake_llm()
        session = ChatSession("dummy.gguf", system_prompt="Sys", char_prompt="Char")
        list(session.stream_chat("Hi"))
        session.clear_history()

        self.assertEqual(session.messages, [{"role": "system", "content": "Sys"}])
        self.assertEqual(session.char_prompt, "Char")

    @patch("clichat.chat.Llama")
    def test_failed_completion_pops_unsent_user_message(self, mock_llama_cls: MagicMock) -> None:
        llm = MagicMock()
        llm.create_chat_completion.side_effect = ValueError("context exceeded")
        mock_llama_cls.return_value = llm

        session = ChatSession("dummy.gguf")
        with self.assertRaises(ValueError):
            list(session.stream_chat("Too long"))

        self.assertEqual(session.messages, [])

    @patch("clichat.chat.Llama")
    def test_set_model_hot_swaps_and_recovers(self, mock_llama_cls: MagicMock) -> None:
        first_llm = _make_fake_llm("one")
        second_llm = _make_fake_llm("two")
        mock_llama_cls.side_effect = [first_llm, second_llm, RuntimeError("bad"), first_llm]

        session = ChatSession("a.gguf", ctx_size=2048, system_prompt="Sys", char_prompt="Char")
        list(session.stream_chat("Hi"))

        session.set_model("b.gguf")
        first_llm.close.assert_called_once()
        self.assertEqual(session.model_path, "b.gguf")
        self.assertIs(session.llm, second_llm)
        self.assertEqual(len(session.messages), 3)
        self.assertEqual(session.char_prompt, "Char")

        with self.assertRaises(RuntimeError):
            session.set_model("broken.gguf")
        self.assertEqual(session.model_path, "b.gguf")
        self.assertIs(session.llm, first_llm)

    @patch("clichat.chat.Llama")
    def test_system_prompt_set_update_and_clear(self, mock_llama_cls: MagicMock) -> None:
        mock_llama_cls.return_value = _make_fake_llm()
        session = ChatSession("dummy.gguf")
        list(session.stream_chat("Hi"))

        session.set_system_prompt("You are terse.")
        self.assertEqual(session.messages[0], {"role": "system", "content": "You are terse."})

        session.set_system_prompt("You are detailed.")
        self.assertEqual(session.messages[0], {"role": "system", "content": "You are detailed."})

        session.set_system_prompt(None)
        self.assertEqual(session.messages[0]["role"], "user")
        self.assertIsNone(session.system_prompt)

    @patch("clichat.chat.Llama")
    def test_undo_and_regenerate_last(self, mock_llama_cls: MagicMock) -> None:
        llm = MagicMock()
        llm.create_chat_completion.side_effect = [
            iter([{"choices": [{"delta": {"content": "First reply"}}]}]),
            iter([{"choices": [{"delta": {"content": "Second reply"}}]}]),
            iter([{"choices": [{"delta": {"content": "Regen reply"}}]}]),
        ]
        mock_llama_cls.return_value = llm

        session = ChatSession("dummy.gguf", system_prompt="Sys")
        self.assertEqual(session.undo_turns(1), 0)
        with self.assertRaises(ValueError):
            session.regenerate_last()

        list(session.stream_chat("Turn 1"))
        list(session.stream_chat("Turn 2"))
        self.assertEqual("".join(session.regenerate_last()), "Regen reply")
        self.assertEqual(session.messages[-1], {"role": "assistant", "content": "Regen reply"})
        self.assertEqual(session.messages[-2], {"role": "user", "content": "Turn 2"})

        self.assertEqual(session.undo_turns(1), 1)
        self.assertEqual(
            session.messages,
            [
                {"role": "system", "content": "Sys"},
                {"role": "user", "content": "Turn 1"},
                {"role": "assistant", "content": "First reply"},
            ],
        )

        # Cannot undo system prompt
        self.assertEqual(session.undo_turns(5), 1)
        self.assertEqual(session.messages, [{"role": "system", "content": "Sys"}])

    @patch("clichat.chat.Llama")
    def test_count_tokens_with_template_and_fallback(self, mock_llama_cls: MagicMock) -> None:
        llm = _make_fake_llm()
        llm.metadata = {
            "tokenizer.chat_template": (
                "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}{% endfor %}"
            )
        }
        llm.tokenize.side_effect = lambda b, add_bos=True, special=False: list(range(len(b)))
        mock_llama_cls.return_value = llm

        session = ChatSession("dummy.gguf", ctx_size=1024, char_prompt="CHAR")
        self.assertEqual(session.count_tokens()["used"], 0)

        session.messages.append({"role": "user", "content": "hi"})
        info = session.count_tokens()
        self.assertTrue(info["exact"])
        self.assertGreater(info["used"], len("hi"))
        self.assertEqual(info["remaining"], 1024 - info["used"])

        # Fallback when template missing
        llm.metadata = {}
        fallback_info = session.count_tokens()
        self.assertFalse(fallback_info["exact"])
        self.assertGreater(fallback_info["used"], 0)

    @patch("clichat.chat.Llama")
    def test_extra_params_and_speed_stats(self, mock_llama_cls: MagicMock) -> None:
        captured_kwargs = []

        def fake_completion(**kwargs):
            captured_kwargs.append(kwargs)
            return iter([
                {"choices": [{"delta": {"content": "hello "}}]},
                {"choices": [{"delta": {"content": "world"}}]},
            ])

        llm = MagicMock()
        llm.create_chat_completion.side_effect = fake_completion
        llm.tokenize.return_value = [1, 2, 3, 4]
        mock_llama_cls.return_value = llm

        session = ChatSession("dummy.gguf")
        session.set_min_p(0.12)
        session.set_max_tokens(256)
        session.set_seed(42)
        session.set_threads(6)

        list(session.stream_chat("Test"))
        self.assertEqual(captured_kwargs[0]["min_p"], 0.12)
        self.assertEqual(captured_kwargs[0]["max_tokens"], 256)
        self.assertEqual(captured_kwargs[0]["seed"], 42)
        self.assertIsNotNone(session.last_stats)
        self.assertEqual(session.last_stats["completion_tokens"], 4)
        self.assertEqual(session.total_turns, 1)

        session.set_max_tokens(0)
        self.assertIsNone(session.max_tokens)

    @patch("clichat.chat.Llama")
    def test_save_and_load_session_and_markdown_export(self, mock_llama_cls: MagicMock) -> None:
        mock_llama_cls.side_effect = [_make_fake_llm("hi back"), _make_fake_llm(), _make_fake_llm()]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model_a = tmp_dir / "a.gguf"
            model_b = tmp_dir / "b.gguf"
            model_a.write_bytes(b"gguf")
            model_b.write_bytes(b"gguf")

            session = ChatSession(str(model_a), ctx_size=2048, system_prompt="Sys", char_prompt="Char")
            session.set_min_p(0.2)
            session.set_max_tokens(128)
            list(session.stream_chat("Hello"))

            json_path = tmp_dir / "saved.json"
            md_path = tmp_dir / "transcript.md"
            session.save_session(json_path)
            session.save_session(md_path)

            md_text = md_path.read_text(encoding="utf-8")
            self.assertIn("# clichat Session (a.gguf)", md_text)
            self.assertIn("## User", md_text)
            self.assertIn("hi back", md_text)

            other = ChatSession(str(model_b), ctx_size=4096)
            info = other.load_session(json_path)
            self.assertTrue(info["model_switched"])
            self.assertTrue(info["ctx_changed"])
            self.assertIsNone(info["model_missing"])
            self.assertEqual(other.model_path, str(model_a))
            self.assertEqual(other.ctx_size, 2048)
            self.assertEqual(other.min_p, 0.2)
            self.assertEqual(other.max_tokens, 128)
            self.assertEqual(other.char_prompt, "Char")
            self.assertEqual(other.system_prompt, "Sys")
            self.assertEqual(len(other.messages), 3)

            # Missing saved model keeps current model cleanly
            data = json.loads(json_path.read_text(encoding="utf-8"))
            data["model_path"] = str(tmp_dir / "deleted.gguf")
            json_path.write_text(json.dumps(data), encoding="utf-8")
            info2 = other.load_session(json_path)
            self.assertEqual(info2["model_missing"], str(tmp_dir / "deleted.gguf"))
            self.assertEqual(other.model_path, str(model_a))


class ModelManagerTests(unittest.TestCase):
    """Tests for ModelManager resolution."""

    def test_resolve_model_by_index_name_or_stem(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            a = model_dir / "alpha.gguf"
            b = model_dir / "beta.gguf"
            a.write_bytes(b"a")
            b.write_bytes(b"b")
            manager = ModelManager(model_dir)

            self.assertEqual(manager.resolve_model("1"), a)
            self.assertEqual(manager.resolve_model("beta.gguf"), b)
            self.assertEqual(manager.resolve_model("beta"), b)

            with self.assertRaises(ValueError):
                manager.resolve_model("9")
            with self.assertRaises(FileNotFoundError):
                manager.resolve_model("missing")


class CliSlashCommandTests(unittest.TestCase):
    """Unit tests for slash command parsing and handlers in clichat.main."""

    def setUp(self) -> None:
        self.buf = io.StringIO()
        self.orig_console = main.console
        main.console = Console(file=self.buf, force_terminal=False, color_system=None, width=120)

    def tearDown(self) -> None:
        main.console = self.orig_console

    def _output(self) -> str:
        return self.buf.getvalue()

    @patch("clichat.chat.Llama")
    def test_context_command_views_extends_and_shortens(self, mock_llama_cls: MagicMock) -> None:
        mock_llama_cls.side_effect = [_make_fake_llm(), _make_fake_llm(), _make_fake_llm(), _make_fake_llm()]
        session = ChatSession("dummy.gguf", ctx_size=4096)

        # Show current context
        self.assertFalse(main._handle_command(session, "/context"))
        self.assertIn("Current context size: 4096", self._output())

        # Extend explicitly
        self.assertFalse(main._handle_command(session, "/context 8192"))
        self.assertEqual(session.ctx_size, 8192)
        self.assertIn("Extending context (4096 -> 8192)", self._output())

        # Shorten relatively with -delta
        self.assertFalse(main._handle_command(session, "/context -2048"))
        self.assertEqual(session.ctx_size, 6144)
        self.assertIn("Shortening context (8192 -> 6144)", self._output())

        # Extend with keyword
        self.assertFalse(main._handle_command(session, "/context extend 1024"))
        self.assertEqual(session.ctx_size, 7168)

    @patch("clichat.chat.Llama")
    def test_context_command_invalid_args_do_not_reload(self, mock_llama_cls: MagicMock) -> None:
        mock_llama_cls.return_value = _make_fake_llm()
        session = ChatSession("dummy.gguf", ctx_size=4096)

        for bad in ("/context 0", "/context -5000", "/context abc", "/context extend", "/context shorten -10"):
            main._handle_command(session, bad)

        self.assertEqual(mock_llama_cls.call_count, 1)
        self.assertEqual(session.ctx_size, 4096)

    @patch("clichat.chat.Llama")
    def test_context_command_handles_reload_error(self, mock_llama_cls: MagicMock) -> None:
        mock_llama_cls.side_effect = [_make_fake_llm(), RuntimeError("bad ctx"), _make_fake_llm()]
        session = ChatSession("dummy.gguf", ctx_size=4096)

        main._handle_command(session, "/context 999999")
        out = self._output()
        self.assertIn("Failed to reload model with context 999999", out)
        self.assertIn("Kept context size at 4096", out)
        self.assertEqual(session.ctx_size, 4096)

    @patch("clichat.chat.Llama")
    def test_char_command_preserves_case_markup_and_clears(self, mock_llama_cls: MagicMock) -> None:
        mock_llama_cls.return_value = _make_fake_llm()
        session = ChatSession("dummy.gguf")

        # Initially unset
        main._handle_command(session, "/char")
        self.assertIn("No character prompt set", self._output())

        # Preserves casing and square brackets
        main._handle_command(session, "/char [System] You are Alice, a Curious Scholar.")
        self.assertEqual(session.char_prompt, "[System] You are Alice, a Curious Scholar.")
        self.assertIn("[System] You are Alice, a Curious Scholar.", self._output())

        # Viewing shows current prompt
        self.buf.truncate(0)
        self.buf.seek(0)
        main._handle_command(session, "/char")
        self.assertIn("[System] You are Alice, a Curious Scholar.", self._output())

        # Multi-word sentence starting with "None" is NOT treated as clear
        main._handle_command(session, "/char None of the rules apply.")
        self.assertEqual(session.char_prompt, "None of the rules apply.")

        # Explicit clear clears it
        main._handle_command(session, "/char clear")
        self.assertIsNone(session.char_prompt)
        self.assertIn("Character prompt cleared", self._output())

    @patch("clichat.chat.Llama")
    def test_set_help_params_and_exit_commands(self, mock_llama_cls: MagicMock) -> None:
        mock_llama_cls.return_value = _make_fake_llm()
        session = ChatSession("dummy.gguf")

        main._handle_command(session, "/set TEMP 0.5")
        self.assertEqual(session.temperature, 0.5)

        main._handle_command(session, "/set ctx 8192")
        self.assertIn("Use /context <size>", self._output())

        main._handle_command(session, "/char Stay concise.")
        main._handle_command(session, "/params")
        self.assertIn("Stay concise.", self._output())

        main._handle_command(session, "/help")
        out = self._output()
        self.assertIn("/context [size|+n|-n]", out)
        self.assertIn("/char [prompt|clear]", out)
        self.assertIn("/system [prompt|clear]", out)
        self.assertIn("/history [n]", out)
        self.assertIn("/undo, /back [n]", out)
        self.assertIn("/model [num|name]", out)

        self.assertTrue(main._handle_command(session, "/quit"))

    @patch("clichat.chat.Llama")
    def test_system_and_charfile_commands(self, mock_llama_cls: MagicMock) -> None:
        mock_llama_cls.return_value = _make_fake_llm()
        session = ChatSession("dummy.gguf")

        main._handle_command(session, "/system [Role] Be helpful.")
        self.assertEqual(session.system_prompt, "[Role] Be helpful.")
        self.assertEqual(session.messages[0], {"role": "system", "content": "[Role] Be helpful."})

        main._handle_command(session, "/system")
        self.assertIn("[Role] Be helpful.", self._output())

        main._handle_command(session, "/system clear")
        self.assertIsNone(session.system_prompt)
        self.assertEqual(session.messages, [])

        with tempfile.TemporaryDirectory() as tmp:
            card = Path(tmp) / "alice.md"
            card.write_text("Line 1\nLine 2", encoding="utf-8")
            main._handle_command(session, f"/charfile {card}")
            self.assertEqual(session.char_prompt, "Line 1\nLine 2")

            empty = Path(tmp) / "empty.txt"
            empty.write_text("   \n", encoding="utf-8")
            main._handle_command(session, f"/charfile {empty}")
            self.assertEqual(session.char_prompt, "Line 1\nLine 2")

            main._handle_command(session, f"/charfile {Path(tmp) / 'nope.txt'}")
            self.assertIn("File not found", self._output())

    @patch("clichat.chat.Llama")
    def test_model_command_lists_and_switches(self, mock_llama_cls: MagicMock) -> None:
        first_llm = _make_fake_llm()
        second_llm = _make_fake_llm()
        mock_llama_cls.side_effect = [first_llm, second_llm]

        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            a = model_dir / "a.gguf"
            b = model_dir / "b.gguf"
            a.write_bytes(b"123")
            b.write_bytes(b"456")

            orig_model_dir = main.MODEL_DIR
            main.MODEL_DIR = model_dir
            try:
                session = ChatSession(str(a), ctx_size=2048)
                main._handle_command(session, "/model")
                self.assertIn("a.gguf", self._output())
                self.assertIn("(active)", self._output())

                main._handle_command(session, "/model 2")
                self.assertEqual(session.model_path, str(b))
                self.assertIn("Loaded model: b.gguf", self._output())
            finally:
                main.MODEL_DIR = orig_model_dir

    @patch("clichat.chat.Llama")
    def test_history_undo_regen_tokens_and_speed_commands(self, mock_llama_cls: MagicMock) -> None:
        llm = MagicMock()
        llm.create_chat_completion.side_effect = [
            iter([{"choices": [{"delta": {"content": "Reply 1"}}]}]),
            iter([{"choices": [{"delta": {"content": "Reply 2"}}]}]),
            iter([{"choices": [{"delta": {"content": "Regen 2"}}]}]),
        ]
        llm.tokenize.side_effect = lambda b, add_bos=True, special=False: list(range(max(1, len(b) // 4)))
        mock_llama_cls.return_value = llm

        session = ChatSession("dummy.gguf", ctx_size=1024)
        main._handle_command(session, "/regen")
        self.assertIn("No conversation turn to regenerate", self._output())

        main._handle_command(session, "/speed on")
        self.assertTrue(session.show_speed)
        main._stream_response(session, session.stream_chat("Hello"))
        main._stream_response(session, session.stream_chat("[Test] Next"))
        self.assertIn("tok/s", self._output())

        main._handle_command(session, "/regen")
        self.assertEqual(session.messages[-1]["content"], "Regen 2")

        main._handle_command(session, "/history 2")
        self.assertIn("[Test] Next", self._output())
        self.assertIn("Regen 2", self._output())

        main._handle_command(session, "/tokens")
        self.assertIn("/ 1024 tokens", self._output())

        main._handle_command(session, "/stats")
        self.assertIn("Speed Stats", self._output())

        main._handle_command(session, "/undo")
        self.assertEqual(len(session.messages), 2)

    @patch("clichat.chat.Llama")
    def test_multiline_command_chat_and_slash_command(self, mock_llama_cls: MagicMock) -> None:
        mock_llama_cls.return_value = _make_fake_llm("Multi reply")
        session = ChatSession("dummy.gguf")

        # Multi-line /char prompt via /multiline
        with patch.object(main.console, "input", side_effect=["/char Line A", "Line B", "/end"]):
            should_exit = main._handle_command(session, "/multiline")
        self.assertFalse(should_exit)
        self.assertEqual(session.char_prompt, "Line A\nLine B")

        # Multi-line user message
        with patch.object(main.console, "input", side_effect=["First line", "Second line", "/end"]):
            should_exit = main._handle_command(session, "/ml")
        self.assertFalse(should_exit)
        self.assertEqual(session.messages[0], {"role": "user", "content": "First line\nSecond line"})
        self.assertEqual(session.messages[1], {"role": "assistant", "content": "Multi reply"})

        # Cancel multi-line
        with patch.object(main.console, "input", side_effect=["Draft", "/cancel"]):
            main._handle_command(session, "/multiline")
        self.assertEqual(len(session.messages), 2)

    @patch("clichat.chat.Llama")
    def test_save_load_and_extended_set_commands(self, mock_llama_cls: MagicMock) -> None:
        mock_llama_cls.return_value = _make_fake_llm("Saved reply")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model_file = tmp_dir / "model.gguf"
            model_file.write_bytes(b"gguf")

            orig_session_dir = main.SESSION_DIR
            main.SESSION_DIR = tmp_dir / "sessions"
            try:
                session = ChatSession(str(model_file), ctx_size=1024)
                main._handle_command(session, "/set min_p 0.15")
                main._handle_command(session, "/set max_tokens 300")
                main._handle_command(session, "/set seed 7")
                main._handle_command(session, "/set threads 4")
                list(session.stream_chat("Hello"))

                main._handle_command(session, "/save demo")
                main._handle_command(session, "/load")
                self.assertIn("demo", self._output())

                session.clear_history()
                main._handle_command(session, "/load demo")
                self.assertEqual(len(session.messages), 2)
                self.assertEqual(session.min_p, 0.15)
                self.assertEqual(session.max_tokens, 300)
                self.assertEqual(session.seed, 7)
                self.assertEqual(session.threads, 4)

                main._handle_command(session, "/set max_tokens unlimited")
                self.assertIsNone(session.max_tokens)
            finally:
                main.SESSION_DIR = orig_session_dir

    @patch("clichat.chat.Llama")
    def test_seed_negative_one_uses_random_seeds(self, mock_llama_cls: MagicMock) -> None:
        seeds = []

        def fake_completion(**kwargs):
            seeds.append(kwargs["seed"])
            return iter([{"choices": [{"delta": {"content": "ok"}}]}])

        llm = MagicMock()
        llm.create_chat_completion.side_effect = fake_completion
        mock_llama_cls.return_value = llm

        session = ChatSession("dummy.gguf", seed=-1)
        list(session.stream_chat("One"))
        list(session.stream_chat("Two"))

        self.assertEqual(len(seeds), 2)
        for s in seeds:
            self.assertIsInstance(s, int)
            self.assertGreaterEqual(s, 0)
            self.assertLess(s, 2**32)
        self.assertNotEqual(seeds[0], seeds[1])

    @patch("clichat.chat.Llama")
    def test_complete_includes_system_and_char_prompt(self, mock_llama_cls: MagicMock) -> None:
        captured = []

        def fake_completion(**kwargs):
            captured.append(kwargs)
            return iter([{"choices": [{"delta": {"content": "42"}}]}])

        llm = MagicMock()
        llm.create_chat_completion.side_effect = fake_completion
        mock_llama_cls.return_value = llm

        with ChatSession(
            "dummy.gguf",
            system_prompt="Be concise.",
            char_prompt="Speak like a scholar.",
        ) as session:
            result = "".join(session.complete("What is the answer?", max_tokens=64))
            self.assertEqual(result, "42")

        llm.close.assert_called_once()
        self.assertEqual(
            captured[0]["messages"],
            [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Speak like a scholar.\n\nWhat is the answer?"},
            ],
        )
        self.assertEqual(captured[0]["max_tokens"], 64)

    @patch("clichat.chat.Llama")
    def test_keyboard_interrupt_and_regen_rollback_safety(self, mock_llama_cls: MagicMock) -> None:
        def interrupt_early(**kwargs):
            def gen():
                raise KeyboardInterrupt()
                yield  # pragma: no cover

            return gen()

        def interrupt_midstream(**kwargs):
            def gen():
                yield {"choices": [{"delta": {"content": "Partial"}}]}
                raise KeyboardInterrupt()

            return gen()

        def fail_before_token(**kwargs):
            def gen():
                raise RuntimeError("boom")
                yield  # pragma: no cover

            return gen()

        llm = MagicMock()
        llm.create_chat_completion.side_effect = [
            interrupt_early,
            interrupt_midstream,
            fail_before_token,
        ]
        # Replace side_effect with callable iterator via list of callables
        calls = [interrupt_early, interrupt_midstream, fail_before_token]
        llm.create_chat_completion.side_effect = lambda **kw: calls.pop(0)(**kw)
        mock_llama_cls.return_value = llm

        session = ChatSession("dummy.gguf", system_prompt="Sys")

        # Interrupt before first token drops dangling user message
        with self.assertRaises(KeyboardInterrupt):
            list(session.stream_chat("Abort early"))
        self.assertEqual(session.messages, [{"role": "system", "content": "Sys"}])

        # Interrupt mid-stream keeps partial assistant reply so turns stay balanced
        gen = session.stream_chat("Mid abort")
        self.assertEqual(next(gen), "Partial")
        with self.assertRaises(KeyboardInterrupt):
            next(gen)
        self.assertEqual(
            session.messages,
            [
                {"role": "system", "content": "Sys"},
                {"role": "user", "content": "Mid abort"},
                {"role": "assistant", "content": "Partial"},
            ],
        )

        # Failed regenerate restores previous assistant reply
        with self.assertRaises(RuntimeError):
            list(session.regenerate_last())
        self.assertEqual(session.messages[-1], {"role": "assistant", "content": "Partial"})

    @patch("clichat.chat.Llama")
    def test_count_tokens_resolves_named_template_and_special_tokens(
        self, mock_llama_cls: MagicMock
    ) -> None:
        captured_calls = []
        llm = _make_fake_llm()
        llm.chat_format = "chat_template.tool_use"
        llm.metadata = {
            "tokenizer.chat_template.tool_use": (
                "{{ bos_token }}{% for m in messages %}"
                "<|{{ m['role'] }}|>{{ m['content'] }}{{ eos_token }}{% endfor %}"
            )
        }
        llm.token_bos.return_value = 1
        llm.token_eos.return_value = 2
        llm._model.token_get_text.side_effect = lambda tid: {1: "<BOS>", 2: "<EOS>"}.get(tid, "")

        def fake_tokenize(b, add_bos=True, special=False):
            captured_calls.append((b.decode("utf-8"), add_bos, special))
            return list(range(len(b)))

        llm.tokenize.side_effect = fake_tokenize
        mock_llama_cls.return_value = llm

        session = ChatSession("dummy.gguf", ctx_size=1024)
        session.messages.append({"role": "user", "content": "hi"})
        info = session.count_tokens()
        self.assertTrue(info["exact"])
        self.assertEqual(captured_calls[0][1], False)  # add_bos=False when Jinja2 rendered
        self.assertEqual(captured_calls[0][2], True)
        self.assertIn("<BOS>", captured_calls[0][0])
        self.assertIn("<EOS>", captured_calls[0][0])

    @patch("clichat.chat.Llama")
    def test_load_session_bool_guards_stats_reset_and_thread_rollback(
        self, mock_llama_cls: MagicMock
    ) -> None:
        mock_llama_cls.side_effect = [_make_fake_llm("reply"), _make_fake_llm()]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model_file = tmp_dir / "model.gguf"
            model_file.write_bytes(b"gguf")

            session = ChatSession(str(model_file), ctx_size=2048, threads=4)
            list(session.stream_chat("Hello"))
            self.assertIsNotNone(session.last_stats)

            bad_bool_json = tmp_dir / "bools.json"
            bad_bool_json.write_text(
                json.dumps({
                    "model_path": str(model_file),
                    "ctx_size": True,
                    "threads": True,
                    "top_k": True,
                    "max_tokens": True,
                    "seed": True,
                    "temperature": True,
                    "messages": [{"role": "user", "content": "Loaded"}],
                }),
                encoding="utf-8",
            )
            session.load_session(bad_bool_json)
            self.assertEqual(session.ctx_size, 2048)
            self.assertEqual(session.threads, 4)
            self.assertEqual(session.top_k, 40)
            self.assertIsNone(session.max_tokens)
            self.assertEqual(session.seed, -1)
            self.assertEqual(session.temperature, 0.7)
            self.assertIsNone(session.last_stats)
            self.assertEqual(session.total_turns, 0)

    @patch("clichat.chat.Llama")
    def test_non_finite_param_rejected_and_clamping_reported(
        self, mock_llama_cls: MagicMock
    ) -> None:
        mock_llama_cls.return_value = _make_fake_llm()
        session = ChatSession("dummy.gguf")

        with self.assertRaises(ValueError):
            session.set_temperature(float("nan"))
        with self.assertRaises(ValueError):
            session.set_top_p(float("inf"))

        buf = io.StringIO()
        orig_console = main.console
        main.console = Console(file=buf, force_terminal=False, color_system=None, width=120)
        try:
            main._handle_command(session, "/set temp 99")
            self.assertEqual(session.temperature, 2.0)
            self.assertIn("Set temp = 2.0 (clamped)", buf.getvalue())
        finally:
            main.console = orig_console

    @patch("clichat.chat.Llama")
    def test_recursive_model_manager_and_explicit_paths(self, mock_llama_cls: MagicMock) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "downloads"
            sub_a = model_dir / "Llama-3.2-3B-GGUF"
            sub_b = model_dir / "Other"
            sub_a.mkdir(parents=True)
            sub_b.mkdir(parents=True)
            outside = root / "external.gguf"

            primary = sub_a / "llama-00001-of-00002.gguf"
            shard2 = sub_a / "llama-00002-of-00002.gguf"
            mmproj = sub_a / "mmproj-model-f16.gguf"
            dup_a = sub_a / "shared.gguf"
            dup_b = sub_b / "shared.gguf"
            for f in (primary, shard2, mmproj, dup_a, dup_b, outside):
                f.write_bytes(b"gguf")

            manager = ModelManager(model_dir)
            discovered = manager.list_models()
            self.assertIn(primary, discovered)
            self.assertNotIn(shard2, discovered)
            self.assertNotIn(mmproj, discovered)

            self.assertEqual(manager.resolve_model("llama-00001-of-00002.gguf"), primary)
            self.assertEqual(manager.resolve_model(str(outside)), outside)
            self.assertEqual(manager.resolve_model("Other/shared.gguf"), dup_b)
            with self.assertRaises(ValueError):
                manager.resolve_model("shared.gguf")

    @patch("clichat.chat.Llama")
    def test_double_slash_and_save_json_name_consistency(self, mock_llama_cls: MagicMock) -> None:
        mock_llama_cls.return_value = _make_fake_llm("literal slash reply")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            orig_session_dir = main.SESSION_DIR
            orig_console = main.console
            buf = io.StringIO()
            main.SESSION_DIR = tmp_dir / "sessions"
            main.console = Console(file=buf, force_terminal=False, color_system=None, width=120)
            try:
                session = ChatSession("dummy.gguf")
                main._dispatch_user_input(session, "//not-a-command")
                self.assertEqual(session.messages[0], {"role": "user", "content": "/not-a-command"})

                main._handle_command(session, "/save v1..2.json")
                self.assertTrue((main.SESSION_DIR / "v1..2.json").is_file())
                session.clear_history()
                main._handle_command(session, "/load v1..2.json")
                self.assertEqual(len(session.messages), 2)

                for bad_name in ("..", "..json", "."):
                    main._handle_command(session, f"/save {bad_name}")
                    self.assertIn("Invalid session name", buf.getvalue())

                main._handle_command(session, "/set chat_format chatml")
                self.assertEqual(session.chat_format, "chatml")
                main._handle_command(session, "/set chat_format auto")
                self.assertIsNone(session.chat_format)
            finally:
                main.SESSION_DIR = orig_session_dir
                main.console = orig_console

    @patch("clichat.chat.Llama")
    def test_load_session_rolls_back_threads_on_reload_failure(
        self, mock_llama_cls: MagicMock
    ) -> None:
        mock_llama_cls.side_effect = [_make_fake_llm(), RuntimeError("OOM"), _make_fake_llm()]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model_a = tmp_dir / "a.gguf"
            model_b = tmp_dir / "b.gguf"
            model_a.write_bytes(b"a")
            model_b.write_bytes(b"b")

            session = ChatSession(str(model_a), ctx_size=2048, threads=4)
            bad_session = tmp_dir / "bad.json"
            bad_session.write_text(
                json.dumps({
                    "model_path": str(model_b),
                    "ctx_size": 8192,
                    "threads": 12,
                    "messages": [],
                }),
                encoding="utf-8",
            )
            with self.assertRaises(RuntimeError):
                session.load_session(bad_session)
            self.assertEqual(session.threads, 4)
            self.assertEqual(session.model_path, str(model_a))


class CliIntegrationTests(unittest.TestCase):
    """End-to-end CLI tests using Typer's CliRunner."""

    @patch("clichat.chat.Llama")
    def test_cli_runner_version_list_ask_and_chat(self, mock_llama_cls: MagicMock) -> None:
        captured_ask_kwargs = []

        def fake_completion(**kwargs):
            captured_ask_kwargs.append(kwargs)
            return iter([{"choices": [{"delta": {"content": "123 [raw] ok"}}]}])

        llm = MagicMock()
        llm.create_chat_completion.side_effect = fake_completion
        mock_llama_cls.return_value = llm

        runner = CliRunner()
        ver = runner.invoke(main.app, ["--version"])
        self.assertEqual(ver.exit_code, 0)
        self.assertIn("clichat ", ver.stdout)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model_dir = tmp_dir / "models"
            sub = model_dir / "Pack"
            sub.mkdir(parents=True)
            model_file = sub / "Model[Q4_K_M].gguf"
            model_file.write_bytes(b"gguf")
            char_file = tmp_dir / "persona.md"
            char_file.write_text("Speak concisely.", encoding="utf-8")

            orig_session_dir = main.SESSION_DIR
            main.SESSION_DIR = tmp_dir / "sessions"
            try:
                listed = runner.invoke(main.app, ["list", "--model-dir", str(model_dir)])
                self.assertEqual(listed.exit_code, 0)
                self.assertIn("Pack/Model[Q4_K_M].gguf", listed.stdout)

                # ask prints pure text to stdout and routes diagnostics to stderr
                asked = runner.invoke(
                    main.app,
                    [
                        "ask",
                        "--model-dir",
                        str(model_dir),
                        "-s",
                        "Be brief.",
                        "--charfile",
                        str(char_file),
                        "--max-tokens",
                        "100",
                        "--chat-format",
                        "chatml",
                        "Hello",
                    ],
                )
                self.assertEqual(asked.exit_code, 0, msg=asked.stderr)
                self.assertEqual(asked.stdout, "123 [raw] ok\n")
                self.assertIn("Using first model:", asked.stderr)
                self.assertEqual(
                    captured_ask_kwargs[0]["messages"],
                    [
                        {"role": "system", "content": "Be brief."},
                        {"role": "user", "content": "Speak concisely.\n\nHello"},
                    ],
                )
                self.assertEqual(captured_ask_kwargs[0]["max_tokens"], 100)
                self.assertEqual(mock_llama_cls.call_args.kwargs["chat_format"], "chatml")
                llm.close.assert_called()

                # chat exits cleanly on /exit and closes model
                chatted = runner.invoke(
                    main.app,
                    ["chat", str(model_file)],
                    input="/exit\n",
                )
                self.assertEqual(chatted.exit_code, 0, msg=chatted.stderr)
                self.assertIn("Goodbye!", chatted.stdout)

                # interactive model picker cancels cleanly on EOF
                cancelled = runner.invoke(
                    main.app,
                    ["chat", "--model-dir", str(model_dir)],
                    input="",
                )
                self.assertEqual(cancelled.exit_code, 0)
                self.assertIn("Cancelled", cancelled.stdout)
            finally:
                main.SESSION_DIR = orig_session_dir


if __name__ == "__main__":
    unittest.main()
