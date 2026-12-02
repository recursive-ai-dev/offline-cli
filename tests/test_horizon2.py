"""Tests for Horizon 2: editing, branching, session search, prompt cards, and @file injection."""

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
from clichat.prompts import (
    inject_attachments_into_message,
    parse_prompt_card,
    resolve_prompt_profile,
)
from clichat.terminal import complete_candidates


def _make_seq_llm(replies):
    """Create a mock Llama returning sequential streaming replies."""
    queue = list(replies)

    def fake_completion(**kwargs):
        text = queue.pop(0) if queue else "default-reply"
        return iter([{"choices": [{"delta": {"content": text}}]}])

    llm = MagicMock()
    llm.create_chat_completion.side_effect = fake_completion
    return llm


class EditingAndBranchingTests(unittest.TestCase):
    """Tests for /edit message replay, /fork, /branches, /switch, and /load search."""

    def setUp(self) -> None:
        self.buf = io.StringIO()
        self.orig_console = main.console
        main.console = Console(file=self.buf, force_terminal=False, color_system=None, width=120)

    def tearDown(self) -> None:
        main.console = self.orig_console

    @patch("clichat.chat.Llama")
    def test_edit_user_assistant_and_system_with_replay(self, mock_llama_cls: MagicMock) -> None:
        mock_llama_cls.return_value = _make_seq_llm([
            "Reply 1",
            "Reply 2",
            "Regen 1",
            "Replayed 2",
            "After assistant edit 2",
        ])

        session = ChatSession("dummy.gguf", system_prompt="Base sys")
        list(session.stream_chat("Q1"))
        list(session.stream_chat("Q2"))
        # Messages: [1:sys, 2:Q1, 3:Reply 1, 4:Q2, 5:Reply 2]
        self.assertEqual(len(session.messages), 5)

        # Edit system prompt (#1) in place without dropping turns
        main._handle_command(session, "/edit 1 Strict sys")
        self.assertEqual(session.system_prompt, "Strict sys")
        self.assertEqual(len(session.messages), 5)

        # Edit earlier user message (#2) with --replay -> regenerates Reply 1 and replays Q2
        main._handle_command(session, "/edit --replay 2 Q1 revised")
        self.assertEqual(
            session.messages,
            [
                {"role": "system", "content": "Strict sys"},
                {"role": "user", "content": "Q1 revised"},
                {"role": "assistant", "content": "Regen 1"},
                {"role": "user", "content": "Q2"},
                {"role": "assistant", "content": "Replayed 2"},
            ],
        )

        # Edit last assistant (#5) -> updates in place without calling LLM
        main._handle_command(session, "/edit 5 Hand-edited reply 2")
        self.assertEqual(session.messages[4]["content"], "Hand-edited reply 2")

        # Edit earlier assistant (#3) -> updates #3 and replays downstream Q2 (#4)
        main._handle_command(session, "/edit 3 Hand-fixed reply 1")
        self.assertEqual(session.messages[2]["content"], "Hand-fixed reply 1")
        self.assertEqual(session.messages[3]["content"], "Q2")
        self.assertEqual(session.messages[4]["content"], "After assistant edit 2")

        # Interactive edit prompt when inline text omitted (and /cancel safety)
        with patch.object(main.Prompt, "ask", return_value="/cancel"):
            main._handle_command(session, "/edit 5")
        self.assertEqual(session.messages[4]["content"], "After assistant edit 2")

    @patch("clichat.chat.Llama")
    def test_fork_switch_branches_and_session_search(self, mock_llama_cls: MagicMock) -> None:
        mock_llama_cls.side_effect = [
            _make_seq_llm(["Main reply", "Alt reply"]),
            _make_seq_llm([]),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model_a = tmp_dir / "Llama-3-Q8_0.gguf"
            model_a.write_bytes(b"gguf")

            orig_session_dir = main.SESSION_DIR
            main.SESSION_DIR = tmp_dir / "sessions"
            try:
                session = ChatSession(str(model_a), ctx_size=2048, system_prompt="Base")
                list(session.stream_chat("Hello main"))

                # Fork into 'creative' and diverge
                main._handle_command(session, "/fork creative")
                self.assertEqual(session.current_branch, "creative")
                main._handle_command(session, "/undo")
                list(session.stream_chat("Hello creative"))

                main._handle_command(session, "/branches")
                out = self.buf.getvalue()
                self.assertIn("main", out)
                self.assertIn("creative (active)", out)

                # Switch back to main -> original messages intact
                main._handle_command(session, "/switch main")
                self.assertEqual(session.current_branch, "main")
                self.assertEqual(session.messages[-1]["content"], "Main reply")

                # Add tags and save multi-branch session
                main._handle_command(session, "/tag research python")
                main._handle_command(session, "/tag rm python")
                main._handle_command(session, "/tag add cli")
                main._handle_command(session, "/save alpha")

                # Create a second session for search/filter testing
                other = ChatSession(str(model_a), ctx_size=2048)
                other.messages = [{"role": "user", "content": "Rust borrow checker notes"}]
                other.set_tags(["rust"])
                other.save_session(main.SESSION_DIR / "beta.json")

                # List all sessions with previews & metadata
                self.buf.truncate(0)
                self.buf.seek(0)
                main._handle_command(session, "/load")
                list_out = self.buf.getvalue()
                self.assertIn("alpha", list_out)
                self.assertIn("beta", list_out)
                self.assertIn("2 branches", list_out)
                self.assertIn("Rust borrow checker notes", list_out)

                # Filter by tag and by branch message content
                self.buf.truncate(0)
                self.buf.seek(0)
                main._handle_command(session, "/load tag:rust")
                self.assertIn("beta", self.buf.getvalue())
                self.assertNotIn("alpha", self.buf.getvalue())

                self.buf.truncate(0)
                self.buf.seek(0)
                main._handle_command(session, "/load search creative")
                self.assertIn("alpha", self.buf.getvalue())

                # Reload alpha and verify branch & tags restored
                session.clear_history()
                main._handle_command(session, "/load alpha")
                self.assertEqual(session.tags, ["research", "cli"])
                self.assertIn("creative", session.branches)
                main._handle_command(session, "/switch creative")
                self.assertEqual(session.messages[-1]["content"], "Alt reply")
            finally:
                main.SESSION_DIR = orig_session_dir


class PromptLibraryAndAttachmentTests(unittest.TestCase):
    """Tests for @profile prompt library, YAML/JSON character cards, /attach, and @file."""

    def test_structured_card_formats_frontmatter_yaml_and_json_v2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p_dir = Path(tmp)

            md_card = p_dir / "reviewer.md"
            md_card.write_text(
                "---\n"
                "name: Code Reviewer\n"
                "system: Review code strictly for bugs.\n"
                "greeting: Share your diff to begin.\n"
                "temperature: 0.2\n"
                "top_k: 25\n"
                "---\n"
                "Focus on edge cases and resource leaks.\n",
                encoding="utf-8",
            )
            parsed_md = parse_prompt_card(md_card)
            self.assertEqual(parsed_md["format"], "frontmatter")
            self.assertEqual(parsed_md["system_prompt"], "Review code strictly for bugs.")
            self.assertEqual(parsed_md["char_prompt"], "Focus on edge cases and resource leaks.")
            self.assertEqual(parsed_md["greeting"], "Share your diff to begin.")
            self.assertEqual(parsed_md["sampling"]["temperature"], 0.2)
            self.assertEqual(parsed_md["sampling"]["top_k"], 25)

            yaml_card = p_dir / "terse.yaml"
            yaml_card.write_text(
                "system_prompt: Answer in one sentence.\n"
                "sampling:\n"
                "  temperature: 0.1\n",
                encoding="utf-8",
            )
            parsed_yaml = parse_prompt_card(yaml_card)
            self.assertEqual(parsed_yaml["format"], "yaml")
            self.assertEqual(parsed_yaml["system_prompt"], "Answer in one sentence.")
            self.assertEqual(parsed_yaml["sampling"]["temperature"], 0.1)

            json_card = p_dir / "captain.json"
            json_card.write_text(
                json.dumps({
                    "spec": "chara_card_v2",
                    "data": {
                        "name": "Captain Ada",
                        "system_prompt": "Stay in character on the bridge.",
                        "description": "Starship captain from the 24th century.",
                        "personality": "Calm, analytical",
                        "scenario": "Orbiting Europa",
                        "first_mes": "All sensors nominal. Report.",
                        "extensions": {"sampling": {"temperature": 0.65, "min_p": 0.08}},
                    },
                }),
                encoding="utf-8",
            )
            parsed_json = parse_prompt_card(json_card)
            self.assertEqual(parsed_json["format"], "json_card")
            self.assertEqual(parsed_json["system_prompt"], "Stay in character on the bridge.")
            self.assertIn("Character: Captain Ada", parsed_json["char_prompt"])
            self.assertIn("Personality: Calm, analytical", parsed_json["char_prompt"])
            self.assertEqual(parsed_json["greeting"], "All sensors nominal. Report.")
            self.assertEqual(parsed_json["sampling"]["temperature"], 0.65)
            self.assertEqual(parsed_json["sampling"]["min_p"], 0.08)

            self.assertEqual(resolve_prompt_profile("@captain", p_dir), json_card)
            self.assertEqual(resolve_prompt_profile("reviewer", p_dir), md_card)

    def test_cli_and_slash_prompt_profiles_and_card_sampling_precedence(self) -> None:
        captured = []

        def fake_completion(**kwargs):
            captured.append(kwargs)
            return iter([{"choices": [{"delta": {"content": "Aye!"}}]}])

        llm = MagicMock()
        llm.create_chat_completion.side_effect = fake_completion

        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model_dir = tmp_dir / "models"
            model_dir.mkdir()
            (model_dir / "m.gguf").write_bytes(b"gguf")

            prompt_dir = tmp_dir / "prompts"
            prompt_dir.mkdir()
            (prompt_dir / "coach.json").write_text(
                json.dumps({
                    "name": "Coach",
                    "system_prompt": "Be an encouraging coach.",
                    "persona": "Uses concise checklists.",
                    "first_mes": "Ready when you are!",
                    "sampling": {"temperature": 0.35, "top_k": 15},
                }),
                encoding="utf-8",
            )

            env = {
                "CLICHAT_CONFIG": str(tmp_dir / "none.toml"),
                "CLICHAT_PROMPT_DIR": str(prompt_dir),
            }

            with patch("clichat.chat.Llama", return_value=llm):
                # ask with --system @coach inherits card sampling unless --temp overridden
                asked = runner.invoke(
                    main.app,
                    ["ask", "--model-dir", str(model_dir), "--system", "@coach", "--top-k", "50", "Help"],
                    env=env,
                )
            self.assertEqual(asked.exit_code, 0, msg=asked.stderr)
            self.assertEqual(captured[0]["messages"][0], {"role": "system", "content": "Be an encouraging coach."})
            self.assertIn("Uses concise checklists.", captured[0]["messages"][1]["content"])
            self.assertEqual(captured[0]["temperature"], 0.35)  # from card
            self.assertEqual(captured[0]["top_k"], 50)  # CLI overrides card

            # Interactive /prompts, /system @coach, /char @coach
            buf = io.StringIO()
            orig_console = main.console
            main.console = Console(file=buf, force_terminal=False, color_system=None, width=120)
            old_env = main.os.environ.get("CLICHAT_PROMPT_DIR") if hasattr(main, "os") else None
            with patch.dict("os.environ", {"CLICHAT_PROMPT_DIR": str(prompt_dir)}):
                try:
                    with patch("clichat.chat.Llama", return_value=llm):
                        session = ChatSession("dummy.gguf")
                    main._handle_command(session, "/prompts")
                    self.assertIn("@coach", buf.getvalue())

                    main._handle_command(session, "/char @coach")
                    self.assertIn("Uses concise checklists.", session.char_prompt)
                    self.assertEqual(session.system_prompt, "Be an encouraging coach.")
                    self.assertEqual(session.temperature, 0.35)
                    self.assertIn("Ready when you are!", buf.getvalue())
                finally:
                    main.console = orig_console
                    _ = old_env

    @patch("clichat.chat.Llama")
    def test_inline_at_file_injection_and_slash_attach_and_completion(
        self, mock_llama_cls: MagicMock
    ) -> None:
        captured = []

        def fake_completion(**kwargs):
            captured.append([dict(m) for m in kwargs["messages"]])
            return iter([{"choices": [{"delta": {"content": "Reviewed"}}]}])

        llm = MagicMock()
        llm.create_chat_completion.side_effect = fake_completion
        mock_llama_cls.return_value = llm

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            sample = tmp_dir / "snippet.py"
            sample.write_text("line1\nline2\nline3\nline4\n", encoding="utf-8")
            prompt_dir = tmp_dir / "prompts"
            prompt_dir.mkdir()
            (prompt_dir / "editor.md").write_text("Edit carefully.", encoding="utf-8")

            # Direct inline expansion preserves emails/@decorators while expanding real files & line ranges
            expanded, injected = inject_attachments_into_message(
                f"Check @{sample}:2-3 and contact dev@example.com about @property"
            )
            self.assertEqual(len(injected), 1)
            self.assertIn("line2\nline3", expanded)
            self.assertNotIn("line1", expanded)
            self.assertIn("dev@example.com", expanded)
            self.assertIn("@property", expanded)

            # Explicit missing path raises FileNotFoundError
            with self.assertRaises(FileNotFoundError):
                inject_attachments_into_message(f"Read @{tmp_dir}/missing.py")

            # Interactive /attach + inline @file + completion
            buf = io.StringIO()
            orig_console = main.console
            main.console = Console(file=buf, force_terminal=False, color_system=None, width=120)
            try:
                session = ChatSession("dummy.gguf")
                main._handle_command(session, f"/attach {sample}:1-2")
                self.assertEqual(len(session.pending_attachments), 1)
                main._handle_command(session, "/attach")
                self.assertIn("Pending Attachments", buf.getvalue())

                main._dispatch_user_input(session, "Explain this code")
                self.assertEqual(session.pending_attachments, [])
                sent_user = captured[0][-1]["content"]
                self.assertIn("line1\nline2", sent_user)
                self.assertIn("Explain this code", sent_user)

                main._dispatch_user_input(session, f"Compare @{sample}:3-4")
                sent_inline = captured[1][-1]["content"]
                self.assertIn("line3\nline4", sent_inline)
                self.assertNotIn("line1", sent_inline)

                # Completion checks for Horizon 2 features
                self.assertEqual(
                    complete_candidates("/switch a", "a", branches=["main", "alt"]),
                    ["alt"],
                )
                self.assertEqual(
                    complete_candidates("/system @e", "@e", prompt_dir=prompt_dir),
                    ["@editor"],
                )
                inline_hits = complete_candidates(f"Check @{tmp_dir}/s", f"@{tmp_dir}/s")
                self.assertIn(f"@{sample}", inline_hits)
            finally:
                main.console = orig_console


if __name__ == "__main__":
    unittest.main()
