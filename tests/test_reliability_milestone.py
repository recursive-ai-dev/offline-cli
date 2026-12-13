"""Reliability milestone validation suite covering all 7 critical areas."""

import json
import os
import struct
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import llama_cpp
from typer.testing import CliRunner

from clichat import main
from clichat._atomic import get_backup_path
from clichat._llama_compat import (
    create_llama_instance,
    read_perf_timings,
    reset_perf_timings,
    safe_detokenize,
    safe_embed,
    safe_tokenize,
)
from clichat.bench import run_model_benchmark
from clichat.chat import ChatSession, ContextOverflowError, inspect_session_file
from clichat.info import (
    estimate_kv_cache_bytes,
    estimate_memory_breakdown,
    inspect_gguf,
    read_gguf_header_metadata,
)
from clichat.prompts import resolve_prompt_profile
from clichat.rag import build_index, chunk_text_with_lines, query_index
from clichat.tools import execute_local_tool


def _make_seq_llm(replies):
    """Create a mock Llama returning sequential streaming replies."""
    queue = list(replies)

    def fake_completion(**kwargs):
        text = queue.pop(0) if queue else "ok"
        return iter([{"choices": [{"delta": {"content": text}}]}])

    llm = MagicMock()
    llm.create_chat_completion.side_effect = fake_completion
    llm.tokenize.side_effect = lambda b, add_bos=True, special=False: list(range(max(1, len(b))))
    return llm


def _write_synthetic_gguf_v3(
    path: Path,
    *,
    arch: str = "custom_new_arch",
    n_layers: int = 8,
    n_embd: int = 1024,
    n_ff: int = 4096,
    n_heads: int = 16,
    n_heads_kv: int = 4,
    ctx_len: int = 32768,
    sliding_window: int = 2048,
    swa_pattern: list[bool] | None = None,
    vocab_size: int = 64000,
    ftype: int = 7,  # Q8_0
) -> None:
    """Write a minimal valid GGUF v3 binary header + tensor info for offline tests."""
    buf = bytearray()

    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kvs: list[tuple[str, int, bytes]] = [
        ("general.architecture", 8, pack_str(arch)),
        ("general.name", 8, pack_str("SynthModel")),
        ("general.file_type", 4, struct.pack("<I", ftype)),
        (f"{arch}.block_count", 4, struct.pack("<I", n_layers)),
        (f"{arch}.context_length", 4, struct.pack("<I", ctx_len)),
        (f"{arch}.embedding_length", 4, struct.pack("<I", n_embd)),
        (f"{arch}.feed_forward_length", 4, struct.pack("<I", n_ff)),
        (f"{arch}.attention.head_count", 4, struct.pack("<I", n_heads)),
        (f"{arch}.attention.head_count_kv", 4, struct.pack("<I", n_heads_kv)),
        (f"{arch}.attention.sliding_window", 4, struct.pack("<I", sliding_window)),
    ]
    if swa_pattern is not None:
        arr_bytes = struct.pack("<IQ", 7, len(swa_pattern)) + b"".join(
            struct.pack("<?", bool(x)) for x in swa_pattern
        )
        kvs.append((f"{arch}.attention.sliding_window_pattern", 9, arr_bytes))

    # Tokenizer array of vocab_size short tokens
    tok_arr = bytearray(struct.pack("<IQ", 8, vocab_size))
    tok_item = pack_str("x")
    tok_arr.extend(tok_item * vocab_size)
    kvs.append(("tokenizer.ggml.tokens", 9, bytes(tok_arr)))

    # 1 tensor: [1024, 1024] Q8_0 (type 8)
    tensor_count = 1
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<I", 3))
    buf.extend(struct.pack("<Q", tensor_count))
    buf.extend(struct.pack("<Q", len(kvs)))
    for k, vtype, payload in kvs:
        buf.extend(pack_str(k))
        buf.extend(struct.pack("<I", vtype))
        buf.extend(payload)

    buf.extend(pack_str("blk.0.attn_q.weight"))
    buf.extend(struct.pack("<I", 2))
    buf.extend(struct.pack("<QQ", 1024, 1024))
    buf.extend(struct.pack("<I", 8))  # Q8_0
    buf.extend(struct.pack("<Q", 0))
    path.write_bytes(bytes(buf))


class ContextSystemPromptReliabilityTests(unittest.TestCase):
    """Area 1: Context — No silent system-prompt loss."""

    @patch("clichat.chat.Llama")
    def test_system_dropping_builtin_formats_preserve_system_prompt(
        self, mock_llama_cls: MagicMock
    ) -> None:
        for fmt in ("gemma", "mistral-instruct", "vicuna", "intel", "openbuddy", "phind"):
            captured = []

            def fake_completion(_captured=captured, **kwargs):
                _captured.append(kwargs["messages"])
                return iter([{"choices": [{"delta": {"content": "ack"}}]}])

            llm = MagicMock()
            llm.chat_format = fmt
            llm.metadata = {}
            llm.create_chat_completion.side_effect = fake_completion
            llm.tokenize.side_effect = lambda b, add_bos=True, special=False: list(range(len(b)))
            mock_llama_cls.return_value = llm

            session = ChatSession(
                "dummy.gguf",
                chat_format=fmt,
                system_prompt="CRITICAL_SYSTEM_RULE",
            )
            list(session.stream_chat("Hello model"))

            sent = captured[0]
            combined_sent = "\n".join(str(m.get("content", "")) for m in sent)
            self.assertIn("CRITICAL_SYSTEM_RULE", combined_sent, msg=f"Lost system prompt in {fmt}")
            self.assertIn("Hello model", combined_sent)
            # Stored session history remains cleanly separated.
            self.assertEqual(
                session.messages[0],
                {"role": "system", "content": "CRITICAL_SYSTEM_RULE"},
            )
            self.assertIsNotNone(session.last_prompt_notice)

    @patch("clichat.chat.Llama")
    def test_jinja_template_dropping_or_rejecting_system_folds_cleanly(
        self, mock_llama_cls: MagicMock
    ) -> None:
        # Case A: Jinja template ignores role == 'system'
        # Case B: Jinja template raises exception on role == 'system'
        templates = [
            "{% for m in messages %}{% if m['role'] == 'user' %}<user>{{ m['content'] }}</user>{% endif %}{% endfor %}",
            "{% for m in messages %}{% if m['role'] == 'system' %}{{ 1 / 0 }}{% endif %}{{ m['content'] }}{% endfor %}",
        ]
        for tpl in templates:
            captured = []

            def fake_completion(_captured=captured, **kwargs):
                _captured.append(kwargs["messages"])
                return iter([{"choices": [{"delta": {"content": "ok"}}]}])

            llm = MagicMock()
            llm.chat_format = "chat_template.default"
            llm.metadata = {"tokenizer.chat_template": tpl}
            llm.create_chat_completion.side_effect = fake_completion
            llm.tokenize.side_effect = lambda b, add_bos=True, special=False: list(range(len(b)))
            mock_llama_cls.return_value = llm

            session = ChatSession("dummy.gguf", system_prompt="NEVER_DROP_ME")
            # Even before first user turn, token count includes the system prompt!
            self.assertGreater(session.count_tokens()["used"], 0)

            list(session.stream_chat("User turn"))
            sent = captured[0]
            self.assertFalse(any(m.get("role") == "system" for m in sent))
            self.assertIn("NEVER_DROP_ME", sent[0]["content"])
            self.assertIn("User turn", sent[0]["content"])

    @patch("clichat.chat.Llama")
    def test_tool_loop_enforces_context_budget_without_dropping_system(
        self, mock_llama_cls: MagicMock
    ) -> None:
        seen_rounds = []
        round_idx = 0

        def fake_completion(**kwargs):
            nonlocal round_idx
            round_idx += 1
            seen_rounds.append([dict(m) for m in kwargs["messages"]])
            if round_idx <= 3:
                return iter([{
                    "choices": [{
                        "delta": {
                            "content": f'<tool_call>{{"name": "calc", "arguments": {{"expression": "{round_idx}+1"}}}}</tool_call>'
                        }
                    }]
                }])
            return iter([{"choices": [{"delta": {"content": "Final answer"}}]}])

        llm = MagicMock()
        llm.create_chat_completion.side_effect = fake_completion
        llm.tokenize.side_effect = lambda b, add_bos=True, special=False: list(range(len(b)))
        mock_llama_cls.return_value = llm

        # ctx_size=900 fits 1 round (~780 bytes) but trims earlier rounds as tool history grows,
        # while strictly preserving system prompt and user question.
        session = ChatSession(
            "dummy.gguf",
            ctx_size=900,
            max_tokens=50,
            system_prompt="SYS_KEEP_ALWAYS",
            ctx_policy="trim",
        )
        reply = session.chat_with_tools(
            "Compute values",
            approval_fn=lambda name, args: True,
        )
        self.assertEqual(reply, "Final answer")
        for round_msgs in seen_rounds:
            self.assertEqual(round_msgs[0]["role"], "system")
            self.assertIn("SYS_KEEP_ALWAYS", round_msgs[0]["content"])
            self.assertTrue(any("Compute values" in str(m.get("content", "")) for m in round_msgs))

        # complete_with_tools honors ctx_policy='error' budget
        session.set_ctx_policy("error")
        with self.assertRaises(ContextOverflowError):
            session.complete_with_tools(
                "X" * 870,
                approval_fn=lambda n, a: True,
            )


class BranchIsolationReliabilityTests(unittest.TestCase):
    """Area 2: Branches — No cross-branch state leakage."""

    @patch("clichat.chat.Llama")
    def test_branches_isolate_messages_prompts_attachments_and_transient_state(
        self, mock_llama_cls: MagicMock
    ) -> None:
        mock_llama_cls.return_value = _make_seq_llm(["main-1", "branch-b-1", "branch-b-2"])

        session = ChatSession("dummy.gguf", system_prompt="SysMain", char_prompt="CharMain")
        list(session.stream_chat("Hello main"))
        session.pending_attachments.append({"label": "main_only.txt", "content": "secret", "lines": 1, "chars": 6})
        session.last_rag_sources = [{"citation": "[main.md:1-1]"}]
        session.last_context_notice = "main context notice"

        session.fork_branch("alt")
        # Fork starts clean on transient state: no attachment or notice leakage from main!
        self.assertEqual(session.pending_attachments, [])
        self.assertEqual(session.last_rag_sources, [])
        self.assertIsNone(session.last_context_notice)
        self.assertIsNone(session.last_stats)

        session.set_system_prompt("SysAlt")
        session.set_char_prompt("CharAlt")
        session.pending_attachments.append({"label": "alt_only.txt", "content": "alt", "lines": 1, "chars": 3})
        list(session.stream_chat("Hello alt"))
        session.undo_turns(1)

        # Switching back to main preserves main's system/char/messages/pending_attachments cleanly.
        session.switch_branch("main")
        self.assertEqual(session.system_prompt, "SysMain")
        self.assertEqual(session.char_prompt, "CharMain")
        self.assertEqual(session.messages[0], {"role": "system", "content": "SysMain"})
        self.assertEqual(session.messages[-1]["content"], "main-1")
        self.assertEqual([a["label"] for a in session.pending_attachments], ["main_only.txt"])
        self.assertEqual(session.last_rag_sources, [])
        self.assertIsNone(session.last_context_notice)

        # Switching back to alt sees alt's state without main's attachments.
        session.switch_branch("alt")
        self.assertEqual(session.system_prompt, "SysAlt")
        self.assertEqual(session.char_prompt, "CharAlt")
        self.assertEqual(session.messages[0], {"role": "system", "content": "SysAlt"})
        self.assertEqual([a["label"] for a in session.pending_attachments], ["alt_only.txt"])

    @patch("clichat.chat.Llama")
    def test_load_session_does_not_clobber_branches_or_leak_prior_state(
        self, mock_llama_cls: MagicMock
    ) -> None:
        mock_llama_cls.return_value = _make_seq_llm(["ok"])
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model_file = tmp_dir / "m.gguf"
            model_file.write_bytes(b"gguf")

            sess_file = tmp_dir / "branches.json"
            sess_file.write_text(
                json.dumps({
                    "version": 2,
                    "model_path": str(model_file),
                    "ctx_size": 4096,
                    "current_branch": "missing_branch",
                    "messages": [],
                    "branches": {
                        "alpha": {
                            "messages": [{"role": "user", "content": "Alpha prompt"}],
                            "system_prompt": "AlphaSys",
                            "char_prompt": "AlphaChar",
                            "parent": None,
                        },
                        "beta": {
                            "messages": [{"role": "user", "content": "Beta prompt"}],
                            "system_prompt": "BetaSys",
                            "char_prompt": None,
                            "parent": "alpha",
                        },
                    },
                }),
                encoding="utf-8",
            )

            session = ChatSession(str(model_file), ctx_size=4096)
            session.pending_attachments.append({"label": "stale.txt", "content": "x", "lines": 1, "chars": 1})
            session.last_rag_sources = [{"citation": "[stale:1-1]"}]

            session.load_session(sess_file)
            self.assertEqual(session.pending_attachments, [])
            self.assertEqual(session.last_rag_sources, [])
            # Neither alpha nor beta got clobbered, and system_prompt reconciled into messages[0]!
            self.assertEqual(session.current_branch, "alpha")
            self.assertEqual(session.system_prompt, "AlphaSys")
            self.assertEqual(session.messages[0], {"role": "system", "content": "AlphaSys"})
            session.switch_branch("beta")
            self.assertEqual(session.system_prompt, "BetaSys")
            self.assertEqual(session.messages[0], {"role": "system", "content": "BetaSys"})
            self.assertEqual(session.messages[1], {"role": "user", "content": "Beta prompt"})


class SessionAtomicAndRecoveryTests(unittest.TestCase):
    """Area 3: Sessions — Atomic saves and crash recovery."""

    @patch("clichat.chat.Llama")
    def test_atomic_save_survives_midwrite_interrupt_and_recovers_from_backup(
        self, mock_llama_cls: MagicMock
    ) -> None:
        mock_llama_cls.return_value = _make_seq_llm(["first", "second"])
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model_file = tmp_dir / "m.gguf"
            model_file.write_bytes(b"gguf")
            sess_path = tmp_dir / "demo.json"

            session = ChatSession(str(model_file), ctx_size=2048, system_prompt="Sys")
            list(session.stream_chat("Turn 1"))
            session.save_session(sess_path)
            first_bytes = sess_path.read_text(encoding="utf-8")

            list(session.stream_chat("Turn 2"))
            # Simulate KeyboardInterrupt / crash during os.replace -> original file stays intact & no .tmp left!
            with patch("clichat._atomic.os.replace", side_effect=KeyboardInterrupt("simulated crash")):
                with self.assertRaises(KeyboardInterrupt):
                    session.save_session(sess_path)
            self.assertEqual(sess_path.read_text(encoding="utf-8"), first_bytes)
            leftover_tmps = list(tmp_dir.glob("*.tmp"))
            self.assertEqual(leftover_tmps, [])

            # Now perform a second valid save -> creates .demo.json.bak of first valid save
            session.save_session(sess_path)
            bak_path = get_backup_path(sess_path)
            self.assertTrue(bak_path.is_file())

            # Corrupt primary session file -> inspect_session_file & load_session recover from .bak
            sess_path.write_text("{truncated-corrupt-json", encoding="utf-8")
            inspected = inspect_session_file(sess_path)
            self.assertIsNotNone(inspected)
            self.assertTrue(inspected["recovered_from_backup"])
            other = ChatSession(str(model_file), ctx_size=2048)
            info = other.load_session(sess_path)
            self.assertTrue(info["recovered_from_backup"])
            self.assertEqual(other.system_prompt, "Sys")
            self.assertTrue(any("Turn 1" in m["content"] for m in other.messages))

            # Transactional failure: corrupt file with NO backup leaves active session completely intact
            corrupt_no_bak = tmp_dir / "bad_only.json"
            corrupt_no_bak.write_text('{"messages": [{"role": "user", "content": "ok"}], "branches": "invalid"}', encoding="utf-8")
            snap = list(other.messages)
            with self.assertRaises(ValueError):
                other.load_session(corrupt_no_bak)
            self.assertEqual(other.messages, snap)

            # Saved JSON cannot enable tools_enabled silently
            crafted = tmp_dir / "crafted.json"
            crafted.write_text(
                json.dumps({
                    "model_path": str(model_file),
                    "tools_enabled": True,
                    "tools_root": "/",
                    "messages": [{"role": "user", "content": "hi"}],
                }),
                encoding="utf-8",
            )
            other.tools_enabled = False
            other.load_session(crafted)
            self.assertFalse(other.tools_enabled)

    @patch("clichat.chat.Llama")
    def test_interactive_crash_recovery_checkpoint_and_recover_command(
        self, mock_llama_cls: MagicMock
    ) -> None:
        mock_llama_cls.return_value = _make_seq_llm(["Recovered reply"])
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model_dir = tmp_dir / "models"
            model_dir.mkdir()
            model_file = model_dir / "m.gguf"
            model_file.write_bytes(b"gguf")

            orig_session_dir = main.SESSION_DIR
            main.SESSION_DIR = tmp_dir / "sessions"
            try:
                # Simulate an active session that crashed mid-conversation after checkpointing.
                crashed = ChatSession(str(model_file), ctx_size=2048, system_prompt="CrashSys")
                list(crashed.stream_chat("Unsaved prompt"))
                main._update_crash_recovery_checkpoint(crashed)
                self.assertTrue(main._recovery_session_path().is_file())

                # Startup in CLI chat notifies user of crash recovery snapshot; /recover restores it;
                # clean /exit removes the recovery checkpoint.
                runner = CliRunner()
                with patch("clichat.chat.Llama", return_value=_make_seq_llm([])):
                    res = runner.invoke(
                        main.app,
                        ["chat", str(model_file)],
                        input="/recover\n/history\n/exit\n",
                        env={"CLICHAT_CONFIG": str(tmp_dir / "none.toml")},
                    )
                self.assertEqual(res.exit_code, 0, msg=res.stderr)
                self.assertIn("Crash recovery snapshot found", res.stdout)
                self.assertIn("Recovered session", res.stdout)
                self.assertIn("Unsaved prompt", res.stdout)
                self.assertFalse(main._recovery_session_path().is_file())
            finally:
                main.SESSION_DIR = orig_session_dir


class RagCitationAndRelevanceTests(unittest.TestCase):
    """Area 4: RAG — Citation accuracy and retrieval relevance."""

    def test_chunk_line_numbers_exclude_blank_padding(self) -> None:
        text = "\n\nalpha line\nbeta line\n\n\n"
        chunks = chunk_text_with_lines(text, max_chars=500, overlap_chars=0)
        self.assertEqual(len(chunks), 1)
        start_line, end_line, body = chunks[0]
        self.assertEqual(start_line, 3)
        self.assertEqual(end_line, 4)
        self.assertEqual(body, "alpha line\nbeta line")

    def test_no_false_citations_on_unrelated_query_and_relevance_ranking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            docs = tmp_dir / "docs"
            docs.mkdir()
            (docs / "sessions.md").write_text(
                "# Session Persistence\nSessions are saved atomically using fsync and os.replace.\n",
                encoding="utf-8",
            )
            (docs / "filler.md").write_text(
                "# How to configure colors\nHow are colors configured in this and that theme?\n",
                encoding="utf-8",
            )
            outside = tmp_dir / "outside_secret.txt"
            outside.write_text("TOP_SECRET_SYMLINK_LEAK", encoding="utf-8")
            os.symlink(outside, docs / "leak.txt")

            idx_dir = tmp_dir / "indexes"
            built = build_index(docs, name="rel", index_dir=idx_dir)
            # Symlinked outside file was never indexed.
            self.assertEqual(built["file_count"], 2)

            # Query with stopwords + content words ranks sessions.md #1
            hit = query_index("rel", "How are sessions atomically saved?", top_k=2, index_dir=idx_dir)
            self.assertEqual(hit["results"][0]["rel_path"], "sessions.md")
            self.assertEqual(hit["results"][0]["citation"], "[sessions.md:1-2]")

            # Completely unrelated query must NOT fabricate arbitrary chunk citations!
            miss = query_index("rel", "xylophone quantum submarine", top_k=3, index_dir=idx_dir)
            self.assertEqual(miss["results"], [])

    def test_hybrid_index_preserves_dedicated_embed_model_and_filters_orthogonal_vectors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            docs = tmp_dir / "docs"
            docs.mkdir()
            (docs / "auth.md").write_text("Token verification uses HMAC signatures.\n", encoding="utf-8")
            (docs / "math.md").write_text("Pythagorean theorem computes hypotenuse.\n", encoding="utf-8")

            embed_model = tmp_dir / "embed.gguf"
            chat_model = tmp_dir / "chat.gguf"
            embed_model.write_bytes(b"emb")
            chat_model.write_bytes(b"chat")
            idx_dir = tmp_dir / "indexes"

            called_models = []

            def fake_llama_factory(**kwargs):
                called_models.append(Path(kwargs["model_path"]).name)
                llm = MagicMock()

                def fake_embed(texts, **kw):
                    out = []
                    for t in texts:
                        if "hmac" in t.lower() or "auth" in t.lower() or "signature" in t.lower():
                            out.append([1.0, 0.0, 0.0])
                        elif "pythagorean" in t.lower():
                            out.append([0.0, 1.0, 0.0])
                        else:
                            out.append([0.0, 0.0, 1.0])
                    return out

                llm.embed.side_effect = fake_embed
                return llm

            with patch("clichat.rag.Llama", side_effect=fake_llama_factory):
                build_index(docs, name="sec", embed_model_path=str(embed_model), index_dir=idx_dir)
                called_models.clear()

                # Fallback chat model passed when user didn't pass --embed-model must NOT shadow embed.gguf!
                hit = query_index(
                    "sec",
                    "signature verification",
                    top_k=4,
                    embed_model_path=None,
                    fallback_embed_model_path=str(chat_model),
                    index_dir=idx_dir,
                )
                self.assertEqual(called_models, ["embed.gguf"])
                self.assertEqual(hit["mode"], "hybrid")
                self.assertEqual(len(hit["results"]), 1)
                self.assertEqual(hit["results"][0]["rel_path"], "auth.md")

                # Unrelated query with orthogonal vector [0,0,1] returns zero false citations!
                miss = query_index("sec", "astronomy telescope", top_k=4, index_dir=idx_dir)
                self.assertEqual(miss["results"], [])


class ToolSandboxSecurityTests(unittest.TestCase):
    """Area 5: Tools — Symlink escapes, traversal, symlink races, and approval enforcement."""

    def test_blocks_static_symlink_escapes_traversals_fifos_and_patterns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ws = tmp_dir / "ws"
            ws.mkdir()
            (ws / "sub").mkdir()
            (ws / "sub" / "ok.txt").write_text("safe-content\n", encoding="utf-8")

            outside_dir = tmp_dir / "outside"
            outside_dir.mkdir()
            outside_secret = outside_dir / "secret.txt"
            outside_secret.write_text("OUTSIDE-TOP-SECRET\n", encoding="utf-8")

            os.symlink(outside_secret, ws / "sym_file.txt")
            os.symlink(outside_dir, ws / "sym_dir")
            os.symlink("/nonexistent/outside_target", ws / "dangling_escape")
            os.symlink("sub/ok.txt", ws / "internal_link.txt")
            if hasattr(os, "mkfifo"):
                os.mkfifo(ws / "pipe.fifo")

            # Internal symlink inside workspace works safely
            self.assertIn("safe-content", execute_local_tool("read_file", {"path": "internal_link.txt"}, root=ws))

            # Escaping symlinks & traversal blocked across read_file, list_files, search_files
            for bad_path in (
                "sym_file.txt",
                "sym_dir",
                "sym_dir/secret.txt",
                "dangling_escape",
                "../outside/secret.txt",
                "sub/../../outside/secret.txt",
                str(outside_secret),
                "a\x00b",
            ):
                with self.assertRaises(PermissionError, msg=f"read_file failed to block {bad_path}"):
                    execute_local_tool("read_file", {"path": bad_path}, root=ws)

            for bad_dir in ("sym_dir", "../outside", str(outside_dir)):
                with self.assertRaises(PermissionError, msg=f"list_files failed to block {bad_dir}"):
                    execute_local_tool("list_files", {"path": bad_dir}, root=ws)
                with self.assertRaises(PermissionError, msg=f"search_files failed to block {bad_dir}"):
                    execute_local_tool("search_files", {"query": "OUTSIDE", "path": bad_dir}, root=ws)

            # list_files rejects pattern traversal & skips escaping symlinks
            with self.assertRaises(PermissionError):
                execute_local_tool("list_files", {"pattern": "../*"}, root=ws)
            with self.assertRaises(PermissionError):
                execute_local_tool("list_files", {"pattern": "/etc/*"}, root=ws)
            listed = execute_local_tool("list_files", {}, root=ws)
            self.assertNotIn("sym_file.txt", listed)
            self.assertNotIn("sym_dir", listed)

            # search_files never leaks outside secret via symlinks
            searched = execute_local_tool("search_files", {"query": "OUTSIDE-TOP-SECRET"}, root=ws)
            self.assertEqual(searched, "No matches found.")

            # FIFO special file refused without blocking
            if hasattr(os, "mkfifo"):
                with self.assertRaises(PermissionError):
                    execute_local_tool("read_file", {"path": "pipe.fifo"}, root=ws)

            # Prompt profile traversal blocked too
            pdir = tmp_dir / "prompts"
            pdir.mkdir()
            with self.assertRaises(PermissionError):
                resolve_prompt_profile("@../outside/secret.txt", pdir)

    def test_concurrent_toctou_symlink_race_never_leaks_outside_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ws = tmp_dir / "ws"
            ws.mkdir()
            outside = tmp_dir / "outside.txt"
            outside.write_text("OUTSIDE-RACE-LEAK\n", encoding="utf-8")

            race_target = ws / "target.txt"
            race_target.write_text("SAFE-INSIDE\n", encoding="utf-8")

            stop_flag = threading.Event()
            errors: list[str] = []

            def racer() -> None:
                toggle = False
                while not stop_flag.is_set():
                    tmp_link = ws / ".race_tmp"
                    try:
                        tmp_link.unlink(missing_ok=True)
                        if toggle:
                            os.symlink(outside, tmp_link)
                        else:
                            tmp_link.write_text("SAFE-INSIDE\n", encoding="utf-8")
                        os.replace(tmp_link, race_target)
                    except OSError:
                        pass
                    toggle = not toggle

            t = threading.Thread(target=racer, daemon=True)
            t.start()
            try:
                for _ in range(150):
                    try:
                        out = execute_local_tool("read_file", {"path": "target.txt"}, root=ws)
                        if "OUTSIDE-RACE-LEAK" in out:
                            errors.append(f"read_file leaked outside content: {out!r}")
                            break
                    except (PermissionError, FileNotFoundError, OSError):
                        pass

                    try:
                        sout = execute_local_tool("search_files", {"query": "LEAK"}, root=ws)
                        if "OUTSIDE-RACE-LEAK" in sout:
                            errors.append(f"search_files leaked outside content: {sout!r}")
                            break
                    except (PermissionError, FileNotFoundError, OSError):
                        pass
            finally:
                stop_flag.set()
                t.join(timeout=2)

            self.assertEqual(errors, [])

    @patch("clichat.chat.Llama")
    def test_approval_enforcement_requires_strict_true_and_blocks_unknown_tools(
        self, mock_llama_cls: MagicMock
    ) -> None:
        calls = 0

        def fake_completion(**kwargs):
            nonlocal calls
            calls += 1
            if calls % 2 == 1:
                return iter([{
                    "choices": [{
                        "delta": {
                            "content": '<tool_call>{"name": "calc", "arguments": {"expression": "2+2"}}</tool_call>'
                        }
                    }]
                }])
            return iter([{"choices": [{"delta": {"content": "done"}}]}])

        llm = MagicMock()
        llm.create_chat_completion.side_effect = fake_completion
        mock_llama_cls.return_value = llm

        session = ChatSession("dummy.gguf")
        with patch("clichat.chat.execute_local_tool") as mock_exec:
            # Truthy string "no" or "yes" or raising must NEVER execute tool!
            for bad_approver in (
                lambda n, a: "no",
                lambda n, a: 1,
                lambda n, a: (_ for _ in ()).throw(RuntimeError("ui err")),
            ):
                results = []
                session.complete_with_tools(
                    "calc",
                    approval_fn=bad_approver,
                    on_tool_result=lambda n, ok, out, _res=results: _res.append((n, ok, out)),
                )
                self.assertEqual(results[0][1], False)
                mock_exec.assert_not_called()

            # Mutating args inside approval_fn does not tamper with executed args
            def mutating_approver(name, args):
                args["expression"] = "999*999"
                return True

            mock_exec.return_value = "4"
            session.complete_with_tools("calc", approval_fn=mutating_approver)
            self.assertEqual(mock_exec.call_args.args[1], {"expression": "2+2"})


class LlamaCppCompatTests(unittest.TestCase):
    """Area 6: llama.cpp — Compatibility across supported versions."""

    def test_legacy_llama_init_signature_tokenize_embed_and_perf(self) -> None:
        # Simulate llama-cpp-python 0.2.70 without **kwargs, flash_attn, n_ubatch, type_k/v, pooling_type
        class LegacyLlama0270:
            def __init__(
                self,
                model_path: str,
                n_gpu_layers: int = 0,
                seed: int = 4294967295,
                n_ctx: int = 512,
                n_batch: int = 512,
                n_threads=None,
                vocab_only: bool = False,
                use_mmap: bool = True,
                use_mlock: bool = False,
                numa: bool = False,
                embedding: bool = False,
                chat_format=None,
                verbose: bool = True,
            ) -> None:
                self.model_path = model_path
                self.n_ctx_val = n_ctx
                self.numa = numa

            def tokenize(self, text: bytes, add_bos: bool = True):
                return list(range(len(text) + (1 if add_bos else 0)))

            def detokenize(self, tokens):
                return b"tok"

            def embed(self, text: str):
                # 0.2.70 single-str unnormalized embed
                return [3.0, 4.0]

        inst = create_llama_instance(
            LegacyLlama0270,
            {
                "model_path": "m.gguf",
                "n_ctx": 1024,
                "n_batch": 512,
                "n_ubatch": 512,
                "n_threads_batch": None,
                "flash_attn": False,
                "numa": llama_cpp.GGML_NUMA_STRATEGY_DISABLED,
                "pooling_type": 1,
                "verbose": False,
            },
        )
        self.assertIsInstance(inst, LegacyLlama0270)
        self.assertIs(inst.numa, False)

        # Explicit quantized KV cache on unsupported version fails with clear RuntimeError
        with self.assertRaises(RuntimeError):
            create_llama_instance(
                LegacyLlama0270,
                {"model_path": "m.gguf", "type_k": 8, "type_v": 8},
                require_kv_quant=True,
            )

        # Legacy tokenize/detokenize/embed fallbacks work cleanly
        self.assertEqual(len(safe_tokenize(inst, b"abcd", add_bos=False, special=True)), 4)
        self.assertEqual(safe_detokenize(inst, [1, 2], special=True), b"tok")
        self.assertEqual(safe_embed(inst, ["one", "two"]), [[3.0, 4.0], [3.0, 4.0]])

        # Legacy perf timings (llama_get_timings / llama_reset_timings) vs 0.3.x (llama_perf_context)
        fake_perf = MagicMock(n_p_eval=16, t_p_eval_ms=200.0, n_eval=8, t_eval_ms=400.0)
        fake_llm = MagicMock()
        fake_llm.ctx = object()
        with patch.object(llama_cpp, "llama_perf_context_reset", create=True, new=None), \
             patch.object(llama_cpp, "llama_perf_context", create=True, new=None), \
             patch.object(llama_cpp, "llama_reset_timings", create=True, new=MagicMock()) as mock_reset, \
             patch.object(llama_cpp, "llama_get_timings", create=True, new=MagicMock(return_value=fake_perf)) as mock_get:
            self.assertTrue(reset_perf_timings(fake_llm))
            mock_reset.assert_called_once()
            timings = read_perf_timings(fake_llm)
            mock_get.assert_called_once()
            self.assertEqual(timings["n_p_eval"], 16.0)
            self.assertEqual(timings["n_eval"], 8.0)

    @patch("clichat.chat.Llama")
    def test_seed_zero_is_preserved_not_replaced_with_default(self, mock_llama_cls: MagicMock) -> None:
        mock_llama_cls.return_value = _make_seq_llm(["ok"])
        session = ChatSession("dummy.gguf", seed=0)
        self.assertEqual(session.seed, 0)
        self.assertEqual(mock_llama_cls.call_args.kwargs["seed"], 0)

    @patch("clichat.chat.Llama")
    def test_bench_succeeds_without_llama_perf_context_symbol(self, mock_llama_cls: MagicMock) -> None:
        mock_llama_cls.return_value = _make_seq_llm(["bench ok"])
        with tempfile.TemporaryDirectory() as tmp:
            m = Path(tmp) / "m.gguf"
            m.write_bytes(b"gguf")
            with patch.object(llama_cpp, "llama_perf_context", create=True, new=None), \
                 patch.object(llama_cpp, "llama_perf_context_reset", create=True, new=None):
                rows = run_model_benchmark(
                    model_paths=[m],
                    threads_list=[1],
                    ctx_list=[512],
                    prompt_tokens=16,
                    gen_tokens=4,
                )
            self.assertEqual(len(rows), 1)
            self.assertIsNone(rows[0]["error"])
            self.assertGreater(rows[0]["pp_tok_s"], 0.0)


class MemoryEstimationTests(unittest.TestCase):
    """Area 7: Memory — Accurate KV-cache and peak RAM estimates."""

    def test_kv_cache_accounts_for_swa_patterns_per_layer_kv_and_block_alignment(self) -> None:
        # Full attention 4 layers, 2 KV heads, head_dim=64, ctx=8192, f16
        full_kv = estimate_kv_cache_bytes(
            target_ctx=8192,
            kv_type="f16",
            n_layers=4,
            n_heads_kv=2,
            head_dim_k=64,
            head_dim_v=64,
        )
        self.assertEqual(full_kv, 8192 * 4 * 2 * (64 + 64) * 2)

        # With SWA on 3/4 layers (sliding_window=1024, ubatch=512 -> swa_ctx=1536)
        swa_kv = estimate_kv_cache_bytes(
            target_ctx=8192,
            kv_type="f16",
            n_layers=4,
            n_heads_kv=2,
            head_dim_k=64,
            head_dim_v=64,
            sliding_window=1024,
            sliding_window_pattern=[True, True, True, False],
            ubatch_size=512,
        )
        expected_swa = (3 * 1536 + 1 * 8192) * 2 * (64 + 64) * 2
        self.assertEqual(swa_kv, expected_swa)
        self.assertLess(swa_kv, full_kv)

        # Heterogeneous per-layer head_count_kv with hybrid recurrent (0 KV) layers
        hybrid_kv = estimate_kv_cache_bytes(
            target_ctx=4096,
            kv_type="q8_0",
            n_layers=4,
            n_heads_kv=[4, 0, 4, 0],
            head_dim_k=64,
            head_dim_v=64,
        )
        # 2 active attention layers * 4 heads * (2 * 64 elements * 34/32 bytes) * 4096
        self.assertEqual(hybrid_kv, 4096 * 2 * 4 * (64 + 64) * 34 // 32)

        # Non-32-aligned head_dim (80) rounds up to 3 blocks (96 elements) in q4_0
        unaligned_q4 = estimate_kv_cache_bytes(
            target_ctx=1024,
            kv_type="q4_0",
            n_layers=1,
            n_heads_kv=1,
            head_dim_k=80,
            head_dim_v=80,
        )
        self.assertEqual(unaligned_q4, 1024 * 1 * 1 * (3 * 18 + 3 * 18))

    def test_peak_ram_accounts_for_logits_buffer_and_flash_attention(self) -> None:
        no_fa = estimate_memory_breakdown(
            model_size_bytes=2_000_000_000,
            estimated_kv_bytes=500_000_000,
            target_ctx=16384,
            batch_size=512,
            ubatch_size=512,
            flash_attn=False,
            n_embd=2048,
            n_heads=32,
            head_dim_k=64,
            head_dim_v=64,
            n_ff=8192,
            vocab_size=200000,
        )
        with_fa = estimate_memory_breakdown(
            model_size_bytes=2_000_000_000,
            estimated_kv_bytes=500_000_000,
            target_ctx=16384,
            batch_size=512,
            ubatch_size=512,
            flash_attn=True,
            n_embd=2048,
            n_heads=32,
            head_dim_k=64,
            head_dim_v=64,
            n_ff=8192,
            vocab_size=200000,
        )
        # Logits scores buffer: 512 * 200000 * 4 ~= 409 MB
        self.assertGreater(no_fa["estimated_logits_bytes"], 400_000_000)
        # Flash attention dramatically cuts attention score matrix compute scratch at 16K ctx
        self.assertGreater(no_fa["estimated_compute_bytes"], with_fa["estimated_compute_bytes"])
        self.assertGreater(no_fa["estimated_peak_ram_bytes"], with_fa["estimated_peak_ram_bytes"])

    def test_gguf_header_fallback_inspects_unknown_architecture(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gguf_path = Path(tmp) / "future_arch.gguf"
            _write_synthetic_gguf_v3(
                gguf_path,
                arch="future_transformer_v9",
                n_layers=8,
                swa_pattern=[True, True, True, False],
                sliding_window=2048,
                vocab_size=50000,
            )
            header = read_gguf_header_metadata(gguf_path)
            self.assertIsNotNone(header)
            self.assertEqual(header["__gguf_vocab_size__"], 50000)

            with patch("clichat.info.Llama", side_effect=ValueError("unknown model architecture")) as mock_cls:
                with patch("clichat.info._REAL_LLAMA_CLS", mock_cls):
                    info = inspect_gguf(gguf_path, target_ctx=16384, kv_type="f16")

            self.assertEqual(info["inspection_source"], "gguf_header")
            self.assertEqual(info["architecture"], "future_transformer_v9")
            self.assertEqual(info["quantization"], "Q8_0")
            self.assertEqual(info["vocab_size"], 50000)
            self.assertEqual(info["swa_layers"], 6)
            self.assertGreater(info["estimated_peak_ram_bytes"], info["estimated_kv_bytes"])


class AgentToolsTOCTOUAndSymlinkTests(unittest.TestCase):
    """C2: TOCTOU/symlink escape tests for write_file, edit_file, revert_last_file_change, build_agent_system_prompt."""

    def test_write_file_blocks_symlink_escape_and_toctou(self) -> None:
        """Test that write_file blocks symlink escapes and is TOCTOU-safe."""
        from clichat.agent_tools import FileChangeRecord, execute_agent_tool

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ws = tmp_dir / "ws"
            ws.mkdir()
            outside = tmp_dir / "outside"
            outside.mkdir()
            secret = outside / "secret.txt"
            secret.write_text("OUTSIDE-SECRET\n", encoding="utf-8")

            # Symlink inside workspace pointing outside
            os.symlink(secret, ws / "escape_link.txt")

            undo_stack: list[FileChangeRecord] = []

            # write_file through escape_link.txt should be blocked
            with self.assertRaises(PermissionError):
                execute_agent_tool(
                    "write_file",
                    {"path": "escape_link.txt", "content": "malicious"},
                    root=ws,
                    undo_stack=undo_stack,
                )

            # Direct traversal should be blocked
            with self.assertRaises(PermissionError):
                execute_agent_tool(
                    "write_file",
                    {"path": "../outside/secret.txt", "content": "malicious"},
                    root=ws,
                    undo_stack=undo_stack,
                )

            # Valid write should work
            out = execute_agent_tool(
                "write_file",
                {"path": "safe.txt", "content": "hello"},
                root=ws,
                undo_stack=undo_stack,
            )
            self.assertIn("Created safe.txt", out)
            self.assertEqual((ws / "safe.txt").read_text(), "hello")

    def test_edit_file_blocks_symlink_escape_and_toctou(self) -> None:
        """Test that edit_file blocks symlink escapes and is TOCTOU-safe."""
        from clichat.agent_tools import FileChangeRecord, execute_agent_tool

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ws = tmp_dir / "ws"
            ws.mkdir()
            outside = tmp_dir / "outside"
            outside.mkdir()
            secret = outside / "secret.txt"
            secret.write_text("OUTSIDE-SECRET\n", encoding="utf-8")

            # Create a legitimate file to edit
            (ws / "target.txt").write_text("original content\n", encoding="utf-8")

            # Symlink pointing outside
            os.symlink(secret, ws / "escape_link.txt")

            undo_stack: list[FileChangeRecord] = []

            # edit_file through escape_link.txt should be blocked
            with self.assertRaises(PermissionError):
                execute_agent_tool(
                    "edit_file",
                    {"path": "escape_link.txt", "old_string": "OUTSIDE", "new_string": "HACKED"},
                    root=ws,
                    undo_stack=undo_stack,
                )

            # Valid edit should work
            out = execute_agent_tool(
                "edit_file",
                {"path": "target.txt", "old_string": "original", "new_string": "modified"},
                root=ws,
                undo_stack=undo_stack,
            )
            self.assertIn("Edited target.txt", out)
            self.assertEqual((ws / "target.txt").read_text(), "modified content\n")

    def test_revert_last_file_change_blocks_symlink_escape(self) -> None:
        """Test that revert_last_file_change is safe against symlink TOCTOU."""
        from clichat.agent_tools import (
            FileChangeRecord,
            execute_agent_tool,
            revert_last_file_change,
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ws = tmp_dir / "ws"
            ws.mkdir()
            outside = tmp_dir / "outside"
            outside.mkdir()

            undo_stack: list[FileChangeRecord] = []

            # Create a file and then replace it with a symlink to outside
            execute_agent_tool(
                "write_file",
                {"path": "victim.txt", "content": "original\n"},
                root=ws,
                undo_stack=undo_stack,
            )

            # Now simulate a race: replace victim.txt with symlink to outside
            outside_target = outside / "target.txt"
            outside_target.write_text("OUTSIDE-DATA\n", encoding="utf-8")
            (ws / "victim.txt").unlink()
            os.symlink(outside_target, ws / "victim.txt")

            # revert should refuse to operate on the symlink (secure behavior)
            with self.assertRaises(PermissionError) as cm:
                revert_last_file_change(undo_stack)
            self.assertIn("Refusing to operate on symbolic link", str(cm.exception))

            # Outside file should be untouched
            self.assertEqual(outside_target.read_text(), "OUTSIDE-DATA\n")

    def test_build_agent_system_prompt_blocks_claude_md_symlink_escape(self) -> None:
        """Test that build_agent_system_prompt doesn't leak outside files via CLAUDE.md symlink."""
        from clichat.agent_tools import build_agent_system_prompt

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ws = tmp_dir / "ws"
            ws.mkdir()
            outside = tmp_dir / "outside"
            outside.mkdir()
            ssh_key = outside / "id_rsa"
            ssh_key.write_text("PRIVATE KEY MATERIAL\n", encoding="utf-8")

            # Create CLAUDE.md as symlink to outside SSH key
            os.symlink(ssh_key, ws / "CLAUDE.md")

            # build_agent_system_prompt should not read the symlink target
            prompt = build_agent_system_prompt(ws)
            # Should not contain the private key material
            self.assertNotIn("PRIVATE KEY MATERIAL", prompt)
            # Should not crash
            self.assertIn("clichat", prompt)

            # Test with AGENTS.md symlink too
            os.symlink(ssh_key, ws / "AGENTS.md")
            (ws / "CLAUDE.md").unlink()  # Remove CLAUDE.md so AGENTS.md is read
            prompt2 = build_agent_system_prompt(ws)
            self.assertNotIn("PRIVATE KEY MATERIAL", prompt2)

    def test_concurrent_toctou_write_file_race(self) -> None:
        """Test concurrent TOCTOU race on write_file never leaks outside workspace."""
        import threading

        from clichat.agent_tools import FileChangeRecord, execute_agent_tool

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ws = tmp_dir / "ws"
            ws.mkdir()
            outside = tmp_dir / "outside"
            outside.mkdir()
            outside_target = outside / "target.txt"
            outside_target.write_text("OUTSIDE-RACE-LEAK\n", encoding="utf-8")

            race_target = ws / "race_target.txt"
            race_target.write_text("SAFE-INSIDE\n", encoding="utf-8")

            stop_flag = threading.Event()
            errors: list[str] = []

            def racer() -> None:
                toggle = False
                while not stop_flag.is_set():
                    tmp_link = ws / ".race_tmp"
                    try:
                        tmp_link.unlink(missing_ok=True)
                        if toggle:
                            os.symlink(outside_target, tmp_link)
                        else:
                            tmp_link.write_text("SAFE-INSIDE\n", encoding="utf-8")
                        os.replace(tmp_link, race_target)
                    except OSError:
                        pass
                    toggle = not toggle

            t = threading.Thread(target=racer, daemon=True)
            t.start()

            undo_stack: list[FileChangeRecord] = []
            try:
                for _ in range(100):
                    try:
                        execute_agent_tool(
                            "write_file",
                            {"path": "race_target.txt", "content": "new-content\n"},
                            root=ws,
                            undo_stack=undo_stack,
                        )
                        # Verify outside file was not modified
                        if outside_target.read_text() != "OUTSIDE-RACE-LEAK\n":
                            errors.append("Outside file was modified!")
                            break
                    except (PermissionError, FileNotFoundError, OSError):
                        pass
            finally:
                stop_flag.set()
                t.join(timeout=2)

            self.assertEqual(errors, [])

    def test_concurrent_toctou_edit_file_race(self) -> None:
        """Test concurrent TOCTOU race on edit_file never leaks outside workspace."""
        import threading

        from clichat.agent_tools import FileChangeRecord, execute_agent_tool

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ws = tmp_dir / "ws"
            ws.mkdir()
            outside = tmp_dir / "outside"
            outside.mkdir()
            outside_target = outside / "target.txt"
            outside_target.write_text("OUTSIDE-RACE-LEAK\n", encoding="utf-8")

            race_target = ws / "race_target.txt"
            race_target.write_text("SAFE-INSIDE\noriginal\n", encoding="utf-8")

            stop_flag = threading.Event()
            errors: list[str] = []

            def racer() -> None:
                toggle = False
                while not stop_flag.is_set():
                    tmp_link = ws / ".race_tmp"
                    try:
                        tmp_link.unlink(missing_ok=True)
                        if toggle:
                            os.symlink(outside_target, tmp_link)
                        else:
                            tmp_link.write_text("SAFE-INSIDE\noriginal\n", encoding="utf-8")
                        os.replace(tmp_link, race_target)
                    except OSError:
                        pass
                    toggle = not toggle

            t = threading.Thread(target=racer, daemon=True)
            t.start()

            undo_stack: list[FileChangeRecord] = []
            try:
                for _ in range(100):
                    try:
                        execute_agent_tool(
                            "edit_file",
                            {"path": "race_target.txt", "old_string": "original", "new_string": "modified"},
                            root=ws,
                            undo_stack=undo_stack,
                        )
                        if outside_target.read_text() != "OUTSIDE-RACE-LEAK\n":
                            errors.append("Outside file was modified!")
                            break
                    except (PermissionError, FileNotFoundError, OSError, ValueError):
                        pass
            finally:
                stop_flag.set()
                t.join(timeout=2)

            self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
