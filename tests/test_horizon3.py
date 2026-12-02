"""Tests for Horizon 3: offline local RAG, sandboxed local tools, bench, and batch."""

import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from rich.console import Console
from typer.testing import CliRunner

from clichat import main
from clichat.bench import load_batch_dataset
from clichat.chat import ChatSession
from clichat.rag import build_index, chunk_text_with_lines, list_indexes, query_index
from clichat.tools import (
    collect_response_with_tool_calls,
    execute_local_tool,
    parse_tool_calls_from_text,
    safe_calc,
)


def _make_fake_llm(reply_text: str = "ok") -> MagicMock:
    """Create a mock Llama instance with reusable streaming chat completion and close()."""
    llm = MagicMock()
    llm.create_chat_completion.side_effect = lambda **kw: iter([
        {"choices": [{"delta": {"content": reply_text}}]}
    ])
    llm.tokenize.side_effect = lambda b, add_bos=True, special=False: list(range(max(1, len(b) // 4)))
    return llm


class OfflineRagTests(unittest.TestCase):
    """Tests for local hybrid SQLite FTS5 + embedding indexing and retrieval."""

    def test_chunking_and_hybrid_index_build_and_query(self) -> None:
        text = "\n".join(f"line {i}: sample documentation content" for i in range(1, 51))
        chunks = chunk_text_with_lines(text, max_chars=350, overlap_chars=80)
        self.assertGreater(len(chunks), 2)
        self.assertEqual(chunks[0][0], 1)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            docs_dir = tmp_dir / "docs"
            (docs_dir / "sub").mkdir(parents=True)
            (docs_dir / "guide.md").write_text(
                "# Offline Mode\nclichat runs completely offline with zero network calls.\n",
                encoding="utf-8",
            )
            (docs_dir / "sub" / "math.py").write_text(
                "def square(x):\n    return x * x\n",
                encoding="utf-8",
            )
            # Binary file should be skipped safely
            (docs_dir / "blob.bin").write_bytes(b"\x00\x01\x02")

            fake_model = tmp_dir / "embed.gguf"
            fake_model.write_bytes(b"gguf")
            idx_dir = tmp_dir / "indexes"

            def fake_embed(texts, normalize=True, truncate=True):
                out = []
                for t in texts:
                    if "offline" in t.lower() or "network" in t.lower():
                        out.append([1.0, 0.0, 0.0])
                    else:
                        out.append([0.0, 1.0, 0.0])
                return out

            embed_llm = MagicMock()
            embed_llm.embed.side_effect = fake_embed

            with patch("clichat.rag.Llama", return_value=embed_llm):
                built = build_index(
                    docs_dir,
                    name="proj",
                    embed_model_path=str(fake_model),
                    index_dir=idx_dir,
                )
                self.assertEqual(built["file_count"], 2)
                self.assertEqual(built["embedding_dim"], 3)

                hit = query_index(
                    "proj",
                    "offline zero network",
                    top_k=2,
                    embed_model_path=str(fake_model),
                    index_dir=idx_dir,
                )
            self.assertEqual(hit["mode"], "hybrid")
            self.assertEqual(hit["results"][0]["rel_path"], "guide.md")
            self.assertIn("[guide.md:1-", hit["results"][0]["citation"])

            listed = list_indexes(idx_dir)
            self.assertEqual([i["name"] for i in listed], ["proj"])

    def test_cli_index_ask_rag_and_slash_rag_commands(self) -> None:
        captured = []

        def fake_completion(**kwargs):
            captured.append([dict(m) for m in kwargs["messages"]])
            return iter([{"choices": [{"delta": {"content": "Cited [notes.md:1-2]"}}]}])

        chat_llm = MagicMock()
        chat_llm.create_chat_completion.side_effect = fake_completion

        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model_dir = tmp_dir / "models"
            model_dir.mkdir()
            model_file = model_dir / "m.gguf"
            model_file.write_bytes(b"gguf")
            docs_dir = tmp_dir / "kb"
            docs_dir.mkdir()
            (docs_dir / "notes.md").write_text(
                "Secret offline passphrase is cedar-lantern-42.\n", encoding="utf-8"
            )
            idx_dir = tmp_dir / "indexes"
            env = {
                "CLICHAT_CONFIG": str(tmp_dir / "none.toml"),
                "CLICHAT_INDEX_DIR": str(idx_dir),
            }

            res_idx = runner.invoke(
                main.app,
                ["index", str(docs_dir), "--name", "kb", "--no-embed"],
                env=env,
            )
            self.assertEqual(res_idx.exit_code, 0, msg=res_idx.stdout)
            self.assertIn("Indexed 'kb'", res_idx.stdout)

            res_list = runner.invoke(main.app, ["index", "--list"], env=env)
            self.assertEqual(res_list.exit_code, 0)
            self.assertIn("kb", res_list.stdout)

            with patch("clichat.chat.Llama", return_value=chat_llm):
                res_ask = runner.invoke(
                    main.app,
                    ["ask", "--model-dir", str(model_dir), "--index", "kb", "What is the passphrase?"],
                    env=env,
                )
            self.assertEqual(res_ask.exit_code, 0, msg=res_ask.stderr)
            self.assertIn("cedar-lantern-42", captured[0][-1]["content"])
            self.assertIn("[notes.md:1-1]", captured[0][-1]["content"])

            # Interactive /index and /rag in chat keeps raw session.messages clean
            buf = io.StringIO()
            orig_console = main.console
            main.console = Console(file=buf, force_terminal=False, color_system=None, width=120)
            with patch.dict("os.environ", {"CLICHAT_INDEX_DIR": str(idx_dir)}):
                try:
                    with patch("clichat.chat.Llama", return_value=chat_llm):
                        session = ChatSession(str(model_file))
                    main._handle_command(session, f"/index {docs_dir} kb2 --no-embed")
                    self.assertTrue(session.rag_enabled)
                    self.assertEqual(session.rag_index, "kb2")

                    main._dispatch_user_input(session, "Tell me the passphrase")
                    self.assertEqual(session.messages[0]["content"], "Tell me the passphrase")
                    self.assertIn("cedar-lantern-42", captured[1][-1]["content"])
                    self.assertIn("RAG (kb2):", buf.getvalue())

                    main._handle_command(session, "/rag off")
                    self.assertFalse(session.rag_enabled)
                    main._handle_command(session, "/index rm kb2")
                    self.assertIsNone(session.rag_index)
                finally:
                    main.console = orig_console


class LocalToolCallingTests(unittest.TestCase):
    """Tests for sandboxed read-only tools and per-call user approval."""

    def test_sandboxed_tools_and_safe_calc(self) -> None:
        self.assertEqual(safe_calc("sqrt(144) + 2**3"), "20.0")
        with self.assertRaises(ValueError):
            safe_calc("__import__('os').system('ls')")
        with self.assertRaises(ValueError):
            safe_calc("10**5000")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ws"
            outside = Path(tmp) / "secret.txt"
            outside.write_text("top-secret", encoding="utf-8")
            root.mkdir()
            (root / "app.py").write_text("def hello():\n    return 'world'\n", encoding="utf-8")

            files_out = execute_local_tool("list_files", {}, root=root)
            self.assertIn("app.py", files_out)

            search_out = execute_local_tool("search_files", {"query": "hello"}, root=root)
            self.assertIn("app.py:1:", search_out)

            read_out = execute_local_tool("read_file", {"path": "app.py", "start_line": 1, "end_line": 2}, root=root)
            self.assertIn("2:     return 'world'", read_out)

            # Path traversal outside sandbox is strictly blocked
            with self.assertRaises(PermissionError):
                execute_local_tool("read_file", {"path": "../secret.txt"}, root=root)
            with self.assertRaises(PermissionError):
                execute_local_tool("read_file", {"path": str(outside)}, root=root)

    def test_tool_call_parsing_and_explicit_approval_gate(self) -> None:
        cleaned, parsed = parse_tool_calls_from_text(
            '<tool_call>{"name": "calc", "arguments": {"expression": "6 * 7"}}</tool_call>'
        )
        self.assertEqual(cleaned, "")
        self.assertEqual(parsed[0]["name"], "calc")
        self.assertEqual(parsed[0]["arguments"], {"expression": "6 * 7"})

        native_text, native_calls = collect_response_with_tool_calls(
            iter([
                {
                    "choices": [{
                        "delta": {
                            "tool_calls": [{
                                "index": 0,
                                "id": "tc_1",
                                "function": {"name": "calc", "arguments": '{"expr'},
                            }]
                        }
                    }]
                },
                {
                    "choices": [{
                        "delta": {
                            "tool_calls": [{
                                "index": 0,
                                "function": {"arguments": 'ession": "2+2"}'},
                            }]
                        }
                    }]
                },
            ])
        )
        self.assertEqual(native_text, "")
        self.assertEqual(native_calls[0]["name"], "calc")
        self.assertEqual(native_calls[0]["arguments"], {"expression": "2+2"})

        # Approval granted vs denied in ChatSession.complete_with_tools & CLI ask --tools
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ws = tmp_dir / "ws"
            ws.mkdir()
            (ws / "note.txt").write_text("alpha-42\n", encoding="utf-8")
            model_dir = tmp_dir / "models"
            model_dir.mkdir()
            (model_dir / "m.gguf").write_bytes(b"gguf")

            seen_tool_results = []

            def fake_completion(**kwargs):
                msgs = kwargs["messages"]
                if any("[Tool result:" in str(m.get("content", "")) or m.get("role") == "tool" for m in msgs):
                    last_msg = msgs[-1]["content"]
                    seen_tool_results.append(last_msg)
                    return iter([{"choices": [{"delta": {"content": f"Final: {last_msg}"}}]}])
                return iter([{
                    "choices": [{
                        "delta": {
                            "content": '<tool_call>{"name": "read_file", "arguments": {"path": "note.txt"}}</tool_call>'
                        }
                    }]
                }])

            llm = MagicMock()
            llm.create_chat_completion.side_effect = fake_completion

            runner = CliRunner()
            env = {"CLICHAT_CONFIG": str(tmp_dir / "none.toml")}
            with patch("clichat.chat.Llama", return_value=llm):
                # Denied ('n') never reads note.txt
                res_deny = runner.invoke(
                    main.app,
                    ["ask", "--model-dir", str(model_dir), "--tools", "--tools-root", str(ws), "Read note"],
                    input="n\n",
                    env=env,
                )
                self.assertEqual(res_deny.exit_code, 0, msg=res_deny.stderr)
                self.assertIn("denied", res_deny.stdout.lower())
                self.assertNotIn("alpha-42", res_deny.stdout)

                # Approved ('y') reads note.txt inside sandbox
                res_allow = runner.invoke(
                    main.app,
                    ["ask", "--model-dir", str(model_dir), "--tools", "--tools-root", str(ws), "Read note"],
                    input="y\n",
                    env=env,
                )
                self.assertEqual(res_allow.exit_code, 0, msg=res_allow.stderr)
                self.assertIn("alpha-42", res_allow.stdout)


class BenchAndBatchTests(unittest.TestCase):
    """Tests for clichat bench and clichat batch."""

    def test_cli_bench_multi_ctx_threads_and_json_export(self) -> None:
        llm = _make_fake_llm("benchmark output tokens")
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model_dir = tmp_dir / "models"
            model_dir.mkdir()
            (model_dir / "a.gguf").write_bytes(b"gguf")
            json_out = tmp_dir / "bench.json"
            env = {"CLICHAT_CONFIG": str(tmp_dir / "none.toml")}

            with patch("clichat.chat.Llama", return_value=llm):
                res = runner.invoke(
                    main.app,
                    [
                        "bench",
                        "--model-dir",
                        str(model_dir),
                        "--ctx",
                        "512,1024",
                        "--threads",
                        "2,4",
                        "--prompt-tokens",
                        "32",
                        "--gen-tokens",
                        "8",
                        "--json-out",
                        str(json_out),
                    ],
                    env=env,
                )
            self.assertEqual(res.exit_code, 0, msg=res.stderr)
            self.assertIn("clichat CPU Benchmark", res.stdout)
            self.assertTrue(json_out.is_file())
            rows = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(len(rows), 4)
            self.assertEqual([(r["ctx_size"], r["threads"]) for r in rows], [
                (512, 2),
                (512, 4),
                (1024, 2),
                (1024, 4),
            ])
            for r in rows:
                self.assertGreater(r["pp_tok_s"], 0.0)
                self.assertGreater(r["tg_tok_s"], 0.0)
                self.assertGreater(r["peak_rss_bytes"], 0)

    def test_cli_batch_jsonl_and_csv_multi_model_comparison(self) -> None:
        captured_seeds = []

        def fake_completion(**kwargs):
            captured_seeds.append(kwargs["seed"])
            prompt = kwargs["messages"][-1]["content"]
            return iter([{"choices": [{"delta": {"content": f"ans:{prompt}"}}]}])

        llm = MagicMock()
        llm.create_chat_completion.side_effect = fake_completion
        llm.tokenize.side_effect = lambda b, add_bos=True, special=False: list(range(len(b)))

        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model_dir = tmp_dir / "models"
            model_dir.mkdir()
            (model_dir / "m1.gguf").write_bytes(b"gguf1")
            (model_dir / "m2.gguf").write_bytes(b"gguf2")

            jsonl_in = tmp_dir / "prompts.jsonl"
            jsonl_in.write_text(
                json.dumps({"id": "p1", "prompt": "One", "expected": "1"}) + "\n"
                + json.dumps({"id": "p2", "prompt": "Two", "system": "Be brief"}) + "\n",
                encoding="utf-8",
            )
            csv_in = tmp_dir / "prompts.csv"
            csv_in.write_text("id,prompt,expected\nc1,Alpha,A\n", encoding="utf-8")
            self.assertEqual(len(load_batch_dataset(csv_in)), 1)

            jsonl_out = tmp_dir / "results.jsonl"
            csv_out = tmp_dir / "results.csv"
            env = {"CLICHAT_CONFIG": str(tmp_dir / "none.toml")}

            with patch("clichat.chat.Llama", return_value=llm):
                res_jsonl = runner.invoke(
                    main.app,
                    [
                        "batch",
                        str(jsonl_in),
                        "--model-dir",
                        str(model_dir),
                        "-m",
                        "m1.gguf",
                        "-m",
                        "m2.gguf",
                        "--seed",
                        "123",
                        "-o",
                        str(jsonl_out),
                    ],
                    env=env,
                )
                self.assertEqual(res_jsonl.exit_code, 0, msg=res_jsonl.stderr)
                parsed_out = [
                    json.loads(line)
                    for line in jsonl_out.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                self.assertEqual(len(parsed_out), 4)
                self.assertEqual([r["model"] for r in parsed_out], ["m1.gguf", "m1.gguf", "m2.gguf", "m2.gguf"])
                self.assertTrue(all(s == 123 for s in captured_seeds))
                self.assertEqual(parsed_out[0]["response"], "ans:One")

                res_csv = runner.invoke(
                    main.app,
                    [
                        "batch",
                        str(csv_in),
                        "--model-dir",
                        str(model_dir),
                        "-o",
                        str(csv_out),
                    ],
                    env=env,
                )
                self.assertEqual(res_csv.exit_code, 0, msg=res_csv.stderr)
                with csv_out.open("r", encoding="utf-8", newline="") as fh:
                    csv_rows = list(csv.DictReader(fh))
                self.assertEqual(len(csv_rows), 1)
                self.assertEqual(csv_rows[0]["id"], "c1")
                self.assertEqual(csv_rows[0]["response"], "ans:Alpha")


if __name__ == "__main__":
    unittest.main()
