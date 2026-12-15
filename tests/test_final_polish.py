"""Regression tests for the final polish pass (chunk dedupe, worktree git
branch, -O-safe guards replacing production asserts)."""

import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from clichat.agent_tools import get_git_branch
from clichat.chat import ChatSession
from clichat.rag import chunk_text_with_lines

# --------------------------------------------------------------------------- #
# RAG chunker: blank-trim + overlap rewind must not re-emit an identical chunk
# --------------------------------------------------------------------------- #

def test_chunker_does_not_emit_duplicate_ranges():
    text = "\n\nhello\n\nworld this is long\n\n"
    chunks = chunk_text_with_lines(text, max_chars=10, overlap_chars=2)
    assert chunks == [(3, 3, "hello"), (5, 5, "world this is long")]


@pytest.mark.parametrize("max_chars,overlap", [(10, 2), (20, 5), (50, 30), (1100, 180)])
def test_chunker_never_repeats_a_range(max_chars, overlap):
    text = "\n\n" + "\n\n".join(f"line {i} content here" for i in range(60)) + "\n\n\n"
    chunks = chunk_text_with_lines(text, max_chars=max_chars, overlap_chars=overlap)
    ranges = [(s, e) for s, e, _ in chunks]
    assert len(ranges) == len(set(ranges))
    assert all(body.strip() for _, _, body in chunks)


# --------------------------------------------------------------------------- #
# get_git_branch: pure-Python worktree/submodule HEAD, sanitized fallback
# --------------------------------------------------------------------------- #

def _make_worktree(root: Path, *, absolute: bool = True, fk_head: str = "ref: refs/heads/feat/x\n"):
    gitdir = root.parent / (root.name + "-gitdir")
    gitdir.mkdir(parents=True, exist_ok=True)
    (gitdir / "HEAD").write_text(fk_head, encoding="utf-8")
    shown = str(gitdir) if absolute else "../" + gitdir.name
    (root / ".git").write_text(f"gitdir: {shown}\n", encoding="utf-8")
    return gitdir


def test_git_branch_worktree_pointer_no_subprocess(tmp_path):
    _make_worktree(tmp_path)
    with patch("clichat.agent_tools.subprocess.run") as mock_run:
        assert get_git_branch(tmp_path) == "feat/x"
        mock_run.assert_not_called()


def test_git_branch_worktree_relative_pointer(tmp_path):
    _make_worktree(tmp_path, absolute=False)
    with patch("clichat.agent_tools.subprocess.run") as mock_run:
        assert get_git_branch(tmp_path) == "feat/x"
        mock_run.assert_not_called()


def test_git_branch_worktree_detached_head(tmp_path):
    _make_worktree(tmp_path, fk_head="deadbeef" * 5 + "\n")
    with patch("clichat.agent_tools.subprocess.run") as mock_run:
        assert get_git_branch(tmp_path) == "HEAD"
        mock_run.assert_not_called()


def test_git_branch_fallback_env_strips_redirection_vars(tmp_path, monkeypatch):
    # .git file points at a gitdir with no HEAD -> subprocess fallback, which
    # must not inherit GIT_DIR-style redirection from the parent env.
    _make_worktree(tmp_path)
    (tmp_path.parent / (tmp_path.name + "-gitdir") / "HEAD").unlink()
    monkeypatch.setenv("GIT_DIR", "/nonexistent")
    monkeypatch.setenv("LD_PRELOAD", "/tmp/evil.so")
    fake = SimpleNamespace(returncode=0, stdout="fallback-branch\n")
    with patch("clichat.agent_tools.subprocess.run", return_value=fake) as mock_run:
        assert get_git_branch(tmp_path) == "fallback-branch"
    env = mock_run.call_args.kwargs["env"]
    assert "GIT_DIR" not in env
    assert "LD_PRELOAD" not in env
    assert env["GIT_TERMINAL_PROMPT"] == "0"


@pytest.mark.skipif(shutil.which("git") is None, reason="git not available")
def test_git_branch_real_worktree_polluted_env(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main", str(repo)], check=True, capture_output=True)
    (repo / "f.txt").write_text("x", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.email=a@b.c", "-c", "user.name=n",
                    "commit", "-qm", "x"], check=True, capture_output=True)
    wt = tmp_path / "wt"
    subprocess.run(["git", "-C", str(repo), "worktree", "add", "-q", str(wt), "-b", "feat"],
                   check=True, capture_output=True)
    assert (wt / ".git").is_file()
    assert get_git_branch(wt) == "feat"


# --------------------------------------------------------------------------- #
# Production asserts replaced by explicit guards (must hold under `python -O`)
# --------------------------------------------------------------------------- #

def _bare_session():
    sess = object.__new__(ChatSession)
    sess.llm = None
    return sess


def test_create_chat_stream_without_model_raises_runtime_error():
    sess = _bare_session()
    with pytest.raises(RuntimeError, match="no model is loaded"):
        sess._create_chat_stream([{"role": "user", "content": "hi"}], max_tokens=8)


def test_tool_loop_without_model_raises_runtime_error():
    sess = _bare_session()
    with pytest.raises(RuntimeError, match="no model is loaded"):
        sess._run_tool_loop(
            [{"role": "user", "content": "hi"}],
            max_tokens=8,
            approval_fn=lambda *_a: True,
        )
