"""Runtime setters, near-limit notices, attachment safety, and tab completion."""

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from clichat import main
from clichat.chat import ChatSession
from clichat.prompts import (
    MAX_ATTACHMENT_BYTES,
    inject_attachments_into_message,
    read_attachment,
    read_bounded_text_file,
)
from clichat.terminal import complete_candidates


def _llm() -> MagicMock:
    llm = MagicMock()
    llm.tokenize.side_effect = lambda b, add_bos=True, special=False: list(range(len(b)))
    return llm


@patch("clichat.chat.Llama")
def test_runtime_batch_mlock_and_numa_setters(mock_llama_cls: MagicMock) -> None:
    mock_llama_cls.side_effect = lambda **kwargs: _llm()
    session = ChatSession("dummy.gguf", ctx_size=2048, batch_size=128, ubatch_size=64)

    assert session.set_batch_size(256) == 256
    assert session.batch_size == 256
    assert session.set_ubatch_size(128) == 128
    assert session.ubatch_size == 128
    assert session.set_mlock(True) is True
    assert session.mlock is True
    assert session.set_numa("distribute") == "distribute"
    assert session.numa == "distribute"
    assert session.set_ctx_warn_pct(70) == 70
    assert session.get_params()["ctx_warn_pct"] == 70

    for bad in (0, -1):
        with pytest.raises(ValueError):
            session.set_batch_size(bad)

    for bad_pct in (0, 101, True):
        with pytest.raises(ValueError):
            session.set_ctx_warn_pct(bad_pct)  # type: ignore[arg-type]


@patch("clichat.chat.Llama")
def test_slash_set_ctx_warn_pct_and_speed(mock_llama_cls: MagicMock) -> None:
    mock_llama_cls.return_value = _llm()
    session = ChatSession("dummy.gguf", ctx_size=2048)

    main._handle_command(session, "/set ctx_warn_pct 75")
    assert session.ctx_warn_pct == 75
    main._handle_command(session, "/set speed on")
    assert session.show_speed is True
    main._handle_command(session, "/set speed off")
    assert session.show_speed is False


@patch("clichat.chat.Llama")
def test_near_limit_context_notice_is_emitted(mock_llama_cls: MagicMock) -> None:
    mock_llama_cls.return_value = _llm()
    session = ChatSession("dummy.gguf", ctx_size=2048, max_tokens=64)
    session.messages = [{"role": "user", "content": "x" * 500}]
    session.ctx_warn_pct = 1

    session._prepare_context_for_chat()

    assert session.last_context_notice is not None
    assert "near limit" in session.last_context_notice.lower()


def test_attachment_tilde_nonexistent_colon_and_safety_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    home_note = fake_home / "note.txt"
    home_note.write_text("from home\n", encoding="utf-8")

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))

    # ~/... must resolve to home even when base_dir is set
    att = read_attachment("~/note.txt", base_dir=workspace)
    assert att["content"] == "from home"

    # Non-path @host:8080 tokens must be left untouched (no FileNotFoundError crash)
    text, injected = inject_attachments_into_message(
        "Check @host:8080 and @missing:1-5 please", base_dir=workspace
    )
    assert text == "Check @host:8080 and @missing:1-5 please"
    assert injected == []

    # Binary file (contains NUL byte) is rejected
    bin_file = workspace / "blob.bin"
    bin_file.write_bytes(b"hello\x00world")
    with pytest.raises(ValueError, match="binary"):
        read_attachment("blob.bin", base_dir=workspace)

    # Oversized file is rejected without reading past cap
    small_file = workspace / "big.txt"
    small_file.write_text("abcdef", encoding="utf-8")
    with pytest.raises(ValueError, match="size limit"):
        read_bounded_text_file(small_file, max_bytes=4)
    assert MAX_ATTACHMENT_BYTES == 4 * 1024 * 1024

    # Directory and FIFO (non-regular files) are rejected cleanly without hanging
    subdir = workspace / "adir"
    subdir.mkdir()
    with pytest.raises(PermissionError, match="regular file"):
        read_attachment("adir", base_dir=workspace)

    if hasattr(os, "mkfifo"):
        fifo = workspace / "pipe.fifo"
        os.mkfifo(fifo)
        with pytest.raises(PermissionError, match="regular file"):
            read_attachment("pipe.fifo", base_dir=workspace)


def test_ask_file_rejects_binary_and_non_regular_files(tmp_path: Path) -> None:
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    (model_dir / "m.gguf").write_bytes(b"GGUF" + b"\x00" * 32)

    bin_file = tmp_path / "data.bin"
    bin_file.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00")
    subdir = tmp_path / "folder"
    subdir.mkdir()

    runner = CliRunner()
    env = {"CLICHAT_CONFIG": str(tmp_path / "none.toml")}
    with patch("clichat.chat.Llama", return_value=_llm()):
        res_bin = runner.invoke(
            main.app,
            ["ask", "--model-dir", str(model_dir), "-f", str(bin_file), "Inspect"],
            env=env,
        )
        assert res_bin.exit_code == 1
        assert "binary" in (res_bin.stderr + res_bin.stdout).lower()

        res_dir = runner.invoke(
            main.app,
            ["ask", "--model-dir", str(model_dir), "-f", str(subdir), "Inspect"],
            env=env,
        )
        assert res_dir.exit_code == 1
        assert "regular file" in (res_dir.stderr + res_dir.stdout).lower()


def test_tab_completion_covers_new_commands_and_set_params() -> None:
    assert "/pin" in complete_candidates("/pi", "/pi")
    assert "/branch-rename" in complete_candidates("/branch-", "/branch-")
    assert "/branch-delete" in complete_candidates("/branch-", "/branch-")

    set_keys = complete_candidates("/set ", "")
    for key in ("batch_size", "ubatch_size", "mlock", "numa", "ctx_warn_pct", "speed"):
        assert key in set_keys

    assert complete_candidates("/set mlock o", "o") == ["on", "off"]
    assert complete_candidates("/set speed o", "o") == ["on", "off"]
    assert "distribute" in complete_candidates("/set numa d", "d")
    assert complete_candidates("/branch-rename a", "a", branches=["main", "alt"]) == ["alt"]
    assert complete_candidates("/branch-delete a", "a", branches=["main", "alt"]) == ["alt"]
    assert complete_candidates("/recover d", "d") == ["discard"]
    assert "template" in complete_candidates("/info t", "t")

