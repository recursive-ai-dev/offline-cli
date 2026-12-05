"""Session persistence for RAG, tools, and pending attachment state."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from clichat.chat import ChatSession


def _attachment(label: str, content: str) -> dict:
    return {
        "label": label,
        "content": content,
        "lines": content.count("\n") + 1,
        "chars": len(content),
    }


@patch("clichat.chat.Llama")
def test_session_round_trip_preserves_rag_tools_and_attachments(
    mock_llama_cls: MagicMock, tmp_path: Path
) -> None:
    mock_llama_cls.return_value = MagicMock()
    session = ChatSession("dummy.gguf", ctx_size=2048)
    session.messages = [{"role": "user", "content": "hello"}]
    session.rag_index = "/tmp/index.sqlite"
    session.rag_enabled = True
    session.rag_top_k = 7
    session.rag_embed_model = "embed.gguf"
    session.tools_enabled = True
    session.tools_root = tmp_path
    session.pending_attachments = [_attachment("notes.txt", "attached context")]
    session._sync_active_branch()

    path = tmp_path / "session.json"
    session.save_session(path)

    restored = ChatSession("dummy.gguf", ctx_size=2048)
    # Tools may never be enabled by an untrusted session file; an already-enabled
    # session keeps its tools when reloading matching state.
    restored.tools_enabled = True
    restored.load_session(path)

    assert restored.rag_index == "/tmp/index.sqlite"
    assert restored.rag_enabled is True
    assert restored.rag_top_k == 7
    assert restored.rag_embed_model == "embed.gguf"
    assert restored.tools_enabled is True
    assert restored.tools_root == tmp_path
    assert restored.pending_attachments == [_attachment("notes.txt", "attached context")]


@patch("clichat.chat.Llama")
def test_branch_attachment_state_survives_save_and_switch(
    mock_llama_cls: MagicMock, tmp_path: Path
) -> None:
    mock_llama_cls.return_value = MagicMock()
    session = ChatSession("dummy.gguf", ctx_size=2048)
    session.pending_attachments = [_attachment("main.txt", "main")]
    session.fork_branch("alt")
    session.pending_attachments = [_attachment("alt.txt", "alt")]
    session._sync_active_branch()

    path = tmp_path / "session.json"
    session.save_session(path)

    restored = ChatSession("dummy.gguf", ctx_size=2048)
    restored.load_session(path)
    assert restored.current_branch == "alt"
    assert restored.pending_attachments == [_attachment("alt.txt", "alt")]

    restored.switch_branch("main")
    assert restored.pending_attachments == [_attachment("main.txt", "main")]


@patch("clichat.chat.Llama")
def test_branch_rename_and_delete_reparent_children(
    mock_llama_cls: MagicMock,
) -> None:
    mock_llama_cls.return_value = MagicMock()
    session = ChatSession("dummy.gguf", ctx_size=2048)
    session.fork_branch("alt")
    session.fork_branch("child")
    session.switch_branch("main")

    assert session.rename_branch("alt", "dev") == "dev"
    assert "alt" not in session.branches
    assert session.branches["child"]["parent"] == "dev"

    with pytest.raises(ValueError):
        session.delete_branch("main")
    with pytest.raises(ValueError):
        session.rename_branch("dev", "main")

    session.switch_branch("dev")
    with pytest.raises(ValueError):
        session.delete_branch("dev")
    session.switch_branch("main")
    assert session.delete_branch("child") == "child"
    assert "child" not in session.branches


@patch("clichat.chat.Llama")
def test_markdown_export_can_include_other_branches(
    mock_llama_cls: MagicMock,
) -> None:
    mock_llama_cls.return_value = MagicMock()
    session = ChatSession("dummy.gguf", ctx_size=2048)
    session.messages = [
        {"role": "user", "content": "main question"},
        {"role": "assistant", "content": "main answer"},
    ]
    session.fork_branch("alt")
    session.messages = [
        {"role": "user", "content": "alt question"},
        {"role": "assistant", "content": "alt answer"},
    ]

    active_only = session.to_markdown()
    assert "alt question" in active_only
    assert "main question" not in active_only

    exported = session.to_markdown(include_branches=True)
    assert "main question" in exported
    assert "# Branch: main" in exported
    assert "alt question" in exported


@patch("clichat.chat.Llama")
def test_load_rejects_malformed_attachment_entries_without_failing(
    mock_llama_cls: MagicMock, tmp_path: Path
) -> None:
    mock_llama_cls.return_value = MagicMock()
    session = ChatSession("dummy.gguf", ctx_size=2048)
    session.messages = [{"role": "user", "content": "hello"}]
    path = tmp_path / "session.json"
    session.save_session(path)

    import json

    data = json.loads(path.read_text(encoding="utf-8"))
    data["pending_attachments"] = [
        {"label": "ok.txt", "content": "ok"},
        {"label": 3, "content": "bad"},
        "not-a-dict",
    ]
    path.write_text(json.dumps(data), encoding="utf-8")

    restored = ChatSession("dummy.gguf", ctx_size=2048)
    restored.load_session(path)
    assert [item["label"] for item in restored.pending_attachments] == ["ok.txt"]


@patch("clichat.chat.Llama")
def test_pinned_state_round_trips_and_sorts_first(
    mock_llama_cls: MagicMock, tmp_path: Path, monkeypatch
) -> None:
    mock_llama_cls.return_value = MagicMock()
    session = ChatSession("dummy.gguf", ctx_size=2048)
    session.pinned = True
    session.messages = [{"role": "user", "content": "pin me"}]
    path = tmp_path / "pinned.json"
    session.save_session(path)

    restored = ChatSession("dummy.gguf", ctx_size=2048)
    restored.load_session(path)
    assert restored.pinned is True

    from clichat.session_store import inspect_session_file

    info = inspect_session_file(path)
    assert info is not None and info["pinned"] is True

    # A pinned session sorts ahead of a newer unpinned one in /load.
    import json

    newer = tmp_path / "newer.json"
    newer.write_text(
        json.dumps({
            "messages": [{"role": "user", "content": "newer"}],
            "updated_at": "2999-01-01T00:00:00+00:00",
            "tags": [],
            "pinned": False,
        }),
        encoding="utf-8",
    )
    from clichat import main as main_mod

    monkeypatch.setattr(main_mod, "SESSION_DIR", tmp_path)
    records = main_mod._list_saved_session_records()
    assert [r["stem"] for r in records][0] == "pinned"
