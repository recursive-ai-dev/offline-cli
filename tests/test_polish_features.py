"""Runtime setters and near-limit context notices."""

from unittest.mock import MagicMock, patch

from clichat.chat import ChatSession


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

    for bad in (0, -1):
        try:
            session.set_batch_size(bad)
        except ValueError:
            pass
        else:  # pragma: no cover - defensive
            raise AssertionError("batch size must reject non-positive values")


@patch("clichat.chat.Llama")
def test_near_limit_context_notice_is_emitted(mock_llama_cls: MagicMock) -> None:
    mock_llama_cls.return_value = _llm()
    session = ChatSession("dummy.gguf", ctx_size=2048, max_tokens=64)
    session.messages = [{"role": "user", "content": "x" * 500}]
    session.ctx_warn_pct = 1

    session._prepare_context_for_chat()

    assert session.last_context_notice is not None
    assert "near limit" in session.last_context_notice.lower()
