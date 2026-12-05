"""H4b: dedicated unit tests for every parser edge case."""

from clichat.parsers import (
    StreamingReasoningParser,
    _coerce_param_value,
    _parse_gemma4_args,
    _strip_leading_open_think,
    parse_all_tool_calls,
)


def test_coerce_param_value_string_schema_params_are_preserved():
    # String-schema parameters must never be coerced, even when the raw
    # value looks like a bool/int/JSON.
    assert _coerce_param_value("true", is_string_param=True) == "true"
    assert _coerce_param_value("123", is_string_param=True) == "123"
    assert _coerce_param_value('{"a": 1}', is_string_param=True) == '{"a": 1}'
    # Non-string params still coerce.
    assert _coerce_param_value("true") is True
    assert _coerce_param_value("false") is False
    assert _coerce_param_value("123") == 123
    assert _coerce_param_value("1.5") == 1.5


def test_qwen_xml_string_params_that_look_like_bool_int_are_preserved():
    qwen_raw = 'Let me check.\n<tool_call>\n<function=edit_file>\n<parameter=path>\nsrc/app.py\n</parameter>\n<parameter=old_string>\na = 1\n</parameter>\n<parameter=new_string>\na = 2\n</parameter>\n</function>\n</tool_call>'
    qwen_bad = qwen_raw.replace("a = 1", "true").replace("a = 2", "123")
    cleaned, calls = parse_all_tool_calls(qwen_bad)
    assert cleaned == "Let me check."
    assert len(calls) == 1
    assert calls[0]["name"] == "edit_file"
    assert calls[0]["arguments"] == {
        "path": "src/app.py",
        "old_string": "true",
        "new_string": "123",
    }


def test_strip_leading_open_think_handles_unclosed_tag():
    text = "visible\n<|channel>thought\nreason without close"
    thinking, visible = _strip_leading_open_think(text)
    assert "reason without close" in thinking
    assert visible == "visible"


def test_streaming_parser_buffers_partial_channel_tag():
    parser = StreamingReasoningParser(initial_in_thinking=False)
    events = []
    events.extend(parser.feed("Hello "))
    events.extend(parser.feed("<|channel>th"))
    # Partial tag must not leak as content.
    assert not any(kind == "content" and "channel" in txt for kind, txt in events)
    events.extend(parser.feed("ought>\n"))
    events.extend(parser.feed("reasoning"))
    events.extend(parser.feed("<channel|>\n"))
    events.extend(parser.feed("after"))
    kinds = [kind for kind, _ in events]
    assert "thinking" in kinds
    assert "content" in kinds


def test_streaming_parser_buffers_partial_redundant_tag_at_start():
    parser = StreamingReasoningParser(initial_in_thinking=True)
    events = []
    events.extend(parser.feed("<|chan"))
    # A partial redundant opening tag must not leak as thinking text.
    assert events == []
    events.extend(parser.feed("nel>thought\nreasoning"))
    events.extend(parser.feed("<channel|>visible"))
    events.extend(parser.flush())
    thinking = "".join(txt for kind, txt in events if kind == "thinking")
    content = "".join(txt for kind, txt in events if kind == "content")
    assert thinking == "reasoning"
    assert content == "visible"


def test_parse_all_tool_calls_fenced_tool_call_block():
    BT = '```'
    fenced = BT + "tool_call\n" + '{"name": "calc", "arguments": {"expression": "1+1"}}' + "\n" + BT
    cleaned, calls = parse_all_tool_calls(fenced)
    assert cleaned == ""
    assert len(calls) == 1
    assert calls[0]["name"] == "calc"
    assert calls[0]["arguments"] == {"expression": "1+1"}
