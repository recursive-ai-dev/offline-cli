"""Multi-format reasoning (<think>, Gemma4 channels) and tool-call parsers."""

import copy
import json
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Collection, Dict, List, Optional, Tuple

# Tag pairs for reasoning blocks across model families:
# - <think>...</think> (Qwen3, Qwen3.5, LFM3, SmolLM3, DeepSeek-R1)
# - <|channel>thought\n...<channel|> (Gemma 4)
_THINK_OPEN_TAGS = ("<think>", "<|channel>thought\n", "<|channel>thought")
_THINK_CLOSE_TAGS = ("</think>", "<channel|>")

_THINK_BLOCK_RE = re.compile(
    r"(?:<think>(.*?)</think>|<\|channel>thought\s*(.*?)<channel\|>)",
    re.DOTALL,
)

# Tool call patterns across model families:
# 1. Qwen3.5 / LFM3 XML-ish tool call:
# <tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>
_QWEN_XML_CALL_RE = re.compile(
    r"<tool_call>\s*<function=([A-Za-z0-9_.\-]+)>(.*?)</function>\s*</tool_call>",
    re.DOTALL,
)
_QWEN_XML_PARAM_RE = re.compile(
    r"<parameter=([A-Za-z0-9_.\-]+)>(?:\r?\n)?(.*?)(?:\r?\n)?</parameter>",
    re.DOTALL,
)

# 2. Gemma 4 tool call:
# <|tool_call>call:NAME{key:<|"|>val<|"|>,num:123}<tool_call|>
_GEMMA4_CALL_RE = re.compile(
    r"<\|tool_call>\s*call:([A-Za-z0-9_.\-]+)\s*\{(.*?)\}\s*<tool_call\|>",
    re.DOTALL,
)


def _strip_leading_open_think(text: str, *, initial_in_thinking: bool = False) -> Tuple[str, str]:
    """
    Separate reasoning from visible content in a complete response string.

    If ``initial_in_thinking`` is True (because the chat template pre-opened
    ``<think>`` in the generation prompt), text before the first closing tag is
    treated as reasoning even without an opening tag.
    """
    thinking_parts: List[str] = []
    remaining = text

    if initial_in_thinking:
        # Check if model also emitted an explicit <think> right at the start anyway
        stripped_lead = remaining.lstrip()
        for open_tag in _THINK_OPEN_TAGS:
            if stripped_lead.startswith(open_tag):
                remaining = stripped_lead[len(open_tag) :]
                break
        close_idx = -1
        close_len = 0
        for close_tag in _THINK_CLOSE_TAGS:
            idx = remaining.find(close_tag)
            if idx != -1 and (close_idx == -1 or idx < close_idx):
                close_idx = idx
                close_len = len(close_tag)
        if close_idx != -1:
            thinking_parts.append(remaining[:close_idx].strip())
            remaining = remaining[close_idx + close_len :]
        else:
            # Model exhausted max_tokens before closing </think>
            return remaining.strip(), ""

    def _collect(match: re.Match[str]) -> str:
        inner = match.group(1) if match.group(1) is not None else (match.group(2) or "")
        if inner.strip():
            thinking_parts.append(inner.strip())
        return ""

    cleaned = _THINK_BLOCK_RE.sub(_collect, remaining)
    # Handle any unclosed trailing <think> (e.g., hit max_tokens mid-thought)
    # Pick the earliest unclosed open tag index (preferring longest tag on tie).
    best_idx = -1
    best_tag_len = 0
    for open_tag in _THINK_OPEN_TAGS:
        idx = cleaned.find(open_tag)
        if idx != -1:
            if best_idx == -1 or idx < best_idx or (idx == best_idx and len(open_tag) > best_tag_len):
                best_idx = idx
                best_tag_len = len(open_tag)
    if best_idx != -1:
        tail = cleaned[best_idx + best_tag_len :].strip()
        if tail:
            thinking_parts.append(tail)
        cleaned = cleaned[:best_idx]

    return "\n\n".join(p for p in thinking_parts if p), cleaned.strip()


def split_reasoning_and_content(
    text: str, *, initial_in_thinking: bool = False
) -> Tuple[str, str]:
    """Return ``(thinking_text, visible_content)`` from a raw model response."""
    if not text:
        return "", ""
    return _strip_leading_open_think(text, initial_in_thinking=initial_in_thinking)


def template_opens_thinking(template: Optional[str]) -> bool:
    """
    Return True if a GGUF Jinja2 chat template likely appends an open ``<think>``
    tag at the end of the generation prompt by default.
    """
    if not template:
        return False
    # Look at the add_generation_prompt tail of the template
    tail = template[-700:]
    if "<think>" in tail and "</think>" not in tail.split("<think>")[-1]:
        return True
    # LFM3 / Qwen3.5 / SmolLM3 check: enable_thinking defaults true and emits <think>
    if "enable_thinking" in template and (
        'default(true)' in template or 'enable_thinking = true' in template
    ):
        if '{{- "<think>" -}}' in tail or "{{- '<think>\\n' }}" in tail or "{{- '<think>' }}" in tail:
            return True
    return False


class StreamingReasoningParser:
    """
    Incremental parser that separates streaming tokens into ``("thinking", text)``
    and ``("content", text)`` events without leaking partial tag prefixes.
    """

    def __init__(self, *, initial_in_thinking: bool = False) -> None:
        self.in_thinking = initial_in_thinking
        self._buf = ""
        self._at_start = initial_in_thinking

    def feed(self, chunk: str) -> List[Tuple[str, str]]:
        """Feed a streamed text chunk and return ``[(kind, text), ...]``."""
        if not chunk:
            return []
        self._buf += chunk
        if self._at_start:
            # Some models emit a redundant <think> even when prompt opened it.
            # Buffer a partial opening tag (including a tag that could still
            # extend to a longer variant like <|channel>thought + \n) so it
            # cannot leak as thinking text or leave a stray leading newline.
            lead = self._buf.lstrip()
            if not lead:
                return []
            if any(tag.startswith(lead) and len(tag) > len(lead) for tag in _THINK_OPEN_TAGS):
                return []
            for tag in _THINK_OPEN_TAGS:
                if lead.startswith(tag):
                    self._buf = lead[len(tag) :]
                    break
            self._at_start = False

        events: List[Tuple[str, str]] = []
        while self._buf:
            if self.in_thinking:
                hit = self._find_first(self._buf, _THINK_CLOSE_TAGS)
                if hit is not None:
                    idx, tag = hit
                    if idx > 0:
                        events.append(("thinking", self._buf[:idx]))
                    self._buf = self._buf[idx + len(tag) :]
                    self.in_thinking = False
                    self._at_start = False
                    continue
                safe_len = self._safe_flush_len(self._buf, _THINK_CLOSE_TAGS)
                if safe_len > 0:
                    events.append(("thinking", self._buf[:safe_len]))
                    self._buf = self._buf[safe_len:]
                break
            else:
                hit = self._find_first(self._buf, _THINK_OPEN_TAGS)
                if hit is not None:
                    idx, tag = hit
                    if idx > 0:
                        events.append(("content", self._buf[:idx]))
                        self._buf = self._buf[idx:]
                        idx = 0
                    # If the matched tag sits at the exact end of _buf and is a
                    # strict prefix of a longer open tag (e.g. <|channel>thought
                    # before \n), wait for the next chunk before consuming it.
                    if idx + len(tag) == len(self._buf) and any(
                        other.startswith(tag) and len(other) > len(tag)
                        for other in _THINK_OPEN_TAGS
                    ):
                        break
                    self._buf = self._buf[len(tag) :]
                    self.in_thinking = True
                    continue
                safe_len = self._safe_flush_len(self._buf, _THINK_OPEN_TAGS)
                if safe_len > 0:
                    events.append(("content", self._buf[:safe_len]))
                    self._buf = self._buf[safe_len:]
                break
        return events

    def flush(self) -> List[Tuple[str, str]]:
        """Flush any remaining buffered text at end-of-stream."""
        if not self._buf:
            return []
        if not self.in_thinking and self._buf in _THINK_OPEN_TAGS:
            self._buf = ""
            self.in_thinking = True
            return []
        kind = "thinking" if self.in_thinking else "content"
        text = self._buf
        self._buf = ""
        return [(kind, text)]

    @staticmethod
    def _find_first(text: str, tags: Tuple[str, ...]) -> Optional[Tuple[int, str]]:
        best: Optional[Tuple[int, str]] = None
        for tag in tags:
            idx = text.find(tag)
            if idx != -1 and (
                best is None
                or idx < best[0]
                or (idx == best[0] and len(tag) > len(best[1]))
            ):
                best = (idx, tag)
        return best

    @staticmethod
    def _safe_flush_len(text: str, tags: Tuple[str, ...]) -> int:
        max_hold = 0
        for tag in tags:
            limit = min(len(text), len(tag) - 1)
            for k in range(limit, 0, -1):
                if text.endswith(tag[:k]):
                    if k > max_hold:
                        max_hold = k
                    break
        return max(0, len(text) - max_hold)


# --------------------------------------------------------- shared tool loop utilities


def parse_tool_arguments(raw: Any) -> Tuple[Dict[str, Any], Optional[str]]:
    """Return ``(arguments, error)`` for a native tool-call arguments payload.

    Errors are returned (not swallowed) so loops can feed them back to the
    model for self-correction instead of executing with empty arguments.
    """
    if isinstance(raw, dict):
        return raw, None
    if not isinstance(raw, str):
        return {}, (
            f"arguments must be a JSON object string or object, "
            f"got {type(raw).__name__}"
        )
    text = raw
    try:
        parsed = json.loads(text or "{}")
    except Exception as exc:
        return {}, f"arguments were not valid JSON ({exc}). Received: {text[:300]}"
    if not isinstance(parsed, dict):
        return {}, f"arguments must be a JSON object, got {type(parsed).__name__}"
    return parsed, None


def _type_name(value: Any) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def validate_tool_arguments(
    name: str, args: Dict[str, Any], schemas: Any
) -> Optional[str]:
    """Validate ``args`` against the tool's JSON schema; return an error or None.

    Catches missing required arguments and primitive type mismatches before
    any approval prompt is shown, so the loop can feed the problem back to
    the model as an ``args_error``. Deliberately permissive otherwise
    (unknown properties and nested shapes are left to the executor).
    """
    fn = None
    for item in schemas or []:
        candidate = (item.get("function") or {}) if isinstance(item, dict) else {}
        if candidate.get("name") == name:
            fn = candidate
            break
    if fn is None:
        return None  # unknown-tool handling lives in the loops
    params = fn.get("parameters") or {}
    properties = params.get("properties") or {}
    required = params.get("required") or []
    missing = [key for key in required if key not in args or args.get(key) is None]
    if missing:
        return f"missing required argument(s): {', '.join(missing)}"
    for key, value in args.items():
        spec = properties.get(key)
        if not isinstance(spec, dict):
            continue
        expected = spec.get("type")
        if expected is None or value is None:
            continue
        actual = _type_name(value)
        if expected == "number" and actual in ("integer", "number"):
            continue
        if actual != expected:
            return f"argument '{key}' must be of type {expected}, got {actual}"
    return None


TOOL_OUTPUT_CHAR_LIMIT = 12000


def cap_tool_output(text: str, limit: int = TOOL_OUTPUT_CHAR_LIMIT) -> str:
    """Bound a tool result before it enters the context window (head+tail kept)."""
    if limit <= 0 or len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head
    omitted = len(text) - limit
    return (
        text[:head]
        + f"\n...[tool output truncated: {omitted} chars omitted]...\n"
        + text[-tail:]
    )


def _merge_tool_name(current: str, incoming: str) -> str:
    """Merge a streamed tool-name fragment, tolerating backends that resend
    the full (or growing) name on every chunk instead of fragments."""
    if not current:
        return incoming
    if not incoming or incoming == current:
        return current
    if incoming.startswith(current):
        return incoming
    if current.startswith(incoming) or current.endswith(incoming):
        return current
    return current + incoming


@dataclass
class CollectedToolResponse:
    """One model round: reasoning, visible content, and native tool calls."""

    thinking: str = ""
    visible: str = ""
    calls: List[Dict[str, Any]] = field(default_factory=list)
    cancelled: bool = False
    first_token_at: Optional[float] = None


def collect_streamed_tool_response(
    stream: Any,
    *,
    initial_in_thinking: bool = False,
    on_thinking_delta: Optional[Callable[[str], None]] = None,
    on_content_delta: Optional[Callable[[str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    allowed_tool_names: Optional[Collection[str]] = None,
) -> CollectedToolResponse:
    """Consume a ``create_chat_completion`` stream/dict (the one shared collector).

    Splits reasoning from visible content via :class:`StreamingReasoningParser`,
    assembles streamed native ``tool_calls`` deltas (multiple resend styles),
    and parses arguments with :func:`parse_tool_arguments` so malformed JSON
    surfaces as ``args_error`` on the call instead of silently becoming ``{}``.
    """
    result = CollectedToolResponse()
    thinking_parts: List[str] = []
    visible_parts: List[str] = []
    slots: Dict[int, Dict[str, Any]] = {}
    id_to_idx: Dict[str, int] = {}
    parser = StreamingReasoningParser(initial_in_thinking=initial_in_thinking)

    def emit(pieces: List[Tuple[str, str]]) -> None:
        for kind, piece in pieces:
            if result.first_token_at is None:
                result.first_token_at = time.perf_counter()
            if kind == "thinking":
                thinking_parts.append(piece)
                if on_thinking_delta is not None:
                    on_thinking_delta(piece)
            else:
                visible_parts.append(piece)
                if on_content_delta is not None:
                    on_content_delta(piece)

    def note_token() -> None:
        if result.first_token_at is None:
            result.first_token_at = time.perf_counter()

    try:
        if isinstance(stream, dict):
            choices = stream.get("choices") or []
            if choices:
                msg = choices[0].get("message") or {}
                text_val = str(msg.get("content") or choices[0].get("text") or "")
                if text_val:
                    emit(parser.feed(text_val) + parser.flush())
                for i, tc in enumerate(msg.get("tool_calls") or []):
                    fn = tc.get("function") or {}
                    name = str(fn.get("name") or "").strip()
                    if not name:
                        continue
                    args, err = parse_tool_arguments(fn.get("arguments") or "{}")
                    result.calls.append({
                        "id": str(tc.get("id") or f"call_{i + 1}"),
                        "name": name, "arguments": args, "args_error": err,
                    })
                if result.calls:
                    note_token()
        else:
            for chunk in stream:
                if cancel_event is not None and cancel_event.is_set():
                    result.cancelled = True
                    break
                if not isinstance(chunk, dict):
                    continue
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                piece_raw = delta.get("content") or ""
                if piece_raw:
                    emit(parser.feed(str(piece_raw)))
                for tc in delta.get("tool_calls") or []:
                    note_token()
                    idx = tc.get("index")
                    if idx is None:
                        tid = str(tc.get("id") or "")
                        idx = id_to_idx.get(tid) if tid in id_to_idx else (max(slots) + 1 if slots else 0)
                    idx = int(idx)
                    if tc.get("id"):
                        id_to_idx[str(tc["id"])] = idx
                    slot = slots.setdefault(idx, {
                        "id": str(tc.get("id") or f"call_{idx + 1}"),
                        "name": "", "name_parts": [], "raw_args": "",
                    })
                    if tc.get("id"):
                        slot["id"] = str(tc["id"])
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        incoming = str(fn["name"])
                        slot["name_parts"].append(incoming)
                        slot["name"] = _merge_tool_name(slot["name"], incoming)
                    if fn.get("arguments"):
                        slot["raw_args"] += str(fn["arguments"])
            emit(parser.flush())
        if slots:
            for idx in sorted(slots):
                slot = slots[idx]
                name = slot["name"].strip()
                # Some backends resend the full name per chunk in pieces the
                # merge above cannot reconcile; recover the first full name.
                if allowed_tool_names is not None and name not in allowed_tool_names:
                    for part in slot["name_parts"]:
                        if part.strip() in allowed_tool_names:
                            name = part.strip()
                            break
                args, err = parse_tool_arguments(slot["raw_args"] or "{}")
                result.calls.append({
                    "id": slot["id"], "name": name, "arguments": args, "args_error": err,
                })
    finally:
        if hasattr(stream, "close"):
            try:
                stream.close()
            except Exception:
                pass

    result.thinking = "".join(thinking_parts).strip()
    result.visible = "".join(visible_parts)
    return result


# String-schema parameter names that should never be coerced
_STRING_SCHEMA_PARAMS = {
    "path", "content", "old_string", "new_string", "command", "query",
    "expression", "pattern",
}

def _coerce_param_value(raw: str, *, is_string_param: bool = False) -> Any:
    """Coerce XML/text parameter values to bool/int/float/JSON when appropriate.

    If ``is_string_param`` is True (for known string-schema parameters like
    path, content, old_string, new_string, command, query, expression, pattern),
    the raw string is returned without coercion.
    """
    if is_string_param:
        return raw
    trimmed = raw.strip()
    if trimmed == "true":
        return True
    if trimmed == "false":
        return False
    if trimmed == "null":
        return None
    if trimmed.startswith(("{", "[")):
        try:
            return json.loads(trimmed)
        except Exception:
            return raw
    if re.fullmatch(r"-?\d+", trimmed):
        try:
            return int(trimmed)
        except Exception:
            return raw
    if re.fullmatch(r"-?\d+\.\d+", trimmed):
        try:
            return float(trimmed)
        except Exception:
            return raw
    return raw

def _parse_gemma4_args(body: str) -> Dict[str, Any]:
    """Parse Gemma 4 ``key:<|"|>val<|"|>,num:123`` argument syntax with quote awareness."""
    args: Dict[str, Any] = {}
    i = 0
    n = len(body)

    def _skip_ws_and_commas(idx: int) -> int:
        while idx < n and body[idx] in " \t\r\n,":
            idx += 1
        return idx

    def _parse_string(idx: int) -> tuple[str, int]:
        """Parse a quoted string (double or single quotes) with escape handling."""
        quote = body[idx]
        idx += 1
        start = idx
        closed = False
        while idx < n:
            if body[idx] == "\\" and idx + 1 < n:
                idx += 2  # Skip escaped character
            elif body[idx] == quote:
                closed = True
                break
            else:
                idx += 1
        raw_str = body[start:idx]
        next_idx = idx + 1 if closed else n
        if closed and quote == '"':
            try:
                decoded = json.loads(body[start - 1 : idx + 1])
                if isinstance(decoded, str):
                    return decoded, next_idx
            except Exception:
                pass
        return raw_str, next_idx

    def _skip_gemma_or_quoted(idx: int) -> int:
        """Advance past a <|"|>...<|"|> or quoted string inside a nested block."""
        if body.startswith('<|"|>', idx):
            end = body.find('<|"|>', idx + 5)
            return n if end == -1 else end + 5
        quote = body[idx]
        idx += 1
        while idx < n:
            if body[idx] == "\\" and idx + 1 < n:
                idx += 2
            elif body[idx] == quote:
                return idx + 1
            else:
                idx += 1
        return n

    def _parse_value(idx: int, param_key: str) -> tuple[Any, int]:
        """Parse a value (string, object, array, or primitive)."""
        idx = _skip_ws_and_commas(idx)
        if idx >= n:
            return None, idx

        # Handle <|"|>...<|"|> quoted strings
        if body.startswith('<|"|>', idx):
            idx += 5
            end = body.find('<|"|>', idx)
            if end == -1:
                val = body[idx:]
                return val, n
            val = body[idx:end]
            return val, end + 5

        # Handle JSON double-quoted or single-quoted strings
        if body[idx] in ('"', "'"):
            return _parse_string(idx)

        # Handle nested object
        if body[idx] == "{":
            depth = 0
            start = idx
            while idx < n:
                if body.startswith('<|"|>', idx) or body[idx] in "\"'":
                    idx = _skip_gemma_or_quoted(idx)
                elif body[idx] == "{":
                    depth += 1
                    idx += 1
                elif body[idx] == "}":
                    depth -= 1
                    idx += 1
                    if depth == 0:
                        break
                else:
                    idx += 1
            inner_end = idx - 1 if (idx > start and body[idx - 1] == "}") else idx
            val = _parse_gemma4_args(body[start + 1 : inner_end])
            return val, idx

        # Handle nested array
        if body[idx] == "[":
            depth = 0
            start = idx
            while idx < n:
                if body.startswith('<|"|>', idx) or body[idx] in "\"'":
                    idx = _skip_gemma_or_quoted(idx)
                elif body[idx] == "[":
                    depth += 1
                    idx += 1
                elif body[idx] == "]":
                    depth -= 1
                    idx += 1
                    if depth == 0:
                        break
                else:
                    idx += 1
            raw_arr = body[start:idx].replace('<|"|>', '"')
            try:
                val = json.loads(raw_arr)
            except Exception:
                val = raw_arr
            return val, idx

        # Handle primitive (number, bool, identifier)
        start = idx
        while idx < n and body[idx] not in ",}":
            idx += 1
        raw = body[start:idx].strip()
        is_str_param = param_key in _STRING_SCHEMA_PARAMS
        val = _coerce_param_value(raw, is_string_param=is_str_param)
        return val, idx

    i = _skip_ws_and_commas(i)
    while i < n:
        # Parse key
        colon = body.find(":", i)
        if colon == -1:
            break
        key = body[i:colon].strip().strip('"').strip("'")
        if key.startswith('<|"|>') and key.endswith('<|"|>'):
            key = key[5:-5]
        i = colon + 1

        # Parse value
        val, i = _parse_value(i, key)
        if key:
            args[key] = val
        i = _skip_ws_and_commas(i)

    return args


def _normalize_call(
    name: Any,
    args: Any,
    idx: int,
    allowed_names: Optional[Collection[str]] = None,
) -> Optional[Dict[str, Any]]:
    if not isinstance(name, str):
        return None
    cleaned_name = name.strip()
    if not cleaned_name:
        return None
    if allowed_names is not None and cleaned_name not in allowed_names:
        return None
    parsed_args, args_error = parse_tool_arguments(args)
    call: Dict[str, Any] = {
        "id": f"call_{idx}",
        "name": cleaned_name,
        "arguments": parsed_args,
    }
    if args_error is not None:
        # Surface malformed arguments like native calls do, so loops feed
        # the error back instead of executing with empty {} defaults.
        call["args_error"] = args_error
    return call


_FENCE_OPEN_RE = re.compile(r"```(?:tool_call|json)\s*")
_FENCE_CLOSE_RE = re.compile(r"\s*```")


def _call_from_parsed_json(
    parsed: Any, idx: int, allowed_names: Optional[Collection[str]]
) -> Optional[Dict[str, Any]]:
    if not isinstance(parsed, dict):
        return None
    fn_name = parsed.get("name") or parsed.get("tool")
    raw_args = parsed.get("arguments")
    if raw_args is None and isinstance(parsed.get("params"), dict):
        raw_args = parsed["params"]
    return _normalize_call(fn_name, raw_args, idx, allowed_names)


def _scan_anchor_json_calls(
    cleaned: str,
    calls: List[Dict[str, Any]],
    allowed_names: Optional[Collection[str]],
) -> str:
    """Extract JSON tool calls by anchor + ``raw_decode`` (balanced-brace safe).

    Anchors are located textually (``<tool_call>``, fenced blocks,
    ``<|python_tag|>``); the JSON object is decoded from the first ``{``
    after the anchor, so nested braces/quotes in arguments cannot truncate
    the match the way regex ``\\{.*?\\}`` groups did. Claimed spans are
    removed from the cleaned text; earlier anchor types take precedence.
    """
    decoder = json.JSONDecoder()
    claimed: List[Tuple[int, int]] = []

    def overlaps(start: int, end: int) -> bool:
        return any(start < c_end and end > c_start for c_start, c_end in claimed)

    def try_decode(brace: int) -> Tuple[Any, int]:
        parsed, end = decoder.raw_decode(cleaned[brace:])
        return parsed, brace + end

    def skip_ws(idx: int) -> int:
        length = len(cleaned)
        while idx < length and cleaned[idx].isspace():
            idx += 1
        return idx

    def scan_tag(tag: str, close_re: Optional[re.Pattern] = None) -> None:
        pos = 0
        while True:
            at = cleaned.find(tag, pos)
            if at < 0:
                break
            pos = at + len(tag)
            if overlaps(at, at + len(tag)):
                continue
            brace = skip_ws(at + len(tag))
            if brace >= len(cleaned) or cleaned[brace] != "{":
                continue
            try:
                parsed, end = try_decode(brace)
            except Exception:
                continue
            close = close_re.match(cleaned, end) if close_re else None
            span_end = close.end() if close else end
            if overlaps(at, span_end):
                continue
            norm = _call_from_parsed_json(parsed, len(calls) + 1, allowed_names)
            if norm is not None:
                calls.append(norm)
                claimed.append((at, span_end))
                pos = span_end

    # Precedence matches the previous regex order: <tool_call> JSON first,
    # then fenced blocks, then <|python_tag|>.
    scan_tag("<tool_call>", re.compile(r"\s*</tool_call>"))
    for m in _FENCE_OPEN_RE.finditer(cleaned):
        brace = m.end()
        if brace >= len(cleaned) or cleaned[brace] != "{":
            continue
        try:
            parsed, end = try_decode(brace)
        except Exception:
            continue
        close = _FENCE_CLOSE_RE.match(cleaned, end)
        span_end = close.end() if close else end
        if overlaps(m.start(), span_end):
            continue
        norm = _call_from_parsed_json(parsed, len(calls) + 1, allowed_names)
        if norm is not None:
            calls.append(norm)
            claimed.append((m.start(), span_end))
    scan_tag("<|python_tag|>")

    for start, end in sorted(claimed, reverse=True):
        cleaned = cleaned[:start] + cleaned[end:]
    return cleaned


def parse_all_tool_calls(
    text: str,
    *,
    allowed_names: Optional[Collection[str]] = None,
) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Extract tool calls in JSON, Qwen3.5/LFM3 XML, Gemma4, fenced, or python_tag format.

    Returns ``(cleaned_text, calls)``.
    """
    calls: List[Dict[str, Any]] = []
    cleaned = text

    # 1. Qwen3.5 / LFM3 XML <tool_call><function=...><parameter=...>...</tool_call>
    xml_matches = list(_QWEN_XML_CALL_RE.finditer(cleaned))
    if xml_matches:
        kept: List[re.Match[str]] = []
        for m in xml_matches:
            fn_name = m.group(1)
            body = m.group(2)
            args: Dict[str, Any] = {}
            for pm in _QWEN_XML_PARAM_RE.finditer(body):
                param_name = pm.group(1).strip()
                is_str_param = param_name in _STRING_SCHEMA_PARAMS
                args[param_name] = _coerce_param_value(pm.group(2), is_string_param=is_str_param)
            norm = _normalize_call(fn_name, args, len(calls) + 1, allowed_names)
            if norm is not None:
                calls.append(norm)
                kept.append(m)
        for m in reversed(kept):
            cleaned = cleaned[: m.start()] + cleaned[m.end() :]

    # 2. Gemma 4 <|tool_call>call:NAME{...}<tool_call|>
    g4_matches = list(_GEMMA4_CALL_RE.finditer(cleaned))
    if g4_matches:
        kept = []
        for m in g4_matches:
            fn_name = m.group(1)
            args = _parse_gemma4_args(m.group(2))
            norm = _normalize_call(fn_name, args, len(calls) + 1, allowed_names)
            if norm is not None:
                calls.append(norm)
                kept.append(m)
        for m in reversed(kept):
            cleaned = cleaned[: m.start()] + cleaned[m.end() :]

    # 3. JSON inside <tool_call>, fenced blocks, or <|python_tag|>:
    # anchor + raw_decode extraction (balanced-brace safe; see _scan_anchor_json_calls).
    cleaned = _scan_anchor_json_calls(cleaned, calls, allowed_names)

    # 4. Bare JSON object fallback
    if not calls:
        stripped = cleaned.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                parsed = json.loads(stripped)
            except Exception:
                parsed = None
            if isinstance(parsed, dict):
                fn_name = parsed.get("name") or parsed.get("tool")
                raw_args = parsed.get("arguments")
                if raw_args is None and isinstance(parsed.get("params"), dict):
                    raw_args = parsed["params"]
                norm = _normalize_call(fn_name, raw_args, 1, allowed_names)
                if norm is not None:
                    calls.append(norm)
                    cleaned = ""

    return cleaned.strip(), calls


class ToolLoopDetector:
    """
    Detects repetitive tool-call patterns to prevent infinite loops.

    Tracks:
    - Individual call signatures (name + args) with outcome hashes
    - Round-level signatures (tuple of call_sigs in a round)
    - Sliding window of recent (call_sig, outcome_hash) pairs

    Detects:
    - Consecutive repeats (period=1): A, A, A
    - Alternating ping-pong cycles (period=2): A, B, A, B
    - 3-step cycles (period=3): A, B, C, A, B, C
    - Repeated identical (call_sig, outcome_hash) pairs in window

    Two-stage response:
    - Stage 1 (warning): append notice to tool result (3rd identical call/outcome or 2nd full cycle)
    - Stage 2 (circuit-breaker): halt further tool rounds (5th identical call/outcome or 3rd unchanged cycle)
    """

    def __init__(
        self,
        *,
        window_size: int = 10,
        warning_call_threshold: int = 3,
        circuit_breaker_call_threshold: int = 5,
        warning_cycle_threshold: int = 2,
        circuit_breaker_cycle_threshold: int = 3,
    ) -> None:
        self.window_size = window_size
        self.warning_call_threshold = warning_call_threshold
        self.circuit_breaker_call_threshold = circuit_breaker_call_threshold
        self.warning_cycle_threshold = warning_cycle_threshold
        self.circuit_breaker_cycle_threshold = circuit_breaker_cycle_threshold

        # Sliding window of (call_sig, outcome_hash) pairs
        self._history: List[Tuple[str, str]] = []
        # Round-level signatures
        self._round_sigs: List[Tuple[str, ...]] = []

    def record_call(self, call_sig: str, outcome_hash: str) -> None:
        """Record a tool call and its outcome."""
        self._history.append((call_sig, outcome_hash))
        if len(self._history) > self.window_size:
            self._history.pop(0)

    def record_round(self, call_sigs: Tuple[str, ...]) -> None:
        """Record a round signature (tuple of call signatures)."""
        self._round_sigs.append(call_sigs)
        if len(self._round_sigs) > self.window_size:
            self._round_sigs.pop(0)

    def _has_repeating_cycle(self, period: int, repetitions: int) -> bool:
        """Return True when the last ``period * repetitions`` rounds form a repeating cycle."""
        needed = period * repetitions
        if len(self._round_sigs) < needed:
            return False
        tail = self._round_sigs[-needed:]
        unit = tail[-period:]
        # Require distinct rounds inside a multi-step cycle so single-step
        # repeats stay governed by the outcome-aware call-history threshold.
        if period > 1 and len(set(unit)) < 2:
            return False
        return all(
            tail[i : i + period] == unit for i in range(0, needed - period, period)
        )

    def check_warning(self) -> Optional[str]:
        """
        Check if a warning notice should be appended.
        Returns warning message or None.
        """
        # Check consecutive identical call+outcome
        if len(self._history) >= self.warning_call_threshold:
            recent = self._history[-self.warning_call_threshold:]
            if all(h == recent[0] for h in recent):
                call_sig, _outcome_hash = recent[0]
                return (
                    f"[Loop warning: identical tool call '{call_sig}' with same outcome "
                    f"repeated {self.warning_call_threshold} times. Try a different approach.]"
                )

        # Check alternating ping-pong cycle (period=2)
        if self._has_repeating_cycle(2, self.warning_cycle_threshold):
            return (
                "[Loop warning: detected alternating tool-call cycle of period 2 "
                "(2 rounds). Try a different approach.]"
            )

        # Check 3-step cycle (period=3)
        if self._has_repeating_cycle(3, self.warning_cycle_threshold):
            return (
                "[Loop warning: detected 3-step tool-call cycle "
                "(3 rounds). Try a different approach.]"
            )

        return None

    def check_circuit_breaker(self) -> bool:
        """
        Check if tool loop should be halted (circuit breaker).
        Returns True if loop should be broken.
        """
        # Check consecutive identical call+outcome
        if len(self._history) >= self.circuit_breaker_call_threshold:
            recent = self._history[-self.circuit_breaker_call_threshold:]
            if all(h == recent[0] for h in recent):
                return True

        # Check full cycle repetition across all circuit_breaker_cycle_threshold cycles
        return self._has_repeating_cycle(
            2, self.circuit_breaker_cycle_threshold
        ) or self._has_repeating_cycle(3, self.circuit_breaker_cycle_threshold)


_UNFINISHED_RE = re.compile(
    r"(?:\b(?:let me|i(?:'ll| will| am going to|'m going to)|now i(?:'ll| will)?|next,? i(?:'ll| will)?|"
    r"first,? i(?:'ll| will)?|going to)\b[^.!?]*[.:]?\s*$)",
    re.IGNORECASE,
)

CONTINUE_NUDGE = (
    "You did not make a tool call. If the task is not finished, continue by calling "
    "the next tool now without further commentary. Only if everything is finished, "
    "give your final answer ending with [TASK_COMPLETE] on its own line."
)


def looks_unfinished(text: str) -> bool:
    """Heuristic: the final message announces an action instead of completing the task."""
    tail = (text or "").strip()
    if not tail:
        return False
    last = tail.splitlines()[-1][-300:]
    return bool(_UNFINISHED_RE.search(last))


# ------------------------------------------------- persisted tool transcripts
#
# Intra-turn convo lists contain scaffolding user messages (continue nudges,
# finalize instructions, trim tombstones) that exist only to steer the current
# turn. Canonical tool exchanges (assistant tool_calls + tool results) are
# worth retaining in session history so later turns, save/load, /compact and
# /edit replay can see what the agent actually did. Loops mark scaffolding
# with TOOL_TRANSCRIPT_SCAFFOLD_KEY; the extractor drops it (plus legacy
# unmarked nudges/tombstones), strips private keys, caps retained tool
# output, and drops oldest exchanges past a total-char budget.

TOOL_TRANSCRIPT_SCAFFOLD_KEY = "_clichat_scaffold"
RETAINED_TOOL_OUTPUT_CHARS = 4000
_CONTEXT_TRIMMED_PREFIX = "[Context trimmed:"


def _is_transcript_scaffold(msg: Dict[str, Any]) -> bool:
    if msg.get(TOOL_TRANSCRIPT_SCAFFOLD_KEY):
        return True
    if msg.get("role") != "user":
        return False
    content = msg.get("content")
    text = "" if content is None else str(content)
    return text == CONTINUE_NUDGE or text.startswith(_CONTEXT_TRIMMED_PREFIX)


def extract_retained_tool_transcript(
    convo: List[Dict[str, Any]],
    *,
    start_index: int,
    max_total_chars: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Return the persistable tool-exchange slice of an intra-turn convo.

    Drops scaffolding/nudge/tombstone user messages and private
    ``_clichat_*`` keys, normalizes ``None`` content to ``""``, caps each
    retained tool result at :data:`RETAINED_TOOL_OUTPUT_CHARS`, and — when
    ``max_total_chars`` is exceeded — drops oldest exchanges whole (never
    leaving orphan tool results), leaving a tombstone user note.
    """
    retained: List[Dict[str, Any]] = []
    for msg in convo[max(0, start_index) :]:
        if not isinstance(msg, dict) or _is_transcript_scaffold(msg):
            continue
        clean = {
            k: copy.deepcopy(v)
            for k, v in msg.items()
            if not str(k).startswith("_clichat_")
        }
        clean["role"] = str(clean.get("role") or "")
        content = clean.get("content")
        clean["content"] = "" if content is None else str(content)
        if clean["role"] == "tool":
            clean["content"] = cap_tool_output(
                clean["content"], limit=RETAINED_TOOL_OUTPUT_CHARS
            )
        if (
            clean["role"] == "assistant"
            and not clean["content"].strip()
            and not clean.get("tool_calls")
        ):
            continue
        retained.append(clean)

    if max_total_chars and max_total_chars > 0:
        def _size(m: Dict[str, Any]) -> int:
            size = len(str(m.get("content") or ""))
            if m.get("tool_calls"):
                size += len(json.dumps(m["tool_calls"], default=str))
            return size

        dropped = 0
        while retained and sum(_size(m) for m in retained) > max_total_chars:
            retained.pop(0)
            dropped += 1
            while retained and retained[0].get("role") == "tool":
                retained.pop(0)
        if dropped and retained:
            retained.insert(0, {
                "role": "user",
                "content": (
                    f"[Context trimmed: {dropped} earlier tool exchange "
                    "message(s) omitted from persisted transcript.]"
                ),
            })
    return retained
