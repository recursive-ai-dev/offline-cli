"""Multi-format reasoning (<think>, Gemma4 channels) and tool-call parsers."""

import json
import re
from typing import Any, Collection, Dict, List, Optional, Tuple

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
# 1. JSON inside <tool_call>{...}</tool_call> (SmolLM3 / fallback)
_TOOL_CALL_JSON_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)

# 2. Qwen3.5 / LFM3 XML-ish tool call:
# <tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>
_QWEN_XML_CALL_RE = re.compile(
    r"<tool_call>\s*<function=([A-Za-z0-9_.\-]+)>(.*?)</function>\s*</tool_call>",
    re.DOTALL,
)
_QWEN_XML_PARAM_RE = re.compile(
    r"<parameter=([A-Za-z0-9_.\-]+)>\n?(.*?)\n?</parameter>",
    re.DOTALL,
)

# 3. Gemma 4 tool call:
# <|tool_call>call:NAME{key:<|"|>val<|"|>,num:123}<tool_call|>
_GEMMA4_CALL_RE = re.compile(
    r"<\|tool_call>\s*call:([A-Za-z0-9_.\-]+)\s*\{(.*?)\}\s*<tool_call\|>",
    re.DOTALL,
)

# 4. Fenced JSON / tool_call blocks & <|python_tag|>
_FENCED_TOOL_RE = re.compile(r"```(?:tool_call|json)\s*(\{.*?\})\s*```", re.DOTALL)
_PYTHON_TAG_RE = re.compile(r"<\|python_tag\|>\s*(\{.*\})", re.DOTALL)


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
    for open_tag in _THINK_OPEN_TAGS:
        idx = cleaned.find(open_tag)
        if idx != -1:
            tail = cleaned[idx + len(open_tag) :].strip()
            if tail:
                thinking_parts.append(tail)
            cleaned = cleaned[:idx]
            break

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
        if self._at_start and len(self._buf) >= 12:
            # Some models emit a redundant <think> even when prompt opened it
            lead = self._buf.lstrip()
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
                    self._buf = self._buf[idx + len(tag) :]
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
        kind = "thinking" if self.in_thinking else "content"
        text = self._buf
        self._buf = ""
        return [(kind, text)]

    @staticmethod
    def _find_first(text: str, tags: Tuple[str, ...]) -> Optional[Tuple[int, str]]:
        best: Optional[Tuple[int, str]] = None
        for tag in tags:
            idx = text.find(tag)
            if idx != -1 and (best is None or idx < best[0]):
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


def _coerce_param_value(raw: str) -> Any:
    """Coerce XML/text parameter values to bool/int/float/JSON when appropriate."""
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
    """Parse Gemma 4 ``key:<|"|>val<|"|>,num:123`` argument syntax."""
    args: Dict[str, Any] = {}
    i = 0
    n = len(body)
    while i < n:
        while i < n and body[i] in " \t\r\n,":
            i += 1
        if i >= n:
            break
        colon = body.find(":", i)
        if colon == -1:
            break
        key = body[i:colon].strip().strip('"').strip("'")
        if key.startswith('<|"|>') and key.endswith('<|"|>'):
            key = key[5:-5]
        i = colon + 1
        while i < n and body[i] in " \t":
            i += 1
        if i >= n:
            break
        if body.startswith('<|"|>', i):
            i += 5
            end = body.find('<|"|>', i)
            if end == -1:
                val: Any = body[i:]
                i = n
            else:
                val = body[i:end]
                i = end + 5
        elif body[i] == "{":
            depth = 0
            start = i
            while i < n:
                if body[i] == "{":
                    depth += 1
                elif body[i] == "}":
                    depth -= 1
                    if depth == 0:
                        i += 1
                        break
                i += 1
            val = _parse_gemma4_args(body[start + 1 : i - 1])
        elif body[i] == "[":
            depth = 0
            start = i
            while i < n:
                if body[i] == "[":
                    depth += 1
                elif body[i] == "]":
                    depth -= 1
                    if depth == 0:
                        i += 1
                        break
                i += 1
            raw_arr = body[start:i].replace('<|"|>', '"')
            try:
                val = json.loads(raw_arr)
            except Exception:
                val = raw_arr
        else:
            start = i
            while i < n and body[i] not in ",}":
                i += 1
            val = _coerce_param_value(body[start:i])
        if key:
            args[key] = val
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
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            args = {}
    if not isinstance(args, dict):
        args = {}
    return {"id": f"call_{idx}", "name": cleaned_name, "arguments": args}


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
                args[pm.group(1).strip()] = _coerce_param_value(pm.group(2))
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

    # 3. JSON inside <tool_call>, fenced blocks, or <|python_tag|>
    for pattern in (_TOOL_CALL_JSON_RE, _FENCED_TOOL_RE, _PYTHON_TAG_RE):
        matches = list(pattern.finditer(cleaned))
        if not matches:
            continue
        kept = []
        for m in matches:
            try:
                parsed = json.loads(m.group(1))
            except Exception:
                continue
            if not isinstance(parsed, dict):
                continue
            fn_name = parsed.get("name") or parsed.get("tool")
            raw_args = parsed.get("arguments")
            if raw_args is None and isinstance(parsed.get("params"), dict):
                raw_args = parsed["params"]
            norm = _normalize_call(fn_name, raw_args, len(calls) + 1, allowed_names)
            if norm is not None:
                calls.append(norm)
                kept.append(m)
        for m in reversed(kept):
            cleaned = cleaned[: m.start()] + cleaned[m.end() :]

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
