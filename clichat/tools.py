"""Opt-in sandboxed local tool calling gated by explicit per-call user approval."""

import ast
import json
import math
import operator
import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files and directories inside the allowed local workspace (read-only).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative directory path within workspace (default '.')",
                    },
                    "pattern": {
                        "type": "string",
                        "description": "Optional glob pattern (default '*')",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Search text inside local workspace files (read-only).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Case-insensitive text to search for"},
                    "path": {
                        "type": "string",
                        "description": "Relative directory or file path (default '.')",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a line-bounded UTF-8 slice from a file inside the workspace (read-only).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path"},
                    "start_line": {"type": "integer", "description": "1-based start line (default 1)"},
                    "end_line": {"type": "integer", "description": "1-based end line (default 120)"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calc",
            "description": "Evaluate a mathematical expression safely offline.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Math expression, e.g. 'sqrt(144) + 3 * 5'"},
                },
                "required": ["expression"],
            },
        },
    },
]

TOOL_NAMES = {item["function"]["name"] for item in TOOL_SCHEMAS}

_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_FENCED_TOOL_RE = re.compile(r"```(?:tool_call|json)\s*(\{.*?\})\s*```", re.DOTALL)
_PYTHON_TAG_RE = re.compile(r"<\|python_tag\|>\s*(\{.*\})", re.DOTALL)

_MATH_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_MATH_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_MATH_FUNCS: Dict[str, Callable[..., Any]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
}
_MATH_CONSTANTS: Dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}

_SKIP_SEARCH_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__"}


def _resolve_sandbox_path(root: Path, rel_path: str) -> Path:
    """Resolve rel_path strictly inside root, blocking traversal and escaping symlinks."""
    resolved_root = root.expanduser().resolve()
    raw = (rel_path or ".").strip() or "."
    candidate_input = Path(raw)
    if candidate_input.is_absolute():
        resolved = candidate_input.resolve()
    else:
        resolved = (resolved_root / candidate_input).resolve()

    if not resolved.is_relative_to(resolved_root):
        raise PermissionError(f"Access denied outside workspace root: {rel_path}")
    return resolved


def safe_calc(expression: str) -> str:
    """Evaluate a pure mathematical expression via AST without eval/exec."""
    cleaned = expression.strip()
    if not cleaned:
        raise ValueError("Expression cannot be empty")
    if len(cleaned) > 256:
        raise ValueError("Expression is too long")

    tree = ast.parse(cleaned, mode="eval")

    def _eval_node(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                return node.value
            raise ValueError(f"Unsupported constant: {node.value!r}")
        if isinstance(node, ast.Name):
            if node.id in _MATH_CONSTANTS:
                return _MATH_CONSTANTS[node.id]
            raise ValueError(f"Unknown identifier: {node.id}")
        if isinstance(node, ast.UnaryOp) and type(node.op) in _MATH_UNARY_OPS:
            return _MATH_UNARY_OPS[type(node.op)](_eval_node(node.operand))
        if isinstance(node, ast.BinOp):
            left = _eval_node(node.left)
            right = _eval_node(node.right)
            if isinstance(node.op, ast.Pow):
                if abs(float(right)) > 1000 or abs(float(left)) > 1_000_000:
                    raise ValueError("Exponentiation operands exceed safe bounds")
                return left**right
            if type(node.op) in _MATH_BINARY_OPS:
                return _MATH_BINARY_OPS[type(node.op)](left, right)
            raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _MATH_FUNCS:
                raise ValueError("Unsupported function call")
            if node.keywords:
                raise ValueError("Keyword arguments are not supported")
            args = [_eval_node(a) for a in node.args]
            return _MATH_FUNCS[node.func.id](*args)
        raise ValueError(f"Unsupported expression construct: {type(node).__name__}")

    result = _eval_node(tree)
    if isinstance(result, complex):
        raise ValueError("Complex numbers are not supported")
    return str(result)


def _tool_list_files(args: Dict[str, Any], *, root: Path) -> str:
    """List files/subdirectories inside sandbox root."""
    rel = str(args.get("path") or ".")
    pattern = str(args.get("pattern") or "*").strip() or "*"
    target = _resolve_sandbox_path(root, rel)
    if not target.exists():
        raise FileNotFoundError(f"Directory not found: {rel}")
    if not target.is_dir():
        raise NotADirectoryError(f"Not a directory: {rel}")

    resolved_root = root.expanduser().resolve()
    entries: List[str] = []
    for p in sorted(target.glob(pattern), key=lambda x: x.name.lower()):
        if p.name.startswith(".") and p.name != ".":
            continue
        if not p.resolve().is_relative_to(resolved_root):
            continue
        rel_str = str(p.resolve().relative_to(resolved_root))
        entries.append(f"{rel_str}/" if p.is_dir() else rel_str)
        if len(entries) >= 100:
            entries.append("... (truncated at 100 entries)")
            break
    return "\n".join(entries) if entries else "(empty)"


def _tool_search_files(args: Dict[str, Any], *, root: Path) -> str:
    """Read-only case-insensitive search inside sandbox root."""
    query = str(args.get("query") or "").strip()
    if not query:
        raise ValueError("search_files requires a non-empty 'query'")
    rel = str(args.get("path") or ".")
    target = _resolve_sandbox_path(root, rel)
    if not target.exists():
        raise FileNotFoundError(f"Path not found: {rel}")

    resolved_root = root.expanduser().resolve()
    needle = query.lower()
    hits: List[str] = []

    def _scan_file(fpath: Path) -> None:
        if len(hits) >= 40:
            return
        try:
            if fpath.stat().st_size > 1024 * 1024:
                return
            raw = fpath.read_bytes()
        except OSError:
            return
        if b"\x00" in raw:
            return
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return
        rel_str = str(fpath.resolve().relative_to(resolved_root))
        for line_no, line in enumerate(text.splitlines(), 1):
            if needle in line.lower():
                hits.append(f"{rel_str}:{line_no}: {line.strip()[:200]}")
                if len(hits) >= 40:
                    hits.append("... (truncated at 40 matches)")
                    return

    if target.is_file():
        _scan_file(target)
    else:
        for dirpath, dirnames, filenames in os.walk(target):
            dirnames[:] = sorted(
                d for d in dirnames if not d.startswith(".") and d not in _SKIP_SEARCH_DIRS
            )
            for fname in sorted(filenames):
                if fname.startswith("."):
                    continue
                fpath = Path(dirpath) / fname
                if fpath.resolve().is_relative_to(resolved_root):
                    _scan_file(fpath)
                    if len(hits) >= 40:
                        break
            if len(hits) >= 40:
                break

    return "\n".join(hits) if hits else "No matches found."


def _tool_read_file(args: Dict[str, Any], *, root: Path) -> str:
    """Read a line-bounded UTF-8 slice from a file inside sandbox root."""
    rel = str(args.get("path") or "").strip()
    if not rel:
        raise ValueError("read_file requires 'path'")
    target = _resolve_sandbox_path(root, rel)
    if not target.exists():
        raise FileNotFoundError(f"File not found: {rel}")
    if not target.is_file():
        raise IsADirectoryError(f"Not a file: {rel}")

    start_line = int(args.get("start_line") or 1)
    end_line = int(args.get("end_line") or (start_line + 119))
    if start_line < 1:
        start_line = 1
    if end_line < start_line:
        end_line = start_line
    # Bound reads to 200 lines max per tool call.
    if (end_line - start_line + 1) > 200:
        end_line = start_line + 199

    text = target.read_text(encoding="utf-8")
    lines = text.splitlines()
    slice_lines = lines[start_line - 1 : end_line]
    numbered = [
        f"{lineno}: {line}"
        for lineno, line in enumerate(slice_lines, start_line)
    ]
    return "\n".join(numbered) if numbered else "(empty)"


def execute_local_tool(name: str, arguments: Dict[str, Any], *, root: Path) -> str:
    """Execute one sandboxed read-only local tool and return string output."""
    if name == "list_files":
        return _tool_list_files(arguments, root=root)
    if name == "search_files":
        return _tool_search_files(arguments, root=root)
    if name == "read_file":
        return _tool_read_file(arguments, root=root)
    if name == "calc":
        return safe_calc(str(arguments.get("expression") or ""))
    raise ValueError(f"Unknown local tool: {name}")


def model_supports_native_tools(llm: Any) -> bool:
    """Return True if the loaded model/template appears to support OpenAI-style tools."""
    if llm is None:
        return False
    chat_format = getattr(llm, "chat_format", None)
    if isinstance(chat_format, str) and any(
        k in chat_format.lower() for k in ("function", "tool")
    ):
        return True
    metadata = getattr(llm, "metadata", None)
    if isinstance(metadata, dict):
        for k, v in metadata.items():
            if k.startswith("tokenizer.chat_template") and isinstance(v, str):
                if "tools" in v or "tool_call" in v:
                    return True
    return False


def build_tool_fallback_instructions() -> str:
    """Return concise tool-calling instructions when template has no native tools block."""
    schema_lines = [
        f"- {t['function']['name']}: {t['function']['description']} "
        f"(args: {list(t['function']['parameters'].get('properties', {}).keys())})"
        for t in TOOL_SCHEMAS
    ]
    return (
        "You have optional read-only local tools available:\n"
        + "\n".join(schema_lines)
        + '\nWhen you need a tool, emit ONLY: <tool_call>{"name": "<tool>", "arguments": {...}}</tool_call>'
    )


def _normalize_tool_call_obj(raw: Any, idx: int) -> Optional[Dict[str, Any]]:
    """Normalize a parsed JSON dict into {id, name, arguments} if valid."""
    if not isinstance(raw, dict):
        return None
    name = raw.get("name") or raw.get("tool")
    if not isinstance(name, str) or name.strip() not in TOOL_NAMES:
        return None
    args = raw.get("arguments")
    if args is None and isinstance(raw.get("params"), dict):
        args = raw["params"]
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            args = {}
    if not isinstance(args, dict):
        args = {}
    return {"id": f"call_{idx}", "name": name.strip(), "arguments": args}


def parse_tool_calls_from_text(text: str) -> Tuple[str, List[Dict[str, Any]]]:
    """Extract <tool_call>, fenced JSON, or <|python_tag|> calls from assistant text."""
    calls: List[Dict[str, Any]] = []
    cleaned = text

    for pattern in (_TOOL_CALL_TAG_RE, _FENCED_TOOL_RE, _PYTHON_TAG_RE):
        matches = list(pattern.finditer(cleaned))
        if not matches:
            continue
        kept_matches: List[re.Match[str]] = []
        for m in matches:
            try:
                parsed = json.loads(m.group(1))
            except Exception:
                continue
            norm = _normalize_tool_call_obj(parsed, len(calls) + 1)
            if norm is not None:
                calls.append(norm)
                kept_matches.append(m)
        if kept_matches:
            for m in reversed(kept_matches):
                cleaned = cleaned[: m.start()] + cleaned[m.end() :]

    if not calls:
        stripped = cleaned.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                parsed = json.loads(stripped)
            except Exception:
                parsed = None
            norm = _normalize_tool_call_obj(parsed, 1)
            if norm is not None:
                calls.append(norm)
                cleaned = ""

    return cleaned.strip(), calls


def collect_response_with_tool_calls(stream_or_dict: Any) -> Tuple[str, List[Dict[str, Any]]]:
    """Consume a create_chat_completion stream or dict, extracting text and tool_calls."""
    text_parts: List[str] = []
    native_calls: Dict[int, Dict[str, Any]] = {}

    if isinstance(stream_or_dict, dict):
        choices = stream_or_dict.get("choices") or []
        if choices:
            msg = choices[0].get("message") or {}
            content = msg.get("content") or choices[0].get("text") or ""
            if content:
                text_parts.append(str(content))
            raw_tcs = msg.get("tool_calls") or []
            for idx, tc in enumerate(raw_tcs):
                fn = tc.get("function") or {}
                name = str(fn.get("name") or "")
                raw_args = fn.get("arguments") or "{}"
                try:
                    parsed_args = (
                        json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    )
                except Exception:
                    parsed_args = {}
                if name:
                    native_calls[idx] = {
                        "id": str(tc.get("id") or f"call_{idx + 1}"),
                        "name": name,
                        "arguments": parsed_args if isinstance(parsed_args, dict) else {},
                    }
    else:
        try:
            for chunk in stream_or_dict:
                if not isinstance(chunk, dict):
                    continue
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                content = delta.get("content") or ""
                if content:
                    text_parts.append(str(content))
                for tc in delta.get("tool_calls") or []:
                    idx = int(tc.get("index", 0))
                    slot = native_calls.setdefault(
                        idx, {"id": tc.get("id") or f"call_{idx + 1}", "name": "", "raw_args": ""}
                    )
                    if tc.get("id"):
                        slot["id"] = str(tc["id"])
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["name"] += str(fn["name"])
                    if fn.get("arguments"):
                        slot["raw_args"] += str(fn["arguments"])
        finally:
            if hasattr(stream_or_dict, "close"):
                try:
                    stream_or_dict.close()
                except Exception:
                    pass

    raw_text = "".join(text_parts)
    if native_calls:
        resolved_calls: List[Dict[str, Any]] = []
        for idx in sorted(native_calls.keys()):
            slot = native_calls[idx]
            if "arguments" in slot:
                args = slot["arguments"]
            else:
                try:
                    args = json.loads(slot["raw_args"] or "{}")
                except Exception:
                    args = {}
            resolved_calls.append({
                "id": slot["id"],
                "name": slot["name"],
                "arguments": args if isinstance(args, dict) else {},
            })
        return raw_text.strip(), resolved_calls

    return parse_tool_calls_from_text(raw_text)
