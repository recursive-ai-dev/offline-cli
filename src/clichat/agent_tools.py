"""Coding-agent local tools (read, write, edit, search, list, shell) with diff previews and undo."""

import difflib
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ._atomic import atomic_write_text
from .parsers import parse_all_tool_calls, split_reasoning_and_content
from .tools import (
    TOOL_NAMES as READONLY_TOOL_NAMES,
    TOOL_SCHEMAS as READONLY_TOOL_SCHEMAS,
    _resolve_sandbox_path,
    execute_local_tool,
)

AGENT_WRITE_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create a new file or overwrite an existing file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path in workspace"},
                    "content": {"type": "string", "description": "Full file contents to write"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": (
                "Edit an existing file by replacing an exact unique old_string with new_string."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path in workspace"},
                    "old_string": {
                        "type": "string",
                        "description": "Exact existing text to replace (must match uniquely)",
                    },
                    "new_string": {
                        "type": "string",
                        "description": "Replacement text",
                    },
                },
                "required": ["path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a local shell command in the workspace directory (e.g. pytest, git status).",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute"},
                    "timeout": {
                        "type": "integer",
                        "description": "Timeout in seconds (default 30, max 120)",
                    },
                },
                "required": ["command"],
            },
        },
    },
]

AGENT_TOOL_SCHEMAS: List[Dict[str, Any]] = [*READONLY_TOOL_SCHEMAS, *AGENT_WRITE_SCHEMAS]
AGENT_TOOL_NAMES = {item["function"]["name"] for item in AGENT_TOOL_SCHEMAS}

_MAX_COMMAND_OUTPUT_CHARS = 12000
_MAX_INSTRUCTION_CHARS = 4000


@dataclass
class FileChangeRecord:
    """Snapshot of a file before a write/edit so /undo can revert it."""

    path: Path
    rel_path: str
    existed: bool
    previous_content: Optional[str]
    diff_text: str


def _make_unified_diff(rel_path: str, old_text: str, new_text: str, *, max_lines: int = 80) -> str:
    lines = list(
        difflib.unified_diff(
            old_text.splitlines(),
            new_text.splitlines(),
            fromfile=f"a/{rel_path}",
            tofile=f"b/{rel_path}",
            lineterm="",
        )
    )
    if len(lines) > max_lines:
        omitted = len(lines) - max_lines
        lines = lines[:max_lines] + [f"... ({omitted} more diff lines omitted)"]
    return "\n".join(lines)


def preview_tool_action(
    name: str, arguments: Dict[str, Any], *, root: Path
) -> Tuple[str, str]:
    """
    Return ``(summary_line, preview_body)`` for approval prompts and UI cards.
    """
    if name == "read_file":
        path = str(arguments.get("path") or "")
        s = arguments.get("start_line", 1)
        e = arguments.get("end_line", 120)
        return f"Read {path} (L{s}-L{e})", ""
    if name == "list_files":
        path = str(arguments.get("path") or ".")
        pat = str(arguments.get("pattern") or "*")
        return f"List {path} ({pat})", ""
    if name == "search_files":
        q = str(arguments.get("query") or "")
        path = str(arguments.get("path") or ".")
        return f"Search '{q}' in {path}", ""
    if name == "calc":
        return f"Calc {arguments.get('expression', '')}", ""
    if name == "run_command":
        cmd = str(arguments.get("command") or "")
        return f"Run shell: {cmd}", cmd
    if name == "write_file":
        rel = str(arguments.get("path") or "")
        new_content = str(arguments.get("content") or "")
        try:
            target = _resolve_sandbox_path(root, rel)
            old_content = target.read_text(encoding="utf-8") if target.is_file() else ""
            diff = _make_unified_diff(rel, old_content, new_content)
        except Exception as exc:
            diff = f"(preview unavailable: {exc})"
        action = "Overwrite" if (root / rel).exists() else "Create"
        return f"{action} {rel}", diff
    if name == "edit_file":
        rel = str(arguments.get("path") or "")
        old_s = str(arguments.get("old_string") or "")
        new_s = str(arguments.get("new_string") or "")
        try:
            target = _resolve_sandbox_path(root, rel)
            if not target.is_file():
                return f"Edit {rel}", f"(file not found: {rel})"
            current = target.read_text(encoding="utf-8")
            count = current.count(old_s) if old_s else 0
            if count != 1:
                return f"Edit {rel}", f"(old_string matched {count} times; must match exactly 1)"
            updated = current.replace(old_s, new_s, 1)
            diff = _make_unified_diff(rel, current, updated)
        except Exception as exc:
            diff = f"(preview unavailable: {exc})"
        return f"Edit {rel}", diff
    return f"{name}({arguments})", ""


def _tool_write_file(
    arguments: Dict[str, Any],
    *,
    root: Path,
    undo_stack: Optional[List[FileChangeRecord]] = None,
) -> str:
    rel = str(arguments.get("path") or "").strip()
    if not rel:
        raise ValueError("write_file requires 'path'")
    if "content" not in arguments or arguments["content"] is None:
        raise ValueError("write_file requires 'content'")
    content = str(arguments["content"])
    target = _resolve_sandbox_path(root, rel)
    existed = target.is_file()
    old_content = target.read_text(encoding="utf-8") if existed else None
    diff = _make_unified_diff(rel, old_content or "", content)
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(target, content, backup=False)
    if undo_stack is not None:
        undo_stack.append(
            FileChangeRecord(
                path=target,
                rel_path=rel,
                existed=existed,
                previous_content=old_content,
                diff_text=diff,
            )
        )
    line_count = len(content.splitlines())
    verb = "Updated" if existed else "Created"
    return f"{verb} {rel} ({line_count} lines, {len(content)} bytes)."


def _tool_edit_file(
    arguments: Dict[str, Any],
    *,
    root: Path,
    undo_stack: Optional[List[FileChangeRecord]] = None,
) -> str:
    rel = str(arguments.get("path") or "").strip()
    if not rel:
        raise ValueError("edit_file requires 'path'")
    old_s = arguments.get("old_string")
    new_s = arguments.get("new_string")
    if not isinstance(old_s, str) or not old_s:
        raise ValueError("edit_file requires non-empty 'old_string'")
    if not isinstance(new_s, str):
        raise ValueError("edit_file requires 'new_string'")
    target = _resolve_sandbox_path(root, rel)
    if not target.is_file():
        raise FileNotFoundError(f"File not found: {rel}")
    current = target.read_text(encoding="utf-8")
    count = current.count(old_s)
    if count == 0:
        raise ValueError(f"old_string not found in {rel}")
    if count > 1:
        raise ValueError(
            f"old_string matched {count} times in {rel}; include more surrounding context to make it unique"
        )
    updated = current.replace(old_s, new_s, 1)
    diff = _make_unified_diff(rel, current, updated)
    atomic_write_text(target, updated, backup=False)
    if undo_stack is not None:
        undo_stack.append(
            FileChangeRecord(
                path=target,
                rel_path=rel,
                existed=True,
                previous_content=current,
                diff_text=diff,
            )
        )
    return f"Edited {rel}:\n{diff}" if diff else f"Edited {rel} (no line changes)."


def _tool_run_command(arguments: Dict[str, Any], *, root: Path) -> str:
    command = str(arguments.get("command") or "").strip()
    if not command:
        raise ValueError("run_command requires 'command'")
    raw_timeout = arguments.get("timeout", 30)
    try:
        timeout_s = max(5, min(120, int(raw_timeout)))
    except (TypeError, ValueError):
        timeout_s = 30
    proc = subprocess.run(
        command,
        shell=True,
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    parts: List[str] = [f"Exit code: {proc.returncode}"]
    if proc.stdout:
        parts.append(f"STDOUT:\n{proc.stdout.rstrip()}")
    if proc.stderr:
        parts.append(f"STDERR:\n{proc.stderr.rstrip()}")
    combined = "\n\n".join(parts)
    if len(combined) > _MAX_COMMAND_OUTPUT_CHARS:
        half = _MAX_COMMAND_OUTPUT_CHARS // 2
        combined = (
            combined[:half]
            + f"\n\n... ({len(combined) - _MAX_COMMAND_OUTPUT_CHARS} chars omitted) ...\n\n"
            + combined[-half:]
        )
    return combined


def execute_agent_tool(
    name: str,
    arguments: Dict[str, Any],
    *,
    root: Path,
    undo_stack: Optional[List[FileChangeRecord]] = None,
) -> str:
    """Execute any coding-agent tool inside ``root``."""
    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be a dictionary")
    if name in READONLY_TOOL_NAMES:
        return execute_local_tool(name, arguments, root=root)
    if name == "write_file":
        return _tool_write_file(arguments, root=root, undo_stack=undo_stack)
    if name == "edit_file":
        return _tool_edit_file(arguments, root=root, undo_stack=undo_stack)
    if name == "run_command":
        return _tool_run_command(arguments, root=root)
    raise ValueError(f"Unknown agent tool: {name}")


def revert_last_file_change(undo_stack: List[FileChangeRecord]) -> Optional[str]:
    """Revert the most recent file write/edit on ``undo_stack``."""
    if not undo_stack:
        return None
    rec = undo_stack.pop()
    if rec.existed and rec.previous_content is not None:
        atomic_write_text(rec.path, rec.previous_content, backup=False)
        return f"Reverted {rec.rel_path} to previous contents."
    if not rec.existed and rec.path.exists():
        rec.path.unlink()
        return f"Removed newly created file {rec.rel_path}."
    return f"Nothing to revert for {rec.rel_path}."


def parse_agent_tool_calls_from_text(text: str) -> Tuple[str, List[Dict[str, Any]]]:
    """Extract coding-agent tool calls from raw model text (after stripping reasoning)."""
    _, visible = split_reasoning_and_content(text)
    target = visible if visible else text
    return parse_all_tool_calls(target, allowed_names=AGENT_TOOL_NAMES)


def get_git_branch(root: Path) -> Optional[str]:
    """Return current git branch name in ``root``, or None if not a git repo."""
    if not (root / ".git").exists():
        return None
    try:
        proc = subprocess.run(
            ["git", "branch", "--show-current"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=2,
        )
        if proc.returncode == 0:
            branch = proc.stdout.strip()
            return branch or "HEAD"
    except Exception:
        pass
    return None


def build_agent_system_prompt(root: Path) -> str:
    """Build a concise coding-agent system prompt with local project context."""
    sections: List[str] = [
        "You are clichat, an offline local coding assistant running directly in the user's workspace.",
        f"Workspace root: {root}",
        (
            "Guidelines:\n"
            "- Work autonomously across multiple tool calls until the user's request is completely resolved and verified.\n"
            "- Do not stop after a single tool call or ask the user to type 'continue'; keep calling tools until you have a complete, verified final answer.\n"
            "- Use tools (list_files, search_files, read_file, write_file, edit_file, run_command, calc) "
            "to inspect files before making claims or edits.\n"
            "- Prefer edit_file for targeted changes and write_file for new files.\n"
            "- If a tool call fails or returns an error, inspect the error, adjust your approach, and try again.\n"
            "- Keep responses concise, accurate, and grounded in observed tool output."
        ),
    ]
    branch = get_git_branch(root)
    if branch:
        sections.append(f"Git branch: {branch}")

    for filename in ("CLAUDE.md", "AGENTS.md", "CONVENTIONS.md", ".clichat/instructions.md"):
        candidate = root / filename
        if candidate.is_file():
            try:
                text = candidate.read_text(encoding="utf-8", errors="replace").strip()
            except Exception:
                continue
            if text:
                if len(text) > _MAX_INSTRUCTION_CHARS:
                    text = text[:_MAX_INSTRUCTION_CHARS] + "\n... (truncated)"
                sections.append(f"Project instructions ({filename}):\n{text}")
            break

    return "\n\n".join(sections)


def build_agent_tool_fallback_instructions() -> str:
    """Tool-calling instructions when a model's chat template has no native tools block."""
    schema_lines = [
        f"- {t['function']['name']}: {t['function']['description']} "
        f"(args: {list(t['function']['parameters'].get('properties', {}).keys())})"
        for t in AGENT_TOOL_SCHEMAS
    ]
    return (
        "Available local tools:\n"
        + "\n".join(schema_lines)
        + '\nTo invoke a tool, output: <tool_call>{"name": "<tool>", "arguments": {...}}</tool_call>'
    )
