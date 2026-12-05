"""Opt-in sandboxed local tool calling gated by explicit per-call user approval."""

import ast
import collections
import errno
import fnmatch
import json
import math
import operator
import os
import re
import stat
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Dict, List, Optional, Tuple

from .parsers import parse_all_tool_calls, split_reasoning_and_content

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
_MAX_SYMLINK_HOPS = 32
_MAX_READ_FILE_BYTES = 4 * 1024 * 1024
_MAX_SEARCH_FILE_BYTES = 1024 * 1024
_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)


def _supports_dir_fd_sandbox() -> bool:
    """Return True when POSIX dir_fd + O_NOFOLLOW kernel sandboxing is available."""
    return (
        os.open in os.supports_dir_fd
        and hasattr(os, "O_NOFOLLOW")
        and hasattr(os, "O_DIRECTORY")
    )


def _extract_rel_parts(raw_root: Path, resolved_root: Path, rel_path: str) -> List[str]:
    """Extract normalized relative path parts, rejecting NUL bytes and outside absolutes."""
    if "\x00" in rel_path:
        raise PermissionError("Invalid null byte in path")
    raw = (rel_path or ".").strip() or "."
    candidate = Path(raw)
    if candidate.is_absolute():
        abs_raw_root = raw_root.expanduser().absolute()
        if candidate.is_relative_to(resolved_root):
            rel_candidate = candidate.relative_to(resolved_root)
        elif candidate.is_relative_to(abs_raw_root):
            rel_candidate = candidate.relative_to(abs_raw_root)
        else:
            raise PermissionError(f"Access denied outside workspace root: {rel_path}")
        return [p for p in rel_candidate.parts if p not in ("", ".")]
    return [p for p in candidate.parts if p not in ("", ".")]


def _close_fd_stack(stack: List[Tuple[int, str]]) -> None:
    """Close all file descriptors in a directory traversal stack."""
    for fd, _ in reversed(stack):
        try:
            os.close(fd)
        except OSError:
            pass
    stack.clear()


def _open_sandbox_fd(
    root: Path,
    rel_path: str,
    *,
    expect_dir: Optional[bool] = None,
) -> Tuple[int, Path, str]:
    """
    Open ``rel_path`` strictly inside ``root`` via dir_fd + O_NOFOLLOW.

    Every path component is opened relative to its parent directory descriptor
    with O_NOFOLLOW so concurrent symlink races (TOCTOU) cannot escape ``root``,
    and the returned file descriptor points directly to the verified inode.
    """
    raw_root = root.expanduser()
    resolved_root = raw_root.resolve()
    if not resolved_root.exists():
        raise FileNotFoundError(f"Workspace root not found: {root}")
    if not resolved_root.is_dir():
        raise NotADirectoryError(f"Workspace root is not a directory: {root}")

    parts = _extract_rel_parts(raw_root, resolved_root, rel_path)
    root_fd = os.open(resolved_root, os.O_RDONLY | _O_DIRECTORY | _O_CLOEXEC)
    dir_stack: List[Tuple[int, str]] = [(root_fd, "")]
    queue = collections.deque(parts)
    symlink_hops = 0

    try:
        if not queue:
            fd = dir_stack.pop()[0]
            return fd, resolved_root, "."

        while queue:
            part = queue.popleft()
            if part in ("", "."):
                continue
            if part == "..":
                if len(dir_stack) <= 1:
                    raise PermissionError(f"Access denied outside workspace root: {rel_path}")
                popped_fd, _ = dir_stack.pop()
                os.close(popped_fd)
                continue

            is_last = len(queue) == 0
            cur_fd, cur_rel = dir_stack[-1]
            next_rel = f"{cur_rel}/{part}" if cur_rel else part
            open_flags = os.O_RDONLY | _O_NOFOLLOW | _O_NONBLOCK | _O_CLOEXEC

            try:
                child_fd = os.open(part, open_flags, dir_fd=cur_fd)
            except OSError as exc:
                if exc.errno in (errno.ELOOP, getattr(errno, "EMLINK", -1)):
                    symlink_hops += 1
                    if symlink_hops > _MAX_SYMLINK_HOPS:
                        raise PermissionError(
                            f"Too many symbolic links inside workspace: {rel_path}"
                        ) from exc
                    try:
                        link_target = os.readlink(part, dir_fd=cur_fd)
                    except OSError as rl_exc:
                        raise PermissionError(
                            f"Access denied due to concurrent path modification: {rel_path}"
                        ) from rl_exc

                    if "\x00" in link_target:
                        raise PermissionError(
                            f"Access denied outside workspace root: {rel_path}"
                        ) from exc

                    target_path = Path(link_target)
                    if target_path.is_absolute():
                        abs_raw_root = raw_root.expanduser().absolute()
                        if target_path.is_relative_to(resolved_root):
                            link_rel = target_path.relative_to(resolved_root)
                        elif target_path.is_relative_to(abs_raw_root):
                            link_rel = target_path.relative_to(abs_raw_root)
                        else:
                            raise PermissionError(
                                f"Access denied outside workspace root: {rel_path}"
                            ) from exc
                        # Reset traversal to root_fd for absolute in-workspace symlink target.
                        while len(dir_stack) > 1:
                            popped_fd, _ = dir_stack.pop()
                            os.close(popped_fd)
                        link_parts = [p for p in link_rel.parts if p not in ("", ".")]
                    else:
                        link_parts = [p for p in target_path.parts if p not in ("", ".")]

                    for lp in reversed(link_parts):
                        queue.appendleft(lp)
                    if not queue and is_last:
                        # Symlink resolved back to root directory itself.
                        fd = dir_stack.pop()[0]
                        st = os.fstat(fd)
                        if expect_dir is False:
                            os.close(fd)
                            raise IsADirectoryError(f"Not a file: {rel_path}")
                        if not stat.S_ISDIR(st.st_mode):
                            os.close(fd)
                            raise NotADirectoryError(f"Not a directory: {rel_path}")
                        return fd, resolved_root, "."
                    continue
                if exc.errno == errno.ENOENT:
                    raise FileNotFoundError(f"Path not found: {rel_path}") from exc
                if exc.errno == errno.ENOTDIR:
                    raise NotADirectoryError(f"Not a directory: {rel_path}") from exc
                if exc.errno in (errno.EACCES, errno.EPERM):
                    raise PermissionError(f"Access denied: {rel_path}") from exc
                raise

            try:
                st = os.fstat(child_fd)
            except BaseException:
                os.close(child_fd)
                raise

            if not is_last:
                if not stat.S_ISDIR(st.st_mode):
                    os.close(child_fd)
                    raise NotADirectoryError(f"Not a directory: {next_rel}")
                dir_stack.append((child_fd, next_rel))
                continue

            if expect_dir is True and not stat.S_ISDIR(st.st_mode):
                os.close(child_fd)
                raise NotADirectoryError(f"Not a directory: {rel_path}")
            if expect_dir is False:
                if stat.S_ISDIR(st.st_mode):
                    os.close(child_fd)
                    raise IsADirectoryError(f"Not a file: {rel_path}")
                if not stat.S_ISREG(st.st_mode):
                    os.close(child_fd)
                    raise PermissionError(f"Refusing to read non-regular file: {rel_path}")

            _close_fd_stack(dir_stack)
            return child_fd, resolved_root, next_rel

        # Only reached if parts collapsed back to root (e.g. "sub/..").
        fd = dir_stack.pop()[0]
        if expect_dir is False:
            os.close(fd)
            raise IsADirectoryError(f"Not a file: {rel_path}")
        return fd, resolved_root, "."
    except BaseException:
        _close_fd_stack(dir_stack)
        raise


def _resolve_sandbox_path(root: Path, rel_path: str) -> Path:
    """Resolve rel_path strictly inside root, blocking traversal and escaping symlinks."""
    raw_root = root.expanduser()
    resolved_root = raw_root.resolve()
    parts = _extract_rel_parts(raw_root, resolved_root, rel_path)
    stack: List[str] = []
    for p in parts:
        if p == "..":
            if not stack:
                raise PermissionError(f"Access denied outside workspace root: {rel_path}")
            stack.pop()
        else:
            stack.append(p)

    candidate = resolved_root.joinpath(*stack) if stack else resolved_root
    resolved = candidate.resolve()
    if not resolved.is_relative_to(resolved_root):
        raise PermissionError(f"Access denied outside workspace root: {rel_path}")

    if _supports_dir_fd_sandbox() and candidate.exists():
        fd, _, verified_rel = _open_sandbox_fd(root, rel_path, expect_dir=None)
        os.close(fd)
        return resolved_root if verified_rel == "." else (resolved_root / verified_rel)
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


def _validate_list_pattern(pattern: str) -> str:
    """Validate glob pattern so it cannot traverse outside the target directory."""
    if "\x00" in pattern:
        raise PermissionError("Invalid null byte in pattern")
    cleaned = pattern.strip() or "*"
    if cleaned.startswith(("/", "\\")) or Path(cleaned).is_absolute():
        raise PermissionError(f"Access denied outside workspace root: {pattern}")
    parts = [p for p in PurePosixPath(cleaned.replace("\\", "/")).parts if p not in ("", ".")]
    if ".." in parts:
        raise PermissionError(f"Access denied outside workspace root: {pattern}")
    return cleaned.replace("\\", "/")


def _tool_list_files(args: Dict[str, Any], *, root: Path) -> str:
    """List files/subdirectories inside sandbox root without symlink escapes or races."""
    rel = str(args.get("path") or ".")
    pattern = _validate_list_pattern(str(args.get("pattern") or "*"))

    if not _supports_dir_fd_sandbox():  # pragma: no cover - non-POSIX fallback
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

    target_fd, _, target_rel = _open_sandbox_fd(root, rel, expect_dir=True)
    entries: List[str] = []
    recursive = "**" in pattern or "/" in pattern

    def _match_entry(rel_from_target: str, name: str) -> bool:
        if "/" not in pattern:
            return fnmatch.fnmatch(name, pattern)
        if "**" in pattern:
            return PurePosixPath(rel_from_target).match(pattern)
        return fnmatch.fnmatch(rel_from_target, pattern)

    def _scan_dir(cur_fd: int, cur_rel: str, cur_sub_rel: str) -> None:
        if len(entries) >= 100:
            return
        try:
            with os.scandir(cur_fd) as it:
                items = sorted(it, key=lambda e: e.name.lower())
        except OSError:
            return

        for entry in items:
            if len(entries) >= 100:
                return
            name = entry.name
            if name.startswith("."):
                continue
            sub_rel = f"{cur_sub_rel}/{name}" if cur_sub_rel else name
            full_rel = f"{cur_rel}/{name}" if cur_rel != "." else name

            if entry.is_symlink():
                # Verify internal symlink safely via dir_fd; skip escaping symlinks.
                try:
                    sym_fd, _, verified_rel = _open_sandbox_fd(root, full_rel, expect_dir=None)
                except (PermissionError, OSError):
                    continue
                try:
                    st = os.fstat(sym_fd)
                    is_dir = stat.S_ISDIR(st.st_mode)
                finally:
                    os.close(sym_fd)
                if _match_entry(sub_rel, name):
                    entries.append(f"{verified_rel}/" if is_dir else verified_rel)
                continue

            is_dir = entry.is_dir(follow_symlinks=False)
            if _match_entry(sub_rel, name):
                entries.append(f"{full_rel}/" if is_dir else full_rel)
                if len(entries) >= 100:
                    return

            if recursive and is_dir and name not in _SKIP_SEARCH_DIRS:
                try:
                    sub_fd = os.open(
                        name,
                        os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC,
                        dir_fd=cur_fd,
                    )
                except OSError:
                    continue
                try:
                    _scan_dir(sub_fd, full_rel, sub_rel)
                finally:
                    os.close(sub_fd)

    try:
        _scan_dir(target_fd, target_rel, "")
    finally:
        os.close(target_fd)

    if len(entries) >= 100:
        entries = entries[:100] + ["... (truncated at 100 entries)"]
    return "\n".join(entries) if entries else "(empty)"


def _tool_search_files(args: Dict[str, Any], *, root: Path) -> str:
    """Read-only case-insensitive search inside sandbox root (race-free via dir_fd)."""
    query = str(args.get("query") or "").strip()
    if not query:
        raise ValueError("search_files requires a non-empty 'query'")
    rel = str(args.get("path") or ".")
    needle = query.lower()
    hits: List[str] = []

    def _scan_raw(raw: bytes, rel_str: str) -> None:
        if len(hits) >= 40 or b"\x00" in raw:
            return
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return
        for line_no, line in enumerate(text.splitlines(), 1):
            if needle in line.lower():
                hits.append(f"{rel_str}:{line_no}: {line.strip()[:200]}")
                if len(hits) >= 40:
                    hits.append("... (truncated at 40 matches)")
                    return

    if not _supports_dir_fd_sandbox():  # pragma: no cover - non-POSIX fallback
        target = _resolve_sandbox_path(root, rel)
        if not target.exists():
            raise FileNotFoundError(f"Path not found: {rel}")
        resolved_root = root.expanduser().resolve()
        if target.is_file():
            if target.stat().st_size <= _MAX_SEARCH_FILE_BYTES:
                _scan_raw(target.read_bytes(), str(target.relative_to(resolved_root)))
        else:
            for dirpath, dirnames, filenames in os.walk(target):
                dirnames[:] = sorted(
                    d for d in dirnames if not d.startswith(".") and d not in _SKIP_SEARCH_DIRS
                )
                for fname in sorted(filenames):
                    if fname.startswith("."):
                        continue
                    fpath = Path(dirpath) / fname
                    if fpath.is_symlink() or not fpath.resolve().is_relative_to(resolved_root):
                        continue
                    try:
                        if fpath.stat().st_size <= _MAX_SEARCH_FILE_BYTES:
                            _scan_raw(
                                fpath.read_bytes(),
                                str(fpath.resolve().relative_to(resolved_root)),
                            )
                    except OSError:
                        continue
                    if len(hits) >= 40:
                        break
                if len(hits) >= 40:
                    break
        return "\n".join(hits) if hits else "No matches found."

    target_fd, _, target_rel = _open_sandbox_fd(root, rel, expect_dir=None)

    def _scan_open_file(file_fd: int, rel_str: str) -> None:
        try:
            st = os.fstat(file_fd)
            if not stat.S_ISREG(st.st_mode) or st.st_size > _MAX_SEARCH_FILE_BYTES:
                os.close(file_fd)
                return
            with os.fdopen(file_fd, "rb") as fh:
                raw = fh.read(_MAX_SEARCH_FILE_BYTES + 1)
        except OSError:
            return
        if len(raw) <= _MAX_SEARCH_FILE_BYTES:
            _scan_raw(raw, rel_str)

    def _walk_dir_fd(cur_fd: int, cur_rel: str) -> None:
        if len(hits) >= 40:
            return
        try:
            with os.scandir(cur_fd) as it:
                entries = sorted(it, key=lambda e: e.name)
        except OSError:
            return

        subdirs: List[str] = []
        for entry in entries:
            if len(hits) >= 40:
                break
            name = entry.name
            if name.startswith(".") or entry.is_symlink():
                continue
            if entry.is_dir(follow_symlinks=False):
                if name not in _SKIP_SEARCH_DIRS:
                    subdirs.append(name)
                continue
            if not entry.is_file(follow_symlinks=False):
                continue
            try:
                file_fd = os.open(
                    name,
                    os.O_RDONLY | _O_NOFOLLOW | _O_NONBLOCK | _O_CLOEXEC,
                    dir_fd=cur_fd,
                )
            except OSError:
                continue
            child_rel = f"{cur_rel}/{name}" if cur_rel != "." else name
            _scan_open_file(file_fd, child_rel)

        for dname in subdirs:
            if len(hits) >= 40:
                break
            try:
                sub_fd = os.open(
                    dname,
                    os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC,
                    dir_fd=cur_fd,
                )
            except OSError:
                continue
            child_rel = f"{cur_rel}/{dname}" if cur_rel != "." else dname
            try:
                _walk_dir_fd(sub_fd, child_rel)
            finally:
                os.close(sub_fd)

    try:
        st = os.fstat(target_fd)
    except OSError:
        os.close(target_fd)
        raise

    if stat.S_ISDIR(st.st_mode):
        try:
            _walk_dir_fd(target_fd, target_rel)
        finally:
            os.close(target_fd)
    elif stat.S_ISREG(st.st_mode):
        _scan_open_file(target_fd, target_rel)
    else:
        os.close(target_fd)
        raise PermissionError(f"Refusing to search non-regular file: {rel}")

    return "\n".join(hits) if hits else "No matches found."


def _parse_line_bound(raw: Any, default: int, field_name: str) -> int:
    """Parse an integer line-bound argument strictly (rejecting booleans/strings)."""
    if raw is None:
        return default
    if isinstance(raw, bool):
        raise ValueError(f"{field_name} must be an integer")
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str) and raw.strip().lstrip("+-").isdigit():
        return int(raw.strip())
    raise ValueError(f"{field_name} must be an integer")


def _tool_read_file(args: Dict[str, Any], *, root: Path) -> str:
    """Read a line-bounded UTF-8 slice from a file inside sandbox root (race-free)."""
    rel = str(args.get("path") or "").strip()
    if not rel:
        raise ValueError("read_file requires 'path'")

    start_line = _parse_line_bound(args.get("start_line"), 1, "start_line")
    end_line = _parse_line_bound(args.get("end_line"), max(1, start_line) + 119, "end_line")
    if start_line < 1:
        start_line = 1
    if end_line < start_line:
        end_line = start_line
    # Bound reads to 200 lines max per tool call.
    if (end_line - start_line + 1) > 200:
        end_line = start_line + 199

    if not _supports_dir_fd_sandbox():  # pragma: no cover - non-POSIX fallback
        target = _resolve_sandbox_path(root, rel)
        if not target.exists():
            raise FileNotFoundError(f"File not found: {rel}")
        if not target.is_file():
            raise IsADirectoryError(f"Not a file: {rel}")
        if target.stat().st_size > _MAX_READ_FILE_BYTES:
            raise ValueError(f"File exceeds safe read limit (4 MiB): {rel}")
        text = target.read_text(encoding="utf-8")
        lines = text.splitlines()
        slice_lines = lines[start_line - 1 : end_line]
        numbered = [f"{lineno}: {line}" for lineno, line in enumerate(slice_lines, start_line)]
        return "\n".join(numbered) if numbered else "(empty)"

    file_fd, _, _ = _open_sandbox_fd(root, rel, expect_dir=False)
    try:
        st = os.fstat(file_fd)
    except BaseException:
        os.close(file_fd)
        raise
    if st.st_size > _MAX_READ_FILE_BYTES:
        os.close(file_fd)
        raise ValueError(f"File exceeds safe read limit (4 MiB): {rel}")

    numbered: List[str] = []
    with os.fdopen(file_fd, "r", encoding="utf-8") as fh:
        for lineno, raw_line in enumerate(fh, 1):
            if lineno < start_line:
                continue
            if lineno > end_line:
                break
            numbered.append(f"{lineno}: {raw_line.rstrip(chr(10)).rstrip(chr(13))}")
    return "\n".join(numbered) if numbered else "(empty)"


def execute_local_tool(name: str, arguments: Dict[str, Any], *, root: Path) -> str:
    """Execute one sandboxed read-only local tool and return string output."""
    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be a dictionary")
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
    """Extract <tool_call>, XML, Gemma4, fenced JSON, or <|python_tag|> calls from text."""
    _, visible = split_reasoning_and_content(text)
    target = visible if visible else text
    return parse_all_tool_calls(target, allowed_names=TOOL_NAMES)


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
                name = str(fn.get("name") or "").strip()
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
                "name": slot["name"].strip(),
                "arguments": args if isinstance(args, dict) else {},
            })
        return raw_text.strip(), resolved_calls

    return parse_tool_calls_from_text(raw_text)
