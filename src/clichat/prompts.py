"""Prompt profiles, character cards (YAML/Markdown/JSON), and inline file attachments."""

import json
import math
import os
import re
import stat
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import yaml  # type: ignore[import-not-found]
except ModuleNotFoundError:  # pragma: no cover
    yaml = None  # type: ignore[assignment]

from ._paths import prompts_dir as _default_prompts_dir

PROMPT_DIR = _default_prompts_dir()
# Ordered tuple (not a set): resolution iterates this for direct candidates,
# and set order varies per process (PYTHONHASHSEED), which made @name
# resolution nondeterministic when several extensions existed.
PROMPT_EXTENSIONS = (".md", ".markdown", ".txt", ".yaml", ".yml", ".json")
MAX_ATTACHMENT_BYTES = 4 * 1024 * 1024

_LINE_RANGE_RE = re.compile(r"^(.+?):(\d+)(?:-(\d+))?$")
_INLINE_AT_RE = re.compile(r'(^|\s)@(?:"([^"]+)"|\'([^\']+)\'|([^\s]+))')
_FRONTMATTER_RE = re.compile(r"^---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n(.*))?$", re.DOTALL)

_SAMPLING_ALIASES = {
    "temp": "temperature",
    "temperature": "temperature",
    "top_p": "top_p",
    "top-p": "top_p",
    "top_k": "top_k",
    "top-k": "top_k",
    "min_p": "min_p",
    "min-p": "min_p",
    "rp": "repeat_penalty",
    "rep_pen": "repeat_penalty",
    "repeat_penalty": "repeat_penalty",
    "repeat-penalty": "repeat_penalty",
    "max_tokens": "max_tokens",
    "max-tokens": "max_tokens",
    "max_gen_tokens": "max_tokens",
    "seed": "seed",
}


def get_prompt_dir(prompt_dir: Optional[Path] = None) -> Path:
    """Return active prompt profile directory, honoring CLICHAT_PROMPT_DIR if set."""
    if prompt_dir is not None:
        return prompt_dir.expanduser()
    env_dir = os.environ.get("CLICHAT_PROMPT_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    # Call-time resolution (CLICHAT_HOME/XDG may be set after import);
    # PROMPT_DIR remains an import-time snapshot for compatibility.
    return _default_prompts_dir()


def list_prompt_profiles(prompt_dir: Optional[Path] = None) -> List[Path]:
    """List discoverable prompt/character card files in prompt_dir."""
    root = get_prompt_dir(prompt_dir)
    if not root.is_dir():
        return []
    resolved_root = root.resolve()
    files = [
        p
        for p in root.rglob("*")
        if p.is_file()
        and p.suffix.lower() in PROMPT_EXTENSIONS
        and p.resolve().is_relative_to(resolved_root)
    ]
    files.sort(key=lambda p: str(p.relative_to(root)).lower())
    return files


def profile_display_name(path: Path, prompt_dir: Optional[Path] = None) -> str:
    """Return relative name without extension when unique/inside prompt_dir."""
    root = get_prompt_dir(prompt_dir)
    try:
        rel = path.relative_to(root)
        return str(rel.with_suffix("")) if rel.parent != Path(".") else rel.stem
    except ValueError:
        return path.stem


def resolve_prompt_profile(name: str, prompt_dir: Optional[Path] = None) -> Path:
    """Resolve an @name or profile name strictly inside prompt_dir."""
    root = get_prompt_dir(prompt_dir)
    resolved_root = root.resolve()
    cleaned = name.strip()
    if cleaned.startswith("@"):
        cleaned = cleaned[1:].strip()
    if not cleaned:
        raise ValueError("Prompt profile name cannot be empty")
    if Path(cleaned).is_absolute() or ".." in Path(cleaned).parts:
        raise PermissionError(f"Prompt profile path escapes prompt directory: {cleaned}")

    # Direct relative path inside prompt_dir: collect every existing
    # candidate so foo.md + foo.json is reported ambiguous instead of
    # silently picking whichever the filesystem/set order yields first.
    direct_candidates = [root / cleaned]
    for ext in PROMPT_EXTENSIONS:
        direct_candidates.append(root / f"{cleaned}{ext}")
    existing_direct = [cand for cand in direct_candidates if cand.is_file()]
    if len(existing_direct) > 1:
        raise ValueError(
            f"Ambiguous prompt profile '{cleaned}'; include extension or subdirectory"
        )
    if existing_direct:
        cand = existing_direct[0]
        if not cand.resolve().is_relative_to(resolved_root):
            raise PermissionError(f"Prompt profile path escapes prompt directory: {cleaned}")
        return cand

    profiles = list_prompt_profiles(root)
    if not profiles:
        raise FileNotFoundError(
            f"Prompt profile '{cleaned}' not found (no profiles in {root})"
        )

    def _matches(p: Path, *, ci: bool) -> bool:
        rel = str(p.relative_to(root))
        rel_no_ext = str(p.relative_to(root).with_suffix(""))
        candidates = (rel, rel_no_ext, p.name, p.stem)
        if ci:
            low = cleaned.lower()
            return any(c.lower() == low for c in candidates)
        return cleaned in candidates

    exact = [p for p in profiles if _matches(p, ci=False)]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        raise ValueError(
            f"Ambiguous prompt profile '{cleaned}'; include extension or subdirectory"
        )

    ci_hits = [p for p in profiles if _matches(p, ci=True)]
    if len(ci_hits) == 1:
        return ci_hits[0]
    if len(ci_hits) > 1:
        raise ValueError(
            f"Ambiguous prompt profile '{cleaned}'; include extension or subdirectory"
        )

    raise FileNotFoundError(f"Prompt profile not found: {cleaned}")


def _extract_sampling_dict(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Extract normalized sampling overrides from a card or metadata dictionary."""
    sampling: Dict[str, Any] = {}
    sources = [raw]
    for subkey in ("sampling", "params", "parameters"):
        sub = raw.get(subkey)
        if isinstance(sub, dict):
            sources.append(sub)
    ext = raw.get("extensions")
    if isinstance(ext, dict) and isinstance(ext.get("sampling"), dict):
        sources.append(ext["sampling"])

    for src in sources:
        for k, v in src.items():
            norm_k = _SAMPLING_ALIASES.get(str(k).strip().lower())
            if not norm_k or v is None or isinstance(v, bool):
                continue
            if norm_k in ("temperature", "top_p", "min_p", "repeat_penalty"):
                if isinstance(v, (int, float)) and math.isfinite(float(v)):
                    # Drop out-of-range card values (nan/inf, top_p=99, ...)
                    # instead of feeding them into session setters post-load.
                    ranges = {
                        "temperature": (0.0, 2.0),
                        "top_p": (0.0, 1.0),
                        "min_p": (0.0, 1.0),
                        "repeat_penalty": (0.0, None),
                    }
                    low, high = ranges[norm_k]
                    if low <= float(v) and (high is None or float(v) <= high):
                        sampling[norm_k] = float(v)
            elif norm_k in ("top_k", "seed"):
                if isinstance(v, int) and not isinstance(v, bool):
                    if norm_k == "top_k" and v < 0:
                        continue
                    if norm_k == "seed" and not (-1 <= v <= 2_147_483_647):
                        continue
                    sampling[norm_k] = int(v)
            elif norm_k == "max_tokens":
                if isinstance(v, int):
                    sampling[norm_k] = int(v) if v > 0 else None
    return sampling


def _parse_yaml_mapping(raw_yaml: str) -> Dict[str, Any]:
    """Parse YAML text via PyYAML if installed, or minimal key: value fallback."""
    if yaml is not None:
        loaded = yaml.safe_load(raw_yaml)
        if loaded is None:
            return {}
        if not isinstance(loaded, dict):
            raise ValueError("YAML prompt card must define a mapping")
        return loaded

    result: Dict[str, Any] = {}
    for line in raw_yaml.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        k, v = stripped.split(":", 1)
        val_str = v.strip().strip('"').strip("'")
        if val_str.isascii() and val_str.isdigit():
            result[k.strip()] = int(val_str)
        else:
            try:
                result[k.strip()] = float(val_str)
            except ValueError:
                result[k.strip()] = val_str
    return result


def _clean_opt_str(value: Any) -> Optional[str]:
    """Return stripped non-empty string or None."""
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned if cleaned else None
    return None


def _card_from_mapping(
    raw: Dict[str, Any],
    *,
    body: Optional[str] = None,
    fmt: str,
    path: Path,
) -> Dict[str, Any]:
    """Normalize a YAML/frontmatter/JSON character card mapping."""
    payload = raw.get("data") if isinstance(raw.get("data"), dict) else raw

    name = _clean_opt_str(payload.get("name") or payload.get("char_name"))
    sys_prompt = _clean_opt_str(payload.get("system_prompt") or payload.get("system"))
    greeting = _clean_opt_str(payload.get("greeting") or payload.get("first_mes"))

    explicit_char = _clean_opt_str(payload.get("char_prompt") or payload.get("char"))
    persona_parts: List[str] = []
    if explicit_char:
        persona_parts.append(explicit_char)
    else:
        for field_key, prefix in (
            ("persona", None),
            ("description", None),
            ("personality", "Personality"),
            ("scenario", "Scenario"),
        ):
            val = _clean_opt_str(payload.get(field_key))
            if val:
                persona_parts.append(f"{prefix}: {val}" if prefix else val)
    char_prompt = "\n\n".join(persona_parts) if persona_parts else None

    if name and char_prompt and not explicit_char and not char_prompt.startswith(name):
        char_prompt = f"Character: {name}\n{char_prompt}"

    cleaned_body = _clean_opt_str(body)
    content = _clean_opt_str(payload.get("content") or payload.get("prompt")) or cleaned_body
    if cleaned_body and sys_prompt and not char_prompt:
        char_prompt = cleaned_body

    return {
        "name": name,
        "system_prompt": sys_prompt,
        "char_prompt": char_prompt,
        "greeting": greeting,
        "content": content or char_prompt or sys_prompt,
        "sampling": _extract_sampling_dict(payload),
        "format": fmt,
        "path": str(path),
    }


def parse_prompt_card(file_path: Path) -> Dict[str, Any]:
    """Parse a plain text, Markdown frontmatter, YAML, or JSON character/prompt card."""
    expanded = file_path.expanduser()
    if not expanded.exists():
        raise FileNotFoundError(f"File not found: {expanded}")
    if not expanded.is_file():
        raise IsADirectoryError(f"Not a file: {expanded}")

    # Bounded read (4 MiB, regular-file + binary guards) like attachments;
    # card files are user data but must not be unbounded reads.
    raw_text = read_bounded_text_file(expanded, label=str(expanded))
    if not raw_text.strip():
        raise ValueError("File is empty")

    suffix = expanded.suffix.lower()
    if suffix == ".json":
        try:
            data = json.loads(raw_text)
        except Exception as e:
            raise ValueError(f"Invalid JSON card in {expanded.name}: {e}") from e
        if not isinstance(data, dict):
            raise ValueError(f"JSON card in {expanded.name} must be an object")
        card = _card_from_mapping(data, fmt="json_card", path=expanded)
        if not card["content"] and not card["system_prompt"] and not card["char_prompt"]:
            raise ValueError(f"JSON card in {expanded.name} contains no prompt fields")
        return card

    if suffix in (".yaml", ".yml"):
        data = _parse_yaml_mapping(raw_text)
        card = _card_from_mapping(data, fmt="yaml", path=expanded)
        if not card["content"] and not card["system_prompt"] and not card["char_prompt"]:
            raise ValueError(f"YAML card in {expanded.name} contains no prompt fields")
        return card

    fm_match = _FRONTMATTER_RE.match(raw_text)
    if fm_match:
        meta = _parse_yaml_mapping(fm_match.group(1))
        body = fm_match.group(2) or ""
        card = _card_from_mapping(meta, body=body, fmt="frontmatter", path=expanded)
        if not card["content"] and not card["system_prompt"] and not card["char_prompt"]:
            raise ValueError(f"Frontmatter card in {expanded.name} contains no prompt content")
        return card

    cleaned = raw_text.strip()
    return {
        "name": expanded.stem,
        "system_prompt": None,
        "char_prompt": None,
        "greeting": None,
        "content": cleaned,
        "sampling": {},
        "format": "text",
        "path": str(expanded),
    }


def _resolve_attachment_path(raw: str, base_dir: Optional[Path]) -> Path:
    """Expand ``~`` and resolve relative paths against ``base_dir`` when supplied."""
    path = Path(raw).expanduser()
    if not path.is_absolute() and base_dir is not None:
        return base_dir / path
    return path


def read_bounded_text_file(
    path: Path,
    *,
    max_bytes: int = MAX_ATTACHMENT_BYTES,
    label: Optional[str] = None,
) -> str:
    """Safely read a regular UTF-8 text file with size, FIFO/device, and binary guards."""
    disp = label or str(path)
    open_flags = (
        os.O_RDONLY
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_BINARY", 0)
    )
    fd = os.open(path, open_flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise PermissionError(f"Attachment path is not a regular file: {disp}")
        if st.st_size > max_bytes:
            limit_mib = max(1, max_bytes // (1024 * 1024))
            raise ValueError(f"Attachment exceeds {limit_mib} MiB size limit: {disp}")

        chunks: List[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, min(65536, max_bytes + 1 - total))
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                limit_mib = max(1, max_bytes // (1024 * 1024))
                raise ValueError(f"Attachment exceeds {limit_mib} MiB size limit: {disp}")
            chunks.append(chunk)
    finally:
        os.close(fd)

    raw_bytes = b"".join(chunks)
    if b"\x00" in raw_bytes:
        raise ValueError(f"Attachment appears to be a binary file: {disp}")
    return raw_bytes.decode("utf-8")


def parse_file_reference(
    spec: str, *, base_dir: Optional[Path] = None
) -> Tuple[Path, Optional[int], Optional[int]]:
    """Parse ``path[:start[-end]]`` into (Path, start_line, end_line).

    If ``base_dir`` is provided, relative paths are resolved against it instead of CWD.
    """
    cleaned = spec.strip()
    if not cleaned:
        raise ValueError("Attachment path cannot be empty")

    if "\x00" in cleaned:
        raise ValueError("Attachment path contains null byte")

    candidate = _resolve_attachment_path(cleaned, base_dir)
    if candidate.exists():
        return candidate, None, None

    range_match = _LINE_RANGE_RE.match(cleaned)
    if range_match:
        path_part = range_match.group(1)
        start_line = int(range_match.group(2))
        end_line = int(range_match.group(3)) if range_match.group(3) else start_line
        if start_line <= 0 or end_line < start_line:
            raise ValueError(f"Invalid line range in '{spec}'")
        path_obj = _resolve_attachment_path(path_part, base_dir)
        return path_obj, start_line, end_line

    return candidate, None, None


def read_attachment(
    spec: str, *, base_dir: Optional[Path] = None
) -> Dict[str, Any]:
    """Read a local file or line-range snippet for injection into a chat message."""
    file_path, start_line, end_line = parse_file_reference(spec, base_dir=base_dir)
    try:
        text = read_bounded_text_file(file_path, label=spec)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Attached file not found: {spec}") from exc

    all_lines = text.splitlines()
    if start_line is not None and end_line is not None:
        selected = all_lines[start_line - 1 : end_line]
        snippet = "\n".join(selected)
        label = (
            f"{spec}"
            if ":" in spec
            else f"{file_path}:{start_line}-{end_line}"
        )
        line_count = len(selected)
    else:
        snippet = text.rstrip("\n")
        label = spec.strip()
        line_count = len(all_lines)

    return {
        "label": label,
        "path": str(file_path),
        "content": snippet,
        "lines": line_count,
        "chars": len(snippet),
    }


def _looks_like_explicit_path(token: str) -> bool:
    """Return True if token explicitly starts like a filesystem path."""
    return token.startswith(("/", "./", "../", "~/")) or "\\" in token


def _resolve_inline_token(
    raw_token: str, *, base_dir: Optional[Path] = None
) -> Optional[Dict[str, Any]]:
    """Try resolving an inline @token to a local file/snippet attachment."""
    candidates = [raw_token]
    stripped = raw_token.rstrip(",;.)]}")
    if stripped and stripped != raw_token:
        candidates.append(stripped)

    for cand in candidates:
        try:
            path_obj, _, _ = parse_file_reference(cand, base_dir=base_dir)
        except ValueError:
            continue
        if path_obj.exists():
            if path_obj.is_file():
                return read_attachment(cand, base_dir=base_dir)
            if _looks_like_explicit_path(raw_token):
                raise PermissionError(f"Attachment path is not a regular file: {raw_token}")

    if _looks_like_explicit_path(raw_token):
        raise FileNotFoundError(f"Attached file not found: {raw_token}")
    return None


def inject_attachments_into_message(
    user_text: str,
    pending_attachments: Optional[List[Dict[str, Any]]] = None,
    *,
    base_dir: Optional[Path] = None,
) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Expand inline ``@path/to/file`` references and prepend queued attachments.

    Only ``@token`` references that resolve to an existing file (or start with an
    explicit path prefix ``./``, ``../``, ``/``, ``~/``) are treated as file
    injections; emails and plain ``@mentions`` are preserved untouched.

    If ``base_dir`` is provided, relative paths are resolved against it instead of CWD.
    """
    injected: List[Dict[str, Any]] = list(pending_attachments or [])
    seen_labels = {a["label"] for a in injected}

    def _replace_match(match: re.Match[str]) -> str:
        ws = match.group(1)
        token = match.group(2) or match.group(3) or match.group(4) or ""
        attachment = _resolve_inline_token(token, base_dir=base_dir)
        if attachment is None:
            return match.group(0)

        if attachment["label"] not in seen_labels:
            injected.append(attachment)
            seen_labels.add(attachment["label"])

        # Keep trailing punctuation if we trimmed it to match the file.
        trailing = token[len(attachment["label"]) :]
        return f"{ws}{attachment['label']}{trailing}"

    rewritten_body = _INLINE_AT_RE.sub(_replace_match, user_text).strip()
    if not injected:
        return user_text, []

    blocks = [f"[File: {item['label']}]\n{item['content']}" for item in injected]
    if rewritten_body and rewritten_body not in seen_labels:
        blocks.append(rewritten_body)

    return "\n\n".join(blocks), injected
