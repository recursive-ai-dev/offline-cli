"""Session store: session file inspection, filtering, and payload validation helpers."""

import copy
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ._atomic import atomic_write_text, get_backup_path


_BRANCH_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 seconds precision."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _validate_branch_name(name: str) -> str:
    """Validate and normalize a conversation branch name."""
    cleaned = name.strip()
    if not cleaned or not _BRANCH_NAME_RE.match(cleaned):
        raise ValueError(
            "Branch name must start with a letter/digit and use only A-Z, a-z, 0-9, '.', '_', '-'"
        )
    return cleaned


def _normalize_tags(tags: Iterable[str]) -> List[str]:
    """Normalize and deduplicate tag names preserving order."""
    seen: set[str] = set()
    result: List[str] = []
    for raw in tags:
        cleaned = str(raw).strip().lower().lstrip("#")
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result


def _is_valid_session_json(raw_text: str) -> bool:
    """Return True if raw_text is valid JSON representing a session dict with messages."""
    try:
        data = json.loads(raw_text)
    except Exception:
        return False
    return isinstance(data, dict) and isinstance(data.get("messages"), list)


def _reconcile_messages_and_system(
    raw_messages: List[dict],
    raw_system: Optional[str],
) -> Tuple[List[dict], Optional[str]]:
    """Keep leading system message and system_prompt strictly synchronized without silent loss."""
    messages = [{"role": str(m["role"]), "content": str(m["content"])} for m in raw_messages]
    clean_sys = raw_system.strip() if isinstance(raw_system, str) and raw_system.strip() else None

    if messages and messages[0].get("role") == "system":
        lead_sys = messages[0].get("content", "").strip()
        if lead_sys:
            messages[0]["content"] = lead_sys
            return messages, lead_sys
        messages.pop(0)

    if clean_sys:
        messages.insert(0, {"role": "system", "content": clean_sys})
        return messages, clean_sys
    return messages, None


def inspect_session_file(path: Path) -> Optional[Dict[str, Any]]:
    """Read session JSON metadata and short preview without loading a model."""
    corrupted = False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        data = None
        corrupted = True

    if not isinstance(data, dict) or not isinstance(data.get("messages"), list):
        corrupted = True
        bak_path = get_backup_path(path)
        if bak_path.is_file():
            try:
                bak_data = json.loads(bak_path.read_text(encoding="utf-8"))
                if isinstance(bak_data, dict) and isinstance(bak_data.get("messages"), list):
                    data = bak_data
                else:
                    return None
            except Exception:
                return None
        else:
            return None

    messages = [
        m
        for m in data["messages"]
        if isinstance(m, dict) and "role" in m and "content" in m
    ]
    non_system = [m for m in messages if m.get("role") != "system"]
    preview_src = ""
    if non_system:
        first_msg = str(non_system[0].get("content", "")).strip()
        preview_src = " ".join(first_msg.split())
    if len(preview_src) > 64:
        preview_src = preview_src[:61] + "..."

    model_path_raw = data.get("model_path")
    model_name = (
        str(data.get("model_name")).strip()
        if isinstance(data.get("model_name"), str) and data.get("model_name").strip()
        else (Path(model_path_raw).name if isinstance(model_path_raw, str) and model_path_raw else "unknown")
    )
    tags = (
        _normalize_tags(t for t in data["tags"] if isinstance(t, str))
        if isinstance(data.get("tags"), list)
        else []
    )
    raw_branches = data.get("branches")
    branch_names = (
        list(raw_branches.keys())
        if isinstance(raw_branches, dict) and raw_branches
        else [str(data.get("current_branch") or "main")]
    )
    updated_at = str(data.get("updated_at") or "")
    created_at = str(data.get("created_at") or "")
    if not updated_at and path.exists():
        updated_at = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat(
            timespec="seconds"
        )

    all_text_parts = [path.stem, model_name, *tags, *branch_names]
    for m in messages:
        all_text_parts.append(str(m.get("content", "")))
    if isinstance(raw_branches, dict):
        for b_data in raw_branches.values():
            if isinstance(b_data, dict) and isinstance(b_data.get("messages"), list):
                for m in b_data["messages"]:
                    if isinstance(m, dict):
                        all_text_parts.append(str(m.get("content", "")))

    return {
        "stem": path.stem,
        "path": path,
        "model_name": model_name,
        "created_at": created_at,
        "updated_at": updated_at,
        "tags": tags,
        "pinned": bool(data.get("pinned")),
        "current_branch": str(data.get("current_branch") or "main"),
        "branch_names": branch_names,
        "message_count": len(messages),
        "preview": preview_src or "(empty)",
        "searchable": "\n".join(all_text_parts).lower(),
        "recovered_from_backup": corrupted,
    }


def filter_sessions(sessions: List[Dict[str, Any]], query: str) -> List[Dict[str, Any]]:
    """Filter inspected session records by query (supports ``tag:<t>`` and ``model:<m>``)."""
    cleaned = query.strip().lower()
    if not cleaned:
        return sessions

    terms = cleaned.split()
    matched: List[Dict[str, Any]] = []
    for sess in sessions:
        ok = True
        for term in terms:
            if term.startswith("tag:"):
                wanted_tag = term[4:].lstrip("#")
                if wanted_tag and wanted_tag not in sess["tags"]:
                    ok = False
                    break
            elif term.startswith("model:"):
                wanted_model = term[6:]
                if wanted_model and wanted_model not in sess["model_name"].lower():
                    ok = False
                    break
            elif term not in sess["searchable"]:
                ok = False
                break
        if ok:
            matched.append(sess)
    return matched



class SessionStoreMixin:
    """Branch/record management shared by ChatSession."""

    @staticmethod
    def _make_branch_record(
        *,
        messages: List[dict],
        system_prompt: Optional[str],
        char_prompt: Optional[str],
        parent: Optional[str],
        created_at: str,
        updated_at: str,
        pending_attachments: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Create a deeply-isolated branch snapshot dict."""
        return {
            "messages": copy.deepcopy([dict(m) for m in messages]),
            "system_prompt": system_prompt,
            "char_prompt": char_prompt,
            "parent": parent,
            "created_at": created_at,
            "updated_at": updated_at,
            "pending_attachments": copy.deepcopy(list(pending_attachments or [])),
        }

    def _sync_active_branch(self, *, touch: bool = False) -> None:
        """Persist current messages/prompts/attachments into the active branch entry."""
        if not hasattr(self, "branches"):
            return
        now = _utc_now_iso()
        if touch:
            self.updated_at = now
        existing = self.branches.get(self.current_branch, {})
        self.branches[self.current_branch] = self._make_branch_record(
            messages=self.messages,
            system_prompt=self.system_prompt,
            char_prompt=self.char_prompt,
            parent=existing.get("parent"),
            created_at=str(existing.get("created_at") or self.created_at),
            updated_at=now if touch else str(existing.get("updated_at") or self.updated_at),
            pending_attachments=getattr(self, "pending_attachments", []),
        )

    def fork_branch(self, name: str) -> str:
        """Fork the current conversation thread into a new isolated branch and switch to it."""
        target = _validate_branch_name(name)
        self._sync_active_branch()
        if target in self.branches:
            raise ValueError(f"Branch '{target}' already exists")
        now = _utc_now_iso()
        parent = self.current_branch
        self.branches[target] = self._make_branch_record(
            messages=self.messages,
            system_prompt=self.system_prompt,
            char_prompt=self.char_prompt,
            parent=parent,
            created_at=now,
            updated_at=now,
            pending_attachments=[],
        )
        self.current_branch = target
        self.messages = copy.deepcopy(self.branches[target]["messages"])
        self.pending_attachments = []
        self.last_context_notice = None
        self.last_prompt_notice = None
        self.last_stats = None
        self.last_rag_sources = []
        self._turn_rag_prompt = None
        self._turn_rag_query = None
        self.updated_at = now
        return target

    def switch_branch(self, name: str) -> Dict[str, Any]:
        """Switch active conversation thread to another saved branch with strict state isolation."""
        target = _validate_branch_name(name)
        self._sync_active_branch()
        if target not in self.branches:
            available = ", ".join(self.branches.keys())
            raise ValueError(f"Branch '{target}' not found. Available: {available}")

        if target != self.current_branch:
            branch_data = self.branches[target]
            self.current_branch = target
            reconciled_msgs, reconciled_sys = _reconcile_messages_and_system(
                branch_data.get("messages", []),
                branch_data.get("system_prompt"),
            )
            self.messages = copy.deepcopy(reconciled_msgs)
            self.system_prompt = reconciled_sys
            self.char_prompt = branch_data.get("char_prompt")
            self.pending_attachments = copy.deepcopy(
                list(branch_data.get("pending_attachments") or [])
            )
            self.last_context_notice = None
            self.last_prompt_notice = None
            self.last_stats = None
            self.last_rag_sources = []
            self._turn_rag_prompt = None
            self._turn_rag_query = None
            self._reset_native_kv_cache()

        return {
            "branch": self.current_branch,
            "messages": len(self.messages),
            "system_prompt": self.system_prompt,
            "char_prompt": self.char_prompt,
        }

    def rename_branch(self, name: str, new_name: str) -> str:
        """Rename a branch and reparent any children onto the new name."""
        old = _validate_branch_name(name)
        new = _validate_branch_name(new_name)
        self._sync_active_branch()
        if old not in self.branches:
            raise ValueError(f"Branch '{old}' not found")
        if new == old:
            return new
        if new in self.branches:
            raise ValueError(f"Branch '{new}' already exists")

        record = self.branches.pop(old)
        for branch in self.branches.values():
            if branch.get("parent") == old:
                branch["parent"] = new
        now = _utc_now_iso()
        record["updated_at"] = now
        self.branches[new] = record
        if self.current_branch == old:
            self.current_branch = new
        self.updated_at = now
        return new

    def delete_branch(self, name: str) -> str:
        """Delete a non-active branch, reparenting its children onto its parent."""
        target = _validate_branch_name(name)
        self._sync_active_branch()
        if target == self.current_branch:
            raise ValueError(f"Cannot delete the active branch '{target}'")
        if target not in self.branches:
            raise ValueError(f"Branch '{target}' not found")

        parent = self.branches[target].get("parent")
        for branch in self.branches.values():
            if branch.get("parent") == target:
                branch["parent"] = parent
        del self.branches[target]
        self.updated_at = _utc_now_iso()
        return target

    def list_branches(self) -> List[Dict[str, Any]]:
        """List all branches in this session with metadata and preview."""
        self._sync_active_branch()
        items: List[Dict[str, Any]] = []
        for name, data in self.branches.items():
            msgs = data.get("messages", [])
            non_sys = [m for m in msgs if m.get("role") != "system"]
            preview = ""
            if non_sys:
                preview = " ".join(str(non_sys[-1].get("content", "")).split())
                if len(preview) > 60:
                    preview = preview[:57] + "..."
            items.append({
                "name": name,
                "active": name == self.current_branch,
                "message_count": len(msgs),
                "parent": data.get("parent"),
                "created_at": data.get("created_at", ""),
                "updated_at": data.get("updated_at", ""),
                "preview": preview or "(empty)",
            })
        return items

    def to_dict(self) -> dict:
        """Serialize session state to a JSON-compatible dictionary."""
        self._ensure_system_message()
        self._sync_active_branch()
        return {
            "version": 2,
            "model_name": Path(self.model_path).name,
            "model_path": self.model_path,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "tags": list(self.tags),
            "pinned": bool(self.pinned),
            "current_branch": self.current_branch,
            "ctx_size": self.ctx_size,
            "ctx_policy": self.ctx_policy,
            "ctx_warn_pct": self.ctx_warn_pct,
            "threads": self.threads,
            "threads_batch": self.threads_batch,
            "batch_size": self.batch_size,
            "ubatch_size": self.ubatch_size,
            "kv_type": self.kv_type,
            "mlock": self.mlock,
            "flash_attn": self.flash_attn,
            "numa": self.numa,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p,
            "repeat_penalty": self.repeat_penalty,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
            "chat_format": self.chat_format,
            "show_speed": self.show_speed,
            "markdown": self.markdown,
            "preset": self.active_preset,
            "system_prompt": self.system_prompt,
            "char_prompt": self.char_prompt,
            "pending_attachments": copy.deepcopy(list(self.pending_attachments)),
            "rag_index": self.rag_index,
            "rag_enabled": self.rag_enabled,
            "rag_top_k": self.rag_top_k,
            "rag_embed_model": self.rag_embed_model,
            "tools_enabled": self.tools_enabled,
            "tools_root": str(self.tools_root),
            "stats": {
                "total_turns": self.total_turns,
                "total_completion_tokens": self.total_completion_tokens,
                "total_gen_time_s": self.total_gen_time_s,
            },
            "messages": copy.deepcopy([dict(m) for m in self.messages]),
            "branches": {
                name: {
                    "messages": copy.deepcopy([dict(m) for m in b.get("messages", [])]),
                    "system_prompt": b.get("system_prompt"),
                    "char_prompt": b.get("char_prompt"),
                    "parent": b.get("parent"),
                    "created_at": b.get("created_at", self.created_at),
                    "updated_at": b.get("updated_at", self.updated_at),
                    "pending_attachments": copy.deepcopy(
                        list(b.get("pending_attachments") or [])
                    ),
                }
                for name, b in self.branches.items()
            },
        }

    def to_markdown(self, *, include_branches: bool = False) -> str:
        """Format conversation history as readable Markdown, optionally with all branches."""
        lines = [
            f"# clichat Session ({Path(self.model_path).name})",
            "",
            f"- Context Size: {self.ctx_size}",
            f"- Branch: {self.current_branch}",
        ]
        if self.tags:
            lines.append(f"- Tags: {', '.join(self.tags)}")
        if self.system_prompt:
            lines.append(f"- System Prompt: {self.system_prompt}")
        if self.char_prompt:
            lines.append(f"- Character Prompt: {self.char_prompt}")
        lines.append("")

        for msg in self.messages:
            role = msg.get("role", "unknown").capitalize()
            content = msg.get("content", "")
            lines.append(f"## {role}")
            lines.append("")
            lines.append(content)
            lines.append("")

        if include_branches:
            self._sync_active_branch()
            for name in sorted(self.branches):
                if name == self.current_branch:
                    continue
                branch = self.branches[name]
                lines.extend(["", f"# Branch: {name}", ""])
                parent = branch.get("parent")
                lines.append(f"- Parent: {parent or '(none)'}")
                lines.append("")
                for msg in branch.get("messages", []):
                    role = msg.get("role", "unknown").capitalize()
                    content = msg.get("content", "")
                    lines.append(f"## {role}")
                    lines.append("")
                    lines.append(content)
                    lines.append("")
        return "\n".join(lines)

    def save_session(self, path: Path, *, backup: Optional[bool] = None) -> None:
        """Atomically save session to JSON (with .bak backup), or export Markdown if .md."""
        is_md = path.suffix.lower() == ".md"
        payload = (
            self.to_markdown()
            if is_md
            else json.dumps(self.to_dict(), indent=2, ensure_ascii=False)
        )
        use_backup = (not is_md) if backup is None else bool(backup)
        atomic_write_text(
            path,
            payload,
            encoding="utf-8",
            backup=use_backup,
            validate_backup_fn=None if is_md else _is_valid_session_json,
        )

    def _read_session_payload(self, path: Path) -> Tuple[dict, bool]:
        """Load and validate JSON session dict from path, recovering from .bak if corrupted."""
        primary_err: Optional[Exception] = None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("messages"), list):
                return data, False
            primary_err = ValueError("Invalid session file format")
        except Exception as exc:
            primary_err = exc

        bak_path = get_backup_path(path)
        if bak_path.is_file():
            try:
                bak_data = json.loads(bak_path.read_text(encoding="utf-8"))
                if isinstance(bak_data, dict) and isinstance(bak_data.get("messages"), list):
                    return bak_data, True
            except Exception:
                pass

        assert primary_err is not None
        raise primary_err
