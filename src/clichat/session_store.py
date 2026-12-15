"""Session store: session file inspection, filtering, and payload validation helpers."""

import copy
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from . import runtime_settings as _runtime_settings
from ._atomic import atomic_write_text, get_backup_path
from .models import _is_runnable_gguf
from .runtime_settings import (
    CTX_POLICIES,
    _is_finite_number,
    _is_strict_int,
    _normalize_numa,
    _resolve_flash_attn,
)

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


def _normalize_persisted_message(item: Any) -> Dict[str, Any]:
    """Validate/normalize one persisted message, preserving tool fields.

    Keeps only ``role``/``content`` plus well-formed ``tool_calls`` (assistant)
    and ``tool_call_id``/``name`` (tool) so persisted tool transcripts survive
    save/load intact; private ``_clichat_*`` keys from untrusted files are
    dropped. ``content=None`` (native tool-call assistants) becomes ``""``.
    """
    if not isinstance(item, dict) or "role" not in item:
        raise ValueError("Invalid message entry in session file")
    if "content" not in item and "tool_calls" not in item:
        raise ValueError("Invalid message entry in session file")
    role = item["role"]
    if not isinstance(role, str) or role not in ("system", "user", "assistant", "tool"):
        raise ValueError(f"Invalid message role in session file: {role!r}")
    content = item.get("content")
    if content is None:
        content_text = ""
    elif isinstance(content, str):
        content_text = content
    elif isinstance(content, list):
        # Structured content parts: keep only textual parts, in order.
        parts: List[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
            else:
                raise ValueError("Invalid structured content part in session file")
        content_text = "".join(parts)
    else:
        raise ValueError("Invalid message content type in session file")
    msg: Dict[str, Any] = {
        "role": role,
        "content": content_text,
    }

    raw_calls = item.get("tool_calls")
    if isinstance(raw_calls, list):
        calls: List[Dict[str, Any]] = []
        for i, tc in enumerate(raw_calls):
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
            name = str(fn.get("name") or tc.get("name") or "").strip()
            if not name:
                continue
            args = fn.get("arguments", tc.get("arguments"))
            if isinstance(args, str):
                args_str = args or "{}"
            elif isinstance(args, dict):
                try:
                    args_str = json.dumps(args)
                except (TypeError, ValueError):
                    continue
            elif args is None:
                args_str = "{}"
            else:
                continue
            calls.append({
                "id": str(tc.get("id") or f"call_{i + 1}"),
                "type": "function",
                "function": {"name": name, "arguments": args_str},
            })
        if calls:
            msg["tool_calls"] = calls

    if role == "tool":
        if isinstance(item.get("tool_call_id"), str) and item["tool_call_id"]:
            msg["tool_call_id"] = item["tool_call_id"]
        if isinstance(item.get("name"), str) and item["name"]:
            msg["name"] = item["name"]
    return msg


def _is_valid_session_json(raw_text: str) -> bool:
    """Return True if raw_text is valid JSON representing a session dict with messages."""
    try:
        data = json.loads(raw_text)
    except Exception:
        return False
    return isinstance(data, dict) and isinstance(data.get("messages"), list)


def _session_payload_usable(data: Any) -> bool:
    """Lightweight semantic validation of a parsed session payload.

    Beyond JSON shape: supported ``version``, strict message roles/content,
    and well-formed branch names/messages. Used so a JSON-valid but
    semantically corrupt primary falls back to the ``.bak`` copy instead of
    sailing through to ``load_session`` and failing there.
    """
    if not isinstance(data, dict) or not isinstance(data.get("messages"), list):
        return False
    version = data.get("version")
    if version is not None and (not _is_strict_int(version) or version not in (1, 2)):
        return False
    try:
        for item in data["messages"]:
            _normalize_persisted_message(item)
        raw_branches = data.get("branches")
        if raw_branches is not None:
            if not isinstance(raw_branches, dict):
                return False
            for branch_name, branch_val in raw_branches.items():
                if (
                    not isinstance(branch_name, str)
                    or not _BRANCH_NAME_RE.match(branch_name)
                    or not isinstance(branch_val, dict)
                    or not isinstance(branch_val.get("messages"), list)
                ):
                    return False
                for item in branch_val["messages"]:
                    _normalize_persisted_message(item)
    except ValueError:
        return False
    return True


def _reconcile_messages_and_system(
    raw_messages: List[dict],
    raw_system: Optional[str],
) -> Tuple[List[dict], Optional[str]]:
    """Keep leading system message and system_prompt strictly synchronized without silent loss."""
    messages = [_normalize_persisted_message(m) for m in raw_messages]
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
        if isinstance(m, dict)
        and "role" in m
        and ("content" in m or "tool_calls" in m)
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

        def _append_md_messages(msgs: List[dict]) -> None:
            for msg in msgs:
                role = msg.get("role", "unknown").capitalize()
                content = str(msg.get("content") or "")
                tool_calls = msg.get("tool_calls")
                if tool_calls:
                    rendered = json.dumps(tool_calls, indent=2, ensure_ascii=False, default=str)
                    call_block = f"```json\n{rendered}\n```"
                    content = f"{content}\n\n{call_block}" if content else call_block
                if msg.get("role") == "tool" and msg.get("name"):
                    role = f"Tool ({msg['name']})"
                lines.append(f"## {role}")
                lines.append("")
                lines.append(content)
                lines.append("")

        _append_md_messages(self.messages)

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
                _append_md_messages(branch.get("messages", []))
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
        """Load and validate JSON session dict from path, recovering from .bak if corrupted.

        Both shape *and* lightweight semantic validation (version, roles,
        branch names) must pass; a semantically corrupt primary falls back
        to a usable backup exactly like a JSON-corrupt one.
        """
        primary_err: Optional[Exception] = None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if _session_payload_usable(data):
                return data, False
            primary_err = ValueError(
                "Invalid session file format"
                if not (isinstance(data, dict) and isinstance(data.get("messages"), list))
                else "Session file failed semantic validation (version/roles/branches)"
            )
        except Exception as exc:
            primary_err = exc

        bak_path = get_backup_path(path)
        if bak_path.is_file():
            try:
                bak_data = json.loads(bak_path.read_text(encoding="utf-8"))
                if _session_payload_usable(bak_data):
                    return bak_data, True
            except Exception:
                pass

        if primary_err is None:  # pragma: no cover - defensive; parse above always sets it
            primary_err = ValueError("Invalid session file format")
        raise primary_err

    def load_session(self, path: Path) -> dict:
        """
        Transactionally load session state from a JSON file (with .bak crash recovery).

        Validates all messages, branches, and numeric/runtime fields BEFORE reloading
        the model or mutating session state so invalid files leave the active session intact.
        """
        data, recovered_from_backup = self._read_session_payload(path)

        # Defense in depth (payload pre-validation also checks this):
        # refuse unknown future formats instead of silently dropping fields.
        file_version = data.get("version")
        if file_version is not None and (
            not _is_strict_int(file_version) or file_version not in (1, 2)
        ):
            raise ValueError(f"Unsupported session file version: {file_version!r}")

        def _validated_attachments(raw: Any) -> List[Dict[str, Any]]:
            """Validate serialized pending attachments, dropping malformed entries."""
            if not isinstance(raw, list):
                return []
            cleaned: List[Dict[str, Any]] = []
            for item in raw:
                if not isinstance(item, dict):
                    continue
                label = item.get("label")
                content = item.get("content")
                if not isinstance(label, str) or not isinstance(content, str):
                    continue
                record = copy.deepcopy(item)
                record["label"] = label
                record["content"] = content
                line_count = item.get("lines")
                char_count = item.get("chars")
                record["lines"] = (
                    int(line_count)
                    if _is_strict_int(line_count) and line_count >= 0
                    else content.count("\n") + 1
                )
                record["chars"] = (
                    int(char_count)
                    if _is_strict_int(char_count) and char_count >= 0
                    else len(content)
                )
                cleaned.append(record)
            return cleaned

        validated_messages: List[dict] = []
        for item in data["messages"]:
            validated_messages.append(_normalize_persisted_message(item))

        now = _utc_now_iso()
        parsed_created_at = (
            str(data["created_at"])
            if isinstance(data.get("created_at"), str) and data["created_at"]
            else now
        )
        parsed_updated_at = (
            str(data["updated_at"])
            if isinstance(data.get("updated_at"), str) and data["updated_at"]
            else parsed_created_at
        )

        # Validate branches upfront before any model reload/state mutation.
        loaded_branches: Dict[str, Dict[str, Any]] = {}
        raw_branches = data.get("branches")
        if raw_branches is not None:
            if not isinstance(raw_branches, dict):
                raise ValueError("Invalid branches structure in session file")
            for b_name, b_val in raw_branches.items():
                if not isinstance(b_name, str) or not isinstance(b_val, dict):
                    raise ValueError(f"Invalid branch entry '{b_name}' in session file")
                if not _BRANCH_NAME_RE.match(b_name):
                    raise ValueError(f"Invalid branch name '{b_name}' in session file")
                b_msgs_raw = b_val.get("messages")
                if not isinstance(b_msgs_raw, list):
                    raise ValueError(f"Invalid messages list in branch '{b_name}'")
                b_msgs = []
                for m in b_msgs_raw:
                    try:
                        b_msgs.append(_normalize_persisted_message(m))
                    except ValueError as exc:
                        raise ValueError(
                            f"Invalid message entry in branch '{b_name}'"
                        ) from exc
                b_sys = b_val.get("system_prompt")
                b_char = b_val.get("char_prompt")
                b_parent = b_val.get("parent")
                reconciled_b_msgs, reconciled_b_sys = _reconcile_messages_and_system(
                    b_msgs, str(b_sys) if isinstance(b_sys, str) else None
                )
                loaded_branches[b_name] = self._make_branch_record(
                    messages=reconciled_b_msgs,
                    system_prompt=reconciled_b_sys,
                    char_prompt=str(b_char).strip() if isinstance(b_char, str) and b_char.strip() else None,
                    parent=str(b_parent) if isinstance(b_parent, str) and b_parent else None,
                    created_at=str(b_val.get("created_at") or parsed_created_at),
                    updated_at=str(b_val.get("updated_at") or parsed_updated_at),
                    pending_attachments=_validated_attachments(
                        b_val.get("pending_attachments")
                    ),
                )
            # Sanitize parent links from the file: unknown/cyclic parents are
            # dropped (reparented to root) instead of creating zombie
            # branches that switch/delete can never reach.
            for branch_name, branch_rec in loaded_branches.items():
                parent = branch_rec.get("parent")
                if parent is not None and (
                    not isinstance(parent, str)
                    or parent not in loaded_branches
                    or parent == branch_name
                ):
                    branch_rec["parent"] = None
            for branch_name in loaded_branches:
                seen: set = set()
                cursor: Optional[str] = branch_name
                while cursor is not None and cursor in loaded_branches:
                    if cursor in seen:
                        loaded_branches[branch_name]["parent"] = None
                        break
                    seen.add(cursor)
                    cursor = loaded_branches[cursor].get("parent")

        # Validate target model / context / runtime config before touching self.
        saved_model = data.get("model_path")
        saved_ctx = data.get("ctx_size")
        model_missing: Optional[str] = None

        target_model = self.model_path
        if isinstance(saved_model, str) and saved_model:
            saved_path = Path(saved_model)
            if saved_path.is_file() and _is_runnable_gguf(saved_path):
                target_model = saved_model
            elif not saved_path.is_file():
                model_missing = saved_model
            # Existing but non-GGUF/companion files are ignored, not adopted.

        target_ctx = (
            saved_ctx
            if _is_strict_int(saved_ctx) and saved_ctx > 0
            else self.ctx_size
        )

        target_chat_format = self.chat_format
        if "chat_format" in data:
            raw_fmt = data["chat_format"]
            if raw_fmt is None:
                target_chat_format = None
            elif isinstance(raw_fmt, str):
                target_chat_format = raw_fmt.strip() or None

        target_kv_type = self.kv_type
        if isinstance(data.get("kv_type"), str) and data["kv_type"].strip().lower() in _runtime_settings.KV_TYPES:
            target_kv_type = data["kv_type"].strip().lower()

        target_batch = (
            data["batch_size"]
            if _is_strict_int(data.get("batch_size")) and data["batch_size"] > 0
            else self.batch_size
        )
        target_ubatch = (
            data["ubatch_size"]
            if _is_strict_int(data.get("ubatch_size")) and data["ubatch_size"] > 0
            else self.ubatch_size
        )
        target_mlock = (
            data["mlock"] if isinstance(data.get("mlock"), bool) else self.mlock
        )
        target_numa = self.numa
        if isinstance(data.get("numa"), (str, bool)):
            try:
                target_numa = _normalize_numa(data["numa"])
            except ValueError:
                target_numa = self.numa

        target_fa_override = self._flash_attn_override
        if isinstance(data.get("flash_attn"), bool):
            target_fa_override = data["flash_attn"]
        if target_kv_type != "f16" and target_fa_override is False:
            target_fa_override = None
        target_flash_attn = _resolve_flash_attn(target_kv_type, target_fa_override)

        # RAG/tools/attachment state is session-level and independent of model reload.
        target_ctx_warn_pct = (
            data["ctx_warn_pct"]
            if _is_strict_int(data.get("ctx_warn_pct"))
            and 1 <= data["ctx_warn_pct"] <= 100
            else self.ctx_warn_pct
        )
        target_pinned = (
            data["pinned"] if isinstance(data.get("pinned"), bool) else self.pinned
        )

        target_rag_index = self.rag_index
        if "rag_index" in data:
            raw_rag_index = data["rag_index"]
            target_rag_index = (
                raw_rag_index.strip()
                if isinstance(raw_rag_index, str) and raw_rag_index.strip()
                else None
            )
        target_rag_enabled = (
            data["rag_enabled"]
            if isinstance(data.get("rag_enabled"), bool)
            else self.rag_enabled
        )
        target_rag_top_k = (
            data["rag_top_k"]
            if _is_strict_int(data.get("rag_top_k")) and data["rag_top_k"] > 0
            else self.rag_top_k
        )
        target_rag_embed_model = self.rag_embed_model
        if "rag_embed_model" in data:
            raw_embed = data["rag_embed_model"]
            target_rag_embed_model = (
                raw_embed.strip()
                if isinstance(raw_embed, str) and raw_embed.strip()
                else None
            )
        # Never let an untrusted session file enable tools; it may only disable them.
        target_tools_enabled = self.tools_enabled and (
            data["tools_enabled"]
            if isinstance(data.get("tools_enabled"), bool)
            else True
        )
        target_tools_root = self.tools_root
        if (
            target_tools_enabled
            and isinstance(data.get("tools_root"), str)
            and data["tools_root"].strip()
        ):
            # Only adopt a file's workspace root when this load actually
            # leaves tools enabled in-process (mirrors the enable gate).
            target_tools_root = Path(data["tools_root"]).expanduser()

        old_threads = self.threads
        old_threads_batch = self.threads_batch
        new_threads = (
            data["threads"]
            if "threads" in data and _is_strict_int(data["threads"]) and data["threads"] >= 0
            else old_threads
        )
        new_threads_batch = (
            data["threads_batch"]
            if "threads_batch" in data
            and _is_strict_int(data["threads_batch"])
            and data["threads_batch"] >= 0
            else old_threads_batch
        )

        model_switched = target_model != self.model_path
        ctx_changed = target_ctx != self.ctx_size
        chat_format_changed = target_chat_format != self.chat_format
        runtime_changed = (
            target_kv_type != self.kv_type
            or target_batch != self.batch_size
            or target_ubatch != self.ubatch_size
            or target_mlock != self.mlock
            or target_numa != self.numa
            or target_flash_attn != self.flash_attn
        )

        self.threads = new_threads
        self.threads_batch = new_threads_batch
        try:
            if model_switched or ctx_changed or chat_format_changed or runtime_changed:
                self._reload(
                    target_model,
                    target_ctx,
                    chat_format=target_chat_format,
                    kv_type=target_kv_type,
                    flash_attn_override=target_fa_override,
                    batch_size=target_batch,
                    ubatch_size=target_ubatch,
                    mlock=target_mlock,
                    numa=target_numa,
                )
            elif "threads" in data or "threads_batch" in data:
                self._apply_runtime_threads()
        except Exception:
            self.threads = old_threads
            self.threads_batch = old_threads_batch
            raise

        if "temperature" in data and _is_finite_number(data["temperature"]):
            self.set_temperature(float(data["temperature"]))
        if "top_p" in data and _is_finite_number(data["top_p"]):
            self.set_top_p(float(data["top_p"]))
        if "top_k" in data and _is_strict_int(data["top_k"]):
            self.set_top_k(data["top_k"])
        if "min_p" in data and _is_finite_number(data["min_p"]):
            self.set_min_p(float(data["min_p"]))
        if "repeat_penalty" in data and _is_finite_number(data["repeat_penalty"]):
            self.set_repeat_penalty(float(data["repeat_penalty"]))
        if "max_tokens" in data:
            max_tok = data["max_tokens"]
            self.set_max_tokens(max_tok if _is_strict_int(max_tok) else None)
        if "seed" in data and _is_strict_int(data["seed"]):
            self.set_seed(data["seed"])
        if "show_speed" in data and isinstance(data["show_speed"], bool):
            self.show_speed = data["show_speed"]
        if "markdown" in data and isinstance(data["markdown"], bool):
            self.markdown = data["markdown"]
        if isinstance(data.get("ctx_policy"), str) and data["ctx_policy"].strip().lower() in CTX_POLICIES:
            self.ctx_policy = data["ctx_policy"].strip().lower()
        self.active_preset = data["preset"] if isinstance(data.get("preset"), str) else None

        self.last_stats = None
        self.last_context_notice = None
        self.last_prompt_notice = None
        self.last_rag_sources = []
        self._turn_rag_prompt = None
        self._turn_rag_query = None

        stats = data.get("stats")
        if isinstance(stats, dict):
            turns = stats.get("total_turns", 0)
            comp_tokens = stats.get("total_completion_tokens", 0)
            gen_time = stats.get("total_gen_time_s", 0.0)
            self.total_turns = turns if _is_strict_int(turns) and turns >= 0 else 0
            self.total_completion_tokens = (
                comp_tokens if _is_strict_int(comp_tokens) and comp_tokens >= 0 else 0
            )
            self.total_gen_time_s = (
                float(gen_time) if _is_finite_number(gen_time) and float(gen_time) >= 0.0 else 0.0
            )
        else:
            self.total_turns = 0
            self.total_completion_tokens = 0
            self.total_gen_time_s = 0.0

        self.created_at = parsed_created_at
        self.updated_at = parsed_updated_at
        raw_tags = data.get("tags")
        self.tags = (
            _normalize_tags(t for t in raw_tags if isinstance(t, str))
            if isinstance(raw_tags, list)
            else []
        )

        raw_sys = data.get("system_prompt")
        reconciled_msgs, reconciled_sys = _reconcile_messages_and_system(
            validated_messages,
            raw_sys if isinstance(raw_sys, str) else None,
        )
        raw_char = data.get("char_prompt")
        top_char = raw_char.strip() if isinstance(raw_char, str) and raw_char.strip() else None

        target_branch = (
            str(data["current_branch"]).strip()
            if isinstance(data.get("current_branch"), str) and data["current_branch"].strip()
            else "main"
        )
        if not loaded_branches:
            loaded_branches[target_branch] = self._make_branch_record(
                messages=reconciled_msgs,
                system_prompt=reconciled_sys,
                char_prompt=top_char,
                parent=None,
                created_at=self.created_at,
                updated_at=self.updated_at,
                pending_attachments=[],
            )
        elif target_branch not in loaded_branches:
            # Never clobber an existing branch if current_branch is missing/corrupted.
            if reconciled_msgs:
                fallback_name = (
                    target_branch
                    if _BRANCH_NAME_RE.match(target_branch)
                    else ("main" if "main" not in loaded_branches else "recovered")
                )
                loaded_branches[fallback_name] = self._make_branch_record(
                    messages=reconciled_msgs,
                    system_prompt=reconciled_sys,
                    char_prompt=top_char,
                    parent=None,
                    created_at=self.created_at,
                    updated_at=self.updated_at,
                    pending_attachments=[],
                )
                target_branch = fallback_name
            else:
                target_branch = next(iter(loaded_branches))
                b_rec = loaded_branches[target_branch]
                reconciled_msgs = copy.deepcopy(b_rec["messages"])
                reconciled_sys = b_rec["system_prompt"]
                top_char = b_rec["char_prompt"]
        else:
            # Active branch exists in loaded_branches; reconcile top-level vs branch snapshot.
            b_rec = loaded_branches[target_branch]
            if not reconciled_msgs and b_rec["messages"]:
                reconciled_msgs = copy.deepcopy(b_rec["messages"])
                reconciled_sys = b_rec["system_prompt"]
                top_char = b_rec["char_prompt"]

        self.messages = reconciled_msgs
        self.system_prompt = reconciled_sys
        self.char_prompt = top_char
        self.current_branch = target_branch
        self.branches = loaded_branches
        self.ctx_warn_pct = target_ctx_warn_pct
        self.pinned = target_pinned
        self.rag_index = target_rag_index
        self.rag_enabled = target_rag_enabled
        self.rag_top_k = target_rag_top_k
        self.rag_embed_model = target_rag_embed_model
        self.tools_enabled = target_tools_enabled
        self.tools_root = target_tools_root
        restored_attachments = _validated_attachments(data.get("pending_attachments"))
        if not restored_attachments:
            restored_attachments = copy.deepcopy(
                list(self.branches.get(target_branch, {}).get("pending_attachments") or [])
            )
        self.pending_attachments = restored_attachments
        self._sync_active_branch()
        self._reset_native_kv_cache()

        return {
            "model_switched": model_switched,
            "ctx_changed": ctx_changed,
            "chat_format_changed": chat_format_changed,
            "runtime_changed": runtime_changed,
            "model_missing": model_missing,
            "recovered_from_backup": recovered_from_backup,
        }
