"""Session lifecycle management: save/load/recover of session files."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from rich.markup import escape
from rich.panel import Panel

from ._atomic import get_backup_path
from .session_store import filter_sessions, inspect_session_file

if TYPE_CHECKING:
    from .chat import ChatSession


def _resolve_session_path(target: str, *, for_save: bool) -> Path:
    """Resolve a session short name or explicit path to a file path."""
    cleaned = target.strip()
    if not cleaned:
        raise ValueError("Session name cannot be empty")

    is_explicit = (
        "/" in cleaned
        or "\\" in cleaned
        or cleaned.startswith(("~", "./", "../", ".\\", "..\\"))
        or cleaned.lower().endswith(".md")
    )
    if is_explicit:
        path = Path(cleaned).expanduser()
        if for_save and not path.suffix:
            path = path.with_suffix(".json")
        elif not for_save and not path.exists() and not path.suffix:
            json_candidate = path.with_suffix(".json")
            if json_candidate.exists():
                path = json_candidate
        return path

    stem = cleaned[:-5] if cleaned.lower().endswith(".json") else cleaned
    if not stem or stem in (".", ".."):
        raise ValueError("Invalid session name")

    base_dir = _cli.SESSION_DIR.resolve()
    resolved = (_cli.SESSION_DIR / f"{stem}.json").resolve()
    if not resolved.is_relative_to(base_dir):
        raise ValueError("Invalid session name")
    return _cli.SESSION_DIR / f"{stem}.json"

def _handle_save(session: ChatSession, args: str) -> None:
    """Handle /save command to persist session JSON or Markdown transcript."""
    stripped = args.strip()
    if not stripped:
        _cli.console.print("[red]Usage: /save <name|path.json|path.md>[/red]")
        return

    try:
        path = _resolve_session_path(stripped, for_save=True)
        session.save_session(path)
    except Exception as e:
        _cli.console.print(f"[red]Failed to save session:[/red] {escape(str(e))}")
        return

    action = "Exported Markdown transcript" if path.suffix.lower() == ".md" else "Saved session"
    _cli.console.print(f"[green]{action} to {escape(str(path))}[/green]")

def _render_saved_sessions(sessions: List[Dict[str, Any]], *, title: str = "Saved Sessions") -> None:
    """Render saved session metadata, tags, branch counts, and message previews."""
    lines: List[str] = []
    for item in sessions:
        tags_str = f" [magenta]#{escape(' #'.join(item['tags']))}[/magenta]" if item["tags"] else ""
        pin_note = " [yellow][pinned][/yellow]" if item.get("pinned") else ""
        branch_count = len(item["branch_names"])
        branch_note = f", {branch_count} branches" if branch_count > 1 else ""
        ts = item["updated_at"][:16].replace("T", " ") if item["updated_at"] else ""
        meta = f"{item['model_name']} | {item['message_count']} msgs{branch_note}"
        if ts:
            meta += f" | {ts}"
        lines.append(
            f"  [cyan]{escape(item['stem'])}[/cyan]{pin_note}{tags_str} [dim]({escape(meta)})[/dim]\n"
            f"    [dim]{escape(item['preview'])}[/dim]"
        )
    _cli.console.print(Panel("\n".join(lines), title=title, border_style="blue"))

def _recovery_session_path() -> Path:
    """Return path to the hidden interactive crash-recovery checkpoint file."""
    return _cli.SESSION_DIR / ".recovery.json"

def _has_recoverable_state(session: ChatSession) -> bool:
    """Return True if session has user/assistant turns or multiple branches worth checkpointing."""
    if len(getattr(session, "branches", {})) > 1:
        return True
    return any(m.get("role") != "system" for m in getattr(session, "messages", []))

def _crash_checkpoint_fingerprint(session: ChatSession) -> tuple:
    """Cheap change-detection fingerprint for the crash-recovery checkpoint.

    Hashing message contents is O(total chars) but avoids the far more
    expensive full ``to_dict()`` deep-copy + JSON serialize + atomic
    fsync rewrite on every REPL loop iteration (including empty Enters
    and read-only commands like /help that change nothing).
    """
    def _msg_fp(message: Dict[str, Any]) -> tuple:
        content = message.get("content")
        if isinstance(content, str):
            digest = hashlib.blake2b(
                content.encode("utf-8", "surrogatepass"), digest_size=8
            ).hexdigest()
            content_fp = (len(content), digest)
        elif content is None:
            content_fp = (0, "")
        else:
            content_fp = (-1, repr(content)[:200])
        tool_calls = message.get("tool_calls") or []
        return (
            message.get("role"),
            content_fp,
            len(tool_calls) if isinstance(tool_calls, (list, tuple)) else -1,
            message.get("name"),
            message.get("tool_call_id"),
        )

    branches = getattr(session, "branches", {}) or {}
    branch_fp = []
    for branch_name in sorted(branches):
        branch = branches[branch_name] or {}
        branch_messages = branch.get("messages", []) if isinstance(branch, dict) else []
        branch_fp.append((
            branch_name,
            len(branch_messages),
            branch.get("updated_at") if isinstance(branch, dict) else None,
        ))
    tags = getattr(session, "tags", ()) or ()
    return (
        getattr(session, "current_branch", None),
        getattr(session, "updated_at", None),
        tuple(tags) if isinstance(tags, (list, tuple)) else (str(tags),),
        bool(getattr(session, "pinned", False)),
        getattr(session, "ctx_size", None),
        tuple(_msg_fp(m) for m in getattr(session, "messages", []) or []),
        tuple(branch_fp),
    )


def _update_crash_recovery_checkpoint(session: ChatSession) -> None:
    """Persist or prune interactive crash-recovery snapshot atomically."""
    rec_path = _recovery_session_path()
    try:
        if _has_recoverable_state(session):
            fingerprint = _crash_checkpoint_fingerprint(session)
            if (
                getattr(session, "_crash_checkpoint_fingerprint", None) == fingerprint
                and rec_path.is_file()
            ):
                return
            session.save_session(rec_path, backup=False)
            session._crash_checkpoint_fingerprint = fingerprint  # type: ignore[attr-defined]
        else:
            rec_path.unlink(missing_ok=True)
            session._crash_checkpoint_fingerprint = None  # type: ignore[attr-defined]
    except Exception:
        pass

def _clear_crash_recovery_checkpoint() -> None:
    """Remove interactive crash-recovery snapshot and any backup after clean exit."""
    rec_path = _recovery_session_path()
    try:
        rec_path.unlink(missing_ok=True)
        get_backup_path(rec_path).unlink(missing_ok=True)
    except OSError:
        pass

def _handle_recover(
    session: ChatSession,
    args: str,
    *,
    model_dir: Optional[Path] = None,
) -> None:
    """Handle /recover [discard] command to restore or clear a crash-recovery snapshot."""
    rec_path = _recovery_session_path()
    stripped = args.strip().lower()
    if stripped in ("discard", "clear", "rm", "delete"):
        _clear_crash_recovery_checkpoint()
        _cli.console.print("[green]Discarded crash recovery snapshot[/green]")
        return

    if not rec_path.is_file():
        _cli.console.print("[yellow]No crash recovery snapshot found[/yellow]")
        return

    try:
        info = session.load_session(rec_path)
    except Exception as e:
        _cli.console.print(f"[red]Failed to restore crash recovery snapshot:[/red] {escape(str(e))}")
        return

    branch_note = (
        f", branch={session.current_branch}"
        if len(session.branches) > 1 or session.current_branch != "main"
        else ""
    )
    _cli.console.print(
        f"[green]Recovered session ({len(session.messages)} messages, "
        f"ctx={session.ctx_size}{branch_note})[/green]"
    )
    missing = info.get("model_missing")
    if missing:
        _cli.console.print(
            f"[yellow]Saved model not found ({escape(missing)}); "
            f"kept {escape(Path(session.model_path).name)}[/yellow]"
        )
        candidate = _cli.get_model_manager(model_dir).find_by_filename(Path(missing).name)
        if candidate is not None:
            _cli.console.print(
                f"[dim]Found {escape(candidate.name)} locally; "
                f"run /model {escape(candidate.name)} to switch.[/dim]"
            )


def _list_saved_session_records() -> List[Dict[str, Any]]:
    """Inspect all saved JSON sessions in SESSION_DIR sorted newest first."""
    if not _cli.SESSION_DIR.exists():
        return []
    records: List[Dict[str, Any]] = []
    for f in sorted(_cli.SESSION_DIR.glob("*.json")):
        if f.name.startswith("."):
            continue
        rec = inspect_session_file(f)
        if rec is not None:
            records.append(rec)
        else:
            records.append({
                "stem": f.stem,
                "path": f,
                "model_name": "unknown",
                "created_at": "",
                "updated_at": "",
                "tags": [],
                "pinned": False,
                "current_branch": "main",
                "branch_names": ["main"],
                "message_count": 0,
                "preview": "(unreadable session)",
                "searchable": f.stem.lower(),
            })
    records.sort(
        key=lambda r: (bool(r.get("pinned")), r["updated_at"], r["stem"].lower()),
        reverse=True,
    )
    return records

def _handle_load(
    session: ChatSession,
    args: str,
    *,
    model_dir: Optional[Path] = None,
) -> None:
    """Handle /load command to list, search/filter, or restore saved sessions."""
    stripped = args.strip()
    if not stripped:
        records = _list_saved_session_records()
        if not records:
            _cli.console.print(
                "[yellow]No saved sessions found.[/yellow]\n"
                "[dim]Usage: /save <name> | /load <name|path> | /load search <query>[/dim]"
            )
            return
        _render_saved_sessions(records, title="Saved Sessions")
        return

    search_query: Optional[str] = None
    if stripped.startswith("?"):
        search_query = stripped[1:].strip()
    elif stripped.lower() == "search":
        search_query = ""
    elif stripped.lower().startswith("search "):
        search_query = stripped[7:].strip()
    elif stripped.lower().startswith(("tag:", "model:")):
        search_query = stripped

    if search_query is not None:
        records = _list_saved_session_records()
        matches = filter_sessions(records, search_query)
        if not matches:
            _cli.console.print(f"[yellow]No saved sessions match '{escape(search_query)}'[/yellow]")
            return
        _render_saved_sessions(
            matches,
            title=f"Matching Sessions ({escape(search_query)})" if search_query else "Saved Sessions",
        )
        return

    try:
        path = _resolve_session_path(stripped, for_save=False)
    except ValueError as e:
        _cli.console.print(f"[red]{escape(str(e))}[/red]")
        return

    if not path.exists():
        if "/" not in stripped and "\\" not in stripped:
            matches = filter_sessions(_list_saved_session_records(), stripped)
            if matches:
                _cli.console.print(f"[yellow]No exact session '{escape(stripped)}'; matching sessions:[/yellow]")
                _render_saved_sessions(matches, title=f"Matching Sessions ({escape(stripped)})")
                return
        _cli.console.print(f"[red]Session not found:[/red] {escape(str(path))}")
        return

    try:
        info = session.load_session(path)
    except Exception as e:
        _cli.console.print(f"[red]Failed to load session:[/red] {escape(str(e))}")
        return

    if info.get("recovered_from_backup"):
        _cli.console.print(
            "[yellow]Primary session file was corrupted; recovered from backup.[/yellow]"
        )
    branch_note = f", branch={session.current_branch}" if len(session.branches) > 1 or session.current_branch != "main" else ""
    _cli.console.print(
        f"[green]Loaded session from {escape(str(path))} "
        f"({len(session.messages)} messages, ctx={session.ctx_size}{branch_note})[/green]"
    )
    missing = info.get("model_missing")
    if missing:
        _cli.console.print(
            f"[yellow]Saved model not found ({escape(missing)}); "
            f"kept {escape(Path(session.model_path).name)}[/yellow]"
        )
        candidate = _cli.get_model_manager(model_dir).find_by_filename(Path(missing).name)
        if candidate is not None:
            _cli.console.print(
                f"[dim]Found {escape(candidate.name)} locally; "
                f"run /model {escape(candidate.name)} to switch.[/dim]"
            )


# Lazy proxy for clichat.main: lookups on _cli happen at call time and never
# trigger loading main at import time (see _main_proxy.py).
from ._main_proxy import main_proxy as _cli  # noqa: E402

