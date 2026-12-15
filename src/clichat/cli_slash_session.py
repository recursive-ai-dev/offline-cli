"""Session slash commands: /edit, branches, /history, /undo, /regen, /tokens.

Extracted from :mod:`clichat.main`; re-exported there for backward
compatibility.  Anything tests may reassign on ``clichat.main`` (``console``,
``Prompt``, ...) is looked up on that module at *call time* via ``_cli``,
never captured at import time.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional

from rich.markup import escape
from rich.panel import Panel

if TYPE_CHECKING:
    from .chat import ChatSession


def _handle_edit(session: ChatSession, args: str) -> None:
    """Handle /edit [--replay|--truncate] <index> [new_text] to revise & replay turns."""
    from .cli_slash_chat import _stream_response
    replay_opt: Optional[bool] = None
    filtered_tokens: List[str] = []
    remaining_raw = args.strip()

    idx: Optional[int] = None
    inline_text = ""
    parts = remaining_raw.split()
    cursor = 0
    while cursor < len(parts):
        tok = parts[cursor]
        if tok == "--replay":
            replay_opt = True
            cursor += 1
        elif tok == "--truncate":
            replay_opt = False
            cursor += 1
        else:
            filtered_tokens = parts[cursor:]
            break

    if not filtered_tokens or not (filtered_tokens[0].isascii() and filtered_tokens[0].isdigit()):
        _cli.console.print("[red]Usage: /edit [--replay|--truncate] <index> [new_text][/red]")
        return

    idx = int(filtered_tokens[0])
    if idx < 1 or idx > len(session.messages):
        _cli.console.print(
            f"[red]Message index must be between 1 and {len(session.messages)}[/red]"
            if session.messages
            else "[yellow]Conversation history is empty[/yellow]"
        )
        return

    # Preserve exact spacing in inline replacement text after the index token.
    idx_tok = filtered_tokens[0]
    after_flags = " ".join(parts[cursor:]) if cursor > 0 else remaining_raw
    pos_idx = after_flags.find(idx_tok)
    inline_text = after_flags[pos_idx + len(idx_tok) :].strip() if pos_idx >= 0 else ""

    if not inline_text:
        old_msg = session.messages[idx - 1]
        _cli.console.print(Panel(
            escape(str(old_msg.get("content", ""))),
            title=f"Editing \\[{idx}] {old_msg.get('role', 'message').capitalize()}",
            border_style="blue",
        ))
        try:
            inline_text = _cli.Prompt.ask(
                "[bold blue]New content[/bold blue] [dim](/cancel to abort)[/dim]",
                console=_cli.console,
            ).strip()
        except (KeyboardInterrupt, EOFError):
            _cli.console.print("\n[yellow]Edit cancelled[/yellow]")
            return
        if not inline_text or inline_text.lower() == "/cancel":
            _cli.console.print("[yellow]Edit cancelled[/yellow]")
            return

    try:
        plan = session.prepare_edit(idx, inline_text, replay_downstream=replay_opt)
    except Exception as e:
        _cli.console.print(f"[red]{escape(str(e))}[/red]")
        return

    mode = plan["mode"]
    if mode == "updated":
        _cli.console.print(f"[green]Updated message #{idx}[/green]")
        return

    if mode == "regenerate":
        _stream_response(session, session._stream_current_messages(pop_user_on_empty_error=False))
        # Restore history if regeneration failed to produce a reply.
        if not session.messages or session.messages[-1].get("role") == "user":
            session.messages = plan["rollback_messages"]
            session._sync_active_branch()
            return

    for replay_prompt in plan["replay_prompts"]:
        _cli.console.print(f"\n[bold blue]You (replay)[/bold blue]\n{escape(replay_prompt)}")
        _stream_response(session, session.stream_chat(replay_prompt))


def _handle_fork(session: ChatSession, args: str) -> None:
    """Handle /fork <name> to branch the active conversation thread."""
    stripped = args.strip()
    if not stripped:
        _cli.console.print("[red]Usage: /fork <branch_name>[/red]")
        return
    try:
        old_branch = session.current_branch
        new_branch = session.fork_branch(stripped)
    except ValueError as e:
        _cli.console.print(f"[red]{escape(str(e))}[/red]")
        return
    _cli.console.print(
        f"[green]Forked '{escape(old_branch)}' -> '{escape(new_branch)}' "
        f"(now on '{escape(new_branch)}')[/green]"
    )


def _handle_branch_rename(session: ChatSession, args: str) -> None:
    """Handle /branch-rename <old> <new> to rename a conversation branch."""
    parts = args.split()
    if len(parts) != 2:
        _cli.console.print("[red]Usage: /branch-rename <old_name> <new_name>[/red]")
        return
    try:
        renamed = session.rename_branch(parts[0], parts[1])
    except ValueError as e:
        _cli.console.print(f"[red]{escape(str(e))}[/red]")
        return
    _cli.console.print(f"[green]Renamed branch to '{escape(renamed)}'[/green]")


def _handle_branch_delete(session: ChatSession, args: str) -> None:
    """Handle /branch-delete <name> to remove a non-active conversation branch."""
    name = args.strip()
    if not name:
        _cli.console.print("[red]Usage: /branch-delete <name>[/red]")
        return
    try:
        deleted = session.delete_branch(name)
    except ValueError as e:
        _cli.console.print(f"[red]{escape(str(e))}[/red]")
        return
    _cli.console.print(f"[green]Deleted branch '{escape(deleted)}'[/green]")


def _handle_branches(session: ChatSession) -> None:
    """Handle /branches to list branches in the active session."""
    branches = session.list_branches()
    lines = []
    for b in branches:
        marker = " [green](active)[/green]" if b["active"] else ""
        parent = f" from {escape(b['parent'])}" if b.get("parent") else ""
        lines.append(
            f"  [cyan]{escape(b['name'])}[/cyan]{marker} "
            f"[dim]({b['message_count']} msgs{parent})[/dim] — {escape(b['preview'])}"
        )
    _cli.console.print(Panel("\n".join(lines), title="Conversation Branches", border_style="blue"))


def _handle_switch(session: ChatSession, args: str) -> None:
    """Handle /switch <name> to change active conversation branch."""
    stripped = args.strip()
    if not stripped:
        _cli.console.print("[red]Usage: /switch <branch_name>[/red]")
        return
    try:
        info = session.switch_branch(stripped)
    except ValueError as e:
        _cli.console.print(f"[red]{escape(str(e))}[/red]")
        return
    _cli.console.print(
        f"[green]Switched to branch '{escape(info['branch'])}' "
        f"({info['messages']} messages)[/green]"
    )


def _handle_tag(session: ChatSession, args: str) -> None:
    """Handle /tag command to view, add, remove, or clear session tags."""
    stripped = args.strip()
    if not stripped:
        tags_str = ", ".join(session.tags) if session.tags else "(none)"
        _cli.console.print(
            f"[cyan]Session tags:[/cyan] {escape(tags_str)}\n"
            "[dim]Usage: /tag <tag1> [tag2...] | /tag rm <tag> | /tag clear[/dim]"
        )
        return

    parts = stripped.split()
    action = parts[0].lower()
    if action == "clear":
        session.set_tags([])
        _cli.console.print("[green]Session tags cleared[/green]")
        return
    if action in ("rm", "remove", "del") and len(parts) > 1:
        updated = session.remove_tags(parts[1:])
        _cli.console.print(
            f"[green]Tags:[/green] {escape(', '.join(updated) if updated else '(none)')}"
        )
        return
    if action == "add" and len(parts) > 1:
        updated = session.add_tags(parts[1:])
    else:
        updated = session.add_tags(parts)
    _cli.console.print(f"[green]Tags:[/green] {escape(', '.join(updated))}")


def _handle_history(session: ChatSession, args: str) -> None:
    """Handle /history command to inspect messages currently in the session."""
    if not session.messages:
        _cli.console.print("[yellow]Conversation history is empty[/yellow]")
        return

    all_messages = session.messages
    start_index = 1
    stripped = args.strip()
    if stripped:
        if not (stripped.isascii() and stripped.isdigit()) or int(stripped) <= 0:
            _cli.console.print("[red]Usage: /history [positive_count][/red]")
            return
        count = int(stripped)
        messages = all_messages[-count:]
        start_index = len(all_messages) - len(messages) + 1
    else:
        messages = all_messages

    role_styles = {
        "system": ("magenta", "System"),
        "user": ("blue", "You"),
        "assistant": ("green", "Assistant"),
    }
    lines = []
    if session.char_prompt:
        lines.append(
            f"[dim]Active character prompt ({len(session.char_prompt)} chars) "
            "is prepended to the latest user message.[/dim]"
        )

    for idx, msg in enumerate(messages, start_index):
        role = msg.get("role", "unknown")
        color, title = role_styles.get(role, ("white", role.capitalize()))
        content = escape(msg.get("content", ""))
        lines.append(f"[dim]\\[{idx}][/dim] [bold {color}]{title}:[/bold {color}]\n{content}")

    _cli.console.print(Panel("\n\n".join(lines), title="Conversation History", border_style="blue"))


def _handle_undo(session: ChatSession, args: str) -> None:
    """Handle /undo command to drop the last N turns."""
    stripped = args.strip()
    if not stripped:
        count = 1
    elif stripped.isascii() and stripped.isdigit() and int(stripped) > 0:
        count = int(stripped)
    else:
        _cli.console.print("[red]Usage: /undo [positive_turns][/red]")
        return

    removed = session.undo_turns(count)
    if removed == 0:
        _cli.console.print("[yellow]Nothing to undo[/yellow]")
    else:
        label = "turn" if removed == 1 else "turns"
        _cli.console.print(f"[green]Removed last {removed} {label}[/green]")


def _handle_regen(session: ChatSession) -> None:
    """Handle /regen command to regenerate the last assistant response."""
    from .cli_slash_chat import _stream_response
    try:
        chunks = session.regenerate_last()
    except (ValueError, RuntimeError) as e:
        _cli.console.print(f"[red]{escape(str(e))}[/red]")
        return

    _stream_response(session, chunks)


def _handle_tokens(session: ChatSession) -> None:
    """Handle /tokens command to show token usage vs context size."""
    try:
        info = session.count_tokens()
    except RuntimeError as e:
        _cli.console.print(f"[red]{escape(str(e))}[/red]")
        return

    used = info["used"]
    ctx_size = info["ctx_size"]
    remaining = info["remaining"]
    pct = (used / ctx_size * 100.0) if ctx_size > 0 else 0.0
    color = "red" if pct >= 90 else ("yellow" if pct >= 75 else "green")
    mode = "chat template" if info["exact"] else "estimate"
    _cli.console.print(
        f"[{color}]Context usage: {used} / {ctx_size} tokens ({pct:.1f}%)[/{color}] "
        f"[dim]— {remaining} remaining ({mode})[/dim]"
    )

# Lazy proxy for clichat.main: lookups on _cli happen at call time and never
# trigger loading main at import time (see _main_proxy.py).
from ._main_proxy import main_proxy as _cli  # noqa: E402
