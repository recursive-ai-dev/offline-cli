"""Interactive chat slash commands: turn dispatch and /-command handlers.

Extracted from :mod:`clichat.main`; re-exported there for backward
compatibility.  Anything tests may reassign on ``clichat.main`` (``console``,
``Prompt``, ``get_model_manager``, ...) is looked up on that module at *call
time* via ``_cli``, never captured at import time.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Iterable, Optional

from rich.markup import escape
from rich.panel import Panel

from .context_window import ContextOverflowError
from .runtime_settings import CTX_POLICIES

if TYPE_CHECKING:
    from .chat import ChatSession
from .cli_helpers import (
    _handle_char,
    _handle_charfile,
    _handle_prompts,
    _handle_system,
    _make_tool_approval_fn,
    _make_tool_result_printer,
    _render_model_info_panel,
    _render_model_list,
)
from .cli_slash_session import (
    _handle_branch_delete,
    _handle_branch_rename,
    _handle_branches,
    _handle_edit,
    _handle_fork,
    _handle_history,
    _handle_regen,
    _handle_switch,
    _handle_tag,
    _handle_tokens,
    _handle_undo,
)
from .config import load_config, resolve_preset
from .info import extract_model_info, inspect_gguf, probe_gguf_kind
from .prompts import inject_attachments_into_message, read_attachment
from .rag import build_index, list_indexes, resolve_index_path
from .session import _handle_load, _handle_recover, _handle_save


def _send_chat_message(session: ChatSession, raw_text: str) -> None:
    """Expand inline @file references and queued /attach files, then stream chat turn."""
    pending_before = list(getattr(session, "pending_attachments", []))
    try:
        final_text, injected = inject_attachments_into_message(raw_text, pending_before)
    except Exception as e:
        _cli.console.print(f"[red]Attachment error:[/red] {escape(str(e))}")
        return

    if injected:
        labels = ", ".join(
            f"{escape(item['label'])} ({item['lines']}L)" for item in injected
        )
        _cli.console.print(f"[dim]Injected context: {labels}[/dim]")

    if hasattr(session, "pending_attachments"):
        session.pending_attachments.clear()

    msg_count_before = len(session.messages)
    turns_before = getattr(session, "total_turns", 0)
    if getattr(session, "tools_enabled", False):
        _cli.console.print("\n[bold green]Assistant[/bold green]")
        try:
            reply = session.chat_with_tools(
                final_text,
                approval_fn=_make_tool_approval_fn(_cli.console),
                tools_root=session.tools_root,
                on_tool_result=_make_tool_result_printer(_cli.console),
                rag_query=raw_text,
            )
            if reply:
                from .terminal import stream_assistant_output

                stream_assistant_output(_cli.console, [reply], markdown=session.markdown)
            _print_turn_notices(session)
        except KeyboardInterrupt:
            _cli.console.print("\n[yellow]Interrupted[/yellow]")
        except ContextOverflowError as e:
            _cli.console.print(f"[red]Context overflow:[/red] {escape(str(e))}")
            _cli.console.print(
                "[dim]Tip: run /compact, /context <larger>, or /ctx-policy trim[/dim]"
            )
        except Exception as e:
            _cli.console.print(f"\n[red]Error:[/red] {escape(str(e))}")
    else:
        _stream_response(session, session.stream_chat(final_text, rag_query=raw_text))
    # Restore queued attachments if turn failed/overflowed before anything committed.
    # Checking total_turns avoids falsely restoring attachments when ctx_policy=trim/compact
    # shrank session.messages during a successful turn.
    turns_after = getattr(session, "total_turns", 0)
    turn_committed = (
        isinstance(turns_before, int)
        and isinstance(turns_after, int)
        and turns_after > turns_before
    ) or (len(session.messages) > msg_count_before)
    if pending_before and not turn_committed and hasattr(session, "pending_attachments"):
        session.pending_attachments = pending_before


def _print_turn_notices(session: ChatSession) -> None:
    """Print RAG citations, prompt/context notices, and speed stats after a turn."""
    rag_sources = getattr(session, "last_rag_sources", None) or []
    if rag_sources and session.rag_index:
        cites = ", ".join(r["citation"] for r in rag_sources)
        _cli.console.print(f"[dim]RAG ({escape(session.rag_index)}): {escape(cites)}[/dim]")
    if getattr(session, "last_prompt_notice", None):
        _cli.console.print(f"[dim]{escape(session.last_prompt_notice)}[/dim]")
    if session.last_context_notice:
        _cli.console.print(f"[dim]{escape(session.last_context_notice)}[/dim]")
    if session.show_speed and session.last_stats:
        stats = session.last_stats
        prompt_tokens = stats.get("prompt_tokens")
        prompt_label = f"{prompt_tokens} prompt tok | " if prompt_tokens else ""
        _cli.console.print(
            f"[dim]({prompt_label}{stats['completion_tokens']} tok | "
            f"TTFT {stats['ttft_s']:.2f}s | "
            f"{stats['tokens_per_sec']:.1f} tok/s)[/dim]"
        )


def _dispatch_user_input(
    session: ChatSession,
    user_input: str,
    *,
    model_dir: Optional[Path] = None,
    presets: Optional[Dict[str, Dict[str, Any]]] = None,
) -> bool:
    """Route user input as slash command, escaped // message, or regular chat turn."""
    stripped = user_input.strip()
    if not stripped:
        return False

    if stripped.startswith("//"):
        _send_chat_message(session, stripped[1:])
        return False

    if stripped.startswith("/"):
        return _handle_command(session, user_input, model_dir=model_dir, presets=presets)

    _send_chat_message(session, user_input)
    return False


def _stream_response(session: ChatSession, chunks: Iterable[str]) -> None:
    """Stream assistant tokens to console and optionally show RAG, context, & speed info."""
    from .terminal import stream_assistant_output

    _cli.console.print("\n[bold green]Assistant[/bold green]")
    try:
        stream_assistant_output(_cli.console, chunks, markdown=session.markdown)
        _print_turn_notices(session)
    except KeyboardInterrupt:
        _cli.console.print("\n[yellow]Interrupted[/yellow]")
    except ContextOverflowError as e:
        _cli.console.print(f"[red]Context overflow:[/red] {escape(str(e))}")
        _cli.console.print(
            "[dim]Tip: run /compact, /context <larger>, or /ctx-policy trim[/dim]"
        )
    except Exception as e:
        _cli.console.print(f"\n[red]Error:[/red] {escape(str(e))}")


def _handle_command(
    session: ChatSession,
    user_input: str,
    *,
    model_dir: Optional[Path] = None,
    presets: Optional[Dict[str, Dict[str, Any]]] = None,
) -> bool:
    """Handle a slash command. Returns True if the chat loop should exit."""
    raw = user_input.strip()[1:].strip()
    if not raw:
        _cli.console.print("[red]Unknown command: /[/red]")
        _cli.console.print("Type [cyan]/help[/cyan] for available commands")
        return False

    parts = raw.split(None, 1)
    cmd_name = parts[0].lower()
    cmd_args = parts[1].strip() if len(parts) > 1 else ""

    if cmd_name in ("exit", "quit", "q"):
        _cli.console.print("[yellow]Goodbye![/yellow]")
        return True
    if cmd_name in ("help", "h"):
        _show_help()
        return False
    if cmd_name == "clear":
        session.clear_history()
        _cli.console.print("[green]History cleared[/green]")
        return False
    if cmd_name == "compact":
        _handle_compact(session, cmd_args)
        return False
    if cmd_name == "edit":
        _handle_edit(session, cmd_args)
        return False
    if cmd_name == "fork":
        _handle_fork(session, cmd_args)
        return False
    if cmd_name == "branches":
        _handle_branches(session)
        return False
    if cmd_name in ("branch-rename", "rename-branch"):
        _handle_branch_rename(session, cmd_args)
        return False
    if cmd_name in ("branch-delete", "delete-branch"):
        _handle_branch_delete(session, cmd_args)
        return False
    if cmd_name == "switch":
        _handle_switch(session, cmd_args)
        return False
    if cmd_name == "tag":
        _handle_tag(session, cmd_args)
        return False
    if cmd_name == "pin":
        session.pinned = not session.pinned
        state = "pinned" if session.pinned else "unpinned"
        _cli.console.print(f"[green]Session {state}[/green]")
        return False
    if cmd_name == "attach":
        _handle_attach(session, cmd_args)
        return False
    if cmd_name == "index":
        _handle_index(session, cmd_args)
        return False
    if cmd_name == "rag":
        _handle_rag(session, cmd_args)
        return False
    if cmd_name == "tools":
        _handle_tools(session, cmd_args)
        return False
    if cmd_name == "prompts":
        _handle_prompts()
        return False
    if cmd_name == "params":
        _show_params(session)
        return False
    if cmd_name == "set":
        _handle_set(session, cmd_args)
        return False
    if cmd_name == "preset":
        _handle_preset(session, cmd_args, presets=presets)
        return False
    if cmd_name in ("markdown", "md"):
        _handle_markdown(session, cmd_args)
        return False
    if cmd_name in ("ctx-policy", "ctx_policy"):
        _handle_ctx_policy(session, cmd_args)
        return False
    if cmd_name in ("context", "ctx"):
        _handle_context(session, cmd_args)
        return False
    if cmd_name == "info":
        _handle_info(session, cmd_args, model_dir=model_dir)
        return False
    if cmd_name == "char":
        _handle_char(session, cmd_args)
        return False
    if cmd_name in ("charfile", "cf"):
        _handle_charfile(session, cmd_args)
        return False
    if cmd_name in ("system", "sys"):
        _handle_system(session, cmd_args)
        return False
    if cmd_name in ("model", "m"):
        _handle_model(session, cmd_args, model_dir=model_dir)
        return False
    if cmd_name in ("history", "hist"):
        _handle_history(session, cmd_args)
        return False
    if cmd_name in ("undo", "back"):
        _handle_undo(session, cmd_args)
        return False
    if cmd_name in ("regen", "retry"):
        _handle_regen(session)
        return False
    if cmd_name in ("tokens", "usage"):
        _handle_tokens(session)
        return False
    if cmd_name in ("multiline", "ml"):
        return _handle_multiline(session, model_dir=model_dir, presets=presets)
    if cmd_name == "save":
        _handle_save(session, cmd_args)
        return False
    if cmd_name == "load":
        _handle_load(session, cmd_args, model_dir=model_dir)
        return False
    if cmd_name == "recover":
        _handle_recover(session, cmd_args, model_dir=model_dir)
        return False
    if cmd_name in ("speed", "stats"):
        _handle_speed(session, cmd_args, toggle_when_empty=(cmd_name == "speed"))
        return False

    _cli.console.print(f"[red]Unknown command: /{escape(cmd_name)}[/red]")
    _cli.console.print("Type [cyan]/help[/cyan] for available commands")
    return False


def _show_help() -> None:
    """Show help panel."""
    _cli.console.print(Panel(
        "[bold]General:[/bold]\n"
        "  [cyan]/help, /h[/cyan]               Show this help\n"
        "  [cyan]/exit, /quit, /q[/cyan]        Exit chat\n"
        "  [cyan]/multiline, /ml[/cyan]         "
        "Enter multi-line input (/end to send, /cancel to abort)\n"
        "  [cyan]//text[/cyan]                  Send a literal message starting with /\n\n"
        "[bold]History, Editing & Branches:[/bold]\n"
        "  [cyan]/history \\[n][/cyan]            Show conversation history (or last n messages)\n"
        "  [cyan]/edit <idx> \\[text][/cyan]     Revise message #idx and regenerate downstream\n"
        "  [cyan]/undo, /back \\[n][/cyan]        Remove last n turns (default 1)\n"
        "  [cyan]/regen, /retry[/cyan]          Regenerate the last assistant response\n"
        "  [cyan]/compact \\[all|focus][/cyan]   Summarize earlier turns locally into context\n"
        "  [cyan]/fork <name>[/cyan]            Fork current conversation into a new branch\n"
        "  [cyan]/branches[/cyan]               List branches in the current session\n"
        "  [cyan]/switch <name>[/cyan]          Switch to another conversation branch\n"
        "  [cyan]/branch-rename <old> <new>[/cyan] Rename a conversation branch\n"
        "  [cyan]/branch-delete <name>[/cyan]   Delete a non-active branch\n"
        "  [cyan]/clear[/cyan]                  Clear conversation history\n\n"
        "[bold]Prompts & Attachments:[/bold]\n"
        "  [cyan]/prompts[/cyan]                List named prompt profiles in prompts dir\n"
        "  [cyan]/system \\[prompt|clear][/cyan] Set, view, or clear system prompt (or @profile)\n"
        "  [cyan]/char \\[prompt|clear][/cyan]   Set, view, or clear char prompt (or @profile)\n"
        "  [cyan]/charfile <path>[/cyan]        Load plain/frontmatter/YAML/JSON character card\n"
        "  [cyan]/attach <path|clear>[/cyan]    Attach local file/snippet (or use @path inline)\n\n"
        "[bold]Offline RAG & Tools:[/bold]\n"
        "  [cyan]/index <dir|list|rm>[/cyan]    Build/list/remove local RAG knowledge index\n"
        "  [cyan]/rag \\[on|off|index][/cyan]    Toggle or select active local RAG index\n"
        "  [cyan]/tools \\[on|off][/cyan]         Toggle sandboxed local tools (per-call approval)\n\n"
        "[bold]Model, Context & Tuning:[/bold]\n"
        "  [cyan]/model \\[num|name][/cyan]      List models or switch model mid-chat\n"
        "  [cyan]/info \\[model|template][/cyan] Inspect GGUF metadata, template & RAM estimate\n"
        "  [cyan]/context \\[size|+n|-n][/cyan]  Show or change context size and reload model\n"
        "  [cyan]/ctx-policy \\[mode][/cyan]     View/set overflow policy (error|trim|compact)\n"
        "  [cyan]/tokens, /usage[/cyan]         Show token usage vs context window\n"
        "  [cyan]/params[/cyan]                 Show current parameters\n"
        "  [cyan]/preset \\[name][/cyan]          List or apply sampling presets\n"
        "  [cyan]/set <param> <value>[/cyan]    "
        "Set temp, top_p, top_k, min_p, rp, max_tokens, seed, threads, kv_type...\n"
        "  [cyan]/markdown \\[on|off][/cyan]      Toggle Rich live Markdown rendering\n"
        "  [cyan]/speed \\[on|off][/cyan]         "
        "Toggle/view generation speed stats (/stats to view)\n\n"
        "[bold]Sessions:[/bold]\n"
        "  [cyan]/tag \\[tags...|clear][/cyan]   View or update session tags\n"
        "  [cyan]/pin[/cyan]                    Pin or unpin this session in the load list\n"
        "  [cyan]/save <name|path>[/cyan]       Save session JSON (or export .md transcript)\n"
        "  [cyan]/load \\[name|search <q>][/cyan] List, search/filter, or load saved sessions\n"
        "  [cyan]/recover \\[discard][/cyan]     Restore or discard crash-recovery snapshot",
        title="Help",
        border_style="blue",
    ))


def _show_params(session: ChatSession) -> None:
    """Show current sampling and session parameters."""
    params = session.get_params()
    sys_display = escape(params["system_prompt"]) if params.get("system_prompt") else "None"
    char_display = escape(params["char_prompt"]) if params.get("char_prompt") else "None"
    max_tok_display = str(params["max_tokens"]) if params.get("max_tokens") else "unlimited"
    threads_display = str(params["threads"]) if params.get("threads") else "auto"
    batch_threads_display = (
        str(params["threads_batch"]) if params.get("threads_batch") else "auto"
    )
    fmt_display = escape(params["chat_format"]) if params.get("chat_format") else "auto"
    speed_display = "on" if params.get("show_speed") else "off"
    md_display = "on" if params.get("markdown") else "off"
    preset_display = escape(params["preset"]) if params.get("preset") else "custom"
    branch_display = escape(params.get("branch") or "main")
    tags_list = params.get("tags") or []
    tags_display = escape(", ".join(tags_list)) if tags_list else "none"
    rag_display = (
        f"{escape(params['rag_index'])} ({'on' if params.get('rag_enabled') else 'off'})"
        if params.get("rag_index")
        else "off"
    )
    tools_display = "on" if params.get("tools_enabled") else "off"
    _cli.console.print(Panel(
        f"[cyan]Model:[/cyan] {escape(params['model'])}\n"
        f"[cyan]Branch / Tags:[/cyan] {branch_display} / {tags_display}\n"
        f"[cyan]RAG / Local Tools:[/cyan] {rag_display} / {tools_display}\n"
        f"[cyan]Chat Format:[/cyan] {fmt_display}\n"
        f"[cyan]Preset:[/cyan] {preset_display}\n"
        f"[cyan]Temperature:[/cyan] {params['temperature']}\n"
        f"[cyan]Top-p:[/cyan] {params['top_p']}\n"
        f"[cyan]Top-k:[/cyan] {params['top_k']}\n"
        f"[cyan]Min-p:[/cyan] {params['min_p']}\n"
        f"[cyan]Repeat Penalty:[/cyan] {params['repeat_penalty']}\n"
        f"[cyan]Max Tokens:[/cyan] {max_tok_display}\n"
        f"[cyan]Seed:[/cyan] {params['seed']}\n"
        f"[cyan]Threads / Batch:[/cyan] {threads_display} / {batch_threads_display}\n"
        f"[cyan]Batch / uBatch:[/cyan] {params['batch_size']} / {params['ubatch_size']}\n"
        f"[cyan]Context:[/cyan] {params['ctx_size']} "
        f"(policy: {params['ctx_policy']}, warn: {params.get('ctx_warn_pct', 85)}%)\n"
        f"[cyan]KV Cache / FlashAttn:[/cyan] {params['kv_type']} / "
        f"{'on' if params['flash_attn'] else 'off'}\n"
        f"[cyan]mlock / NUMA:[/cyan] {'on' if params['mlock'] else 'off'} / {params['numa']}\n"
        f"[cyan]Markdown / Speed Stats:[/cyan] {md_display} / {speed_display}\n"
        f"[cyan]System Prompt:[/cyan] {sys_display}\n"
        f"[cyan]Char Prompt:[/cyan] {char_display}",
        title="Current Parameters",
        border_style="blue",
    ))


def _parse_bool_toggle(value_str: str) -> bool:
    """Parse an on/off/true/false string into a boolean."""
    low = value_str.strip().lower()
    if low in ("on", "true", "1", "yes"):
        return True
    if low in ("off", "false", "0", "no"):
        return False
    raise ValueError("Expected 'on' or 'off'")


def _handle_set(session: ChatSession, args: str) -> None:
    """Handle /set command."""
    parts = args.split()
    if len(parts) != 2:
        _cli.console.print("[red]Usage: /set <param> <value>[/red]")
        return

    param = parts[0].lower()
    value_str = parts[1]

    ctx_hint = (
        "[yellow]Use /context <size> to change context size and reload the model[/yellow]"
    )
    char_hint = (
        "[yellow]Use /char <prompt> to set or /char clear to clear the character prompt[/yellow]"
    )
    sys_hint = (
        "[yellow]Use /system <prompt> to set or /system clear to clear the system prompt[/yellow]"
    )
    redirect_hints = {
        "ctx": ctx_hint,
        "ctx_size": ctx_hint,
        "context": ctx_hint,
        "char": char_hint,
        "char_prompt": char_hint,
        "system": sys_hint,
        "system_prompt": sys_hint,
        "sys": sys_hint,
    }
    if param in redirect_hints:
        _cli.console.print(redirect_hints[param])
        return

    if param in ("chat_format", "chat-format", "format"):
        clear_fmt = value_str.lower() in ("auto", "default", "none", "clear")
        target_fmt = None if clear_fmt else value_str
        _cli.console.print(
            f"[yellow]Setting chat format to {escape(target_fmt or 'auto')} "
            "and reloading model...[/yellow]"
        )
        try:
            applied_fmt = session.set_chat_format(target_fmt)
        except Exception as e:
            _cli.console.print(f"[red]Failed to set chat format:[/red] {escape(str(e))}")
            return
        _cli.console.print(f"[green]Set chat_format = {escape(applied_fmt or 'auto')}[/green]")
        return

    if param in ("kv_type", "kv-type", "kv"):
        _cli.console.print(
            f"[yellow]Setting KV cache type to {escape(value_str.lower())} "
            "and reloading model...[/yellow]"
        )
        try:
            applied_kv = session.set_kv_type(value_str)
        except Exception as e:
            _cli.console.print(f"[red]Failed to set kv_type:[/red] {escape(str(e))}")
            return
        _cli.console.print(f"[green]Set kv_type = {escape(applied_kv)}[/green]")
        return

    if param in ("ctx_policy", "ctx-policy"):
        try:
            applied_policy = session.set_ctx_policy(value_str)
        except ValueError as e:
            _cli.console.print(f"[red]{escape(str(e))}[/red]")
            return
        _cli.console.print(f"[green]Set ctx_policy = {escape(applied_policy)}[/green]")
        return

    reload_settings = {
        "batch_size": ("batch size", session.set_batch_size),
        "batch-size": ("batch size", session.set_batch_size),
        "ubatch_size": ("micro-batch size", session.set_ubatch_size),
        "ubatch-size": ("micro-batch size", session.set_ubatch_size),
        "mlock": ("mlock", session.set_mlock),
        "numa": ("NUMA policy", session.set_numa),
    }
    if param in reload_settings:
        label, setter = reload_settings[param]
        _cli.console.print(
            f"[yellow]Setting {label} to {escape(value_str)} and reloading model...[/yellow]"
        )
        try:
            if param == "mlock":
                applied_value = setter(_parse_bool_toggle(value_str))
            elif param in ("batch_size", "batch-size", "ubatch_size", "ubatch-size"):
                applied_value = setter(int(value_str))
            else:
                applied_value = setter(value_str)
        except Exception as e:
            _cli.console.print(f"[red]Failed to set {label}:[/red] {escape(str(e))}")
            return
        _cli.console.print(f"[green]Set {escape(param)} = {escape(str(applied_value))}[/green]")
        return

    if param in ("markdown", "md"):
        try:
            session.markdown = _parse_bool_toggle(value_str)
        except ValueError:
            _cli.console.print("[red]Usage: /set markdown on|off[/red]")
            return
        _cli.console.print(f"[green]Set markdown = {'on' if session.markdown else 'off'}[/green]")
        return

    if param == "speed":
        try:
            session.show_speed = _parse_bool_toggle(value_str)
        except ValueError:
            _cli.console.print("[red]Usage: /set speed on|off[/red]")
            return
        _cli.console.print(f"[green]Set speed = {'on' if session.show_speed else 'off'}[/green]")
        return

    if param in ("ctx_warn_pct", "ctx-warn-pct"):
        try:
            applied_warn = session.set_ctx_warn_pct(int(value_str))
        except ValueError as e:
            _cli.console.print(f"[red]{escape(str(e))}[/red]")
            return
        _cli.console.print(f"[green]Set ctx_warn_pct = {applied_warn}%[/green]")
        return

    float_setters = {
        "temp": session.set_temperature,
        "temperature": session.set_temperature,
        "top_p": session.set_top_p,
        "top-p": session.set_top_p,
        "min_p": session.set_min_p,
        "min-p": session.set_min_p,
        "repeat_penalty": session.set_repeat_penalty,
        "repeat-penalty": session.set_repeat_penalty,
        "rp": session.set_repeat_penalty,
    }
    int_setters = {
        "top_k": session.set_top_k,
        "top-k": session.set_top_k,
        "seed": session.set_seed,
        "threads": session.set_threads,
        "t": session.set_threads,
        "threads_batch": session.set_threads_batch,
        "threads-batch": session.set_threads_batch,
    }

    try:
        clamped = False
        if param in float_setters:
            parsed_f = float(value_str)
            applied = float_setters[param](parsed_f)
            clamped = applied != parsed_f
            display = str(applied)
        elif param in int_setters:
            parsed_i = int(value_str)
            applied_i = int_setters[param](parsed_i)
            clamped = applied_i != parsed_i
            display = str(applied_i)
        elif param in ("max_tokens", "max-tokens", "max"):
            if value_str.lower() in ("none", "off", "unlimited", "0"):
                session.set_max_tokens(None)
                display = "unlimited"
            else:
                parsed_i = int(value_str)
                applied_opt = session.set_max_tokens(parsed_i)
                display = "unlimited" if applied_opt is None else str(applied_opt)
                clamped = applied_opt is None
        else:
            _cli.console.print(f"[red]Unknown parameter: {escape(param)}[/red]")
            return

        suffix = " [dim](clamped)[/dim]" if clamped else ""
        _cli.console.print(f"[green]Set {escape(param)} = {escape(display)}[/green]{suffix}")
    except ValueError:
        _cli.console.print(f"[red]Invalid value for {escape(param)}[/red]")


def _handle_compact(session: ChatSession, args: str) -> None:
    """Handle /compact command to summarize earlier conversation turns locally."""
    stripped = args.strip()
    keep_recent_turns = 1
    instructions: Optional[str] = stripped or None
    if stripped.lower() == "all":
        keep_recent_turns = 0
        instructions = None
    elif stripped.lower().startswith("all "):
        keep_recent_turns = 0
        instructions = stripped[4:].strip() or None

    _cli.console.print("[yellow]Compacting earlier turns locally...[/yellow]")
    try:
        result = session.compact_history(instructions, keep_recent_turns=keep_recent_turns)
    except Exception as e:
        _cli.console.print(f"[red]Failed to compact history:[/red] {escape(str(e))}")
        return

    if result is None:
        _cli.console.print("[yellow]Not enough conversation history to compact[/yellow]")
        return

    _cli.console.print(
        f"[green]Compacted {result['summarized_messages']} messages "
        f"({result['tokens_before']} -> {result['tokens_after']} tokens)[/green]"
    )


def _handle_preset(
    session: ChatSession,
    args: str,
    *,
    presets: Optional[Dict[str, Dict[str, Any]]] = None,
) -> None:
    """Handle /preset command to list available sampling presets or apply one."""
    if presets is None:
        presets = load_config().get("presets", {})
    stripped = args.strip()
    if not stripped:
        lines = []
        for name in sorted(presets.keys()):
            p = presets[name]
            marker = " [green](active)[/green]" if session.active_preset == name else ""
            lines.append(
                f"  [cyan]{escape(name)}[/cyan]{marker}: "
                f"temp={p.get('temperature', session.temperature)}, "
                f"top_p={p.get('top_p', session.top_p)}, "
                f"top_k={p.get('top_k', session.top_k)}, "
                f"min_p={p.get('min_p', session.min_p)}, "
                f"rp={p.get('repeat_penalty', session.repeat_penalty)}"
            )
        _cli.console.print(Panel("\n".join(lines), title="Sampling Presets", border_style="blue"))
        _cli.console.print("[dim]Usage: /preset <name>[/dim]")
        return

    try:
        chosen = resolve_preset(stripped, presets)
        session.apply_preset(chosen, name=stripped)
    except ValueError as e:
        _cli.console.print(f"[red]{escape(str(e))}[/red]")
        return

    _cli.console.print(
        f"[green]Applied preset '{escape(stripped.lower())}'[/green] "
        f"[dim](temp={session.temperature}, top_p={session.top_p}, "
        f"top_k={session.top_k}, min_p={session.min_p}, rp={session.repeat_penalty})[/dim]"
    )


def _handle_markdown(session: ChatSession, args: str) -> None:
    """Handle /markdown command to view or toggle Rich Markdown streaming."""
    stripped = args.strip().lower()
    if not stripped:
        session.markdown = not session.markdown
    else:
        try:
            session.markdown = _parse_bool_toggle(stripped)
        except ValueError:
            _cli.console.print("[red]Usage: /markdown [on|off][/red]")
            return

    state = "enabled" if session.markdown else "disabled"
    _cli.console.print(f"[green]Markdown rendering {state}[/green]")


def _handle_ctx_policy(session: ChatSession, args: str) -> None:
    """Handle /ctx-policy command to view or change context overflow policy."""
    stripped = args.strip().lower()
    if not stripped:
        options = ", ".join(CTX_POLICIES)
        _cli.console.print(
            f"[cyan]Context overflow policy:[/cyan] {session.ctx_policy}\n"
            f"[dim]Usage: /ctx-policy <{options}>[/dim]"
        )
        return

    try:
        applied = session.set_ctx_policy(stripped)
    except ValueError as e:
        _cli.console.print(f"[red]{escape(str(e))}[/red]")
        return
    _cli.console.print(f"[green]Set ctx_policy = {escape(applied)}[/green]")


def _handle_info(
    session: ChatSession,
    args: str,
    *,
    model_dir: Optional[Path] = None,
) -> None:
    """Handle /info command to inspect the active model or another GGUF model."""
    stripped = args.strip()
    if not stripped or stripped.lower() == "template":
        show_tpl = stripped.lower() == "template"
        if session.llm is None:
            _cli.console.print("[red]Model is not loaded.[/red]")
            return
        info = extract_model_info(
            session.llm,
            Path(session.model_path),
            target_ctx=session.ctx_size,
            kv_type=session.kv_type,
            batch_size=session.batch_size,
            ubatch_size=session.ubatch_size,
            flash_attn=session.flash_attn,
        )
        _render_model_info_panel(info, show_template=show_tpl)
        return

    manager = _cli.get_model_manager(model_dir)
    try:
        target_path = manager.resolve_model(stripped)
    except (ValueError, FileNotFoundError) as e:
        _cli.console.print(f"[red]{escape(str(e))}[/red]")
        return

    try:
        info = inspect_gguf(
            target_path,
            target_ctx=session.ctx_size,
            kv_type=session.kv_type,
            batch_size=session.batch_size,
            ubatch_size=session.ubatch_size,
            flash_attn=session.flash_attn,
        )
    except Exception as e:
        _cli.console.print(f"[red]Failed to inspect model:[/red] {escape(str(e))}")
        return
    _render_model_info_panel(info)


def _parse_context_size(args: str, current_ctx: int) -> int:
    """Parse /context arguments into a positive target context size."""
    tokens = args.strip().split()
    if len(tokens) == 1:
        token = tokens[0]
        if token.startswith(("+", "-")):
            if len(token) == 1 or not (token[1:].isascii() and token[1:].isdigit()):
                raise ValueError("Usage: /context <size> | +<delta> | -<delta>")
            delta = int(token[1:])
            if delta <= 0:
                raise ValueError("Context adjustment must be greater than 0")
            new_ctx = current_ctx + delta if token[0] == "+" else current_ctx - delta
        elif token.isascii() and token.isdigit():
            new_ctx = int(token)
        else:
            raise ValueError("Usage: /context <size> | +<delta> | -<delta>")
    elif len(tokens) == 2:
        action = tokens[0].lower()
        amount_str = tokens[1]
        if not (amount_str.isascii() and amount_str.isdigit()):
            raise ValueError("Context adjustment must be a positive integer")
        delta = int(amount_str)
        if delta <= 0:
            raise ValueError("Context adjustment must be greater than 0")
        if action in ("extend", "add", "inc"):
            new_ctx = current_ctx + delta
        elif action in ("shorten", "sub", "dec", "reduce"):
            new_ctx = current_ctx - delta
        else:
            raise ValueError("Usage: /context <size> | +<delta> | -<delta>")
    else:
        raise ValueError("Usage: /context <size> | +<delta> | -<delta>")

    if new_ctx <= 0:
        raise ValueError(f"Resulting context size ({new_ctx}) must be positive")
    return new_ctx


def _handle_context(session: ChatSession, args: str) -> None:
    """Handle /context command to view or change context size and reload the model."""
    if not args.strip():
        _cli.console.print(
            f"[cyan]Current context size:[/cyan] {session.ctx_size}\n"
            "[dim]Usage: /context <size> | /context +<delta> | /context -<delta>[/dim]"
        )
        return

    try:
        new_ctx = _parse_context_size(args, session.ctx_size)
    except ValueError as e:
        _cli.console.print(f"[red]{escape(str(e))}[/red]")
        return

    old_ctx = session.ctx_size
    if new_ctx > old_ctx:
        status_msg = f"Extending context ({old_ctx} -> {new_ctx}) and reloading model..."
    elif new_ctx < old_ctx:
        status_msg = f"Shortening context ({old_ctx} -> {new_ctx}) and reloading model..."
    else:
        status_msg = f"Reloading model with context size {new_ctx}..."

    _cli.console.print(f"[yellow]{status_msg}[/yellow]")
    try:
        session.set_context_size(new_ctx)
    except Exception as e:
        _cli.console.print(f"[red]Failed to reload model with context {new_ctx}:[/red] {escape(str(e))}")
        if session.llm is not None:
            _cli.console.print(f"[yellow]Kept context size at {session.ctx_size}[/yellow]")
        else:
            _cli.console.print(
                "[red]Previous model could not be restored. Use /context <size> to reload.[/red]"
            )
        return

    _cli.console.print(f"[green]Model reloaded with context size {session.ctx_size}[/green]")


def _handle_attach(session: ChatSession, args: str) -> None:
    """Handle /attach <path[:start-end]|clear> to attach local files to the next turn."""
    stripped = args.strip()
    if not stripped:
        pending = getattr(session, "pending_attachments", [])
        if not pending:
            _cli.console.print(
                "[yellow]No pending attachments.[/yellow]\n"
                "[dim]Usage: /attach <path[:start-end]> | /attach clear | or use @path inline[/dim]"
            )
            return
        lines = [
            f"  [cyan]- {escape(item['label'])}[/cyan] [dim]({item['lines']} lines, {item['chars']} chars)[/dim]"
            for item in pending
        ]
        _cli.console.print(Panel("\n".join(lines), title="Pending Attachments", border_style="blue"))
        return

    if stripped.lower() == "clear":
        session.pending_attachments.clear()
        _cli.console.print("[green]Cleared pending attachments[/green]")
        return

    try:
        attachment = read_attachment(stripped)
    except Exception as e:
        _cli.console.print(f"[red]Failed to attach file:[/red] {escape(str(e))}")
        return

    session.pending_attachments.append(attachment)
    _cli.console.print(
        f"[green]Attached {escape(attachment['label'])}[/green] "
        f"[dim]({attachment['lines']} lines, {attachment['chars']} chars — included on next turn)[/dim]"
    )


def _handle_index(session: ChatSession, args: str) -> None:
    """Handle /index <dir|list|rm> command for offline local RAG indexing."""
    stripped = args.strip()
    if not stripped or stripped.lower() == "list":
        indexes = list_indexes()
        if not indexes:
            _cli.console.print(
                "[yellow]No local RAG indexes found.[/yellow]\n"
                "[dim]Usage: /index <dir> [name] | /index rm <name>[/dim]"
            )
            return
        lines = []
        for item in indexes:
            marker = (
                " [green](active)[/green]"
                if session.rag_index == item["name"] and session.rag_enabled
                else ""
            )
            mode = f"dim={item.get('embedding_dim', '0')}" if int(item.get("embedding_dim") or 0) > 0 else "FTS5"
            lines.append(
                f"  [cyan]{escape(item['name'])}[/cyan]{marker} "
                f"[dim]({item.get('file_count', '0')} files, {item.get('chunk_count', '0')} chunks, {mode})[/dim]"
            )
        _cli.console.print(Panel("\n".join(lines), title="Local RAG Indexes", border_style="blue"))
        return

    parts = stripped.split()
    if parts[0].lower() == "rm" and len(parts) == 2:
        target_name = parts[1]
        try:
            db_path = resolve_index_path(target_name)
        except ValueError as e:
            _cli.console.print(f"[red]{escape(str(e))}[/red]")
            return
        if not db_path.exists():
            _cli.console.print(f"[red]Index not found:[/red] {escape(target_name)}")
            return
        db_path.unlink()
        if session.rag_index == target_name:
            session.rag_index = None
            session.rag_enabled = False
        _cli.console.print(f"[green]Removed index '{escape(target_name)}'[/green]")
        return

    no_embed = False
    clean_parts = []
    for p in parts:
        if p == "--no-embed":
            no_embed = True
        else:
            clean_parts.append(p)
    if not clean_parts:
        _cli.console.print("[red]Usage: /index <dir> [name] | /index list | /index rm <name>[/red]")
        return

    target_dir = Path(clean_parts[0])
    index_name = clean_parts[1] if len(clean_parts) > 1 else None
    embed_model = None if no_embed else (session.rag_embed_model or session.model_path)

    _cli.console.print(f"[yellow]Indexing {escape(str(target_dir))} locally...[/yellow]")
    try:
        res = build_index(target_dir, name=index_name, embed_model_path=embed_model)
    except Exception as e:
        _cli.console.print(f"[red]Failed to build index:[/red] {escape(str(e))}")
        return

    session.rag_index = res["name"]
    session.rag_enabled = True
    mode_str = f"hybrid, dim={res['embedding_dim']}" if res["embedding_dim"] else "FTS5"
    _cli.console.print(
        f"[green]Indexed '{escape(res['name'])}'[/green]: {res['file_count']} files, "
        f"{res['chunk_count']} chunks ({mode_str}) — RAG enabled"
    )


def _handle_rag(session: ChatSession, args: str) -> None:
    """Handle /rag [on|off|index_name] to toggle or switch local RAG retrieval."""
    stripped = args.strip()
    if not stripped:
        state = "on" if session.rag_enabled else "off"
        idx_label = session.rag_index or "(none)"
        _cli.console.print(
            f"[cyan]RAG:[/cyan] {state} | [cyan]Active index:[/cyan] {escape(idx_label)}\n"
            "[dim]Usage: /rag on | /rag off | /rag <index_name> | /index <dir>[/dim]"
        )
        return

    low = stripped.lower()
    if low in ("on", "true", "1"):
        if not session.rag_index:
            indexes = list_indexes()
            if len(indexes) == 1:
                session.rag_index = indexes[0]["name"]
            else:
                _cli.console.print(
                    "[yellow]No active RAG index selected. Use /rag <index_name> or /index <dir>[/yellow]"
                )
                return
        session.rag_enabled = True
        _cli.console.print(f"[green]RAG enabled (index: {escape(session.rag_index)})[/green]")
        return

    if low in ("off", "false", "0"):
        session.rag_enabled = False
        _cli.console.print("[green]RAG disabled[/green]")
        return

    try:
        db_path = resolve_index_path(stripped)
    except ValueError as e:
        _cli.console.print(f"[red]{escape(str(e))}[/red]")
        return
    if not db_path.is_file():
        _cli.console.print(f"[red]RAG index not found:[/red] {escape(stripped)}")
        return
    session.rag_index = stripped
    session.rag_enabled = True
    _cli.console.print(f"[green]RAG enabled using index '{escape(stripped)}'[/green]")


def _handle_tools(session: ChatSession, args: str) -> None:
    """Handle /tools [on|off] to toggle opt-in sandboxed local tool calling."""
    stripped = args.strip().lower()
    if not stripped:
        session.tools_enabled = not session.tools_enabled
    else:
        try:
            session.tools_enabled = _parse_bool_toggle(stripped)
        except ValueError:
            _cli.console.print("[red]Usage: /tools [on|off][/red]")
            return

    if session.tools_enabled and not Path(session.tools_root).is_dir():
        session.tools_enabled = False
        _cli.console.print(
            f"[red]Tools workspace is not a directory:[/red] {escape(str(session.tools_root))} "
            f"[dim](tools left disabled)[/dim]"
        )
        return

    state = "enabled" if session.tools_enabled else "disabled"
    _cli.console.print(
        f"[green]Local tool calling {state}[/green] "
        f"[dim](workspace: {escape(str(session.tools_root))}, per-call approval required)[/dim]"
    )


def _handle_model(
    session: ChatSession,
    args: str,
    *,
    model_dir: Optional[Path] = None,
) -> None:
    """Handle /model command to list available models or hot-swap models."""
    manager = _cli.get_model_manager(model_dir)
    models = manager.list_models()

    stripped = args.strip()
    if not stripped:
        if not models:
            _cli.console.print(f"[red]No GGUF models found in {escape(str(manager.model_dir))}[/red]")
            return
        _render_model_list(
            manager,
            models,
            title="Available Models",
            active_path=Path(session.model_path),
        )
        _cli.console.print("[dim]Usage: /model <number|filename|path>[/dim]")
        return

    try:
        target_path = manager.resolve_model(stripped, models)
    except (ValueError, FileNotFoundError) as e:
        _cli.console.print(f"[red]{escape(str(e))}[/red]")
        return

    if str(target_path) == session.model_path:
        _cli.console.print(f"[yellow]Already using {escape(target_path.name)}[/yellow]")
        return

    target_kind = probe_gguf_kind(target_path)
    if target_kind.get("model_kind") == "audio":
        _cli.console.print(
            f"[red]'{escape(target_path.name)}' is an audio/TTS model, which is not supported in chat.[/red]"
        )
        return
    if target_kind.get("is_image_companion"):
        _cli.console.print(
            f"[red]'{escape(target_path.name)}' is a companion image component, not runnable directly.[/red]"
        )
        return
    if target_kind.get("model_kind") == "image":
        session._pending_model_switch = target_path  # type: ignore[attr-defined]
        _cli.console.print(
            f"[yellow]Switching to image generation mode ({escape(target_path.name)})...[/yellow]"
        )
        return

    _cli.console.print(
        f"[yellow]Switching model to {escape(target_path.name)} "
        f"(ctx={session.ctx_size})...[/yellow]"
    )
    try:
        session.set_model(str(target_path))
    except Exception as e:
        _cli.console.print(
            f"[red]Failed to load model {escape(target_path.name)}:[/red] {escape(str(e))}"
        )
        if session.llm is not None:
            _cli.console.print(f"[yellow]Kept model {escape(Path(session.model_path).name)}[/yellow]")
        else:
            _cli.console.print(
                "[red]Previous model could not be restored. Use /model <name> to load.[/red]"
            )
        return

    _cli.console.print(f"[green]Loaded model: {escape(target_path.name)}[/green]")


def _handle_multiline(
    session: ChatSession,
    *,
    model_dir: Optional[Path] = None,
    presets: Optional[Dict[str, Dict[str, Any]]] = None,
) -> bool:
    """Collect multi-line input until /end or EOF, then dispatch as command or chat."""
    _cli.console.print(
        "[cyan]Multi-line mode:[/cyan] type or paste text. "
        "Enter [bold]/end[/bold] (or Ctrl+D) to submit, [bold]/cancel[/bold] to abort."
    )
    lines = []
    while True:
        try:
            line = _cli.console.input("")
        except EOFError:
            break
        except KeyboardInterrupt:
            _cli.console.print("\n[yellow]Multi-line input cancelled[/yellow]")
            return False

        marker = line.strip().lower()
        if marker == "/end":
            break
        if marker == "/cancel":
            _cli.console.print("[yellow]Multi-line input cancelled[/yellow]")
            return False
        lines.append(line)

    text = "\n".join(lines).strip()
    if not text:
        _cli.console.print("[yellow]Empty input; nothing sent[/yellow]")
        return False

    return _dispatch_user_input(session, text, model_dir=model_dir, presets=presets)


def _handle_speed(session: ChatSession, args: str, *, toggle_when_empty: bool) -> None:
    """Handle /speed and /stats commands."""
    stripped = args.strip().lower()
    if stripped in ("on", "true", "1"):
        session.show_speed = True
        _cli.console.print("[green]Speed display enabled[/green]")
        return
    if stripped in ("off", "false", "0"):
        session.show_speed = False
        _cli.console.print("[green]Speed display disabled[/green]")
        return
    if stripped:
        _cli.console.print("[red]Usage: /speed [on|off][/red]")
        return

    if toggle_when_empty:
        session.show_speed = not session.show_speed
        state = "enabled" if session.show_speed else "disabled"
        _cli.console.print(f"[green]Speed display {state}[/green]")

    if session.last_stats is None:
        _cli.console.print("[dim]No generation stats recorded yet[/dim]")
        return

    last = session.last_stats
    avg_tps = (
        session.total_completion_tokens / session.total_gen_time_s
        if session.total_gen_time_s > 0
        else 0.0
    )
    prompt_tokens = last.get("prompt_tokens")
    prompt_label = f"{prompt_tokens} prompt tok | " if prompt_tokens else ""
    _cli.console.print(Panel(
        f"[cyan]Last Turn:[/cyan] {prompt_label}{last['completion_tokens']} tokens in "
        f"{last['total_time_s']:.2f}s "
        f"(TTFT {last['ttft_s']:.2f}s | {last['tokens_per_sec']:.1f} tok/s)\n"
        f"[cyan]Session:[/cyan] {session.total_turns} turns, "
        f"{session.total_completion_tokens} tokens ({avg_tps:.1f} avg tok/s)",
        title="Speed Stats",
        border_style="blue",
    ))

# Lazy proxy for clichat.main: lookups on _cli happen at call time and never
# trigger loading main at import time (see _main_proxy.py).
from ._main_proxy import main_proxy as _cli  # noqa: E402
