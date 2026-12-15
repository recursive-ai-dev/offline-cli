"""Image-generation slash commands: dispatch and /-command handlers.

Extracted from :mod:`clichat.main`; re-exported there for backward
compatibility.  Anything tests may reassign on ``clichat.main`` (``console``,
``get_model_manager``, ...) is looked up on that module at *call time* via
``_cli``, never captured at import time.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Optional

from rich.markup import escape
from rich.panel import Panel

from .cli_helpers import (
    _generate_image_with_feedback,
    _render_model_info_panel,
    _render_model_list,
)
from .cli_slash_chat import _parse_bool_toggle
from .info import inspect_gguf, probe_gguf_kind

if TYPE_CHECKING:
    from .image_gen import ImageSession


def _show_image_help() -> None:
    """Show help panel for interactive image generation mode."""
    _cli.console.print(Panel(
        "[bold]Image Generation Mode:[/bold]\n"
        "  [cyan]<prompt>[/cyan]               Generate image(s) from text prompt\n"
        "  [cyan]//text[/cyan]                 Use a literal prompt starting with /\n"
        "  [cyan]/regen, /retry[/cyan]         Re-generate the last prompt\n"
        "  [cyan]/history \\[n][/cyan]          Show generated images in this session\n\n"
        "[bold]Parameters:[/bold]\n"
        "  [cyan]/neg \\[text|clear][/cyan]     View, set, or clear negative prompt\n"
        "  [cyan]/size \\[WxH][/cyan]           View or set image resolution (e.g. 512x512)\n"
        "  [cyan]/steps \\[n][/cyan]            View or set sampling steps\n"
        "  [cyan]/cfg \\[scale][/cyan]          View or set CFG scale\n"
        "  [cyan]/sampler \\[name][/cyan]       List or set sampling method\n"
        "  [cyan]/scheduler \\[name][/cyan]     List or set sigma scheduler\n"
        "  [cyan]/seed \\[n][/cyan]             View or set seed (-1 = random)\n"
        "  [cyan]/output \\[dir][/cyan]         View or set output directory\n"
        "  [cyan]/set <param> <val>[/cyan]     Set width, height, steps, cfg, guidance, threads, batch_count...\n"
        "  [cyan]/params[/cyan]                Show current image generation parameters\n\n"
        "[bold]Models & Exit:[/bold]\n"
        "  [cyan]/model \\[num|name][/cyan]     List models or switch model (supports LLM <-> image)\n"
        "  [cyan]/info \\[model][/cyan]         Inspect GGUF metadata & RAM estimate\n"
        "  [cyan]/exit, /quit, /q[/cyan]       Exit",
        title="Image Mode Help",
        border_style="magenta",
    ))


def _show_image_params(session: ImageSession) -> None:
    """Render active ImageSession parameters."""
    p = session.get_params()
    neg_display = escape(p["negative_prompt"]) if p["negative_prompt"] else "(none)"
    threads_display = str(p["threads"]) if p["threads"] else "auto"
    _cli.console.print(Panel(
        f"[cyan]Model:[/cyan] {escape(p['model'])} ({escape(p['image_arch'])})\n"
        f"[cyan]Size:[/cyan] {p['width']}x{p['height']}\n"
        f"[cyan]Steps:[/cyan] {p['steps']}\n"
        f"[cyan]CFG Scale / Guidance:[/cyan] {p['cfg_scale']} / {p['guidance']}\n"
        f"[cyan]Sampler / Scheduler:[/cyan] {escape(p['sample_method'])} / {escape(p['scheduler'])}\n"
        f"[cyan]Seed / Batch Count:[/cyan] {p['seed']} / {p['batch_count']}\n"
        f"[cyan]Strength / CLIP Skip:[/cyan] {p['strength']} / {p['clip_skip']}\n"
        f"[cyan]Threads / FlashAttn / VAE Tiling:[/cyan] {threads_display} / "
        f"{'on' if p['flash_attn'] else 'off'} / {'on' if p['vae_tiling'] else 'off'}\n"
        f"[cyan]Output Dir:[/cyan] {escape(p['output_dir'])}\n"
        f"[cyan]Negative Prompt:[/cyan] {neg_display}",
        title="Image Generation Parameters",
        border_style="magenta",
    ))


def _run_image_prompt(session: ImageSession, prompt_text: str) -> None:
    """Run local CPU image generation for a prompt and print saved paths."""
    try:
        res = _generate_image_with_feedback(session, prompt_text, diag=_cli.console)
    except KeyboardInterrupt:
        _cli.console.print("\n[yellow]Interrupted[/yellow]")
        return
    except Exception as e:
        _cli.console.print(f"[red]Generation failed:[/red] {escape(str(e))}")
        return

    for out_p in res["output_paths"]:
        _cli.console.print(f"[green]Saved:[/green] {escape(out_p)}")
    _cli.console.print(
        f"[dim]({res['width']}x{res['height']} | {res['steps']} steps | "
        f"seed={res['seed']} | {res['gen_time_s']:.2f}s)[/dim]"
    )


def _handle_image_set(session: ImageSession, args: str) -> None:
    """Handle /set <param> <value> inside ImageSession mode."""
    parts = args.split(None, 1)
    if len(parts) != 2:
        _cli.console.print("[red]Usage: /set <param> <value>[/red]")
        return
    param = parts[0].lower().replace("-", "_")
    val_str = parts[1].strip()
    try:
        if param == "width":
            applied = session.set_width(int(val_str))
        elif param == "height":
            applied = session.set_height(int(val_str))
        elif param == "steps":
            applied = session.set_steps(int(val_str))
        elif param in ("cfg", "cfg_scale"):
            applied = session.set_cfg_scale(float(val_str))
        elif param == "guidance":
            applied = session.set_guidance(float(val_str))
        elif param in ("sampler", "sample_method"):
            applied = session.set_sampler(val_str)
        elif param == "scheduler":
            applied = session.set_scheduler(val_str)
        elif param == "seed":
            applied = session.set_seed(int(val_str))
        elif param in ("threads", "t"):
            applied = session.set_threads(int(val_str))
        elif param == "strength":
            applied = session.set_strength(float(val_str))
        elif param == "clip_skip":
            applied = session.set_clip_skip(int(val_str))
        elif param in ("batch_count", "count"):
            applied = session.set_batch_count(int(val_str))
        elif param == "vae_tiling":
            session.vae_tiling = _parse_bool_toggle(val_str)
            applied = "on" if session.vae_tiling else "off"
        elif param in ("negative", "neg", "negative_prompt"):
            applied = session.set_negative_prompt(val_str)
        else:
            _cli.console.print(f"[red]Unknown image parameter: {escape(param)}[/red]")
            return
        _cli.console.print(f"[green]Set {escape(param)} = {escape(str(applied))}[/green]")
    except ValueError as e:
        _cli.console.print(f"[red]{escape(str(e))}[/red]")


def _handle_image_command(
    session: ImageSession,
    user_input: str,
    *,
    model_dir: Optional[Path] = None,
) -> tuple[bool, Optional[Path]]:
    """Handle slash commands in ImageSession mode. Returns (should_exit, switch_to_text_model)."""
    raw = user_input.strip()[1:].strip()
    if not raw:
        _cli.console.print("[red]Unknown command: /[/red]")
        _cli.console.print("Type [cyan]/help[/cyan] for available commands")
        return False, None

    parts = raw.split(None, 1)
    cmd = parts[0].lower()
    args = parts[1].strip() if len(parts) > 1 else ""

    if cmd in ("exit", "quit", "q"):
        _cli.console.print("[yellow]Goodbye![/yellow]")
        return True, None
    if cmd in ("help", "h"):
        _show_image_help()
        return False, None
    if cmd == "params":
        _show_image_params(session)
        return False, None
    if cmd == "set":
        _handle_image_set(session, args)
        return False, None
    if cmd in ("neg", "negative"):
        if not args:
            _cli.console.print(
                f"[cyan]Negative prompt:[/cyan] {escape(session.negative_prompt) if session.negative_prompt else '(none)'}"
            )
            return False, None
        if args.lower() in ("clear", "none", "off", "reset"):
            session.set_negative_prompt("")
            _cli.console.print("[green]Negative prompt cleared[/green]")
            return False, None
        session.set_negative_prompt(args)
        _cli.console.print(f"[green]Negative prompt set:[/green] {escape(session.negative_prompt)}")
        return False, None
    if cmd == "size":
        if not args:
            _cli.console.print(f"[cyan]Size:[/cyan] {session.width}x{session.height}")
            return False, None
        try:
            w, h = session.set_size(args)
            _cli.console.print(f"[green]Set size = {w}x{h}[/green]")
        except ValueError as e:
            _cli.console.print(f"[red]{escape(str(e))}[/red]")
        return False, None
    if cmd == "steps":
        if not args:
            _cli.console.print(f"[cyan]Steps:[/cyan] {session.steps}")
            return False, None
        try:
            val = session.set_steps(int(args))
            _cli.console.print(f"[green]Set steps = {val}[/green]")
        except ValueError as e:
            _cli.console.print(f"[red]{escape(str(e))}[/red]")
        return False, None
    if cmd in ("cfg", "cfg-scale", "cfg_scale"):
        if not args:
            _cli.console.print(f"[cyan]CFG scale:[/cyan] {session.cfg_scale}")
            return False, None
        try:
            val = session.set_cfg_scale(float(args))
            _cli.console.print(f"[green]Set cfg_scale = {val}[/green]")
        except ValueError as e:
            _cli.console.print(f"[red]{escape(str(e))}[/red]")
        return False, None
    if cmd == "sampler":
        if not args:
            from .image_gen import IMAGE_SAMPLERS

            _cli.console.print(
                f"[cyan]Sampler:[/cyan] {escape(session.sample_method)}\n"
                f"[dim]Available: {', '.join(IMAGE_SAMPLERS)}[/dim]"
            )
            return False, None
        try:
            val = session.set_sampler(args)
            _cli.console.print(f"[green]Set sampler = {escape(val)}[/green]")
        except ValueError as e:
            _cli.console.print(f"[red]{escape(str(e))}[/red]")
        return False, None
    if cmd == "scheduler":
        if not args:
            from .image_gen import IMAGE_SCHEDULERS

            _cli.console.print(
                f"[cyan]Scheduler:[/cyan] {escape(session.scheduler)}\n"
                f"[dim]Available: {', '.join(IMAGE_SCHEDULERS)}[/dim]"
            )
            return False, None
        try:
            val = session.set_scheduler(args)
            _cli.console.print(f"[green]Set scheduler = {escape(val)}[/green]")
        except ValueError as e:
            _cli.console.print(f"[red]{escape(str(e))}[/red]")
        return False, None
    if cmd == "seed":
        if not args:
            _cli.console.print(f"[cyan]Seed:[/cyan] {session.seed}")
            return False, None
        try:
            val = session.set_seed(int(args))
            _cli.console.print(f"[green]Set seed = {val}[/green]")
        except ValueError:
            _cli.console.print("[red]Usage: /seed <integer> (-1 for random)[/red]")
        return False, None
    if cmd in ("output", "out"):
        if not args:
            _cli.console.print(f"[cyan]Output directory:[/cyan] {escape(str(session.output_dir))}")
            return False, None
        out_dir = Path(args).expanduser()
        if out_dir.exists() and not out_dir.is_dir():
            _cli.console.print(f"[red]Not a directory:[/red] {escape(str(out_dir))}")
            return False, None
        session.output_dir = out_dir
        _cli.console.print(f"[green]Output directory set to {escape(str(out_dir))}[/green]")
        return False, None
    if cmd in ("history", "hist"):
        if not session.history:
            _cli.console.print("[yellow]No images generated yet[/yellow]")
            return False, None
        items = session.history
        if args:
            if not (args.isascii() and args.isdigit()) or int(args) <= 0:
                _cli.console.print("[red]Usage: /history [positive_count][/red]")
                return False, None
            items = items[-int(args) :]
        lines = []
        start_i = len(session.history) - len(items) + 1
        for idx, rec in enumerate(items, start_i):
            paths_str = ", ".join(escape(p) for p in rec["output_paths"])
            lines.append(
                f"[dim]\\[{idx}][/dim] [cyan]{escape(rec['prompt'])}[/cyan] "
                f"[dim]({rec['width']}x{rec['height']}, steps={rec['steps']}, "
                f"seed={rec['seed']}, {rec['gen_time_s']:.2f}s)[/dim]\n  -> {paths_str}"
            )
        _cli.console.print(Panel("\n".join(lines), title="Generated Images", border_style="magenta"))
        return False, None
    if cmd in ("regen", "retry"):
        if not session.last_prompt:
            _cli.console.print("[yellow]No previous prompt to regenerate[/yellow]")
            return False, None
        _run_image_prompt(session, session.last_prompt)
        return False, None
    if cmd == "info":
        target_p = Path(session.model_path)
        if args:
            manager = _cli.get_model_manager(model_dir)
            try:
                target_p = manager.resolve_model(args)
            except (ValueError, FileNotFoundError) as e:
                _cli.console.print(f"[red]{escape(str(e))}[/red]")
                return False, None
        try:
            _render_model_info_panel(inspect_gguf(target_p))
        except Exception as e:
            _cli.console.print(f"[red]Failed to inspect model:[/red] {escape(str(e))}")
        return False, None
    if cmd in ("model", "m"):
        manager = _cli.get_model_manager(model_dir)
        models = manager.list_models()
        if not args:
            if not models:
                _cli.console.print(f"[red]No GGUF models found in {escape(str(manager.model_dir))}[/red]")
                return False, None
            _render_model_list(
                manager,
                models,
                title="Available Models",
                active_path=Path(session.model_path),
            )
            _cli.console.print("[dim]Usage: /model <number|filename|path>[/dim]")
            return False, None
        try:
            target_path = manager.resolve_model(args, models)
        except (ValueError, FileNotFoundError) as e:
            _cli.console.print(f"[red]{escape(str(e))}[/red]")
            return False, None
        if str(target_path) == session.model_path:
            _cli.console.print(f"[yellow]Already using {escape(target_path.name)}[/yellow]")
            return False, None

        target_kind = probe_gguf_kind(target_path)
        if target_kind.get("model_kind") == "audio":
            _cli.console.print(
                f"[red]'{escape(target_path.name)}' is an audio/TTS model, not supported here.[/red]"
            )
            return False, None
        if target_kind.get("is_image_companion"):
            _cli.console.print(
                f"[red]'{escape(target_path.name)}' is a companion image component, not runnable.[/red]"
            )
            return False, None
        if target_kind.get("model_kind") != "image":
            return False, target_path

        _cli.console.print(f"[yellow]Switching image model to {escape(target_path.name)}...[/yellow]")
        try:
            session.set_model(str(target_path))
        except Exception as e:
            _cli.console.print(f"[red]Failed to load model:[/red] {escape(str(e))}")
            return False, None
        _cli.console.print(f"[green]Loaded image model: {escape(target_path.name)}[/green]")
        return False, None

    _cli.console.print(f"[red]Unknown command: /{escape(cmd)}[/red]")
    _cli.console.print("Type [cyan]/help[/cyan] for available commands")
    return False, None


def _dispatch_image_input(
    session: ImageSession,
    user_input: str,
    *,
    model_dir: Optional[Path] = None,
) -> tuple[bool, Optional[Path]]:
    """Route input in ImageSession mode as slash command, escaped // prompt, or image prompt."""
    stripped = user_input.strip()
    if not stripped:
        return False, None
    if stripped.startswith("//"):
        _run_image_prompt(session, stripped[1:])
        return False, None
    if stripped.startswith("/"):
        return _handle_image_command(session, user_input, model_dir=model_dir)
    _run_image_prompt(session, stripped)
    return False, None

# Lazy proxy for clichat.main: lookups on _cli happen at call time and never
# trigger loading main at import time (see _main_proxy.py).
from ._main_proxy import main_proxy as _cli  # noqa: E402
