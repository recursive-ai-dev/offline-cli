"""Main CLI entry point for clichat."""

import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import typer
from llama_cpp import LlamaGrammar
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn, TimeElapsedColumn
from rich.prompt import Confirm, Prompt
from rich.table import Table

from . import __version__
from ._atomic import atomic_write_text, get_backup_path
from ._llama_compat import grammar_from_json_schema, grammar_from_string
from .bench import (
    format_batch_records,
    load_batch_dataset,
    run_batch_evaluation,
    run_model_benchmark,
)
from .chat import (
    CTX_POLICIES,
    ChatSession,
    ContextOverflowError,
    filter_sessions,
    inspect_session_file,
)
from .config import (
    get_config_path,
    load_config,
    render_default_config_toml,
    resolve_preset,
    resolve_runtime_settings,
)
from .image_gen import IMAGE_SAMPLERS, IMAGE_SCHEDULERS, ImageSession
from .info import (
    extract_model_info,
    format_bytes,
    format_params,
    inspect_gguf,
    probe_gguf_kind,
)
from .models import ModelManager
from .prompts import (
    get_prompt_dir,
    inject_attachments_into_message,
    list_prompt_profiles,
    parse_prompt_card,
    profile_display_name,
    read_attachment,
    resolve_prompt_profile,
)
from .rag import (
    build_index,
    format_rag_prompt,
    list_indexes,
    query_index,
    resolve_index_path,
)
from .terminal import ReadlineSession, read_chat_input, stream_assistant_output

app = typer.Typer(
    name="clichat",
    help="Local LLM chat & coding agent - runs GGUF models from ~/Downloads purely on CPU",
    add_completion=False,
    no_args_is_help=False,
)

console = Console()
err_console = Console(stderr=True)
MODEL_DIR = Path.home() / "Downloads"
SESSION_DIR = Path.home() / ".local" / "share" / "clichat" / "sessions"


def _version_callback(value: bool) -> None:
    """Print clichat version and exit when --version is passed."""
    if value:
        typer.echo(f"clichat {__version__}")
        raise typer.Exit()


@app.callback(invoke_without_command=True)
def _root_callback(
    ctx: typer.Context,
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        callback=_version_callback,
        is_eager=True,
        help="Show version and exit.",
    ),
) -> None:
    """Local LLM chat & offline coding agent CLI."""
    if ctx.invoked_subcommand is None:
        _launch_tui(
            ctx=ctx,
            model=None,
            model_dir=None,
            workspace=None,
            ctx_size=4096,
            threads=0,
            kv_type="f16",
            auto_approve=False,
            show_thinking=True,
        )


def get_model_manager(model_dir: Optional[Path] = None) -> ModelManager:
    """Get model manager instance."""
    return ModelManager(model_dir if model_dir is not None else MODEL_DIR)


def _is_cli_explicit(ctx: Optional[typer.Context], param_name: str) -> bool:
    """Return True if a Typer parameter came from CLI/env rather than its default."""
    if ctx is None:
        return False
    source = ctx.get_parameter_source(param_name)
    return source is not None and getattr(source, "name", "DEFAULT") != "DEFAULT"


def _load_user_config_or_exit(diag: Console) -> Dict[str, Any]:
    """Load ~/.config/clichat/config.toml (respecting CLICHAT_CONFIG) or exit on error."""
    try:
        config = load_config()
    except Exception as e:
        diag.print(f"[red]Failed to load config:[/red] {escape(str(e))}")
        raise typer.Exit(1)
    for warning in config.get("warnings", []):
        diag.print(
            f"[yellow]Config warning:[/yellow] unknown key "
            f"'{escape(str(warning))}' in {escape(str(config.get('path')))}"
        )
    return config


def _resolve_model_dir(
    cli_model_dir: Optional[Path],
    ctx: Optional[typer.Context],
    config: Dict[str, Any],
) -> Optional[Path]:
    """Resolve effective model_dir from CLI/env, then config.toml, then default MODEL_DIR."""
    if cli_model_dir is not None or _is_cli_explicit(ctx, "model_dir"):
        return cli_model_dir
    cfg_dir = config.get("defaults", {}).get("model_dir")
    if isinstance(cfg_dir, Path):
        return cfg_dir
    return None


def _model_kind_badge(model_path: Path) -> str:
    """Return a concise Rich markup tag for non-LLM GGUFs (image/audio)."""
    kind_info = probe_gguf_kind(model_path)
    kind = kind_info.get("model_kind")
    if kind == "image":
        if kind_info.get("is_image_companion"):
            label = escape(str(kind_info.get("image_arch") or "image component"))
            return f" [dim]\\[{label}][/dim]"
        arch = escape(str(kind_info.get("image_arch") or "image"))
        return f" [magenta]\\[image: {arch}][/magenta]"
    if kind == "audio":
        return " [dim]\\[audio][/dim]"
    return ""


def _render_model_list(
    manager: ModelManager,
    models: List[Path],
    *,
    title: str = "Available Models",
    active_path: Optional[Path] = None,
) -> None:
    """Render a numbered list of GGUF models with sizes."""
    console.print(Panel.fit(f"[bold]{escape(title)}[/bold]", border_style="blue"))
    active_resolved = active_path.resolve() if active_path and active_path.exists() else None
    for i, m in enumerate(models, 1):
        size_gb = m.stat().st_size / (1024**3)
        is_active = False
        if active_path is not None:
            is_active = (
                m.resolve() == active_resolved
                if active_resolved is not None and m.exists()
                else m.name == active_path.name
            )
        marker = " [green](active)[/green]" if is_active else ""
        badge = _model_kind_badge(m)
        label = escape(manager.display_name(m))
        console.print(
            f"  [cyan]{i}.[/cyan] {label} ([green]{size_gb:.1f} GB[/green]){badge}{marker}"
        )


def _is_runnable_image_model(path: Path) -> bool:
    """Return True if path is a runnable diffusion image-generation GGUF."""
    info = probe_gguf_kind(path)
    return info.get("model_kind") == "image" and not info.get("is_image_companion", False)


def _is_text_llm_model(path: Path) -> bool:
    """Return True if path appears to be a text LLM GGUF."""
    return probe_gguf_kind(path).get("model_kind") == "text"


def _select_initial_model(
    manager: ModelManager,
    model: Optional[str],
    *,
    interactive: bool,
    diag_console: Optional[Console] = None,
    prefer_kind: Optional[str] = None,
    require_kind: Optional[str] = None,
) -> Path:
    """Resolve CLI model argument or prompt/default from available GGUF models."""
    diag = diag_console or console
    if model is not None:
        try:
            return manager.resolve_model(model)
        except (ValueError, FileNotFoundError) as e:
            diag.print(f"[red]{escape(str(e))}[/red]")
            raise typer.Exit(1)

    models = manager.list_models()
    if not models:
        diag.print(f"[red]No GGUF models found in {escape(str(manager.model_dir))}[/red]")
        raise typer.Exit(1)

    if require_kind == "image":
        models = [m for m in models if _is_runnable_image_model(m)]
        if not models:
            diag.print(
                f"[red]No image-generation GGUF models found in {escape(str(manager.model_dir))}[/red]"
            )
            raise typer.Exit(1)
    elif require_kind == "text":
        models = [m for m in models if _is_text_llm_model(m)]
        if not models:
            diag.print(
                f"[red]No text LLM GGUF models found in {escape(str(manager.model_dir))}[/red]"
            )
            raise typer.Exit(1)

    if interactive:
        _render_model_list(manager, models, title="Select a model:")
        try:
            choice = Prompt.ask(
                "Enter number",
                choices=[str(i) for i in range(1, len(models) + 1)],
                console=console,
            )
        except (KeyboardInterrupt, EOFError):
            console.print("\n[yellow]Cancelled[/yellow]")
            raise typer.Exit(0)
        return models[int(choice) - 1]

    if prefer_kind == "text":
        text_models = [m for m in models if _is_text_llm_model(m)]
        if text_models:
            model_path = text_models[0]
        else:
            runnable = [
                m
                for m in models
                if _is_runnable_image_model(m) or _is_text_llm_model(m)
            ]
            model_path = runnable[0] if runnable else models[0]
    elif prefer_kind == "image":
        img_models = [m for m in models if _is_runnable_image_model(m)]
        model_path = img_models[0] if img_models else models[0]
    else:
        model_path = models[0]
    diag.print(f"[yellow]Using first model:[/yellow] {escape(manager.display_name(model_path))}")
    return model_path


def _read_char_file(file_path: Path) -> str:
    """Read and validate a non-empty UTF-8 character prompt file (plain or structured card)."""
    card = parse_prompt_card(file_path)
    content = card.get("char_prompt") or card.get("content") or card.get("system_prompt") or ""
    if not content:
        raise ValueError("File is empty")
    return content


def _resolve_initial_prompts(
    *,
    ctx: typer.Context,
    settings: Dict[str, Any],
    charfile: Optional[Path],
    diag: Console,
) -> tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]:
    """Resolve --system @name, --char @name, --charfile, and recommended card sampling."""
    if settings.get("char") and charfile is not None:
        diag.print("[red]Specify either --char or --charfile, not both[/red]")
        raise typer.Exit(1)

    system_val: Optional[str] = settings.get("system")
    char_val: Optional[str] = settings.get("char")
    card_sampling: Dict[str, Any] = {}
    greeting_info: Optional[Dict[str, Any]] = None

    if isinstance(system_val, str) and system_val.strip().startswith("@"):
        try:
            card = parse_prompt_card(resolve_prompt_profile(system_val))
        except Exception as e:
            diag.print(f"[red]Failed to load system profile:[/red] {escape(str(e))}")
            raise typer.Exit(1)
        system_val = card.get("system_prompt") or card.get("content") or card.get("char_prompt")
        if card.get("char_prompt") and not char_val and charfile is None:
            char_val = card["char_prompt"]
        card_sampling.update(card.get("sampling") or {})
        if card.get("greeting"):
            greeting_info = {"name": card.get("name"), "greeting": card["greeting"]}

    if charfile is not None:
        try:
            card = parse_prompt_card(charfile)
        except Exception as e:
            diag.print(f"[red]Failed to load character file:[/red] {escape(str(e))}")
            raise typer.Exit(1)
        char_val = card.get("char_prompt") or card.get("content") or card.get("system_prompt")
        if card.get("system_prompt") and not _is_cli_explicit(ctx, "system") and not settings.get("system"):
            system_val = card["system_prompt"]
        card_sampling.update(card.get("sampling") or {})
        if card.get("greeting"):
            greeting_info = {"name": card.get("name"), "greeting": card["greeting"]}
    elif isinstance(char_val, str) and char_val.strip().startswith("@"):
        try:
            card = parse_prompt_card(resolve_prompt_profile(char_val))
        except Exception as e:
            diag.print(f"[red]Failed to load character profile:[/red] {escape(str(e))}")
            raise typer.Exit(1)
        char_val = card.get("char_prompt") or card.get("content") or card.get("system_prompt")
        if card.get("system_prompt") and not _is_cli_explicit(ctx, "system") and not settings.get("system"):
            system_val = card["system_prompt"]
        card_sampling.update(card.get("sampling") or {})
        if card.get("greeting"):
            greeting_info = {"name": card.get("name"), "greeting": card["greeting"]}

    for key, val in card_sampling.items():
        cli_key = _CLI_PARAM_NAMES.get(key, key)
        if not _is_cli_explicit(ctx, cli_key) and not _is_cli_explicit(ctx, "preset"):
            settings[key] = val

    settings["system"] = system_val
    return char_val, system_val, greeting_info


def _render_model_info_panel(info: Dict[str, Any], *, show_template: bool = False) -> None:
    """Render GGUF metadata and RAM estimate as a formatted Rich panel."""
    params_str = format_params(info.get("n_params"))
    if info.get("size_label"):
        params_str = f"{params_str} ({info['size_label']})"

    model_kind = info.get("model_kind", "text")
    if model_kind == "image":
        comps = info.get("image_components") or []
        comp_label = ", ".join(comps) if comps else "unknown"
        if info.get("is_image_companion"):
            kind_desc = "Image Component (companion file)"
        elif info.get("is_standalone_diffusion"):
            kind_desc = "Image Generation (standalone UNet/DiT; needs --vae / encoders)"
        else:
            kind_desc = "Image Generation (full checkpoint)"
        tensor_count = info.get("tensor_count")
        if tensor_count:
            params_str = f"{params_str} ({tensor_count} tensors)"
        lines = [
            f"[cyan]File:[/cyan] {escape(info['file_name'])} ({format_bytes(info.get('file_size_bytes'))})",
            f"[cyan]Name:[/cyan] {escape(info['name'])}",
            f"[cyan]Kind:[/cyan] {escape(kind_desc)}",
            f"[cyan]Architecture:[/cyan] {escape(info['architecture'])}",
            f"[cyan]Components:[/cyan] {escape(comp_label)}",
            f"[cyan]Quantization:[/cyan] {escape(info['quantization'])}",
            f"[cyan]Parameters:[/cyan] {escape(params_str)}",
            f"[cyan]Weights Size:[/cyan] {format_bytes(info.get('model_size_bytes'))}",
            f"[cyan]Est. Compute Scratch:[/cyan] {format_bytes(info.get('estimated_overhead_bytes'))}",
            f"[cyan]Est. Total CPU RAM:[/cyan] {format_bytes(info.get('estimated_total_bytes'))}",
        ]
        console.print(Panel("\n".join(lines), title="GGUF Image Model Info", border_style="magenta"))
        if show_template:
            console.print("[dim]Image generation models do not use a chat template.[/dim]")
        return

    if model_kind == "audio":
        lines = [
            f"[cyan]File:[/cyan] {escape(info['file_name'])} ({format_bytes(info.get('file_size_bytes'))})",
            f"[cyan]Name:[/cyan] {escape(info['name'])}",
            "[cyan]Kind:[/cyan] Audio / Text-to-Speech (not supported for chat or image generation)",
            f"[cyan]Architecture:[/cyan] {escape(info['architecture'])}",
            f"[cyan]Quantization:[/cyan] {escape(info['quantization'])}",
            f"[cyan]Parameters:[/cyan] {escape(params_str)}",
            f"[cyan]Weights Size:[/cyan] {format_bytes(info.get('model_size_bytes'))}",
        ]
        console.print(Panel("\n".join(lines), title="GGUF Audio Model Info", border_style="yellow"))
        return

    n_ctx_train = info.get("n_ctx_train")
    train_ctx_str = str(n_ctx_train) if n_ctx_train else "unknown"
    vocab_str = str(info["vocab_size"]) if info.get("vocab_size") else "unknown"
    layers_str = str(info["n_layers"]) if info.get("n_layers") else "unknown"
    embd_str = str(info["n_embd"]) if info.get("n_embd") else "unknown"

    if info.get("has_chat_template"):
        variants = info.get("chat_template_variants") or []
        tpl_status = "embedded"
        if variants:
            tpl_status += f" (+ {', '.join(variants)})"
    else:
        tpl_status = "none embedded"

    kv_est = format_bytes(info.get("estimated_kv_bytes"))
    overhead_est = format_bytes(info.get("estimated_overhead_bytes"))
    total_est = format_bytes(info.get("estimated_total_bytes"))
    fa_label = "on" if info.get("flash_attn") else "off"

    lines = [
        f"[cyan]File:[/cyan] {escape(info['file_name'])} ({format_bytes(info.get('file_size_bytes'))})",
        f"[cyan]Name:[/cyan] {escape(info['name'])}",
        f"[cyan]Architecture:[/cyan] {escape(info['architecture'])}",
        f"[cyan]Quantization:[/cyan] {escape(info['quantization'])}",
        f"[cyan]Parameters:[/cyan] {escape(params_str)}",
        f"[cyan]Training Context:[/cyan] {train_ctx_str}",
        f"[cyan]Layers / Embedding / Vocab:[/cyan] {layers_str} / {embd_str} / {vocab_str}",
        f"[cyan]Chat Template:[/cyan] {escape(tpl_status)} "
        f"(format: {escape(info.get('chat_format') or 'auto')})",
        f"[cyan]Weights Size:[/cyan] {format_bytes(info.get('model_size_bytes'))}",
        f"[cyan]Est. KV Cache (ctx={info['target_ctx']}, {info['kv_type']}):[/cyan] {kv_est}",
        f"[cyan]Est. Compute + Logits (flash_attn={fa_label}):[/cyan] {overhead_est}",
        f"[cyan]Est. Total CPU RAM:[/cyan] {total_est}",
    ]
    if info.get("sliding_window"):
        lines.insert(7, f"[cyan]Sliding Window:[/cyan] {info['sliding_window']}")

    console.print(Panel("\n".join(lines), title="GGUF Model Info", border_style="blue"))

    if show_template:
        tpl = info.get("chat_template")
        if tpl:
            console.print(Panel(escape(tpl), title="Embedded Chat Template", border_style="dim"))
        else:
            console.print("[yellow]No embedded tokenizer.chat_template found[/yellow]")


def _build_session_from_settings(
    *,
    model_path: Path,
    settings: Dict[str, Any],
    char_prompt: Optional[str],
    flash_attn_override: Optional[bool],
    diag: Console,
) -> ChatSession:
    """Construct a ChatSession from resolved settings with consistent error reporting."""
    try:
        session = ChatSession(
            model_path=str(model_path),
            ctx_size=settings["ctx_size"],
            threads=settings["threads"],
            temperature=settings["temperature"],
            top_p=settings["top_p"],
            top_k=settings["top_k"],
            min_p=settings["min_p"],
            repeat_penalty=settings["repeat_penalty"],
            max_tokens=settings["max_tokens"],
            seed=settings["seed"],
            system_prompt=settings["system"],
            char_prompt=char_prompt,
            chat_format=settings["chat_format"],
            threads_batch=settings["threads_batch"],
            batch_size=settings["batch_size"],
            ubatch_size=settings["ubatch_size"],
            mlock=settings["mlock"],
            flash_attn=flash_attn_override,
            numa=settings["numa"],
            kv_type=settings["kv_type"],
            ctx_policy=settings["ctx_policy"],
            markdown=settings["markdown"],
        )
        session.ctx_warn_pct = int(settings.get("ctx_warn_pct", 85))
        return session
    except Exception as e:
        diag.print(f"[red]Failed to load model:[/red] {escape(str(e))}")
        raise typer.Exit(1)


def _build_image_session_from_settings(
    *,
    model_path: Path,
    settings: Dict[str, Any],
    diag: Console,
    width: Optional[int] = None,
    height: Optional[int] = None,
    steps: Optional[int] = None,
    cfg_scale: Optional[float] = None,
    guidance: float = 3.5,
    sampler: Optional[str] = None,
    scheduler: Optional[str] = None,
    negative_prompt: Optional[str] = None,
    clip_skip: int = -1,
    batch_count: int = 1,
    strength: float = 0.75,
    vae_tiling: bool = False,
    mmap: bool = True,
    vae: Optional[Path] = None,
    clip_l: Optional[Path] = None,
    clip_g: Optional[Path] = None,
    t5xxl: Optional[Path] = None,
    llm_encoder: Optional[Path] = None,
    taesd: Optional[Path] = None,
    lora_dir: Optional[Path] = None,
    control_net: Optional[Path] = None,
    upscaler: Optional[Path] = None,
) -> ImageSession:
    """Construct an ImageSession from resolved settings with consistent error reporting."""
    eff_width = width if width is not None else settings.get("image_width")
    eff_height = height if height is not None else settings.get("image_height")
    eff_steps = steps if steps is not None else int(settings.get("image_steps", 20))
    eff_cfg = cfg_scale if cfg_scale is not None else settings.get("image_cfg_scale")
    eff_sampler = sampler if sampler is not None else str(settings.get("image_sampler", "default"))
    eff_sched = scheduler if scheduler is not None else str(settings.get("image_scheduler", "default"))
    eff_neg = (
        negative_prompt
        if negative_prompt is not None
        else str(settings.get("image_negative_prompt") or "")
    )
    eff_out_dir = settings.get("image_output_dir")
    try:
        return ImageSession(
            model_path=str(model_path),
            threads=int(settings.get("threads", 0)),
            width=eff_width,
            height=eff_height,
            steps=eff_steps,
            cfg_scale=eff_cfg,
            guidance=guidance,
            sample_method=eff_sampler,
            scheduler=eff_sched,
            negative_prompt=eff_neg,
            seed=int(settings.get("seed", -1)),
            clip_skip=clip_skip,
            batch_count=batch_count,
            strength=strength,
            flash_attn=bool(settings.get("flash_attn", False)),
            vae_tiling=vae_tiling,
            mmap=mmap,
            vae_path=str(vae) if vae is not None else None,
            clip_l_path=str(clip_l) if clip_l is not None else None,
            clip_g_path=str(clip_g) if clip_g is not None else None,
            t5xxl_path=str(t5xxl) if t5xxl is not None else None,
            llm_path=str(llm_encoder) if llm_encoder is not None else None,
            taesd_path=str(taesd) if taesd is not None else None,
            lora_dir=str(lora_dir) if lora_dir is not None else None,
            control_net_path=str(control_net) if control_net is not None else None,
            upscaler_path=str(upscaler) if upscaler is not None else None,
            output_dir=eff_out_dir if isinstance(eff_out_dir, Path) else None,
        )
    except Exception as e:
        diag.print(f"[red]Failed to load image model:[/red] {escape(str(e))}")
        raise typer.Exit(1)


def _generate_image_with_feedback(
    image_session: ImageSession,
    prompt: str,
    *,
    diag: Console,
    output_path: Optional[Path] = None,
    init_image: Optional[Path] = None,
    mask_image: Optional[Path] = None,
    control_image: Optional[Path] = None,
    control_strength: float = 0.9,
) -> Dict[str, Any]:
    """Run local CPU image generation with terminal progress feedback."""
    if diag.is_terminal:
        with Progress(
            SpinnerColumn(),
            TextColumn("[cyan]{task.description}[/cyan]"),
            BarColumn(),
            TaskProgressColumn(),
            TimeElapsedColumn(),
            console=diag,
            transient=True,
        ) as progress:
            task_id = progress.add_task(
                f"Generating {image_session.width}x{image_session.height}",
                total=image_session.steps,
            )

            def _on_step(step: int, total_steps: int, _elapsed: float) -> None:
                if total_steps > 0:
                    progress.update(
                        task_id,
                        total=total_steps,
                        completed=min(step, total_steps),
                        description=f"Sampling step {step}/{total_steps}",
                    )

            return image_session.generate(
                prompt,
                init_image=init_image,
                mask_image=mask_image,
                control_image=control_image,
                control_strength=control_strength,
                output_path=output_path,
                progress_callback=_on_step,
            )

    diag.print(
        f"[dim]Generating {image_session.width}x{image_session.height} "
        f"({image_session.steps} steps)...[/dim]"
    )
    return image_session.generate(
        prompt,
        init_image=init_image,
        mask_image=mask_image,
        control_image=control_image,
        control_strength=control_strength,
        output_path=output_path,
    )


_CLI_PARAM_NAMES = {
    "temperature": "temp",
    "show_speed": "speed",
    "rag_index": "index",
    "rag_embed_model": "embed_model",
}


def _resolve_cli_settings(
    ctx: typer.Context,
    *,
    raw_values: Dict[str, Any],
    diag: Console,
) -> tuple[Dict[str, Any], Dict[str, Any], Optional[bool]]:
    """Load config.toml and merge presets and explicit CLI overrides."""
    config = _load_user_config_or_exit(diag)
    cli_sources = {
        key: _is_cli_explicit(ctx, _CLI_PARAM_NAMES.get(key, key))
        for key in raw_values
    }
    try:
        resolved = resolve_runtime_settings(
            cli_values=raw_values,
            cli_sources=cli_sources,
            config=config,
        )
    except ValueError as e:
        diag.print(f"[red]{escape(str(e))}[/red]")
        raise typer.Exit(1)

    if resolved["flash_attn"] or cli_sources.get("flash_attn", False):
        flash_attn_override: Optional[bool] = bool(resolved["flash_attn"])
    else:
        flash_attn_override = None

    return resolved, config, flash_attn_override


@app.command("list")
def list_models(
    ctx: typer.Context,
    model_dir: Optional[Path] = typer.Option(
        None,
        "--model-dir",
        envvar="CLICHAT_MODEL_DIR",
        help="Directory to scan for GGUF models",
    ),
) -> None:
    """List available GGUF models in ~/Downloads (or --model-dir)."""
    config = _load_user_config_or_exit(console)
    effective_dir = _resolve_model_dir(model_dir, ctx, config)
    manager = get_model_manager(effective_dir)
    models = manager.list_models()

    if not models:
        console.print(f"[yellow]No GGUF models found in {escape(str(manager.model_dir))}[/yellow]")
        console.print("Download a GGUF model from Hugging Face (e.g., from TheBloke or bartowski)")
        return

    _render_model_list(manager, models, title="Available Models")


@app.command("config")
def show_config(
    init: bool = typer.Option(False, "--init", help="Create starter config.toml if missing"),
    force: bool = typer.Option(False, "--force", help="Overwrite existing config.toml with --init"),
    path_only: bool = typer.Option(False, "--path", help="Print resolved config.toml path and exit"),
) -> None:
    """Show active configuration path, defaults, and sampling presets."""
    target = get_config_path()
    if path_only:
        typer.echo(str(target))
        return

    if init:
        if target.exists() and not force:
            console.print(
                f"[yellow]Config already exists at {escape(str(target))}[/yellow]\n"
                "[dim]Pass --force to overwrite with starter defaults.[/dim]"
            )
            raise typer.Exit(1)
        atomic_write_text(target, render_default_config_toml(), encoding="utf-8")
        console.print(f"[green]Wrote starter config to {escape(str(target))}[/green]")
        return

    config = _load_user_config_or_exit(console)
    status = "[green]loaded[/green]" if config["exists"] else "[dim]not found (using defaults)[/dim]"
    presets = ", ".join(sorted(config["presets"].keys()))
    defaults = config["defaults"]
    default_lines = (
        "\n".join(f"  {escape(str(k))} = {escape(str(v))}" for k, v in sorted(defaults.items()))
        if defaults
        else "  (none)"
    )
    console.print(Panel(
        f"[cyan]Path:[/cyan] {escape(str(config['path']))} ({status})\n"
        f"[cyan]Presets:[/cyan] {escape(presets)}\n"
        f"[cyan]Overrides:[/cyan]\n{default_lines}",
        title="clichat Configuration",
        border_style="blue",
    ))


@app.command("info")
def model_info(
    ctx: typer.Context,
    model: Optional[str] = typer.Argument(None, help="Model filename, path, or number from list"),
    model_dir: Optional[Path] = typer.Option(
        None, "--model-dir", envvar="CLICHAT_MODEL_DIR", help="Directory containing GGUF models"
    ),
    ctx_size: int = typer.Option(4096, "--ctx", "-c", help="Target context size for RAM estimate"),
    kv_type: str = typer.Option("f16", "--kv-type", help="Target KV cache type (f16, q8_0, q4_0)"),
    batch_size: int = typer.Option(512, "--batch-size", help="Target batch size for RAM estimate"),
    ubatch_size: int = typer.Option(512, "--ubatch-size", help="Target micro-batch size for RAM estimate"),
    flash_attn: bool = typer.Option(False, "--flash-attn/--no-flash-attn", help="Assume flash attention"),
    template: bool = typer.Option(False, "--template", help="Print embedded Jinja2 chat template"),
) -> None:
    """Inspect GGUF metadata, architecture, chat template, and RAM estimate."""
    config = _load_user_config_or_exit(console)
    cfg_defaults = config.get("defaults", {})
    effective_dir = _resolve_model_dir(model_dir, ctx, config)
    target_ctx = (
        ctx_size
        if _is_cli_explicit(ctx, "ctx_size")
        else int(cfg_defaults.get("ctx_size", ctx_size))
    )
    target_kv = (
        kv_type
        if _is_cli_explicit(ctx, "kv_type")
        else str(cfg_defaults.get("kv_type", kv_type))
    )
    target_batch = (
        batch_size
        if _is_cli_explicit(ctx, "batch_size")
        else int(cfg_defaults.get("batch_size", batch_size))
    )
    target_ubatch = (
        ubatch_size
        if _is_cli_explicit(ctx, "ubatch_size")
        else int(cfg_defaults.get("ubatch_size", ubatch_size))
    )
    target_fa: Optional[bool] = (
        flash_attn
        if _is_cli_explicit(ctx, "flash_attn")
        else (bool(cfg_defaults["flash_attn"]) if "flash_attn" in cfg_defaults else None)
    )
    effective_model = model if model is not None else cfg_defaults.get("model")

    manager = get_model_manager(effective_dir)
    model_path = _select_initial_model(
        manager,
        effective_model,
        interactive=sys.stdin.isatty(),
        diag_console=console,
    )
    try:
        info = inspect_gguf(
            model_path,
            target_ctx=target_ctx,
            kv_type=target_kv,
            batch_size=target_batch,
            ubatch_size=target_ubatch,
            flash_attn=target_fa,
        )
    except Exception as e:
        console.print(f"[red]Failed to inspect GGUF:[/red] {escape(str(e))}")
        raise typer.Exit(1)

    _render_model_info_panel(info, show_template=template)


def _stdin_has_real_fd() -> bool:
    """Return True if sys.stdin is backed by a real OS file descriptor (pipe/file/tty)."""
    try:
        sys.stdin.fileno()
        return True
    except Exception:
        return False


def _make_tool_approval_fn(diag_console: Console):
    """Build an explicit per-call confirmation prompt for sandboxed local tools."""

    def _approve(tool_name: str, arguments: Dict[str, Any]) -> bool:
        formatted_args = json.dumps(arguments, indent=2, ensure_ascii=False)
        diag_console.print(Panel(
            f"[bold yellow]Tool:[/bold yellow] {escape(tool_name)}\n"
            f"[cyan]Arguments:[/cyan]\n{escape(formatted_args)}",
            title="Tool Execution Approval Required",
            border_style="yellow",
        ))
        try:
            # If stdin was a real pipe (not a tty and backed by an OS fd), read approval from /dev/tty.
            if not sys.stdin.isatty() and _stdin_has_real_fd():
                try:
                    with open("/dev/tty", "r", encoding="utf-8") as tty_in:
                        diag_console.print("Approve local tool execution? [y/N]: ", end="")
                        answer = tty_in.readline().strip().lower()
                        return answer in ("y", "yes")
                except OSError:
                    return False
            return Confirm.ask(
                "Approve local tool execution?",
                default=False,
                console=diag_console,
            )
        except (KeyboardInterrupt, EOFError):
            return False

    return _approve


def _make_tool_result_printer(diag_console: Console):
    """Build a concise tool execution feedback printer."""

    def _on_result(tool_name: str, approved: bool, output: str) -> None:
        if approved:
            lines = len(output.splitlines())
            diag_console.print(
                f"[dim]Tool '{escape(tool_name)}' executed ({lines} lines returned)[/dim]"
            )
        else:
            diag_console.print(f"[yellow]Tool '{escape(tool_name)}' denied[/yellow]")

    return _on_result


def _parse_int_csv(raw: str, label: str) -> List[int]:
    """Parse a comma-separated list of integers for benchmark sweeps."""
    values: List[int] = []
    for part in raw.split(","):
        cleaned = part.strip()
        if not cleaned:
            continue
        try:
            val = int(cleaned)
        except ValueError as e:
            raise ValueError(f"Invalid integer '{cleaned}' in {label}") from e
        values.append(val)
    if not values:
        raise ValueError(f"{label} cannot be empty")
    return values


@app.command("index")
def index_command(
    ctx: typer.Context,
    directory: Optional[Path] = typer.Argument(None, help="Directory of files to index"),
    name: Optional[str] = typer.Option(None, "--name", "-n", help="Index name (default: dir name)"),
    embed_model: Optional[str] = typer.Option(
        None, "--embed-model", help="GGUF model to compute local embeddings"
    ),
    model_dir: Optional[Path] = typer.Option(
        None, "--model-dir", envvar="CLICHAT_MODEL_DIR", help="Directory containing GGUF models"
    ),
    no_embed: bool = typer.Option(
        False, "--no-embed", help="Build FTS5 lexical index only (skip embedding model)"
    ),
    list_all: bool = typer.Option(False, "--list", help="List built local RAG indexes"),
    rm_name: Optional[str] = typer.Option(None, "--rm", help="Remove a saved RAG index by name"),
) -> None:
    """Build, list, or remove offline local RAG indexes."""
    if list_all:
        indexes = list_indexes()
        if not indexes:
            console.print("[yellow]No local RAG indexes found.[/yellow]")
            return
        table = Table(title="Local RAG Indexes")
        table.add_column("Name", style="cyan")
        table.add_column("Files", justify="right")
        table.add_column("Chunks", justify="right")
        table.add_column("Emb Dim", justify="right")
        table.add_column("Source")
        for item in indexes:
            table.add_row(
                item["name"],
                item.get("file_count", "0"),
                item.get("chunk_count", "0"),
                item.get("embedding_dim", "0"),
                item.get("source_dir", ""),
            )
        console.print(table)
        return

    if rm_name:
        try:
            db_path = resolve_index_path(rm_name)
        except ValueError as e:
            console.print(f"[red]{escape(str(e))}[/red]")
            raise typer.Exit(1)
        if not db_path.exists():
            console.print(f"[red]Index not found:[/red] {escape(rm_name)}")
            raise typer.Exit(1)
        db_path.unlink()
        console.print(f"[green]Removed index '{escape(rm_name)}'[/green]")
        return

    if directory is None:
        console.print("[red]Provide a directory to index, --list, or --rm <name>[/red]")
        raise typer.Exit(1)

    config = _load_user_config_or_exit(console)
    effective_dir = _resolve_model_dir(model_dir, ctx, config)
    embed_path: Optional[str] = None
    if not no_embed:
        manager = get_model_manager(effective_dir)
        if embed_model is not None:
            try:
                resolved_embed = manager.resolve_model(embed_model)
            except (ValueError, FileNotFoundError) as e:
                console.print(f"[red]{escape(str(e))}[/red]")
                raise typer.Exit(1)
            if not _is_text_llm_model(resolved_embed):
                console.print(
                    f"[red]Model '{escape(resolved_embed.name)}' is not a text GGUF and cannot compute embeddings.[/red]"
                )
                raise typer.Exit(1)
            embed_path = str(resolved_embed)
        else:
            models = [m for m in manager.list_models() if _is_text_llm_model(m)]
            if models:
                embed_path = str(models[0])

    try:
        res = build_index(directory, name=name, embed_model_path=embed_path)
    except Exception as e:
        console.print(f"[red]Failed to build index:[/red] {escape(str(e))}")
        raise typer.Exit(1)

    mode_str = f"hybrid, dim={res['embedding_dim']}" if res["embedding_dim"] else "FTS5 lexical"
    console.print(
        f"[green]Indexed '{escape(res['name'])}'[/green]: {res['file_count']} files, "
        f"{res['chunk_count']} chunks ({escape(mode_str)}) -> {escape(res['db_path'])}"
    )
    if res.get("embedding_error"):
        console.print(
            f"[yellow]Embedding skipped ({escape(res['embedding_error'])}); built FTS5 index.[/yellow]"
        )


@app.command("bench")
def bench_command(
    ctx: typer.Context,
    models: Optional[List[str]] = typer.Argument(
        None, help="Model filename(s), path(s), or list index(es)"
    ),
    all_models: bool = typer.Option(False, "--all", help="Benchmark all discovered GGUF models"),
    model_dir: Optional[Path] = typer.Option(
        None, "--model-dir", envvar="CLICHAT_MODEL_DIR", help="Directory containing GGUF models"
    ),
    ctx_list: str = typer.Option("4096", "--ctx", "-c", help="Context size(s), comma-separated"),
    threads_list: str = typer.Option("0", "--threads", "-t", help="Thread count(s), comma-separated"),
    prompt_tokens: int = typer.Option(128, "--prompt-tokens", help="Synthetic prompt token length"),
    gen_tokens: int = typer.Option(64, "--gen-tokens", help="Generated tokens per run"),
    repeats: int = typer.Option(1, "--repeats", help="Repetitions per configuration"),
    kv_type: str = typer.Option("f16", "--kv-type", help="KV cache type (f16, q8_0, q4_0)"),
    batch_size: int = typer.Option(512, "--batch-size", help="Logical batch size (n_batch)"),
    ubatch_size: int = typer.Option(512, "--ubatch-size", help="Physical micro-batch size (n_ubatch)"),
    mlock: bool = typer.Option(False, "--mlock/--no-mlock", help="Lock weights in RAM"),
    flash_attn: bool = typer.Option(False, "--flash-attn/--no-flash-attn", help="Flash attention"),
    numa: str = typer.Option("disabled", "--numa", help="NUMA policy"),
    json_out: Optional[Path] = typer.Option(None, "--json-out", help="Write benchmark JSON to path"),
) -> None:
    """Benchmark local CPU pp tok/s, tg tok/s, TTFT, and peak RSS across models/threads/ctx."""
    config = _load_user_config_or_exit(err_console)
    effective_dir = _resolve_model_dir(model_dir, ctx, config)
    manager = get_model_manager(effective_dir)

    try:
        parsed_ctxs = _parse_int_csv(ctx_list, "--ctx")
        parsed_threads = _parse_int_csv(threads_list, "--threads")
        if any(c <= 0 for c in parsed_ctxs):
            raise ValueError("Context sizes must be positive integers")
        if any(t < 0 for t in parsed_threads):
            raise ValueError("Thread counts must be 0 (auto) or positive")
    except ValueError as e:
        err_console.print(f"[red]{escape(str(e))}[/red]")
        raise typer.Exit(1)

    target_paths: List[Path] = []
    if all_models:
        discovered = manager.list_models()
        target_paths = [p for p in discovered if _is_text_llm_model(p)]
        skipped = [p.name for p in discovered if not _is_text_llm_model(p)]
        if skipped:
            err_console.print(
                f"[dim]Skipping non-LLM GGUF(s): {escape(', '.join(skipped))}[/dim]"
            )
    elif models:
        for sel in models:
            try:
                resolved_p = manager.resolve_model(sel)
            except (ValueError, FileNotFoundError) as e:
                err_console.print(f"[red]{escape(str(e))}[/red]")
                raise typer.Exit(1)
            kind = probe_gguf_kind(resolved_p).get("model_kind")
            if kind != "text":
                err_console.print(
                    f"[red]'{escape(resolved_p.name)}' is a {escape(str(kind))} GGUF; "
                    "clichat bench measures LLM token throughput (use clichat imagine --stats for image models).[/red]"
                )
                raise typer.Exit(1)
            target_paths.append(resolved_p)
    else:
        available = [p for p in manager.list_models() if _is_text_llm_model(p)]
        if available:
            target_paths = [available[0]]

    if not target_paths:
        err_console.print(f"[red]No GGUF models found in {escape(str(manager.model_dir))}[/red]")
        raise typer.Exit(1)

    fa_override: Optional[bool] = (
        flash_attn if (flash_attn or _is_cli_explicit(ctx, "flash_attn")) else None
    )

    try:
        rows = run_model_benchmark(
            model_paths=target_paths,
            threads_list=parsed_threads,
            ctx_list=parsed_ctxs,
            prompt_tokens=prompt_tokens,
            gen_tokens=gen_tokens,
            repeats=repeats,
            kv_type=kv_type,
            batch_size=batch_size,
            ubatch_size=ubatch_size,
            mlock=mlock,
            flash_attn=fa_override,
            numa=numa,
            on_progress=lambda msg: err_console.print(f"[dim]{escape(msg)}[/dim]"),
        )
    except Exception as e:
        err_console.print(f"[red]Benchmark failed:[/red] {escape(str(e))}")
        raise typer.Exit(1)

    table = Table(title="clichat CPU Benchmark")
    table.add_column("Model", style="cyan")
    table.add_column("Ctx", justify="right")
    table.add_column("Threads", justify="right")
    table.add_column("KV", justify="center")
    table.add_column("pp tok/s", justify="right", style="green")
    table.add_column("tg tok/s", justify="right", style="green")
    table.add_column("TTFT", justify="right")
    table.add_column("Load", justify="right")
    table.add_column("Peak RSS", justify="right")

    had_error = False
    for r in rows:
        if r.get("error"):
            had_error = True
            table.add_row(
                r["model"],
                str(r["ctx_size"]),
                str(r["threads"] or "auto"),
                r["kv_type"],
                "ERR",
                "ERR",
                "-",
                f"{r['load_s']:.2f}s",
                format_bytes(r["peak_rss_bytes"]),
            )
            err_console.print(f"[red]{escape(r['model'])} error:[/red] {escape(r['error'])}")
        else:
            table.add_row(
                r["model"],
                str(r["ctx_size"]),
                str(r["threads"] or "auto"),
                r["kv_type"],
                f"{r['pp_tok_s']:.1f}",
                f"{r['tg_tok_s']:.1f}",
                f"{r['ttft_s']:.2f}s",
                f"{r['load_s']:.2f}s",
                format_bytes(r["peak_rss_bytes"]),
            )
    console.print(table)

    if json_out is not None:
        out_path = json_out.expanduser()
        atomic_write_text(out_path, json.dumps(rows, indent=2), encoding="utf-8")
        err_console.print(f"[green]Wrote benchmark results to {escape(str(out_path))}[/green]")

    if had_error:
        raise typer.Exit(1)


@app.command("batch")
def batch_command(
    ctx: typer.Context,
    dataset: Path = typer.Argument(..., help="Input .jsonl or .csv prompt dataset"),
    model: Optional[List[str]] = typer.Option(
        None, "--model", "-m", help="Model selector(s) to evaluate (repeatable)"
    ),
    model_dir: Optional[Path] = typer.Option(
        None, "--model-dir", envvar="CLICHAT_MODEL_DIR", help="Directory containing GGUF models"
    ),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Output .jsonl or .csv file"),
    fmt: str = typer.Option("jsonl", "--format", help="Output format when stdout (jsonl or csv)"),
    ctx_size: int = typer.Option(4096, "--ctx", "-c", help="Context window size"),
    ctx_policy: str = typer.Option("trim", "--ctx-policy", help="Context overflow policy"),
    threads: int = typer.Option(0, "--threads", "-t", help="CPU threads (0 = auto)"),
    threads_batch: int = typer.Option(0, "--threads-batch", help="Batch threads (0 = auto)"),
    batch_size: int = typer.Option(512, "--batch-size", help="Prompt batch size"),
    ubatch_size: int = typer.Option(512, "--ubatch-size", help="Micro-batch size"),
    kv_type: str = typer.Option("f16", "--kv-type", help="KV cache type"),
    mlock: bool = typer.Option(False, "--mlock/--no-mlock", help="Lock weights in RAM"),
    flash_attn: bool = typer.Option(False, "--flash-attn/--no-flash-attn", help="Flash attention"),
    numa: str = typer.Option("disabled", "--numa", help="NUMA policy"),
    preset: Optional[str] = typer.Option(None, "--preset", help="Sampling preset"),
    temp: float = typer.Option(0.7, "--temp", help="Sampling temperature"),
    top_p: float = typer.Option(0.95, "--top-p", help="Top-p sampling"),
    top_k: int = typer.Option(40, "--top-k", help="Top-k sampling"),
    min_p: float = typer.Option(0.05, "--min-p", help="Min-p sampling"),
    repeat_penalty: float = typer.Option(1.1, "--repeat-penalty", help="Repeat penalty"),
    max_tokens: Optional[int] = typer.Option(None, "--max-tokens", help="Max tokens per item"),
    seed: int = typer.Option(42, "--seed", help="Fixed random seed for reproducibility"),
    system: Optional[str] = typer.Option(None, "--system", "-s", help="System prompt"),
    char: Optional[str] = typer.Option(None, "--char", help="Character prompt"),
    charfile: Optional[Path] = typer.Option(None, "--charfile", help="Character card/file path"),
    chat_format: Optional[str] = typer.Option(None, "--chat-format", help="Override chat format"),
    stop: Optional[List[str]] = typer.Option(None, "--stop", help="Stop sequence (repeatable)"),
    json_mode: bool = typer.Option(False, "--json", help="Constrain output to valid JSON"),
    grammar: Optional[Path] = typer.Option(None, "--grammar", help="Path to GBNF grammar file"),
    json_schema: Optional[Path] = typer.Option(None, "--json-schema", help="Path to JSON schema"),
) -> None:
    """Evaluate a .jsonl or .csv dataset offline across one or more models."""
    resolved, config, flash_attn_override = _resolve_cli_settings(
        ctx,
        raw_values={
            "ctx_size": ctx_size,
            "ctx_policy": ctx_policy,
            "threads": threads,
            "threads_batch": threads_batch,
            "batch_size": batch_size,
            "ubatch_size": ubatch_size,
            "kv_type": kv_type,
            "mlock": mlock,
            "flash_attn": flash_attn,
            "numa": numa,
            "preset": preset,
            "temperature": temp,
            "top_p": top_p,
            "top_k": top_k,
            "min_p": min_p,
            "repeat_penalty": repeat_penalty,
            "max_tokens": max_tokens,
            "seed": seed if _is_cli_explicit(ctx, "seed") else 42,
            "system": system,
            "char": char,
            "chat_format": chat_format,
        },
        diag=err_console,
    )
    if not _is_cli_explicit(ctx, "seed") and resolved.get("seed", -1) < 0:
        resolved["seed"] = 42

    try:
        rows = load_batch_dataset(dataset)
    except Exception as e:
        err_console.print(f"[red]Failed to load dataset:[/red] {escape(str(e))}")
        raise typer.Exit(1)

    response_format, compiled_grammar = _resolve_ask_constraints(
        json_mode=json_mode,
        grammar_path=grammar,
        json_schema_path=json_schema,
        diag=err_console,
    )

    effective_dir = _resolve_model_dir(model_dir, ctx, config)
    manager = get_model_manager(effective_dir)
    char_prompt, _, _ = _resolve_initial_prompts(
        ctx=ctx, settings=resolved, charfile=charfile, diag=err_console
    )
    resolved["char"] = char_prompt

    target_models: List[Path] = []
    if model:
        for sel in model:
            try:
                resolved_p = manager.resolve_model(sel)
            except (ValueError, FileNotFoundError) as e:
                err_console.print(f"[red]{escape(str(e))}[/red]")
                raise typer.Exit(1)
            if not _is_text_llm_model(resolved_p):
                err_console.print(
                    f"[red]'{escape(resolved_p.name)}' is not a text LLM GGUF; cannot run batch text eval.[/red]"
                )
                raise typer.Exit(1)
            target_models.append(resolved_p)
    else:
        cfg_model = resolved.get("model")
        target_models.append(
            _select_initial_model(
                manager,
                cfg_model,
                interactive=False,
                diag_console=err_console,
                require_kind="text",
            )
        )

    out_fmt = fmt.strip().lower()
    if output is not None and not _is_cli_explicit(ctx, "fmt") and output.suffix.lower() == ".csv":
        out_fmt = "csv"

    try:
        records = run_batch_evaluation(
            dataset=rows,
            model_paths=target_models,
            settings=resolved,
            flash_attn_override=flash_attn_override,
            stop=stop,
            response_format=response_format,
            grammar=compiled_grammar,
            on_progress=lambda i, n, rec: err_console.print(
                f"[dim]\\[{i}/{n}] {escape(rec['model'])} id={escape(rec['id'])} "
                f"({rec['completion_tokens']} tok)[/dim]"
            ),
        )
        serialized = format_batch_records(records, fmt=out_fmt)
    except Exception as e:
        err_console.print(f"[red]Batch evaluation failed:[/red] {escape(str(e))}")
        raise typer.Exit(1)

    if output is not None:
        out_path = output.expanduser()
        atomic_write_text(out_path, serialized, encoding="utf-8")
        err_console.print(
            f"[green]Wrote {len(records)} batch records to {escape(str(out_path))}[/green]"
        )
    else:
        typer.echo(serialized, nl=False)

    if any(r.get("error") for r in records):
        raise typer.Exit(1)


@app.command()
def chat(
    ctx: typer.Context,
    model: Optional[str] = typer.Argument(None, help="Model filename, path, or number from list"),
    model_dir: Optional[Path] = typer.Option(
        None, "--model-dir", envvar="CLICHAT_MODEL_DIR", help="Directory containing GGUF models"
    ),
    ctx_size: int = typer.Option(4096, "--ctx", "-c", help="Context window size"),
    ctx_policy: str = typer.Option(
        "trim", "--ctx-policy", help="Context overflow policy (error, trim, compact)"
    ),
    threads: int = typer.Option(0, "--threads", "-t", help="CPU threads (0 = auto)"),
    threads_batch: int = typer.Option(
        0, "--threads-batch", help="CPU threads for batch processing (0 = auto)"
    ),
    batch_size: int = typer.Option(512, "--batch-size", help="Prompt batch size (n_batch)"),
    ubatch_size: int = typer.Option(512, "--ubatch-size", help="Physical micro-batch size (n_ubatch)"),
    kv_type: str = typer.Option("f16", "--kv-type", help="KV cache type (f16, q8_0, q4_0)"),
    mlock: bool = typer.Option(False, "--mlock/--no-mlock", help="Lock model weights in RAM"),
    flash_attn: bool = typer.Option(
        False, "--flash-attn/--no-flash-attn", help="Enable flash attention"
    ),
    numa: str = typer.Option(
        "disabled", "--numa", help="NUMA policy (disabled, distribute, isolate, numactl, mirror)"
    ),
    preset: Optional[str] = typer.Option(
        None, "--preset", help="Sampling preset (precise, balanced, creative, coding, or custom)"
    ),
    temp: float = typer.Option(0.7, "--temp", help="Sampling temperature"),
    top_p: float = typer.Option(0.95, "--top-p", help="Top-p sampling"),
    top_k: int = typer.Option(40, "--top-k", help="Top-k sampling"),
    min_p: float = typer.Option(0.05, "--min-p", help="Min-p sampling"),
    repeat_penalty: float = typer.Option(1.1, "--repeat-penalty", help="Repeat penalty"),
    max_tokens: Optional[int] = typer.Option(
        None, "--max-tokens", help="Max tokens per response (default: unlimited)"
    ),
    seed: int = typer.Option(-1, "--seed", help="Random seed (-1 = random)"),
    system: Optional[str] = typer.Option(None, "--system", "-s", help="System prompt"),
    char: Optional[str] = typer.Option(None, "--char", help="Character prompt prepended to prompt"),
    charfile: Optional[Path] = typer.Option(
        None, "--charfile", help="Path to character prompt text/markdown file"
    ),
    chat_format: Optional[str] = typer.Option(
        None, "--chat-format", help="Override llama.cpp chat format (auto by default)"
    ),
    speed: bool = typer.Option(False, "--speed", help="Show generation speed metrics after turns"),
    markdown: bool = typer.Option(
        False, "--markdown/--no-markdown", help="Stream assistant replies as Rich Markdown"
    ),
    index: Optional[str] = typer.Option(
        None, "--index", help="Enable offline RAG with a built local index name"
    ),
    rag_top_k: int = typer.Option(4, "--rag-top-k", help="Number of RAG chunks to retrieve"),
    embed_model: Optional[str] = typer.Option(
        None, "--embed-model", help="GGUF model for local RAG embeddings"
    ),
    tools: bool = typer.Option(
        False, "--tools/--no-tools", help="Enable opt-in sandboxed local tools (per-call approval)"
    ),
    tools_root: Optional[Path] = typer.Option(
        None, "--tools-root", help="Workspace root directory for sandboxed local tools"
    ),
) -> None:
    """Start interactive chat with a GGUF model."""
    resolved, config, flash_attn_override = _resolve_cli_settings(
        ctx,
        raw_values={
            "model": model,
            "ctx_size": ctx_size,
            "ctx_policy": ctx_policy,
            "threads": threads,
            "threads_batch": threads_batch,
            "batch_size": batch_size,
            "ubatch_size": ubatch_size,
            "kv_type": kv_type,
            "mlock": mlock,
            "flash_attn": flash_attn,
            "numa": numa,
            "preset": preset,
            "temperature": temp,
            "top_p": top_p,
            "top_k": top_k,
            "min_p": min_p,
            "repeat_penalty": repeat_penalty,
            "max_tokens": max_tokens,
            "seed": seed,
            "system": system,
            "char": char,
            "chat_format": chat_format,
            "show_speed": speed,
            "markdown": markdown,
            "rag_index": index,
            "rag_top_k": rag_top_k,
            "rag_embed_model": embed_model,
            "tools": tools,
            "tools_root": tools_root,
        },
        diag=console,
    )

    effective_index = index if _is_cli_explicit(ctx, "index") else resolved.get("rag_index")
    effective_rag_top_k = (
        rag_top_k
        if _is_cli_explicit(ctx, "rag_top_k")
        else int(resolved.get("rag_top_k") or rag_top_k)
    )
    effective_embed_model = (
        embed_model
        if _is_cli_explicit(ctx, "embed_model")
        else resolved.get("rag_embed_model")
    )
    effective_tools = (
        tools if _is_cli_explicit(ctx, "tools") else bool(resolved.get("tools"))
    )
    effective_tools_root = (
        tools_root
        if _is_cli_explicit(ctx, "tools_root")
        else resolved.get("tools_root")
    )

    effective_dir = _resolve_model_dir(model_dir, ctx, config)
    manager = get_model_manager(effective_dir)
    if effective_index is not None:
        try:
            idx_path = resolve_index_path(str(effective_index))
        except ValueError as e:
            console.print(f"[red]{escape(str(e))}[/red]")
            raise typer.Exit(1)
        if not idx_path.is_file():
            console.print(f"[red]RAG index not found:[/red] {escape(str(effective_index))}")
            raise typer.Exit(1)

    embed_model_path: Optional[str] = None
    if effective_embed_model is not None:
        try:
            embed_model_path = str(manager.resolve_model(str(effective_embed_model)))
        except (ValueError, FileNotFoundError) as e:
            console.print(f"[red]{escape(str(e))}[/red]")
            raise typer.Exit(1)

    char_prompt, _, greeting_info = _resolve_initial_prompts(
        ctx=ctx, settings=resolved, charfile=charfile, diag=console
    )
    model_selector = model if model is not None else resolved.get("model")
    model_path = _select_initial_model(manager, model_selector, interactive=True)

    initial_kind = probe_gguf_kind(model_path)
    if initial_kind.get("model_kind") == "audio":
        console.print(
            f"[red]'{escape(model_path.name)}' is an audio/TTS GGUF model, which is not supported in chat.[/red]"
        )
        raise typer.Exit(1)
    if initial_kind.get("is_image_companion"):
        console.print(
            f"[red]'{escape(model_path.name)}' is a companion image component, not a runnable model.[/red]"
        )
        raise typer.Exit(1)

    history_file = SESSION_DIR.parent / "history"
    state: Dict[str, Any] = {
        "is_image": initial_kind.get("model_kind") == "image",
        "chat_session": None,
        "image_session": None,
    }

    def _enter_chat_session(target_path: Path, *, show_recovery: bool) -> ChatSession:
        console.print(f"[green]Loading:[/green] {escape(manager.display_name(target_path))}")
        cs = _build_session_from_settings(
            model_path=target_path,
            settings=resolved,
            char_prompt=char_prompt,
            flash_attn_override=flash_attn_override,
            diag=console,
        )
        cs.show_speed = bool(resolved["show_speed"])
        cs.active_preset = resolved.get("preset")
        if effective_index is not None:
            cs.rag_index = str(effective_index).strip()
            cs.rag_enabled = True
        cs.rag_top_k = max(1, int(effective_rag_top_k))
        cs.rag_embed_model = embed_model_path
        cs.tools_enabled = bool(effective_tools)
        if effective_tools_root is not None:
            cs.tools_root = Path(effective_tools_root).expanduser().resolve()

        params = cs.get_params()
        fmt_label = params.get("chat_format") or "auto"
        console.print(Panel.fit(
            f"[bold]Chat started[/bold] — Model: {escape(target_path.name)}\n"
            f"Context: {cs.ctx_size} ({cs.ctx_policy}) | "
            f"KV: {cs.kv_type} | Threads: {cs.threads or 'auto'} | "
            f"Temp: {cs.temperature} | Format: {escape(fmt_label)}\n"
            f"Type [cyan]/help[/cyan] for commands, [cyan]Alt+Enter[/cyan] or [cyan]\\[/cyan] for newline, "
            f"[cyan]//[/cyan] for literal slash, [cyan]/exit[/cyan] to quit",
            border_style="green",
        ))
        if greeting_info and show_recovery:
            console.print(Panel(
                escape(greeting_info["greeting"]),
                title=escape(greeting_info.get("name") or "Greeting"),
                border_style="cyan",
            ))
        if show_recovery:
            recovery_path = _recovery_session_path()
            if recovery_path.is_file():
                rec_info = inspect_session_file(recovery_path)
                if rec_info and rec_info.get("message_count", 0) > 0:
                    console.print(
                        f"[yellow]Crash recovery snapshot found ({rec_info['message_count']} messages, "
                        f"branch={escape(rec_info['current_branch'])}). "
                        "Run [cyan]/recover[/cyan] to restore or [cyan]/recover discard[/cyan] to remove.[/yellow]"
                    )
        return cs

    def _enter_image_session(target_path: Path) -> ImageSession:
        console.print(f"[green]Loading image model:[/green] {escape(manager.display_name(target_path))}")
        img_sess = _build_image_session_from_settings(
            model_path=target_path,
            settings=resolved,
            diag=console,
        )
        p = img_sess.get_params()
        console.print(Panel.fit(
            f"[bold]Image generation mode[/bold] — Model: {escape(target_path.name)} "
            f"({escape(p['image_arch'])})\n"
            f"Size: {p['width']}x{p['height']} | Steps: {p['steps']} | CFG: {p['cfg_scale']} | "
            f"Sampler: {escape(p['sample_method'])} | Threads: {p['threads'] or 'auto'} | "
            f"Output: {escape(p['output_dir'])}\n"
            f"Enter a prompt to generate an image locally, [cyan]/help[/cyan] for commands, "
            f"[cyan]/model[/cyan] to switch, [cyan]/exit[/cyan] to quit",
            border_style="magenta",
        ))
        return img_sess

    if state["is_image"]:
        state["image_session"] = _enter_image_session(model_path)
    else:
        state["chat_session"] = _enter_chat_session(model_path, show_recovery=True)

    with ReadlineSession(
        history_file=history_file,
        model_dir_getter=lambda: manager.model_dir,
        session_dir_getter=lambda: SESSION_DIR,
        presets_getter=lambda: config.get("presets", {}).keys(),
        branches_getter=lambda: (
            state["chat_session"].branches.keys() if state["chat_session"] is not None else ()
        ),
        prompt_dir_getter=lambda: get_prompt_dir(),
        image_mode_getter=lambda: bool(state["is_image"]),
    ):
        try:
            while True:
                if state["is_image"]:
                    img_sess = state["image_session"]
                    assert img_sess is not None
                    try:
                        user_input = read_chat_input(console, prompt_label="Prompt")
                    except (KeyboardInterrupt, EOFError):
                        console.print("\n[yellow]Goodbye![/yellow]")
                        break

                    should_exit, switch_path = _dispatch_image_input(
                        img_sess,
                        user_input,
                        model_dir=manager.model_dir,
                    )
                    if should_exit:
                        break
                    if switch_path is not None:
                        img_sess.close()
                        state["image_session"] = None
                        state["is_image"] = False
                        state["chat_session"] = _enter_chat_session(switch_path, show_recovery=False)
                else:
                    chat_sess = state["chat_session"]
                    assert chat_sess is not None
                    try:
                        user_input = read_chat_input(console)
                    except (KeyboardInterrupt, EOFError):
                        _clear_crash_recovery_checkpoint()
                        console.print("\n[yellow]Goodbye![/yellow]")
                        break

                    if _dispatch_user_input(
                        chat_sess,
                        user_input,
                        model_dir=manager.model_dir,
                        presets=config.get("presets"),
                    ):
                        _clear_crash_recovery_checkpoint()
                        break
                    switch_path = getattr(chat_sess, "_pending_model_switch", None)
                    if switch_path is not None:
                        chat_sess._pending_model_switch = None
                        _clear_crash_recovery_checkpoint()
                        chat_sess.close()
                        state["chat_session"] = None
                        state["is_image"] = True
                        state["image_session"] = _enter_image_session(Path(switch_path))
                        continue
                    _update_crash_recovery_checkpoint(chat_sess)
        finally:
            if state["chat_session"] is not None:
                state["chat_session"].close()
            if state["image_session"] is not None:
                state["image_session"].close()


def _assemble_ask_prompt(
    prompt: Optional[str],
    files: Optional[List[Path]],
    diag: Console,
    *,
    allow_stdin: bool = True,
) -> str:
    """Combine --file attachments, piped stdin, and prompt argument for ask mode."""
    sections: List[str] = []

    for file_path in files or []:
        expanded = file_path.expanduser()
        if not expanded.exists():
            diag.print(f"[red]Context file not found:[/red] {escape(str(expanded))}")
            raise typer.Exit(1)
        if not expanded.is_file():
            diag.print(f"[red]Context path is not a file:[/red] {escape(str(expanded))}")
            raise typer.Exit(1)
        try:
            content = expanded.read_text(encoding="utf-8")
        except Exception as e:
            diag.print(f"[red]Failed to read {escape(str(expanded))}:[/red] {escape(str(e))}")
            raise typer.Exit(1)
        sections.append(f"[File: {file_path}]\n{content}")

    stdin_text = ""
    if allow_stdin and not sys.stdin.isatty():
        try:
            stdin_text = sys.stdin.read()
        except OSError:
            stdin_text = ""

    clean_stdin = stdin_text.strip()
    clean_prompt = prompt.strip() if prompt else ""

    if clean_stdin:
        if not sections and not clean_prompt:
            return stdin_text.rstrip("\n")
        sections.append(f"[Stdin]\n{stdin_text.rstrip()}")

    if clean_prompt:
        sections.append(prompt or clean_prompt)

    if not sections:
        diag.print("[red]Provide a prompt argument, --file, or pipe input via stdin[/red]")
        raise typer.Exit(1)

    return "\n\n".join(sections)


def _resolve_ask_constraints(
    *,
    json_mode: bool,
    grammar_path: Optional[Path],
    json_schema_path: Optional[Path],
    diag: Console,
) -> tuple[Optional[dict], Optional[LlamaGrammar]]:
    """Validate and compile output format / grammar constraints for ask mode."""
    selected_count = sum(
        bool(x) for x in (json_mode, grammar_path is not None, json_schema_path is not None)
    )
    if selected_count > 1:
        diag.print("[red]Specify at most one of --json, --grammar, or --json-schema[/red]")
        raise typer.Exit(1)

    if json_mode:
        return {"type": "json_object"}, None

    if grammar_path is not None:
        expanded = grammar_path.expanduser()
        if not expanded.is_file():
            diag.print(f"[red]Grammar file not found:[/red] {escape(str(expanded))}")
            raise typer.Exit(1)
        try:
            grammar_text = expanded.read_text(encoding="utf-8")
            return None, grammar_from_string(LlamaGrammar, grammar_text)
        except Exception as e:
            diag.print(f"[red]Invalid GBNF grammar:[/red] {escape(str(e))}")
            raise typer.Exit(1)

    if json_schema_path is not None:
        expanded = json_schema_path.expanduser()
        if not expanded.is_file():
            diag.print(f"[red]JSON schema file not found:[/red] {escape(str(expanded))}")
            raise typer.Exit(1)
        try:
            schema_text = expanded.read_text(encoding="utf-8")
            return None, grammar_from_json_schema(LlamaGrammar, schema_text)
        except Exception as e:
            diag.print(f"[red]Invalid JSON schema:[/red] {escape(str(e))}")
            raise typer.Exit(1)

    return None, None


@app.command()
def ask(
    ctx: typer.Context,
    prompt: Optional[str] = typer.Argument(
        None, help="Prompt to send (or combine with piped stdin / --file)"
    ),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Model filename or path"),
    model_dir: Optional[Path] = typer.Option(
        None, "--model-dir", envvar="CLICHAT_MODEL_DIR", help="Directory containing GGUF models"
    ),
    ctx_size: int = typer.Option(4096, "--ctx", "-c", help="Context window size"),
    ctx_policy: str = typer.Option(
        "trim", "--ctx-policy", help="Context overflow policy (error, trim, compact)"
    ),
    threads: int = typer.Option(0, "--threads", "-t", help="CPU threads (0 = auto)"),
    threads_batch: int = typer.Option(
        0, "--threads-batch", help="CPU threads for batch processing (0 = auto)"
    ),
    batch_size: int = typer.Option(512, "--batch-size", help="Prompt batch size (n_batch)"),
    ubatch_size: int = typer.Option(512, "--ubatch-size", help="Physical micro-batch size (n_ubatch)"),
    kv_type: str = typer.Option("f16", "--kv-type", help="KV cache type (f16, q8_0, q4_0)"),
    mlock: bool = typer.Option(False, "--mlock/--no-mlock", help="Lock model weights in RAM"),
    flash_attn: bool = typer.Option(
        False, "--flash-attn/--no-flash-attn", help="Enable flash attention"
    ),
    numa: str = typer.Option(
        "disabled", "--numa", help="NUMA policy (disabled, distribute, isolate, numactl, mirror)"
    ),
    preset: Optional[str] = typer.Option(
        None, "--preset", help="Sampling preset (precise, balanced, creative, coding, or custom)"
    ),
    temp: float = typer.Option(0.7, "--temp", help="Sampling temperature"),
    top_p: float = typer.Option(0.95, "--top-p", help="Top-p sampling"),
    top_k: int = typer.Option(40, "--top-k", help="Top-k sampling"),
    min_p: float = typer.Option(0.05, "--min-p", help="Min-p sampling"),
    repeat_penalty: float = typer.Option(1.1, "--repeat-penalty", help="Repeat penalty"),
    max_tokens: Optional[int] = typer.Option(
        None, "--max-tokens", help="Max tokens to generate (default: unlimited)"
    ),
    seed: int = typer.Option(-1, "--seed", help="Random seed (-1 = random)"),
    system: Optional[str] = typer.Option(None, "--system", "-s", help="System prompt"),
    char: Optional[str] = typer.Option(None, "--char", help="Character prompt prepended to prompt"),
    charfile: Optional[Path] = typer.Option(
        None, "--charfile", help="Path to character prompt text/markdown file"
    ),
    chat_format: Optional[str] = typer.Option(
        None, "--chat-format", help="Override llama.cpp chat format (auto by default)"
    ),
    file: Optional[List[Path]] = typer.Option(
        None, "--file", "-f", help="Attach local file(s) as context (repeatable)"
    ),
    stop: Optional[List[str]] = typer.Option(
        None, "--stop", help="Stop sequence (repeatable)"
    ),
    json_mode: bool = typer.Option(
        False, "--json", help="Constrain output to valid JSON"
    ),
    grammar: Optional[Path] = typer.Option(
        None, "--grammar", help="Path to GBNF grammar file"
    ),
    json_schema: Optional[Path] = typer.Option(
        None, "--json-schema", help="Path to JSON schema file"
    ),
    stats: bool = typer.Option(
        False, "--stats", help="Print generation stats to stderr"
    ),
    index: Optional[str] = typer.Option(
        None, "--index", help="Retrieve relevant chunks from a local RAG index"
    ),
    rag_top_k: int = typer.Option(4, "--rag-top-k", help="Number of RAG chunks to retrieve"),
    embed_model: Optional[str] = typer.Option(
        None, "--embed-model", help="GGUF model for local RAG embeddings"
    ),
    tools: bool = typer.Option(
        False, "--tools/--no-tools", help="Enable opt-in sandboxed local tools (per-call approval)"
    ),
    tools_root: Optional[Path] = typer.Option(
        None, "--tools-root", help="Workspace root directory for sandboxed local tools"
    ),
    output: Optional[Path] = typer.Option(
        None, "--output", "-o", help="Output image path/dir (when using an image-gen GGUF)"
    ),
) -> None:
    """Single-shot prompt (non-interactive, Unix pipe friendly)."""
    resolved, config, flash_attn_override = _resolve_cli_settings(
        ctx,
        raw_values={
            "model": model,
            "ctx_size": ctx_size,
            "ctx_policy": ctx_policy,
            "threads": threads,
            "threads_batch": threads_batch,
            "batch_size": batch_size,
            "ubatch_size": ubatch_size,
            "kv_type": kv_type,
            "mlock": mlock,
            "flash_attn": flash_attn,
            "numa": numa,
            "preset": preset,
            "temperature": temp,
            "top_p": top_p,
            "top_k": top_k,
            "min_p": min_p,
            "repeat_penalty": repeat_penalty,
            "max_tokens": max_tokens,
            "seed": seed,
            "system": system,
            "char": char,
            "chat_format": chat_format,
        },
        diag=err_console,
    )

    allow_stdin = (not tools) or (prompt is None) or _stdin_has_real_fd()
    full_prompt = _assemble_ask_prompt(prompt, file, err_console, allow_stdin=allow_stdin)
    response_format, compiled_grammar = _resolve_ask_constraints(
        json_mode=json_mode,
        grammar_path=grammar,
        json_schema_path=json_schema,
        diag=err_console,
    )

    effective_dir = _resolve_model_dir(model_dir, ctx, config)
    manager = get_model_manager(effective_dir)
    if index is not None:
        try:
            idx_path = resolve_index_path(index)
        except ValueError as e:
            err_console.print(f"[red]{escape(str(e))}[/red]")
            raise typer.Exit(1)
        if not idx_path.is_file():
            err_console.print(f"[red]RAG index not found:[/red] {escape(index)}")
            raise typer.Exit(1)

    embed_model_path: Optional[str] = None
    if embed_model is not None:
        try:
            embed_model_path = str(manager.resolve_model(embed_model))
        except (ValueError, FileNotFoundError) as e:
            err_console.print(f"[red]{escape(str(e))}[/red]")
            raise typer.Exit(1)

    char_prompt, _, _ = _resolve_initial_prompts(
        ctx=ctx, settings=resolved, charfile=charfile, diag=err_console
    )
    model_selector = model if model is not None else resolved.get("model")
    model_path = _select_initial_model(
        manager,
        model_selector,
        interactive=False,
        diag_console=err_console,
        prefer_kind="text",
    )

    kind_info = probe_gguf_kind(model_path)
    if kind_info.get("model_kind") == "audio":
        err_console.print(
            f"[red]'{escape(model_path.name)}' is an audio/TTS GGUF model, which is not supported by ask.[/red]"
        )
        raise typer.Exit(1)
    if kind_info.get("is_image_companion"):
        err_console.print(
            f"[red]'{escape(model_path.name)}' is a companion image component, not a runnable model.[/red]"
        )
        raise typer.Exit(1)
    if kind_info.get("model_kind") == "image":
        if json_mode or grammar is not None or json_schema is not None or tools or index is not None:
            err_console.print(
                "[red]--json, --grammar, --json-schema, --tools, and --index only apply to text LLM models.[/red]"
            )
            raise typer.Exit(1)
        img_prompt = f"{char_prompt}, {full_prompt}" if char_prompt else full_prompt
        img_session = _build_image_session_from_settings(
            model_path=model_path,
            settings=resolved,
            diag=err_console,
        )
        try:
            with img_session:
                res = _generate_image_with_feedback(
                    img_session,
                    img_prompt,
                    diag=err_console,
                    output_path=output,
                )
            for out_p in res["output_paths"]:
                typer.echo(out_p)
            if stats:
                err_console.print(
                    f"[dim]({res['width']}x{res['height']} | {res['steps']} steps | "
                    f"seed={res['seed']} | total {res['gen_time_s']:.2f}s)[/dim]"
                )
        except KeyboardInterrupt:
            err_console.print("\n[yellow]Interrupted[/yellow]")
            raise typer.Exit(130)
        except Exception as e:
            err_console.print(f"[red]Error:[/red] {escape(str(e))}")
            raise typer.Exit(1)
        return

    if index is not None:
        try:
            rag_query_text = prompt.strip() if (prompt and prompt.strip()) else full_prompt[:1000]
            rag_hit = query_index(
                index,
                rag_query_text,
                top_k=max(1, rag_top_k),
                embed_model_path=embed_model_path,
                fallback_embed_model_path=str(model_path),
            )
            rag_results = rag_hit.get("results", [])
            if rag_results:
                full_prompt = format_rag_prompt(full_prompt, rag_results)
                cites = ", ".join(r["citation"] for r in rag_results)
                err_console.print(
                    f"[dim]RAG ({escape(index)}, {rag_hit['mode']}): {escape(cites)}[/dim]"
                )
        except Exception as e:
            err_console.print(f"[red]RAG lookup failed:[/red] {escape(str(e))}")
            raise typer.Exit(1)

    chat_session = _build_session_from_settings(
        model_path=model_path,
        settings=resolved,
        char_prompt=char_prompt,
        flash_attn_override=flash_attn_override,
        diag=err_console,
    )

    try:
        with chat_session:
            if tools:
                eff_root = (tools_root or Path.cwd()).expanduser().resolve()
                reply = chat_session.complete_with_tools(
                    full_prompt,
                    max_tokens=resolved["max_tokens"],
                    approval_fn=_make_tool_approval_fn(err_console),
                    tools_root=eff_root,
                    on_tool_result=_make_tool_result_printer(err_console),
                    stop=stop,
                    response_format=response_format,
                    grammar=compiled_grammar,
                )
                console.print(reply, markup=False, highlight=False)
            else:
                for chunk in chat_session.complete(
                    full_prompt,
                    max_tokens=resolved["max_tokens"],
                    stop=stop,
                    response_format=response_format,
                    grammar=compiled_grammar,
                ):
                    console.print(chunk, end="", markup=False, highlight=False)
                console.print()
            if stats and chat_session.last_stats:
                s = chat_session.last_stats
                prompt_tokens = s.get("prompt_tokens")
                prompt_label = f"{prompt_tokens} prompt tok | " if prompt_tokens else ""
                err_console.print(
                    f"[dim]({prompt_label}{s['completion_tokens']} tok | "
                    f"TTFT {s['ttft_s']:.2f}s | "
                    f"{s['tokens_per_sec']:.1f} tok/s | "
                    f"total {s['total_time_s']:.2f}s)[/dim]"
                )
    except KeyboardInterrupt:
        err_console.print("\n[yellow]Interrupted[/yellow]")
        raise typer.Exit(130)
    except Exception as e:
        err_console.print(f"[red]Error:[/red] {escape(str(e))}")
        raise typer.Exit(1)


@app.command("imagine")
def imagine_command(
    ctx: typer.Context,
    prompt: Optional[str] = typer.Argument(
        None, help="Text prompt for image generation (or pipe via stdin)"
    ),
    model: Optional[str] = typer.Option(
        None, "--model", "-m", help="Image-gen GGUF model filename, path, or list index"
    ),
    model_dir: Optional[Path] = typer.Option(
        None, "--model-dir", envvar="CLICHAT_MODEL_DIR", help="Directory containing GGUF models"
    ),
    output: Optional[Path] = typer.Option(
        None, "--output", "-o", help="Output image file path or directory"
    ),
    negative: str = typer.Option(
        "", "--negative", "--neg", "-n", help="Negative prompt"
    ),
    width: Optional[int] = typer.Option(
        None, "--width", "-W", help="Image width in pixels (default: 512 for SD1/2, 1024 for SDXL/FLUX)"
    ),
    height: Optional[int] = typer.Option(
        None, "--height", "-H", help="Image height in pixels (default: 512 for SD1/2, 1024 for SDXL/FLUX)"
    ),
    steps: int = typer.Option(20, "--steps", help="Number of sampling steps"),
    cfg_scale: Optional[float] = typer.Option(
        None, "--cfg-scale", "--cfg", help="Classifier-free guidance scale"
    ),
    guidance: float = typer.Option(
        3.5, "--guidance", help="Distilled guidance scale (for FLUX/DiT models)"
    ),
    sampler: str = typer.Option(
        "default", "--sampler", help="Sampling method (default, euler, euler_a, dpm++2m, lcm, ...)"
    ),
    scheduler: str = typer.Option(
        "default", "--scheduler", help="Sigma scheduler (default, discrete, karras, simple, lcm, ...)"
    ),
    seed: int = typer.Option(-1, "--seed", help="Random seed (-1 = random)"),
    batch_count: int = typer.Option(
        1, "--batch-count", "--count", help="Number of images to generate"
    ),
    threads: int = typer.Option(0, "--threads", "-t", help="CPU threads (0 = auto)"),
    clip_skip: int = typer.Option(-1, "--clip-skip", help="CLIP layers to skip (-1 = model default)"),
    init_image: Optional[Path] = typer.Option(
        None, "--init-image", help="Input image path for img2img or inpainting"
    ),
    mask_image: Optional[Path] = typer.Option(
        None, "--mask-image", help="Mask image path for inpainting (with --init-image)"
    ),
    strength: float = typer.Option(
        0.75, "--strength", help="Denoising strength for img2img (0.0-1.0)"
    ),
    vae: Optional[Path] = typer.Option(
        None, "--vae", help="Local VAE path (for standalone UNet/DiT GGUFs)"
    ),
    clip_l: Optional[Path] = typer.Option(
        None, "--clip-l", help="Local CLIP-L text encoder path"
    ),
    clip_g: Optional[Path] = typer.Option(
        None, "--clip-g", help="Local CLIP-G text encoder path"
    ),
    t5xxl: Optional[Path] = typer.Option(
        None, "--t5xxl", help="Local T5-XXL text encoder path"
    ),
    llm_encoder: Optional[Path] = typer.Option(
        None, "--llm-encoder", help="Local LLM text encoder path"
    ),
    taesd: Optional[Path] = typer.Option(
        None, "--taesd", help="Local TAESD tiny autoencoder path"
    ),
    lora_dir: Optional[Path] = typer.Option(
        None, "--lora-dir", help="Local directory containing LoRA weights"
    ),
    control_net: Optional[Path] = typer.Option(
        None, "--control-net", help="Local ControlNet model path"
    ),
    control_image: Optional[Path] = typer.Option(
        None, "--control-image", help="Control conditioning image path"
    ),
    control_strength: float = typer.Option(0.9, "--control-strength", help="ControlNet strength"),
    upscaler: Optional[Path] = typer.Option(
        None, "--upscaler", help="Local ESRGAN upscaler path"
    ),
    flash_attn: bool = typer.Option(
        False, "--flash-attn/--no-flash-attn", help="Enable flash attention"
    ),
    vae_tiling: bool = typer.Option(
        False, "--vae-tiling/--no-vae-tiling", help="Enable tiled VAE decoding"
    ),
    mmap: bool = typer.Option(True, "--mmap/--no-mmap", help="Memory-map GGUF model weights"),
    stats: bool = typer.Option(False, "--stats", help="Print generation timing and seed to stderr"),
) -> None:
    """Generate images locally on CPU from an image-generation GGUF (zero networking)."""
    resolved, config, _ = _resolve_cli_settings(
        ctx,
        raw_values={
            "model": model,
            "threads": threads,
            "seed": seed,
            "flash_attn": flash_attn,
        },
        diag=err_console,
    )
    full_prompt = _assemble_ask_prompt(prompt, None, err_console, allow_stdin=True)

    effective_dir = _resolve_model_dir(model_dir, ctx, config)
    manager = get_model_manager(effective_dir)
    model_selector = model if model is not None else resolved.get("model")
    if model_selector is not None and model is None:
        # Don't accidentally force a configured default text LLM when running `imagine` without -m.
        try:
            cand = manager.resolve_model(str(model_selector))
            if not _is_runnable_image_model(cand):
                model_selector = None
        except Exception:
            model_selector = None

    model_path = _select_initial_model(
        manager,
        model_selector,
        interactive=False,
        diag_console=err_console,
        require_kind="image",
    )
    kind_info = probe_gguf_kind(model_path)
    if kind_info.get("model_kind") != "image":
        err_console.print(
            f"[red]'{escape(model_path.name)}' is a {escape(str(kind_info.get('model_kind')))} GGUF, "
            "not an image-generation model. Use clichat ask or chat instead.[/red]"
        )
        raise typer.Exit(1)
    if kind_info.get("is_image_companion"):
        err_console.print(
            f"[red]'{escape(model_path.name)}' is a companion image component, not a runnable diffusion model.[/red]"
        )
        raise typer.Exit(1)

    eff_width = width if _is_cli_explicit(ctx, "width") else resolved.get("image_width")
    eff_height = height if _is_cli_explicit(ctx, "height") else resolved.get("image_height")
    eff_steps = steps if _is_cli_explicit(ctx, "steps") else int(resolved.get("image_steps", steps))
    eff_cfg = cfg_scale if _is_cli_explicit(ctx, "cfg_scale") else resolved.get("image_cfg_scale")
    eff_sampler = sampler if _is_cli_explicit(ctx, "sampler") else str(resolved.get("image_sampler", sampler))
    eff_sched = scheduler if _is_cli_explicit(ctx, "scheduler") else str(resolved.get("image_scheduler", scheduler))
    eff_neg = negative if _is_cli_explicit(ctx, "negative") else str(resolved.get("image_negative_prompt") or "")

    img_session = _build_image_session_from_settings(
        model_path=model_path,
        settings=resolved,
        diag=err_console,
        width=eff_width,
        height=eff_height,
        steps=eff_steps,
        cfg_scale=eff_cfg,
        guidance=guidance,
        sampler=eff_sampler,
        scheduler=eff_sched,
        negative_prompt=eff_neg,
        clip_skip=clip_skip,
        batch_count=batch_count,
        strength=strength,
        vae_tiling=vae_tiling,
        mmap=mmap,
        vae=vae,
        clip_l=clip_l,
        clip_g=clip_g,
        t5xxl=t5xxl,
        llm_encoder=llm_encoder,
        taesd=taesd,
        lora_dir=lora_dir,
        control_net=control_net,
        upscaler=upscaler,
    )
    try:
        with img_session:
            res = _generate_image_with_feedback(
                img_session,
                full_prompt,
                diag=err_console,
                output_path=output,
                init_image=init_image,
                mask_image=mask_image,
                control_image=control_image,
                control_strength=control_strength,
            )
        for out_p in res["output_paths"]:
            typer.echo(out_p)
        if stats:
            err_console.print(
                f"[dim]({res['width']}x{res['height']} | {res['steps']} steps | "
                f"seed={res['seed']} | total {res['gen_time_s']:.2f}s)[/dim]"
            )
    except KeyboardInterrupt:
        err_console.print("\n[yellow]Interrupted[/yellow]")
        raise typer.Exit(130)
    except Exception as e:
        err_console.print(f"[red]Error:[/red] {escape(str(e))}")
        raise typer.Exit(1)


def _send_chat_message(session: ChatSession, raw_text: str) -> None:
    """Expand inline @file references and queued /attach files, then stream chat turn."""
    pending_before = list(getattr(session, "pending_attachments", []))
    try:
        final_text, injected = inject_attachments_into_message(raw_text, pending_before)
    except Exception as e:
        console.print(f"[red]Attachment error:[/red] {escape(str(e))}")
        return

    if injected:
        labels = ", ".join(
            f"{escape(item['label'])} ({item['lines']}L)" for item in injected
        )
        console.print(f"[dim]Injected context: {labels}[/dim]")

    if hasattr(session, "pending_attachments"):
        session.pending_attachments.clear()

    msg_count_before = len(session.messages)
    if getattr(session, "tools_enabled", False):
        console.print("\n[bold green]Assistant[/bold green]")
        try:
            reply = session.chat_with_tools(
                final_text,
                approval_fn=_make_tool_approval_fn(console),
                tools_root=session.tools_root,
                on_tool_result=_make_tool_result_printer(console),
                rag_query=raw_text,
            )
            if reply:
                stream_assistant_output(console, [reply], markdown=session.markdown)
            _print_turn_notices(session)
        except KeyboardInterrupt:
            console.print("\n[yellow]Interrupted[/yellow]")
        except ContextOverflowError as e:
            console.print(f"[red]Context overflow:[/red] {escape(str(e))}")
            console.print(
                "[dim]Tip: run /compact, /context <larger>, or /ctx-policy trim[/dim]"
            )
        except Exception as e:
            console.print(f"\n[red]Error:[/red] {escape(str(e))}")
    else:
        _stream_response(session, session.stream_chat(final_text, rag_query=raw_text))
    # Restore queued attachments if turn failed/overflowed before anything committed.
    if pending_before and len(session.messages) <= msg_count_before and hasattr(session, "pending_attachments"):
        session.pending_attachments = pending_before


def _print_turn_notices(session: ChatSession) -> None:
    """Print RAG citations, prompt/context notices, and speed stats after a turn."""
    rag_sources = getattr(session, "last_rag_sources", None) or []
    if rag_sources and session.rag_index:
        cites = ", ".join(r["citation"] for r in rag_sources)
        console.print(f"[dim]RAG ({escape(session.rag_index)}): {escape(cites)}[/dim]")
    if getattr(session, "last_prompt_notice", None):
        console.print(f"[dim]{escape(session.last_prompt_notice)}[/dim]")
    if session.last_context_notice:
        console.print(f"[dim]{escape(session.last_context_notice)}[/dim]")
    if session.show_speed and session.last_stats:
        stats = session.last_stats
        prompt_tokens = stats.get("prompt_tokens")
        prompt_label = f"{prompt_tokens} prompt tok | " if prompt_tokens else ""
        console.print(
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
    console.print("\n[bold green]Assistant[/bold green]")
    try:
        stream_assistant_output(console, chunks, markdown=session.markdown)
        _print_turn_notices(session)
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted[/yellow]")
    except ContextOverflowError as e:
        console.print(f"[red]Context overflow:[/red] {escape(str(e))}")
        console.print(
            "[dim]Tip: run /compact, /context <larger>, or /ctx-policy trim[/dim]"
        )
    except Exception as e:
        console.print(f"\n[red]Error:[/red] {escape(str(e))}")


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
        console.print("[red]Unknown command: /[/red]")
        console.print("Type [cyan]/help[/cyan] for available commands")
        return False

    parts = raw.split(None, 1)
    cmd_name = parts[0].lower()
    cmd_args = parts[1].strip() if len(parts) > 1 else ""

    if cmd_name in ("exit", "quit", "q"):
        console.print("[yellow]Goodbye![/yellow]")
        return True
    if cmd_name in ("help", "h"):
        _show_help()
        return False
    if cmd_name == "clear":
        session.clear_history()
        console.print("[green]History cleared[/green]")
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
        console.print(f"[green]Session {state}[/green]")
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

    console.print(f"[red]Unknown command: /{escape(cmd_name)}[/red]")
    console.print("Type [cyan]/help[/cyan] for available commands")
    return False


def _show_help() -> None:
    """Show help panel."""
    console.print(Panel(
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
    console.print(Panel(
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
        f"[cyan]Context:[/cyan] {params['ctx_size']} (policy: {params['ctx_policy']})\n"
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
        console.print("[red]Usage: /set <param> <value>[/red]")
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
        console.print(redirect_hints[param])
        return

    if param in ("chat_format", "chat-format", "format"):
        clear_fmt = value_str.lower() in ("auto", "default", "none", "clear")
        target_fmt = None if clear_fmt else value_str
        console.print(
            f"[yellow]Setting chat format to {escape(target_fmt or 'auto')} "
            "and reloading model...[/yellow]"
        )
        try:
            applied_fmt = session.set_chat_format(target_fmt)
        except Exception as e:
            console.print(f"[red]Failed to set chat format:[/red] {escape(str(e))}")
            return
        console.print(f"[green]Set chat_format = {escape(applied_fmt or 'auto')}[/green]")
        return

    if param in ("kv_type", "kv-type", "kv"):
        console.print(
            f"[yellow]Setting KV cache type to {escape(value_str.lower())} "
            "and reloading model...[/yellow]"
        )
        try:
            applied_kv = session.set_kv_type(value_str)
        except Exception as e:
            console.print(f"[red]Failed to set kv_type:[/red] {escape(str(e))}")
            return
        console.print(f"[green]Set kv_type = {escape(applied_kv)}[/green]")
        return

    if param in ("ctx_policy", "ctx-policy"):
        try:
            applied_policy = session.set_ctx_policy(value_str)
        except ValueError as e:
            console.print(f"[red]{escape(str(e))}[/red]")
            return
        console.print(f"[green]Set ctx_policy = {escape(applied_policy)}[/green]")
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
        console.print(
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
            console.print(f"[red]Failed to set {label}:[/red] {escape(str(e))}")
            return
        console.print(f"[green]Set {escape(param)} = {escape(str(applied_value))}[/green]")
        return

    if param in ("markdown", "md"):
        try:
            session.markdown = _parse_bool_toggle(value_str)
        except ValueError:
            console.print("[red]Usage: /set markdown on|off[/red]")
            return
        console.print(f"[green]Set markdown = {'on' if session.markdown else 'off'}[/green]")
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
            console.print(f"[red]Unknown parameter: {escape(param)}[/red]")
            return

        suffix = " [dim](clamped)[/dim]" if clamped else ""
        console.print(f"[green]Set {escape(param)} = {escape(display)}[/green]{suffix}")
    except ValueError:
        console.print(f"[red]Invalid value for {escape(param)}[/red]")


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

    console.print("[yellow]Compacting earlier turns locally...[/yellow]")
    try:
        result = session.compact_history(instructions, keep_recent_turns=keep_recent_turns)
    except Exception as e:
        console.print(f"[red]Failed to compact history:[/red] {escape(str(e))}")
        return

    if result is None:
        console.print("[yellow]Not enough conversation history to compact[/yellow]")
        return

    console.print(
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
        console.print(Panel("\n".join(lines), title="Sampling Presets", border_style="blue"))
        console.print("[dim]Usage: /preset <name>[/dim]")
        return

    try:
        chosen = resolve_preset(stripped, presets)
        session.apply_preset(chosen, name=stripped)
    except ValueError as e:
        console.print(f"[red]{escape(str(e))}[/red]")
        return

    console.print(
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
            console.print("[red]Usage: /markdown [on|off][/red]")
            return

    state = "enabled" if session.markdown else "disabled"
    console.print(f"[green]Markdown rendering {state}[/green]")


def _handle_ctx_policy(session: ChatSession, args: str) -> None:
    """Handle /ctx-policy command to view or change context overflow policy."""
    stripped = args.strip().lower()
    if not stripped:
        options = ", ".join(CTX_POLICIES)
        console.print(
            f"[cyan]Context overflow policy:[/cyan] {session.ctx_policy}\n"
            f"[dim]Usage: /ctx-policy <{options}>[/dim]"
        )
        return

    try:
        applied = session.set_ctx_policy(stripped)
    except ValueError as e:
        console.print(f"[red]{escape(str(e))}[/red]")
        return
    console.print(f"[green]Set ctx_policy = {escape(applied)}[/green]")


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
            console.print("[red]Model is not loaded.[/red]")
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

    manager = get_model_manager(model_dir)
    try:
        target_path = manager.resolve_model(stripped)
    except (ValueError, FileNotFoundError) as e:
        console.print(f"[red]{escape(str(e))}[/red]")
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
        console.print(f"[red]Failed to inspect model:[/red] {escape(str(e))}")
        return
    _render_model_info_panel(info)


def _parse_context_size(args: str, current_ctx: int) -> int:
    """Parse /context arguments into a positive target context size."""
    tokens = args.strip().split()
    if len(tokens) == 1:
        token = tokens[0]
        if token.startswith(("+", "-")):
            if len(token) == 1 or not token[1:].isdigit():
                raise ValueError("Usage: /context <size> | +<delta> | -<delta>")
            delta = int(token[1:])
            if delta <= 0:
                raise ValueError("Context adjustment must be greater than 0")
            new_ctx = current_ctx + delta if token[0] == "+" else current_ctx - delta
        elif token.isdigit():
            new_ctx = int(token)
        else:
            raise ValueError("Usage: /context <size> | +<delta> | -<delta>")
    elif len(tokens) == 2:
        action = tokens[0].lower()
        amount_str = tokens[1]
        if not amount_str.isdigit():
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
        console.print(
            f"[cyan]Current context size:[/cyan] {session.ctx_size}\n"
            "[dim]Usage: /context <size> | /context +<delta> | /context -<delta>[/dim]"
        )
        return

    try:
        new_ctx = _parse_context_size(args, session.ctx_size)
    except ValueError as e:
        console.print(f"[red]{escape(str(e))}[/red]")
        return

    old_ctx = session.ctx_size
    if new_ctx > old_ctx:
        status_msg = f"Extending context ({old_ctx} -> {new_ctx}) and reloading model..."
    elif new_ctx < old_ctx:
        status_msg = f"Shortening context ({old_ctx} -> {new_ctx}) and reloading model..."
    else:
        status_msg = f"Reloading model with context size {new_ctx}..."

    console.print(f"[yellow]{status_msg}[/yellow]")
    try:
        session.set_context_size(new_ctx)
    except Exception as e:
        console.print(f"[red]Failed to reload model with context {new_ctx}:[/red] {escape(str(e))}")
        if session.llm is not None:
            console.print(f"[yellow]Kept context size at {session.ctx_size}[/yellow]")
        else:
            console.print(
                "[red]Previous model could not be restored. Use /context <size> to reload.[/red]"
            )
        return

    console.print(f"[green]Model reloaded with context size {session.ctx_size}[/green]")


def _handle_prompt_toggle(
    *,
    label: str,
    cmd_name: str,
    current_value: Optional[str],
    setter: Any,
    args: str,
) -> None:
    """Shared handler for /char and /system view/set/clear flows."""
    stripped = args.strip()
    if not stripped:
        if current_value:
            console.print(Panel(
                escape(current_value),
                title=label,
                border_style="blue",
            ))
        else:
            console.print(
                f"[yellow]No {label.lower()} set.[/yellow]\n"
                f"[dim]Usage: /{cmd_name} <prompt> | /{cmd_name} clear[/dim]"
            )
        return

    sentence_label = f"{label[0].upper()}{label[1:].lower()}"
    if stripped.lower() in ("clear", "off", "reset", "none"):
        setter(None)
        console.print(f"[green]{sentence_label} cleared[/green]")
        return

    setter(stripped)
    console.print(f"[green]{sentence_label} set:[/green] {escape(stripped)}")


def _apply_prompt_card(
    session: ChatSession,
    card: Dict[str, Any],
    *,
    primary: str,
    source_label: str,
) -> None:
    """Apply a parsed prompt/character card to an active ChatSession."""
    if primary == "system":
        sys_val = card.get("system_prompt") or card.get("content") or card.get("char_prompt")
        session.set_system_prompt(sys_val)
        if card.get("char_prompt"):
            session.set_char_prompt(card["char_prompt"])
        console.print(f"[green]Loaded system profile from {escape(source_label)}[/green]")
    else:
        char_val = card.get("char_prompt") or card.get("content") or card.get("system_prompt")
        session.set_char_prompt(char_val)
        if card.get("system_prompt"):
            session.set_system_prompt(card["system_prompt"])
        char_len = len(char_val or "")
        console.print(
            f"[green]Loaded character prompt from {escape(source_label)} "
            f"({char_len} chars)[/green]"
        )

    sampling = card.get("sampling") or {}
    if sampling:
        session.apply_preset(sampling)
        summary = ", ".join(f"{k}={v}" for k, v in sorted(sampling.items()))
        console.print(f"[dim]Applied card sampling: {escape(summary)}[/dim]")

    if card.get("greeting"):
        console.print(Panel(
            escape(card["greeting"]),
            title=escape(card.get("name") or "Greeting"),
            border_style="cyan",
        ))


def _handle_char(session: ChatSession, args: str) -> None:
    """Handle /char command to view, set, load @profile, or clear character prompt."""
    stripped = args.strip()
    if stripped.startswith("@"):
        try:
            profile_path = resolve_prompt_profile(stripped)
            card = parse_prompt_card(profile_path)
        except Exception as e:
            console.print(f"[red]Failed to load profile:[/red] {escape(str(e))}")
            return
        _apply_prompt_card(
            session,
            card,
            primary="char",
            source_label=profile_path.name,
        )
        return

    _handle_prompt_toggle(
        label="Character Prompt",
        cmd_name="char",
        current_value=session.char_prompt,
        setter=session.set_char_prompt,
        args=args,
    )


def _handle_system(session: ChatSession, args: str) -> None:
    """Handle /system command to view, set, load @profile, or clear system prompt."""
    stripped = args.strip()
    if stripped.startswith("@"):
        try:
            profile_path = resolve_prompt_profile(stripped)
            card = parse_prompt_card(profile_path)
        except Exception as e:
            console.print(f"[red]Failed to load profile:[/red] {escape(str(e))}")
            return
        _apply_prompt_card(
            session,
            card,
            primary="system",
            source_label=profile_path.name,
        )
        return

    _handle_prompt_toggle(
        label="System Prompt",
        cmd_name="system",
        current_value=session.system_prompt,
        setter=session.set_system_prompt,
        args=args,
    )


def _handle_charfile(session: ChatSession, args: str) -> None:
    """Handle /charfile command to load a character prompt or card from disk."""
    raw_path = args.strip()
    if not raw_path:
        console.print("[red]Usage: /charfile <path>[/red]")
        return

    file_path = Path(raw_path).expanduser()
    try:
        card = parse_prompt_card(file_path)
    except ValueError as e:
        if "empty" in str(e).lower():
            console.print("[yellow]File is empty; character prompt unchanged[/yellow]")
        else:
            console.print(f"[red]{escape(str(e))}[/red]")
        return
    except Exception as e:
        console.print(f"[red]{escape(str(e))}[/red]")
        return

    _apply_prompt_card(session, card, primary="char", source_label=file_path.name)


def _handle_prompts() -> None:
    """List named prompt/character profiles from ~/.local/share/clichat/prompts."""
    prompt_dir = get_prompt_dir()
    profiles = list_prompt_profiles(prompt_dir)
    if not profiles:
        console.print(
            f"[yellow]No prompt profiles found in {escape(str(prompt_dir))}[/yellow]\n"
            "[dim]Add .md, .txt, .yaml, or .json cards there and use /system @name or /char @name.[/dim]"
        )
        return

    lines = []
    for p in profiles:
        rel_name = profile_display_name(p, prompt_dir)
        lines.append(f"  [cyan]@{escape(rel_name)}[/cyan] [dim]({escape(p.name)})[/dim]")
    console.print(Panel("\n".join(lines), title="Prompt Profiles", border_style="blue"))


def _handle_edit(session: ChatSession, args: str) -> None:
    """Handle /edit [--replay|--truncate] <index> [new_text] to revise & replay turns."""
    tokens = args.strip().split()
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

    if not filtered_tokens or not filtered_tokens[0].isdigit():
        console.print("[red]Usage: /edit [--replay|--truncate] <index> [new_text][/red]")
        return

    idx = int(filtered_tokens[0])
    if idx < 1 or idx > len(session.messages):
        console.print(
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
        console.print(Panel(
            escape(str(old_msg.get("content", ""))),
            title=f"Editing \\[{idx}] {old_msg.get('role', 'message').capitalize()}",
            border_style="blue",
        ))
        try:
            inline_text = Prompt.ask(
                "[bold blue]New content[/bold blue] [dim](/cancel to abort)[/dim]",
                console=console,
            ).strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[yellow]Edit cancelled[/yellow]")
            return
        if not inline_text or inline_text.lower() == "/cancel":
            console.print("[yellow]Edit cancelled[/yellow]")
            return

    try:
        plan = session.prepare_edit(idx, inline_text, replay_downstream=replay_opt)
    except Exception as e:
        console.print(f"[red]{escape(str(e))}[/red]")
        return

    mode = plan["mode"]
    if mode == "updated":
        console.print(f"[green]Updated message #{idx}[/green]")
        return

    if mode == "regenerate":
        before_count = len(session.messages)
        _stream_response(session, session._stream_current_messages(pop_user_on_empty_error=False))
        # Restore history if regeneration failed to produce a reply.
        if len(session.messages) == before_count and session.messages[-1].get("role") == "user":
            session.messages = plan["rollback_messages"]
            session._sync_active_branch()
            return

    for replay_prompt in plan["replay_prompts"]:
        console.print(f"\n[bold blue]You (replay)[/bold blue]\n{escape(replay_prompt)}")
        _stream_response(session, session.stream_chat(replay_prompt))


def _handle_fork(session: ChatSession, args: str) -> None:
    """Handle /fork <name> to branch the active conversation thread."""
    stripped = args.strip()
    if not stripped:
        console.print("[red]Usage: /fork <branch_name>[/red]")
        return
    try:
        old_branch = session.current_branch
        new_branch = session.fork_branch(stripped)
    except ValueError as e:
        console.print(f"[red]{escape(str(e))}[/red]")
        return
    console.print(
        f"[green]Forked '{escape(old_branch)}' -> '{escape(new_branch)}' "
        f"(now on '{escape(new_branch)}')[/green]"
    )


def _handle_branch_rename(session: ChatSession, args: str) -> None:
    """Handle /branch-rename <old> <new> to rename a conversation branch."""
    parts = args.split()
    if len(parts) != 2:
        console.print("[red]Usage: /branch-rename <old_name> <new_name>[/red]")
        return
    try:
        renamed = session.rename_branch(parts[0], parts[1])
    except ValueError as e:
        console.print(f"[red]{escape(str(e))}[/red]")
        return
    console.print(f"[green]Renamed branch to '{escape(renamed)}'[/green]")


def _handle_branch_delete(session: ChatSession, args: str) -> None:
    """Handle /branch-delete <name> to remove a non-active conversation branch."""
    name = args.strip()
    if not name:
        console.print("[red]Usage: /branch-delete <name>[/red]")
        return
    try:
        deleted = session.delete_branch(name)
    except ValueError as e:
        console.print(f"[red]{escape(str(e))}[/red]")
        return
    console.print(f"[green]Deleted branch '{escape(deleted)}'[/green]")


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
    console.print(Panel("\n".join(lines), title="Conversation Branches", border_style="blue"))


def _handle_switch(session: ChatSession, args: str) -> None:
    """Handle /switch <name> to change active conversation branch."""
    stripped = args.strip()
    if not stripped:
        console.print("[red]Usage: /switch <branch_name>[/red]")
        return
    try:
        info = session.switch_branch(stripped)
    except ValueError as e:
        console.print(f"[red]{escape(str(e))}[/red]")
        return
    console.print(
        f"[green]Switched to branch '{escape(info['branch'])}' "
        f"({info['messages']} messages)[/green]"
    )


def _handle_tag(session: ChatSession, args: str) -> None:
    """Handle /tag command to view, add, remove, or clear session tags."""
    stripped = args.strip()
    if not stripped:
        tags_str = ", ".join(session.tags) if session.tags else "(none)"
        console.print(
            f"[cyan]Session tags:[/cyan] {escape(tags_str)}\n"
            "[dim]Usage: /tag <tag1> [tag2...] | /tag rm <tag> | /tag clear[/dim]"
        )
        return

    parts = stripped.split()
    action = parts[0].lower()
    if action == "clear":
        session.set_tags([])
        console.print("[green]Session tags cleared[/green]")
        return
    if action in ("rm", "remove", "del") and len(parts) > 1:
        updated = session.remove_tags(parts[1:])
        console.print(
            f"[green]Tags:[/green] {escape(', '.join(updated) if updated else '(none)')}"
        )
        return
    if action == "add" and len(parts) > 1:
        updated = session.add_tags(parts[1:])
    else:
        updated = session.add_tags(parts)
    console.print(f"[green]Tags:[/green] {escape(', '.join(updated))}")


def _handle_attach(session: ChatSession, args: str) -> None:
    """Handle /attach <path[:start-end]|clear> to attach local files to the next turn."""
    stripped = args.strip()
    if not stripped:
        pending = getattr(session, "pending_attachments", [])
        if not pending:
            console.print(
                "[yellow]No pending attachments.[/yellow]\n"
                "[dim]Usage: /attach <path[:start-end]> | /attach clear | or use @path inline[/dim]"
            )
            return
        lines = [
            f"  [cyan]- {escape(item['label'])}[/cyan] [dim]({item['lines']} lines, {item['chars']} chars)[/dim]"
            for item in pending
        ]
        console.print(Panel("\n".join(lines), title="Pending Attachments", border_style="blue"))
        return

    if stripped.lower() == "clear":
        session.pending_attachments.clear()
        console.print("[green]Cleared pending attachments[/green]")
        return

    try:
        attachment = read_attachment(stripped)
    except Exception as e:
        console.print(f"[red]Failed to attach file:[/red] {escape(str(e))}")
        return

    session.pending_attachments.append(attachment)
    console.print(
        f"[green]Attached {escape(attachment['label'])}[/green] "
        f"[dim]({attachment['lines']} lines, {attachment['chars']} chars — included on next turn)[/dim]"
    )


def _handle_index(session: ChatSession, args: str) -> None:
    """Handle /index <dir|list|rm> command for offline local RAG indexing."""
    stripped = args.strip()
    if not stripped or stripped.lower() == "list":
        indexes = list_indexes()
        if not indexes:
            console.print(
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
        console.print(Panel("\n".join(lines), title="Local RAG Indexes", border_style="blue"))
        return

    parts = stripped.split()
    if parts[0].lower() == "rm" and len(parts) == 2:
        target_name = parts[1]
        try:
            db_path = resolve_index_path(target_name)
        except ValueError as e:
            console.print(f"[red]{escape(str(e))}[/red]")
            return
        if not db_path.exists():
            console.print(f"[red]Index not found:[/red] {escape(target_name)}")
            return
        db_path.unlink()
        if session.rag_index == target_name:
            session.rag_index = None
            session.rag_enabled = False
        console.print(f"[green]Removed index '{escape(target_name)}'[/green]")
        return

    no_embed = False
    clean_parts = []
    for p in parts:
        if p == "--no-embed":
            no_embed = True
        else:
            clean_parts.append(p)
    if not clean_parts:
        console.print("[red]Usage: /index <dir> [name] | /index list | /index rm <name>[/red]")
        return

    target_dir = Path(clean_parts[0])
    index_name = clean_parts[1] if len(clean_parts) > 1 else None
    embed_model = None if no_embed else (session.rag_embed_model or session.model_path)

    console.print(f"[yellow]Indexing {escape(str(target_dir))} locally...[/yellow]")
    try:
        res = build_index(target_dir, name=index_name, embed_model_path=embed_model)
    except Exception as e:
        console.print(f"[red]Failed to build index:[/red] {escape(str(e))}")
        return

    session.rag_index = res["name"]
    session.rag_enabled = True
    mode_str = f"hybrid, dim={res['embedding_dim']}" if res["embedding_dim"] else "FTS5"
    console.print(
        f"[green]Indexed '{escape(res['name'])}'[/green]: {res['file_count']} files, "
        f"{res['chunk_count']} chunks ({mode_str}) — RAG enabled"
    )


def _handle_rag(session: ChatSession, args: str) -> None:
    """Handle /rag [on|off|index_name] to toggle or switch local RAG retrieval."""
    stripped = args.strip()
    if not stripped:
        state = "on" if session.rag_enabled else "off"
        idx_label = session.rag_index or "(none)"
        console.print(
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
                console.print(
                    "[yellow]No active RAG index selected. Use /rag <index_name> or /index <dir>[/yellow]"
                )
                return
        session.rag_enabled = True
        console.print(f"[green]RAG enabled (index: {escape(session.rag_index)})[/green]")
        return

    if low in ("off", "false", "0"):
        session.rag_enabled = False
        console.print("[green]RAG disabled[/green]")
        return

    try:
        db_path = resolve_index_path(stripped)
    except ValueError as e:
        console.print(f"[red]{escape(str(e))}[/red]")
        return
    if not db_path.is_file():
        console.print(f"[red]RAG index not found:[/red] {escape(stripped)}")
        return
    session.rag_index = stripped
    session.rag_enabled = True
    console.print(f"[green]RAG enabled using index '{escape(stripped)}'[/green]")


def _handle_tools(session: ChatSession, args: str) -> None:
    """Handle /tools [on|off] to toggle opt-in sandboxed local tool calling."""
    stripped = args.strip().lower()
    if not stripped:
        session.tools_enabled = not session.tools_enabled
    else:
        try:
            session.tools_enabled = _parse_bool_toggle(stripped)
        except ValueError:
            console.print("[red]Usage: /tools [on|off][/red]")
            return

    state = "enabled" if session.tools_enabled else "disabled"
    console.print(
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
    manager = get_model_manager(model_dir)
    models = manager.list_models()

    stripped = args.strip()
    if not stripped:
        if not models:
            console.print(f"[red]No GGUF models found in {escape(str(manager.model_dir))}[/red]")
            return
        _render_model_list(
            manager,
            models,
            title="Available Models",
            active_path=Path(session.model_path),
        )
        console.print("[dim]Usage: /model <number|filename|path>[/dim]")
        return

    try:
        target_path = manager.resolve_model(stripped, models)
    except (ValueError, FileNotFoundError) as e:
        console.print(f"[red]{escape(str(e))}[/red]")
        return

    if str(target_path) == session.model_path:
        console.print(f"[yellow]Already using {escape(target_path.name)}[/yellow]")
        return

    target_kind = probe_gguf_kind(target_path)
    if target_kind.get("model_kind") == "audio":
        console.print(
            f"[red]'{escape(target_path.name)}' is an audio/TTS model, which is not supported in chat.[/red]"
        )
        return
    if target_kind.get("is_image_companion"):
        console.print(
            f"[red]'{escape(target_path.name)}' is a companion image component, not runnable directly.[/red]"
        )
        return
    if target_kind.get("model_kind") == "image":
        session._pending_model_switch = target_path  # type: ignore[attr-defined]
        console.print(
            f"[yellow]Switching to image generation mode ({escape(target_path.name)})...[/yellow]"
        )
        return

    console.print(
        f"[yellow]Switching model to {escape(target_path.name)} "
        f"(ctx={session.ctx_size})...[/yellow]"
    )
    try:
        session.set_model(str(target_path))
    except Exception as e:
        console.print(
            f"[red]Failed to load model {escape(target_path.name)}:[/red] {escape(str(e))}"
        )
        if session.llm is not None:
            console.print(f"[yellow]Kept model {escape(Path(session.model_path).name)}[/yellow]")
        else:
            console.print(
                "[red]Previous model could not be restored. Use /model <name> to load.[/red]"
            )
        return

    console.print(f"[green]Loaded model: {escape(target_path.name)}[/green]")


def _show_image_help() -> None:
    """Show help panel for interactive image generation mode."""
    console.print(Panel(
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
    console.print(Panel(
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
        res = _generate_image_with_feedback(session, prompt_text, diag=console)
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted[/yellow]")
        return
    except Exception as e:
        console.print(f"[red]Generation failed:[/red] {escape(str(e))}")
        return

    for out_p in res["output_paths"]:
        console.print(f"[green]Saved:[/green] {escape(out_p)}")
    console.print(
        f"[dim]({res['width']}x{res['height']} | {res['steps']} steps | "
        f"seed={res['seed']} | {res['gen_time_s']:.2f}s)[/dim]"
    )


def _handle_image_set(session: ImageSession, args: str) -> None:
    """Handle /set <param> <value> inside ImageSession mode."""
    parts = args.split(None, 1)
    if len(parts) != 2:
        console.print("[red]Usage: /set <param> <value>[/red]")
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
            console.print(f"[red]Unknown image parameter: {escape(param)}[/red]")
            return
        console.print(f"[green]Set {escape(param)} = {escape(str(applied))}[/green]")
    except ValueError as e:
        console.print(f"[red]{escape(str(e))}[/red]")


def _handle_image_command(
    session: ImageSession,
    user_input: str,
    *,
    model_dir: Optional[Path] = None,
) -> tuple[bool, Optional[Path]]:
    """Handle slash commands in ImageSession mode. Returns (should_exit, switch_to_text_model)."""
    raw = user_input.strip()[1:].strip()
    if not raw:
        console.print("[red]Unknown command: /[/red]")
        console.print("Type [cyan]/help[/cyan] for available commands")
        return False, None

    parts = raw.split(None, 1)
    cmd = parts[0].lower()
    args = parts[1].strip() if len(parts) > 1 else ""

    if cmd in ("exit", "quit", "q"):
        console.print("[yellow]Goodbye![/yellow]")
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
            console.print(
                f"[cyan]Negative prompt:[/cyan] {escape(session.negative_prompt) if session.negative_prompt else '(none)'}"
            )
            return False, None
        if args.lower() in ("clear", "none", "off", "reset"):
            session.set_negative_prompt("")
            console.print("[green]Negative prompt cleared[/green]")
            return False, None
        session.set_negative_prompt(args)
        console.print(f"[green]Negative prompt set:[/green] {escape(session.negative_prompt)}")
        return False, None
    if cmd == "size":
        if not args:
            console.print(f"[cyan]Size:[/cyan] {session.width}x{session.height}")
            return False, None
        try:
            w, h = session.set_size(args)
            console.print(f"[green]Set size = {w}x{h}[/green]")
        except ValueError as e:
            console.print(f"[red]{escape(str(e))}[/red]")
        return False, None
    if cmd == "steps":
        if not args:
            console.print(f"[cyan]Steps:[/cyan] {session.steps}")
            return False, None
        try:
            val = session.set_steps(int(args))
            console.print(f"[green]Set steps = {val}[/green]")
        except ValueError as e:
            console.print(f"[red]{escape(str(e))}[/red]")
        return False, None
    if cmd in ("cfg", "cfg-scale", "cfg_scale"):
        if not args:
            console.print(f"[cyan]CFG scale:[/cyan] {session.cfg_scale}")
            return False, None
        try:
            val = session.set_cfg_scale(float(args))
            console.print(f"[green]Set cfg_scale = {val}[/green]")
        except ValueError as e:
            console.print(f"[red]{escape(str(e))}[/red]")
        return False, None
    if cmd == "sampler":
        if not args:
            console.print(
                f"[cyan]Sampler:[/cyan] {escape(session.sample_method)}\n"
                f"[dim]Available: {', '.join(IMAGE_SAMPLERS)}[/dim]"
            )
            return False, None
        try:
            val = session.set_sampler(args)
            console.print(f"[green]Set sampler = {escape(val)}[/green]")
        except ValueError as e:
            console.print(f"[red]{escape(str(e))}[/red]")
        return False, None
    if cmd == "scheduler":
        if not args:
            console.print(
                f"[cyan]Scheduler:[/cyan] {escape(session.scheduler)}\n"
                f"[dim]Available: {', '.join(IMAGE_SCHEDULERS)}[/dim]"
            )
            return False, None
        try:
            val = session.set_scheduler(args)
            console.print(f"[green]Set scheduler = {escape(val)}[/green]")
        except ValueError as e:
            console.print(f"[red]{escape(str(e))}[/red]")
        return False, None
    if cmd == "seed":
        if not args:
            console.print(f"[cyan]Seed:[/cyan] {session.seed}")
            return False, None
        try:
            val = session.set_seed(int(args))
            console.print(f"[green]Set seed = {val}[/green]")
        except ValueError:
            console.print("[red]Usage: /seed <integer> (-1 for random)[/red]")
        return False, None
    if cmd in ("output", "out"):
        if not args:
            console.print(f"[cyan]Output directory:[/cyan] {escape(str(session.output_dir))}")
            return False, None
        out_dir = Path(args).expanduser()
        if out_dir.exists() and not out_dir.is_dir():
            console.print(f"[red]Not a directory:[/red] {escape(str(out_dir))}")
            return False, None
        session.output_dir = out_dir
        console.print(f"[green]Output directory set to {escape(str(out_dir))}[/green]")
        return False, None
    if cmd in ("history", "hist"):
        if not session.history:
            console.print("[yellow]No images generated yet[/yellow]")
            return False, None
        items = session.history
        if args:
            if not args.isdigit() or int(args) <= 0:
                console.print("[red]Usage: /history [positive_count][/red]")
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
        console.print(Panel("\n".join(lines), title="Generated Images", border_style="magenta"))
        return False, None
    if cmd in ("regen", "retry"):
        if not session.last_prompt:
            console.print("[yellow]No previous prompt to regenerate[/yellow]")
            return False, None
        _run_image_prompt(session, session.last_prompt)
        return False, None
    if cmd == "info":
        target_p = Path(session.model_path)
        if args:
            manager = get_model_manager(model_dir)
            try:
                target_p = manager.resolve_model(args)
            except (ValueError, FileNotFoundError) as e:
                console.print(f"[red]{escape(str(e))}[/red]")
                return False, None
        try:
            _render_model_info_panel(inspect_gguf(target_p))
        except Exception as e:
            console.print(f"[red]Failed to inspect model:[/red] {escape(str(e))}")
        return False, None
    if cmd in ("model", "m"):
        manager = get_model_manager(model_dir)
        models = manager.list_models()
        if not args:
            if not models:
                console.print(f"[red]No GGUF models found in {escape(str(manager.model_dir))}[/red]")
                return False, None
            _render_model_list(
                manager,
                models,
                title="Available Models",
                active_path=Path(session.model_path),
            )
            console.print("[dim]Usage: /model <number|filename|path>[/dim]")
            return False, None
        try:
            target_path = manager.resolve_model(args, models)
        except (ValueError, FileNotFoundError) as e:
            console.print(f"[red]{escape(str(e))}[/red]")
            return False, None
        if str(target_path) == session.model_path:
            console.print(f"[yellow]Already using {escape(target_path.name)}[/yellow]")
            return False, None

        target_kind = probe_gguf_kind(target_path)
        if target_kind.get("model_kind") == "audio":
            console.print(
                f"[red]'{escape(target_path.name)}' is an audio/TTS model, not supported here.[/red]"
            )
            return False, None
        if target_kind.get("is_image_companion"):
            console.print(
                f"[red]'{escape(target_path.name)}' is a companion image component, not runnable.[/red]"
            )
            return False, None
        if target_kind.get("model_kind") != "image":
            return False, target_path

        console.print(f"[yellow]Switching image model to {escape(target_path.name)}...[/yellow]")
        try:
            session.set_model(str(target_path))
        except Exception as e:
            console.print(f"[red]Failed to load model:[/red] {escape(str(e))}")
            return False, None
        console.print(f"[green]Loaded image model: {escape(target_path.name)}[/green]")
        return False, None

    console.print(f"[red]Unknown command: /{escape(cmd)}[/red]")
    console.print("Type [cyan]/help[/cyan] for available commands")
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


def _handle_history(session: ChatSession, args: str) -> None:
    """Handle /history command to inspect messages currently in the session."""
    if not session.messages:
        console.print("[yellow]Conversation history is empty[/yellow]")
        return

    all_messages = session.messages
    start_index = 1
    stripped = args.strip()
    if stripped:
        if not stripped.isdigit() or int(stripped) <= 0:
            console.print("[red]Usage: /history [positive_count][/red]")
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

    console.print(Panel("\n\n".join(lines), title="Conversation History", border_style="blue"))


def _handle_undo(session: ChatSession, args: str) -> None:
    """Handle /undo command to drop the last N turns."""
    stripped = args.strip()
    if not stripped:
        count = 1
    elif stripped.isdigit() and int(stripped) > 0:
        count = int(stripped)
    else:
        console.print("[red]Usage: /undo [positive_turns][/red]")
        return

    removed = session.undo_turns(count)
    if removed == 0:
        console.print("[yellow]Nothing to undo[/yellow]")
    else:
        label = "turn" if removed == 1 else "turns"
        console.print(f"[green]Removed last {removed} {label}[/green]")


def _handle_regen(session: ChatSession) -> None:
    """Handle /regen command to regenerate the last assistant response."""
    try:
        chunks = session.regenerate_last()
    except (ValueError, RuntimeError) as e:
        console.print(f"[red]{escape(str(e))}[/red]")
        return

    _stream_response(session, chunks)


def _handle_tokens(session: ChatSession) -> None:
    """Handle /tokens command to show token usage vs context size."""
    try:
        info = session.count_tokens()
    except RuntimeError as e:
        console.print(f"[red]{escape(str(e))}[/red]")
        return

    used = info["used"]
    ctx_size = info["ctx_size"]
    remaining = info["remaining"]
    pct = (used / ctx_size * 100.0) if ctx_size > 0 else 0.0
    color = "red" if pct >= 90 else ("yellow" if pct >= 75 else "green")
    mode = "chat template" if info["exact"] else "estimate"
    console.print(
        f"[{color}]Context usage: {used} / {ctx_size} tokens ({pct:.1f}%)[/{color}] "
        f"[dim]— {remaining} remaining ({mode})[/dim]"
    )


def _handle_multiline(
    session: ChatSession,
    *,
    model_dir: Optional[Path] = None,
    presets: Optional[Dict[str, Dict[str, Any]]] = None,
) -> bool:
    """Collect multi-line input until /end or EOF, then dispatch as command or chat."""
    console.print(
        "[cyan]Multi-line mode:[/cyan] type or paste text. "
        "Enter [bold]/end[/bold] (or Ctrl+D) to submit, [bold]/cancel[/bold] to abort."
    )
    lines = []
    while True:
        try:
            line = console.input("")
        except EOFError:
            break
        except KeyboardInterrupt:
            console.print("\n[yellow]Multi-line input cancelled[/yellow]")
            return False

        marker = line.strip().lower()
        if marker == "/end":
            break
        if marker == "/cancel":
            console.print("[yellow]Multi-line input cancelled[/yellow]")
            return False
        lines.append(line)

    text = "\n".join(lines).strip()
    if not text:
        console.print("[yellow]Empty input; nothing sent[/yellow]")
        return False

    return _dispatch_user_input(session, text, model_dir=model_dir, presets=presets)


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

    base_dir = SESSION_DIR.resolve()
    resolved = (SESSION_DIR / f"{stem}.json").resolve()
    if not resolved.is_relative_to(base_dir):
        raise ValueError("Invalid session name")
    return SESSION_DIR / f"{stem}.json"


def _handle_save(session: ChatSession, args: str) -> None:
    """Handle /save command to persist session JSON or Markdown transcript."""
    stripped = args.strip()
    if not stripped:
        console.print("[red]Usage: /save <name|path.json|path.md>[/red]")
        return

    try:
        path = _resolve_session_path(stripped, for_save=True)
        session.save_session(path)
    except Exception as e:
        console.print(f"[red]Failed to save session:[/red] {escape(str(e))}")
        return

    action = "Exported Markdown transcript" if path.suffix.lower() == ".md" else "Saved session"
    console.print(f"[green]{action} to {escape(str(path))}[/green]")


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
    console.print(Panel("\n".join(lines), title=title, border_style="blue"))


def _recovery_session_path() -> Path:
    """Return path to the hidden interactive crash-recovery checkpoint file."""
    return SESSION_DIR / ".recovery.json"


def _has_recoverable_state(session: ChatSession) -> bool:
    """Return True if session has user/assistant turns or multiple branches worth checkpointing."""
    if len(getattr(session, "branches", {})) > 1:
        return True
    return any(m.get("role") != "system" for m in getattr(session, "messages", []))


def _update_crash_recovery_checkpoint(session: ChatSession) -> None:
    """Persist or prune interactive crash-recovery snapshot atomically."""
    rec_path = _recovery_session_path()
    try:
        if _has_recoverable_state(session):
            session.save_session(rec_path, backup=False)
        else:
            rec_path.unlink(missing_ok=True)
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
        console.print("[green]Discarded crash recovery snapshot[/green]")
        return

    if not rec_path.is_file():
        console.print("[yellow]No crash recovery snapshot found[/yellow]")
        return

    try:
        info = session.load_session(rec_path)
    except Exception as e:
        console.print(f"[red]Failed to restore crash recovery snapshot:[/red] {escape(str(e))}")
        return

    branch_note = (
        f", branch={session.current_branch}"
        if len(session.branches) > 1 or session.current_branch != "main"
        else ""
    )
    console.print(
        f"[green]Recovered session ({len(session.messages)} messages, "
        f"ctx={session.ctx_size}{branch_note})[/green]"
    )
    missing = info.get("model_missing")
    if missing:
        console.print(
            f"[yellow]Saved model not found ({escape(missing)}); "
            f"kept {escape(Path(session.model_path).name)}[/yellow]"
        )
        candidate = get_model_manager(model_dir).find_by_filename(Path(missing).name)
        if candidate is not None:
            console.print(
                f"[dim]Found {escape(candidate.name)} locally; "
                f"run /model {escape(candidate.name)} to switch.[/dim]"
            )


def _list_saved_session_records() -> List[Dict[str, Any]]:
    """Inspect all saved JSON sessions in SESSION_DIR sorted newest first."""
    if not SESSION_DIR.exists():
        return []
    records: List[Dict[str, Any]] = []
    for f in sorted(SESSION_DIR.glob("*.json")):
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
            console.print(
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
            console.print(f"[yellow]No saved sessions match '{escape(search_query)}'[/yellow]")
            return
        _render_saved_sessions(
            matches,
            title=f"Matching Sessions ({escape(search_query)})" if search_query else "Saved Sessions",
        )
        return

    try:
        path = _resolve_session_path(stripped, for_save=False)
    except ValueError as e:
        console.print(f"[red]{escape(str(e))}[/red]")
        return

    if not path.exists():
        if "/" not in stripped and "\\" not in stripped:
            matches = filter_sessions(_list_saved_session_records(), stripped)
            if matches:
                console.print(f"[yellow]No exact session '{escape(stripped)}'; matching sessions:[/yellow]")
                _render_saved_sessions(matches, title=f"Matching Sessions ({escape(stripped)})")
                return
        console.print(f"[red]Session not found:[/red] {escape(str(path))}")
        return

    try:
        info = session.load_session(path)
    except Exception as e:
        console.print(f"[red]Failed to load session:[/red] {escape(str(e))}")
        return

    if info.get("recovered_from_backup"):
        console.print(
            "[yellow]Primary session file was corrupted; recovered from backup.[/yellow]"
        )
    branch_note = f", branch={session.current_branch}" if len(session.branches) > 1 or session.current_branch != "main" else ""
    console.print(
        f"[green]Loaded session from {escape(str(path))} "
        f"({len(session.messages)} messages, ctx={session.ctx_size}{branch_note})[/green]"
    )
    missing = info.get("model_missing")
    if missing:
        console.print(
            f"[yellow]Saved model not found ({escape(missing)}); "
            f"kept {escape(Path(session.model_path).name)}[/yellow]"
        )
        candidate = get_model_manager(model_dir).find_by_filename(Path(missing).name)
        if candidate is not None:
            console.print(
                f"[dim]Found {escape(candidate.name)} locally; "
                f"run /model {escape(candidate.name)} to switch.[/dim]"
            )


def _handle_speed(session: ChatSession, args: str, *, toggle_when_empty: bool) -> None:
    """Handle /speed and /stats commands."""
    stripped = args.strip().lower()
    if stripped in ("on", "true", "1"):
        session.show_speed = True
        console.print("[green]Speed display enabled[/green]")
        return
    if stripped in ("off", "false", "0"):
        session.show_speed = False
        console.print("[green]Speed display disabled[/green]")
        return
    if stripped:
        console.print("[red]Usage: /speed [on|off][/red]")
        return

    if toggle_when_empty:
        session.show_speed = not session.show_speed
        state = "enabled" if session.show_speed else "disabled"
        console.print(f"[green]Speed display {state}[/green]")

    if session.last_stats is None:
        console.print("[dim]No generation stats recorded yet[/dim]")
        return

    last = session.last_stats
    avg_tps = (
        session.total_completion_tokens / session.total_gen_time_s
        if session.total_gen_time_s > 0
        else 0.0
    )
    prompt_tokens = last.get("prompt_tokens")
    prompt_label = f"{prompt_tokens} prompt tok | " if prompt_tokens else ""
    console.print(Panel(
        f"[cyan]Last Turn:[/cyan] {prompt_label}{last['completion_tokens']} tokens in "
        f"{last['total_time_s']:.2f}s "
        f"(TTFT {last['ttft_s']:.2f}s | {last['tokens_per_sec']:.1f} tok/s)\n"
        f"[cyan]Session:[/cyan] {session.total_turns} turns, "
        f"{session.total_completion_tokens} tokens ({avg_tps:.1f} avg tok/s)",
        title="Speed Stats",
        border_style="blue",
    ))


def _launch_tui(
    *,
    ctx: Optional[typer.Context],
    model: Optional[str],
    model_dir: Optional[Path],
    workspace: Optional[Path],
    ctx_size: int,
    threads: int,
    kv_type: str,
    auto_approve: bool,
    show_thinking: bool,
) -> None:
    """Launch the full-screen OpenCode-style offline coding agent TUI."""
    from .tui import ClichatTUI

    resolved, config, flash_attn_override = _resolve_cli_settings(
        ctx,
        raw_values={
            "model": model,
            "ctx_size": ctx_size,
            "ctx_policy": "compact",
            "threads": threads,
            "threads_batch": 0,
            "batch_size": 512,
            "ubatch_size": 512,
            "kv_type": kv_type,
            "mlock": False,
            "flash_attn": False,
            "numa": "disabled",
            "preset": None,
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 40,
            "min_p": 0.05,
            "repeat_penalty": 1.1,
            "max_tokens": None,
            "seed": -1,
            "system": None,
            "char": None,
            "chat_format": None,
            "show_speed": True,
            "markdown": True,
        },
        diag=console,
    )
    effective_dir = _resolve_model_dir(model_dir, ctx, config)
    manager = get_model_manager(effective_dir)
    ws_root = (workspace or Path.cwd()).expanduser().resolve()

    initial_path: Optional[Path] = None
    model_selector = model if model is not None else resolved.get("model")
    if model_selector is not None:
        try:
            initial_path = manager.resolve_model(str(model_selector))
        except (ValueError, FileNotFoundError) as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            raise typer.Exit(1)

    def _session_factory(target_path: Path) -> ChatSession:
        return _build_session_from_settings(
            model_path=target_path,
            settings=resolved,
            char_prompt=None,
            flash_attn_override=flash_attn_override,
            diag=err_console,
        )

    tui_app = ClichatTUI(
        manager=manager,
        workspace_root=ws_root,
        session_factory=_session_factory,
        initial_model=initial_path,
        auto_approve=auto_approve,
        show_thinking=show_thinking,
    )
    tui_app.run()


@app.command("tui")
def tui_command(
    ctx: typer.Context,
    model: Optional[str] = typer.Argument(None, help="Model filename, path, or number from list"),
    model_dir: Optional[Path] = typer.Option(
        None, "--model-dir", envvar="CLICHAT_MODEL_DIR", help="Directory containing GGUF models"
    ),
    workspace: Optional[Path] = typer.Option(
        None, "--workspace", "-w", help="Workspace directory for coding-agent tools (default: cwd)"
    ),
    ctx_size: int = typer.Option(4096, "--ctx", "-c", help="Context window size"),
    threads: int = typer.Option(0, "--threads", "-t", help="CPU threads (0 = auto)"),
    kv_type: str = typer.Option("f16", "--kv-type", help="KV cache type (f16, q8_0, q4_0)"),
    auto_approve: bool = typer.Option(
        False, "--auto-approve", help="Auto-accept local tool calls without prompting"
    ),
    show_thinking: bool = typer.Option(
        True, "--think/--no-think", help="Show collapsible model thinking blocks"
    ),
) -> None:
    """Launch the full-screen OpenCode-style offline coding agent TUI."""
    _launch_tui(
        ctx=ctx,
        model=model,
        model_dir=model_dir,
        workspace=workspace,
        ctx_size=ctx_size,
        threads=threads,
        kv_type=kv_type,
        auto_approve=auto_approve,
        show_thinking=show_thinking,
    )


@app.command("code")
def code_command(
    ctx: typer.Context,
    model: Optional[str] = typer.Argument(None, help="Model filename, path, or number from list"),
    model_dir: Optional[Path] = typer.Option(
        None, "--model-dir", envvar="CLICHAT_MODEL_DIR", help="Directory containing GGUF models"
    ),
    workspace: Optional[Path] = typer.Option(
        None, "--workspace", "-w", help="Workspace directory for coding-agent tools (default: cwd)"
    ),
    ctx_size: int = typer.Option(4096, "--ctx", "-c", help="Context window size"),
    threads: int = typer.Option(0, "--threads", "-t", help="CPU threads (0 = auto)"),
    kv_type: str = typer.Option("f16", "--kv-type", help="KV cache type (f16, q8_0, q4_0)"),
    auto_approve: bool = typer.Option(
        False, "--auto-approve", help="Auto-accept local tool calls without prompting"
    ),
    show_thinking: bool = typer.Option(
        True, "--think/--no-think", help="Show collapsible model thinking blocks"
    ),
) -> None:
    """Alias for `clichat tui`."""
    _launch_tui(
        ctx=ctx,
        model=model,
        model_dir=model_dir,
        workspace=workspace,
        ctx_size=ctx_size,
        threads=threads,
        kv_type=kv_type,
        auto_approve=auto_approve,
        show_thinking=show_thinking,
    )


def main() -> None:
    """Entry point for console script."""
    app()


if __name__ == "__main__":
    main()
