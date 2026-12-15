"""Shared CLI helpers: config resolution, model discovery, session builders.

Re-exported by :mod:`clichat.main` for backward compatibility.  Anything that
tests may reassign on ``clichat.main`` (``console``, ``MODEL_DIR``, ``Prompt``,
``Confirm``, ``_load_user_config_or_exit``, ...) is looked up on that module
at *call time* via ``_cli``, never captured at import time.

Heavy native-backed classes (``ChatSession``, ``ImageSession``,
``LlamaGrammar``) are imported locally inside the functions that need them so
importing this module stays cheap enough for ``--help``/``list`` fast paths.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import typer
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
)

from ._llama_compat import grammar_from_json_schema, grammar_from_string
from .agent_tools import set_run_command_allowlist
from .config import load_config, resolve_runtime_settings
from .info import format_bytes, format_params, probe_gguf_kind

if TYPE_CHECKING:
    from llama_cpp import LlamaGrammar

    from .chat import ChatSession
    from .image_gen import ImageSession
from .models import ModelManager
from .prompts import (
    MAX_ATTACHMENT_BYTES,
    get_prompt_dir,
    list_prompt_profiles,
    parse_prompt_card,
    profile_display_name,
    read_bounded_text_file,
    resolve_prompt_profile,
)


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
    # Apply run_command allowlist from config (if set)
    allowlist = config.get("defaults", {}).get("run_command_allowlist")
    if allowlist:
        set_run_command_allowlist(allowlist)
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
    _cli.console.print(Panel.fit(f"[bold]{escape(title)}[/bold]", border_style="blue"))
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
        _cli.console.print(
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
    diag = diag_console or _cli.console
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
            choice = _cli.Prompt.ask(
                "Enter number",
                choices=[str(i) for i in range(1, len(models) + 1)],
                console=_cli.console,
            )
        except (KeyboardInterrupt, EOFError):
            _cli.console.print("\n[yellow]Cancelled[/yellow]")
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


_CLI_PARAM_NAMES = {
    "temperature": "temp",
    "show_speed": "speed",
    "rag_index": "index",
    "rag_embed_model": "embed_model",
}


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
        _cli.console.print(Panel("\n".join(lines), title="GGUF Image Model Info", border_style="magenta"))
        if show_template:
            _cli.console.print("[dim]Image generation models do not use a chat template.[/dim]")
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
        _cli.console.print(Panel("\n".join(lines), title="GGUF Audio Model Info", border_style="yellow"))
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
        (
            f"[cyan]Chat Template:[/cyan] {escape(tpl_status)} "
            f"(format: {escape(info.get('chat_format') or 'auto')})"
        ),
        f"[cyan]Weights Size:[/cyan] {format_bytes(info.get('model_size_bytes'))}",
        f"[cyan]Est. KV Cache (ctx={info['target_ctx']}, {info['kv_type']}):[/cyan] {kv_est}",
        f"[cyan]Est. Compute + Logits (flash_attn={fa_label}):[/cyan] {overhead_est}",
        f"[cyan]Est. Total CPU RAM:[/cyan] {total_est}",
    ]
    if info.get("sliding_window"):
        lines.insert(7, f"[cyan]Sliding Window:[/cyan] {info['sliding_window']}")

    _cli.console.print(Panel("\n".join(lines), title="GGUF Model Info", border_style="blue"))

    if show_template:
        tpl = info.get("chat_template")
        if tpl:
            _cli.console.print(Panel(escape(tpl), title="Embedded Chat Template", border_style="dim"))
        else:
            _cli.console.print("[yellow]No embedded tokenizer.chat_template found[/yellow]")


def _build_session_from_settings(
    *,
    model_path: Path,
    settings: Dict[str, Any],
    char_prompt: Optional[str],
    flash_attn_override: Optional[bool],
    diag: Console,
) -> ChatSession:
    """Construct a ChatSession from resolved settings with consistent error reporting."""
    from .chat import ChatSession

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
    from .image_gen import ImageSession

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


def _dup_fd_console(diag: Console):
    """Return a Console writing to a dup'ed copy of ``diag``'s real fd.

    stable-diffusion.cpp's ``generate_image`` wraps the native call in
    ``suppress_stdout_stderr`` (sd ``verbose=False``), which dup2()s
    /dev/null over fds 1/2 *and* replaces ``sys.stdout``/``sys.stderr``
    for the whole generation. Rich's ``Console(stderr=True)`` resolves
    ``sys.stderr`` at write time, so every progress refresh during
    generation went to /dev/null and the terminal froze on the initial
    0% frame. A dup'ed fd (e.g. fd 5 -> same tty) is unaffected by the
    dup2() over fd 2, so the progress bar stays visible. Falls back to
    ``diag`` itself when it has no real fileno (e.g. StringIO in tests).
    Returns ``(console, file_to_close_or_None)``.
    """
    try:
        real_fd = diag.file.fileno()
        if real_fd < 0:
            return diag, None
        dup_file = os.fdopen(
            os.dup(real_fd), "w", encoding=getattr(diag.file, "encoding", None) or "utf-8"
        )
    except Exception:
        return diag, None
    return (
        Console(
            file=dup_file,
            force_terminal=diag.is_terminal,
            force_interactive=diag.is_interactive,
        ),
        dup_file,
    )


class _StepProgressTracker:
    """Turn per-step backend callbacks into smooth progress + a decode phase.

    The diffusion backend fires one authoritative callback at each step
    boundary (step 0 immediately, then 1..N as each sampling step
    completes) and then does VAE decoding inside the same native call
    with no further callbacks. Between callbacks a step can take tens
    of seconds on CPU, so ``snapshot()`` interpolates fractionally
    within the current step using an EMA of observed step durations
    (capped below the next integer, snapping to the authoritative
    count at each callback). Total units = steps + 1, where the extra
    unit is the post-sampling decode phase, estimated at
    ``_DECODE_EST_FACTOR`` x a step (measured ~2.2-2.7x).
    """

    _DECODE_EST_FACTOR = 2.5

    def __init__(self, total_steps: int = 0) -> None:
        self._lock = threading.Lock()
        self._step = 0
        self._total = int(total_steps)
        self._last_time: Optional[float] = None
        self._step_est: Optional[float] = None

    @property
    def total_units(self) -> int:
        return self._total + 1 if self._total > 0 else 0

    def on_step(self, step: int, total_steps: int, now: Optional[float] = None) -> None:
        now = time.monotonic() if now is None else float(now)
        with self._lock:
            if total_steps > 0:
                self._total = int(total_steps)
            if self._last_time is not None and step > self._step:
                per_step = (now - self._last_time) / max(step - self._step, 1)
                if per_step > 0:
                    self._step_est = (
                        per_step
                        if self._step_est is None
                        else 0.5 * self._step_est + 0.5 * per_step
                    )
            self._step = int(step)
            self._last_time = now

    def snapshot(self, now: Optional[float] = None):
        """Return ``(completed_units, total_units, description)``."""
        now = time.monotonic() if now is None else float(now)
        with self._lock:
            step, total = self._step, self._total
            last_time, est = self._last_time, self._step_est
        if total <= 0:
            return 0.0, 0, ""
        completed = float(step)
        if step < total:
            description = f"Sampling step {step + 1}/{total}"
            if est and last_time is not None:
                completed += min(max((now - last_time) / est, 0.0), 0.99)
        else:
            description = "Decoding image…"
            if est and last_time is not None:
                decode_est = est * self._DECODE_EST_FACTOR
                completed += min(max((now - last_time) / decode_est, 0.0), 0.99)
        return completed, total + 1, description

    def finish(self):
        """All work (sampling + decode) is done: snap to 100%."""
        with self._lock:
            total = self._total
        if total <= 0:
            return 0.0, 0, "Done"
        return float(total + 1), total + 1, "Done"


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
    if diag.is_terminal and diag.is_interactive and not diag.is_dumb_terminal:
        # Use a dup'ed-fd console: the native generate call redirects
        # sys.stderr/fd 2 to /dev/null (see _dup_fd_console), which would
        # otherwise swallow every progress refresh and freeze the bar at 0%.
        progress_console, dup_file = _dup_fd_console(diag)
        tracker = _StepProgressTracker(total_steps=image_session.steps)
        stop_ticker = threading.Event()
        ticker: Optional[threading.Thread] = None
        try:
            with Progress(
                SpinnerColumn(),
                TextColumn("[cyan]{task.description}[/cyan]"),
                BarColumn(),
                TaskProgressColumn(),
                TimeElapsedColumn(),
                console=progress_console,
                transient=True,
            ) as progress:
                task_id = progress.add_task(
                    f"Generating {image_session.width}x{image_session.height}",
                    total=tracker.total_units or image_session.steps,
                )

                def _apply_snapshot() -> None:
                    completed, units, description = tracker.snapshot()
                    if units > 0:
                        progress.update(
                            task_id,
                            total=units,
                            completed=completed,
                            description=description,
                            refresh=True,
                        )

                def _tick() -> None:
                    # Interpolate within the current (tens-of-seconds) step
                    # and through the callback-free decode phase, between
                    # the backend's authoritative per-step callbacks.
                    while not stop_ticker.wait(0.25):
                        try:
                            _apply_snapshot()
                        except Exception:
                            pass

                def _on_step(step: int, total_steps: int, _elapsed: float) -> None:
                    if total_steps > 0:
                        tracker.on_step(step, total_steps)
                        _apply_snapshot()

                ticker = threading.Thread(
                    target=_tick, name="clichat-image-progress", daemon=True
                )
                ticker.start()
                try:
                    result = image_session.generate(
                        prompt,
                        init_image=init_image,
                        mask_image=mask_image,
                        control_image=control_image,
                        control_strength=control_strength,
                        output_path=output_path,
                        progress_callback=_on_step,
                    )
                finally:
                    stop_ticker.set()
                    ticker.join(timeout=2)
                completed, units, description = tracker.finish()
                if units > 0:
                    progress.update(
                        task_id, total=units, completed=completed, description=description
                    )
                return result
        finally:
            stop_ticker.set()
            if ticker is not None:
                ticker.join(timeout=2)
            if dup_file is not None:
                dup_file.close()

    diag.print(
        f"[dim]Generating {image_session.width}x{image_session.height} "
        f"({image_session.steps} steps)...[/dim]"
    )
    # Non-terminal: still report every step. Use a dup'ed-fd console for
    # the same reason as above -- diag would resolve to /dev/null during
    # the native call and swallow the per-step lines.
    plain_console, plain_dup_file = _dup_fd_console(diag)
    plain_tracker = _StepProgressTracker(total_steps=image_session.steps)

    def _on_step_plain(step: int, total_steps: int, _elapsed: float) -> None:
        plain_tracker.on_step(step, total_steps)
        if step < total_steps:
            plain_console.print(f"Sampling step {step + 1}/{total_steps}")
        else:
            plain_console.print("Decoding image…")

    try:
        return image_session.generate(
            prompt,
            init_image=init_image,
            mask_image=mask_image,
            control_image=control_image,
            control_strength=control_strength,
            output_path=output_path,
            progress_callback=_on_step_plain,
        )
    finally:
        if plain_dup_file is not None:
            plain_dup_file.close()


def _resolve_cli_settings(
    ctx: typer.Context,
    *,
    raw_values: Dict[str, Any],
    diag: Console,
) -> tuple[Dict[str, Any], Dict[str, Any], Optional[bool]]:
    """Load config.toml and merge presets and explicit CLI overrides."""
    config = _cli._load_user_config_or_exit(diag)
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


def _stdin_has_real_fd() -> bool:
    """Return True if sys.stdin is backed by a real OS file descriptor (pipe/file/tty)."""
    try:
        sys.stdin.fileno()
        return True
    except Exception:
        return False


def _validate_tools_root(root: Any, diag: Console) -> Path:
    """Resolve a tools workspace and fail fast unless it is a directory.

    Called *before* the (expensive) model load so a bad --tools-root is a
    clean CLI error instead of every tool call failing after load.
    """
    resolved = Path(root).expanduser().resolve()
    if not resolved.is_dir():
        diag.print(f"[red]Tools workspace is not a directory:[/red] {escape(str(resolved))}")
        raise typer.Exit(1)
    return resolved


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
            return _cli.Confirm.ask(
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
        try:
            content = read_bounded_text_file(expanded, label=str(file_path))
        except FileNotFoundError:
            diag.print(f"[red]Context file not found:[/red] {escape(str(expanded))}")
            raise typer.Exit(1)
        except Exception as e:
            diag.print(f"[red]Failed to read {escape(str(expanded))}:[/red] {escape(str(e))}")
            raise typer.Exit(1)
        sections.append(f"[File: {file_path}]\n{content}")

    stdin_text = ""
    if allow_stdin and not sys.stdin.isatty():
        # Bounded read: a piped binary/huge stream must not consume
        # unbounded memory or die with an uncaught decode traceback
        # before the model even loads. Same 4 MiB cap as --file context.
        limit_mib = max(1, MAX_ATTACHMENT_BYTES // (1024 * 1024))
        try:
            buffer = getattr(sys.stdin, "buffer", None)
            if buffer is not None:
                raw = buffer.read(MAX_ATTACHMENT_BYTES + 1)
                if len(raw) > MAX_ATTACHMENT_BYTES:
                    diag.print(
                        f"[red]Piped stdin exceeds the {limit_mib} MiB input "
                        f"limit; pipe a smaller excerpt or attach files with --file[/red]"
                    )
                    raise typer.Exit(1)
                try:
                    stdin_text = raw.decode("utf-8")
                except UnicodeDecodeError:
                    diag.print("[red]Piped stdin is not valid UTF-8 text[/red]")
                    raise typer.Exit(1) from None
            else:
                stdin_text = sys.stdin.read(MAX_ATTACHMENT_BYTES + 1)
                if len(stdin_text) > MAX_ATTACHMENT_BYTES:
                    diag.print(
                        f"[red]Piped stdin exceeds the {limit_mib} MiB input "
                        f"limit; pipe a smaller excerpt or attach files with --file[/red]"
                    )
                    raise typer.Exit(1)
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
            from llama_cpp import LlamaGrammar

            grammar_text = read_bounded_text_file(expanded, label=str(grammar_path))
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
            from llama_cpp import LlamaGrammar

            schema_text = read_bounded_text_file(expanded, label=str(json_schema_path))
            return None, grammar_from_json_schema(LlamaGrammar, schema_text)
        except Exception as e:
            diag.print(f"[red]Invalid JSON schema:[/red] {escape(str(e))}")
            raise typer.Exit(1)

    return None, None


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
            _cli.console.print(Panel(
                escape(current_value),
                title=label,
                border_style="blue",
            ))
        else:
            _cli.console.print(
                f"[yellow]No {label.lower()} set.[/yellow]\n"
                f"[dim]Usage: /{cmd_name} <prompt> | /{cmd_name} clear[/dim]"
            )
        return

    sentence_label = f"{label[0].upper()}{label[1:].lower()}"
    if stripped.lower() in ("clear", "off", "reset", "none"):
        setter(None)
        _cli.console.print(f"[green]{sentence_label} cleared[/green]")
        return

    setter(stripped)
    _cli.console.print(f"[green]{sentence_label} set:[/green] {escape(stripped)}")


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
        _cli.console.print(f"[green]Loaded system profile from {escape(source_label)}[/green]")
    else:
        char_val = card.get("char_prompt") or card.get("content") or card.get("system_prompt")
        session.set_char_prompt(char_val)
        if card.get("system_prompt"):
            session.set_system_prompt(card["system_prompt"])
        char_len = len(char_val or "")
        _cli.console.print(
            f"[green]Loaded character prompt from {escape(source_label)} "
            f"({char_len} chars)[/green]"
        )

    sampling = card.get("sampling") or {}
    if sampling:
        session.apply_preset(sampling)
        summary = ", ".join(f"{k}={v}" for k, v in sorted(sampling.items()))
        _cli.console.print(f"[dim]Applied card sampling: {escape(summary)}[/dim]")

    if card.get("greeting"):
        _cli.console.print(Panel(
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
            _cli.console.print(f"[red]Failed to load profile:[/red] {escape(str(e))}")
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
            _cli.console.print(f"[red]Failed to load profile:[/red] {escape(str(e))}")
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
        _cli.console.print("[red]Usage: /charfile <path>[/red]")
        return

    file_path = Path(raw_path).expanduser()
    try:
        card = parse_prompt_card(file_path)
    except ValueError as e:
        if "empty" in str(e).lower():
            _cli.console.print("[yellow]File is empty; character prompt unchanged[/yellow]")
        else:
            _cli.console.print(f"[red]{escape(str(e))}[/red]")
        return
    except Exception as e:
        _cli.console.print(f"[red]{escape(str(e))}[/red]")
        return

    _apply_prompt_card(session, card, primary="char", source_label=file_path.name)


def _handle_prompts() -> None:
    """List named prompt/character profiles from ~/.local/share/clichat/prompts."""
    prompt_dir = get_prompt_dir()
    profiles = list_prompt_profiles(prompt_dir)
    if not profiles:
        _cli.console.print(
            f"[yellow]No prompt profiles found in {escape(str(prompt_dir))}[/yellow]\n"
            "[dim]Add .md, .txt, .yaml, or .json cards there and use /system @name or /char @name.[/dim]"
        )
        return

    lines = []
    for p in profiles:
        rel_name = profile_display_name(p, prompt_dir)
        lines.append(f"  [cyan]@{escape(rel_name)}[/cyan] [dim]({escape(p.name)})[/dim]")
    _cli.console.print(Panel("\n".join(lines), title="Prompt Profiles", border_style="blue"))


# Lazy proxy for clichat.main: attribute lookups happen at call time and
# never trigger loading main at import time (avoids circular imports when
# this module is imported directly; see _main_proxy.py).
from ._main_proxy import main_proxy as _cli  # noqa: E402
