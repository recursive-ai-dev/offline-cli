"""Main CLI entry point for clichat."""

import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

if TYPE_CHECKING:
    from .chat import ChatSession
    from .image_gen import ImageSession

import typer
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.prompt import Confirm as Confirm
from rich.prompt import Prompt as Prompt
from rich.table import Table

from . import __version__
from ._atomic import atomic_write_text
from ._paths import default_model_dir as _default_model_dir
from ._paths import session_dir as _default_session_dir
from .cli_helpers import (
    _assemble_ask_prompt,
    _build_image_session_from_settings,
    _build_session_from_settings,
    _generate_image_with_feedback,
    _is_cli_explicit,
    _is_runnable_image_model,
    _is_text_llm_model,
    _load_user_config_or_exit,
    _make_tool_approval_fn,
    _make_tool_result_printer,
    _parse_int_csv,
    _render_model_info_panel,
    _render_model_list,
    _resolve_ask_constraints,
    _resolve_cli_settings,
    _resolve_initial_prompts,
    _resolve_model_dir,
    _select_initial_model,
    _stdin_has_real_fd,
    _validate_tools_root,
)
from .doctor import verify_offline
from .cli_slash_chat import _dispatch_user_input as _dispatch_user_input
from .cli_slash_chat import _handle_attach as _handle_attach
from .cli_slash_chat import _handle_command as _handle_command
from .cli_slash_chat import _handle_compact as _handle_compact
from .cli_slash_chat import _handle_context as _handle_context
from .cli_slash_chat import _handle_ctx_policy as _handle_ctx_policy
from .cli_slash_chat import _handle_index as _handle_index
from .cli_slash_chat import _handle_info as _handle_info
from .cli_slash_chat import _handle_markdown as _handle_markdown
from .cli_slash_chat import _handle_model as _handle_model
from .cli_slash_chat import _handle_multiline as _handle_multiline
from .cli_slash_chat import _handle_preset as _handle_preset
from .cli_slash_chat import _handle_rag as _handle_rag
from .cli_slash_chat import _handle_set as _handle_set
from .cli_slash_chat import _handle_speed as _handle_speed
from .cli_slash_chat import _handle_tools as _handle_tools
from .cli_slash_chat import _parse_bool_toggle as _parse_bool_toggle
from .cli_slash_chat import _parse_context_size as _parse_context_size
from .cli_slash_chat import _print_turn_notices as _print_turn_notices
from .cli_slash_chat import _send_chat_message as _send_chat_message
from .cli_slash_chat import _show_help as _show_help
from .cli_slash_chat import _show_params as _show_params
from .cli_slash_chat import _stream_response as _stream_response
from .cli_slash_image import _dispatch_image_input as _dispatch_image_input
from .cli_slash_image import _handle_image_command as _handle_image_command
from .cli_slash_image import _handle_image_set as _handle_image_set
from .cli_slash_image import _run_image_prompt as _run_image_prompt
from .cli_slash_image import _show_image_help as _show_image_help
from .cli_slash_image import _show_image_params as _show_image_params
from .cli_slash_session import _handle_branch_delete as _handle_branch_delete
from .cli_slash_session import _handle_branch_rename as _handle_branch_rename
from .cli_slash_session import _handle_branches as _handle_branches
from .cli_slash_session import _handle_edit as _handle_edit
from .cli_slash_session import _handle_fork as _handle_fork
from .cli_slash_session import _handle_history as _handle_history
from .cli_slash_session import _handle_regen as _handle_regen
from .cli_slash_session import _handle_switch as _handle_switch
from .cli_slash_session import _handle_tag as _handle_tag
from .cli_slash_session import _handle_tokens as _handle_tokens
from .cli_slash_session import _handle_undo as _handle_undo
from .config import get_config_path, render_default_config_toml
from .models import ModelManager
from .prompts import get_prompt_dir
from .session import (
    _clear_crash_recovery_checkpoint,
    _recovery_session_path,
    _update_crash_recovery_checkpoint,
)
from .session import _list_saved_session_records as _list_saved_session_records

# Heavy/native-backed names are resolved lazily (PEP 562) so that
# ``clichat --help`` / ``--version`` / ``list`` / ``config`` never import
# llama.cpp, stable-diffusion.cpp, or Textual.  Attribute access still works
# exactly as before (and unittest ``patch("clichat.main.ChatSession")`` still
# intercepts), because the first access imports + caches the real object in
# this module's globals, where patches then shadow it.  Internal call sites
# use ``_lazy(name)`` which goes through the same module-attribute lookup.
_LAZY_MAIN_ATTRS = {
    "ChatSession": ("clichat.chat", "ChatSession"),
    "ImageSession": ("clichat.image_gen", "ImageSession"),
    "inspect_session_file": ("clichat.session_store", "inspect_session_file"),
    "format_bytes": ("clichat.info", "format_bytes"),
    "inspect_gguf": ("clichat.info", "inspect_gguf"),
    "probe_gguf_kind": ("clichat.info", "probe_gguf_kind"),
    "build_index": ("clichat.rag", "build_index"),
    "format_rag_prompt": ("clichat.rag", "format_rag_prompt"),
    "list_indexes": ("clichat.rag", "list_indexes"),
    "query_index": ("clichat.rag", "query_index"),
    "resolve_index_path": ("clichat.rag", "resolve_index_path"),
    "format_batch_records": ("clichat.bench", "format_batch_records"),
    "load_batch_dataset": ("clichat.bench", "load_batch_dataset"),
    "run_batch_evaluation": ("clichat.bench", "run_batch_evaluation"),
    "run_model_benchmark": ("clichat.bench", "run_model_benchmark"),
    "ReadlineSession": ("clichat.terminal", "ReadlineSession"),
    "read_chat_input": ("clichat.terminal", "read_chat_input"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_MAIN_ATTRS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    value = getattr(importlib.import_module(target[0]), target[1])
    globals()[name] = value
    return value


def _lazy(name: str) -> Any:
    """Resolve a lazy ``clichat.main`` attribute, honouring test patches."""
    return getattr(sys.modules[__name__], name)


app = typer.Typer(
    name="clichat",
    help="Local LLM chat & coding agent - runs GGUF models from ~/Downloads purely on CPU",
    add_completion=False,
    no_args_is_help=False,
)

console = Console()
err_console = Console(stderr=True)
MODEL_DIR = _default_model_dir()
SESSION_DIR = _default_session_dir()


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


@app.command("doctor")
def doctor_command(
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show details for passing checks"),
    run_verification: bool = typer.Option(True, "--verify-offline/--no-verify-offline", help="Run offline guarantee verification"),
) -> None:
    """Self-audit the running environment for the offline guarantee (air-gapped smoke test).
    
    Exits 0 on PASS, non-zero on FAIL. Use --no-verify-offline to skip the check.
    """
    if run_verification:
        exit_code = verify_offline(verbose=verbose)
        raise typer.Exit(exit_code)
    else:
        console.print("[yellow]Offline verification skipped (--no-verify-offline)[/yellow]")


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
        info = _lazy("inspect_gguf")(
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
        indexes = _lazy("list_indexes")()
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
            db_path = _lazy("resolve_index_path")(rm_name)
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
        res = _lazy("build_index")(directory, name=name, embed_model_path=embed_path)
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
        skipped: List[str] = []
        for p in discovered:
            if _is_text_llm_model(p):
                target_paths.append(p)
            else:
                skipped.append(p.name)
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
            kind = _lazy("probe_gguf_kind")(resolved_p).get("model_kind")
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
        rows = _lazy("run_model_benchmark")(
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
    table.add_column("Peak RSS (proc.)", justify="right")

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
                _lazy("format_bytes")(r["peak_rss_bytes"]),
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
                _lazy("format_bytes")(r["peak_rss_bytes"]),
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
        rows = _lazy("load_batch_dataset")(dataset)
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
        records = _lazy("run_batch_evaluation")(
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
        serialized = _lazy("format_batch_records")(records, fmt=out_fmt)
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
    if effective_tools:
        # Fail fast on a bad workspace before paying the model-load cost.
        effective_tools_root = _validate_tools_root(
            effective_tools_root or Path.cwd(), console
        )

    effective_dir = _resolve_model_dir(model_dir, ctx, config)
    manager = get_model_manager(effective_dir)
    if effective_index is not None:
        try:
            idx_path = _lazy("resolve_index_path")(str(effective_index))
        except ValueError as e:
            console.print(f"[red]{escape(str(e))}[/red]")
            raise typer.Exit(1)
        if not idx_path.is_file():
            console.print(f"[red]RAG index not found:[/red] {escape(str(effective_index))}")
            raise typer.Exit(1)

    embed_model_path: Optional[str] = None
    embed_explicit = _is_cli_explicit(ctx, "embed_model")
    if effective_embed_model is not None and (effective_index is not None or embed_explicit):
        # A config-only rag_embed_model must not block plain chat startup
        # when RAG is inactive; an explicit --embed-model still fails fast.
        try:
            embed_model_path = str(manager.resolve_model(str(effective_embed_model)))
        except (ValueError, FileNotFoundError) as e:
            if embed_explicit:
                console.print(f"[red]{escape(str(e))}[/red]")
                raise typer.Exit(1)
            console.print(
                f"[yellow]Configured rag_embed_model unavailable ({escape(str(e))}); "
                f"falling back to the index/active-model embedder[/yellow]"
            )

    char_prompt, _, greeting_info = _resolve_initial_prompts(
        ctx=ctx, settings=resolved, charfile=charfile, diag=console
    )
    model_selector = model if model is not None else resolved.get("model")
    model_path = _select_initial_model(manager, model_selector, interactive=True)

    initial_kind = _lazy("probe_gguf_kind")(model_path)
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

    def _enter_chat_session(target_path: Path, *, show_recovery: bool) -> "ChatSession":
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
                rec_info = _lazy("inspect_session_file")(recovery_path)
                if rec_info and rec_info.get("message_count", 0) > 0:
                    console.print(
                        f"[yellow]Crash recovery snapshot found ({rec_info['message_count']} messages, "
                        f"branch={escape(rec_info['current_branch'])}). "
                        "Run [cyan]/recover[/cyan] to restore or [cyan]/recover discard[/cyan] to remove.[/yellow]"
                    )
        return cs

    def _enter_image_session(target_path: Path) -> "ImageSession":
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

    with _lazy("ReadlineSession")(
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
                    if img_sess is None:  # invariant guard (asserts vanish under -O)
                        console.print("[red]No image session is active; exiting.[/red]")
                        break
                    try:
                        user_input = _lazy("read_chat_input")(console, prompt_label="Prompt")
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
                    if chat_sess is None:  # invariant guard (asserts vanish under -O)
                        console.print("[red]No chat session is active; exiting.[/red]")
                        break
                    try:
                        user_input = _lazy("read_chat_input")(console)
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
            idx_path = _lazy("resolve_index_path")(index)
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

    kind_info = _lazy("probe_gguf_kind")(model_path)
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
            rag_hit = _lazy("query_index")(
                index,
                rag_query_text,
                top_k=max(1, rag_top_k),
                embed_model_path=embed_model_path,
                fallback_embed_model_path=str(model_path),
            )
            rag_results = rag_hit.get("results", [])
            if rag_results:
                full_prompt = _lazy("format_rag_prompt")(full_prompt, rag_results)
                cites = ", ".join(r["citation"] for r in rag_results)
                err_console.print(
                    f"[dim]RAG ({escape(index)}, {rag_hit['mode']}): {escape(cites)}[/dim]"
                )
        except Exception as e:
            err_console.print(f"[red]RAG lookup failed:[/red] {escape(str(e))}")
            raise typer.Exit(1)

    if tools:
        # Validate before the expensive model load.
        tools_root = _validate_tools_root(tools_root or Path.cwd(), err_console)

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
                eff_root = tools_root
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
    kind_info = _lazy("probe_gguf_kind")(model_path)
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
    try:
        from .tui import ClichatTUI
    except ImportError as exc:
        # Lean core installs may omit Textual; every other command still works.
        console.print(
            f"[red]TUI unavailable ({escape(str(exc))}).[/red] "
            "Install with [cyan]pip install 'clichat[tui]'[/cyan] or use the classic REPL: [cyan]clichat chat[/cyan]"
        )
        raise typer.Exit(1) from exc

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
    cfg_defaults = config.get("defaults", {})
    if "ctx_policy" not in cfg_defaults:
        resolved["ctx_policy"] = "compact"
    if "temperature" not in cfg_defaults and not cfg_defaults.get("preset"):
        resolved["temperature"] = 0.6

    effective_dir = _resolve_model_dir(model_dir, ctx, config)
    manager = get_model_manager(effective_dir)
    ws_root = (workspace or Path.cwd()).expanduser().resolve()
    if not ws_root.exists() or not ws_root.is_dir():
        console.print(f"[red]Workspace directory not found:[/red] {escape(str(ws_root))}")
        raise typer.Exit(1)

    initial_path: Optional[Path] = None
    model_selector = model if model is not None else resolved.get("model")
    if model_selector is not None:
        try:
            cand = manager.resolve_model(str(model_selector))
        except (ValueError, FileNotFoundError) as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            raise typer.Exit(1)
        cand_kind = _lazy("probe_gguf_kind")(cand).get("model_kind")
        if cand_kind != "text":
            if model is not None:
                console.print(
                    f"[red]'{escape(cand.name)}' is a {escape(str(cand_kind))} GGUF; "
                    "TUI requires a text LLM model.[/red]"
                )
                raise typer.Exit(1)
        else:
            initial_path = cand

    def _session_factory(target_path: Path) -> "ChatSession":
        # Construct ChatSession directly (rather than _build_session_from_settings)
        # so failures on the TUI worker thread propagate their real error message
        # into the transcript instead of printing to stderr behind alt-screen or
        # turning into an empty typer.Exit(1).
        # Resolved via _lazy so patch("clichat.main.ChatSession") intercepts.
        session = _lazy("ChatSession")(
            model_path=str(target_path),
            ctx_size=resolved["ctx_size"],
            threads=resolved["threads"],
            temperature=resolved["temperature"],
            top_p=resolved["top_p"],
            top_k=resolved["top_k"],
            min_p=resolved["min_p"],
            repeat_penalty=resolved["repeat_penalty"],
            max_tokens=resolved["max_tokens"],
            seed=resolved["seed"],
            system_prompt=resolved["system"],
            char_prompt=None,
            chat_format=resolved["chat_format"],
            threads_batch=resolved["threads_batch"],
            batch_size=resolved["batch_size"],
            ubatch_size=resolved["ubatch_size"],
            mlock=resolved["mlock"],
            flash_attn=flash_attn_override,
            numa=resolved["numa"],
            kv_type=resolved["kv_type"],
            ctx_policy=resolved["ctx_policy"],
            markdown=resolved["markdown"],
        )
        session.ctx_warn_pct = int(resolved.get("ctx_warn_pct", 85))
        return session

    tui_app = ClichatTUI(
        manager=manager,
        workspace_root=ws_root,
        session_factory=_session_factory,
        initial_model=initial_path,
        auto_approve=auto_approve,
        show_thinking=show_thinking,
        tui_session_dir=SESSION_DIR.parent / "tui",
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
