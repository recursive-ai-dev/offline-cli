"""Terminal UX utilities: Markdown live streaming, readline completion, and multi-line input."""

import contextlib
import sys
from pathlib import Path
from typing import Callable, Iterable, List, Optional

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.prompt import Prompt

from . import runtime_settings as _runtime_settings
from .models import ModelManager
from .prompts import list_prompt_profiles, profile_display_name
from .runtime_settings import CTX_POLICIES

SLASH_COMMANDS: List[str] = [
    "/help",
    "/h",
    "/exit",
    "/quit",
    "/q",
    "/multiline",
    "/ml",
    "/history",
    "/hist",
    "/edit",
    "/undo",
    "/back",
    "/regen",
    "/retry",
    "/clear",
    "/compact",
    "/fork",
    "/branches",
    "/branch-rename",
    "/branch-delete",
    "/switch",
    "/tag",
    "/pin",
    "/attach",
    "/index",
    "/rag",
    "/tools",
    "/prompts",
    "/system",
    "/sys",
    "/char",
    "/charfile",
    "/cf",
    "/model",
    "/m",
    "/info",
    "/context",
    "/ctx",
    "/ctx-policy",
    "/tokens",
    "/usage",
    "/params",
    "/set",
    "/preset",
    "/markdown",
    "/md",
    "/speed",
    "/stats",
    "/save",
    "/load",
    "/recover",
]

SET_PARAM_KEYS: List[str] = [
    "temp",
    "top_p",
    "top_k",
    "min_p",
    "rp",
    "max_tokens",
    "seed",
    "threads",
    "threads_batch",
    "batch_size",
    "ubatch_size",
    "chat_format",
    "kv_type",
    "mlock",
    "numa",
    "ctx_policy",
    "ctx_warn_pct",
    "markdown",
    "speed",
]

COMMON_CHAT_FORMATS: List[str] = [
    "auto",
    "chatml",
    "llama-2",
    "llama-3",
    "mistral-instruct",
    "gemma",
    "zephyr",
    "alpaca",
    "vicuna",
]

IMAGE_SLASH_COMMANDS: List[str] = [
    "/help",
    "/h",
    "/exit",
    "/quit",
    "/q",
    "/neg",
    "/negative",
    "/size",
    "/steps",
    "/cfg",
    "/sampler",
    "/scheduler",
    "/seed",
    "/output",
    "/out",
    "/params",
    "/set",
    "/info",
    "/history",
    "/hist",
    "/regen",
    "/retry",
    "/model",
    "/m",
]

IMAGE_SET_PARAM_KEYS: List[str] = [
    "width",
    "height",
    "steps",
    "cfg",
    "guidance",
    "sampler",
    "scheduler",
    "seed",
    "threads",
    "strength",
    "clip_skip",
    "batch_count",
    "vae_tiling",
    "negative",
]


def _complete_filesystem_paths(prefix: str) -> List[str]:
    """Return filesystem completion candidates for a path prefix."""
    raw = prefix or ""
    expand_tilde = raw.startswith("~")
    if expand_tilde:
        expanded = Path(raw).expanduser()
    else:
        expanded = Path(raw) if raw else Path(".")

    if raw.endswith(("/", "\\")):
        search_dir = expanded
        name_prefix = ""
        display_dir = raw
    elif raw:
        search_dir = expanded.parent if str(expanded.parent) else Path(".")
        name_prefix = expanded.name
        slash_idx = max(raw.rfind("/"), raw.rfind("\\"))
        display_dir = raw[: slash_idx + 1] if slash_idx >= 0 else ""
    else:
        search_dir = Path(".")
        name_prefix = ""
        display_dir = ""

    if not search_dir.is_dir():
        return []

    matches: List[str] = []
    try:
        entries = sorted(search_dir.iterdir(), key=lambda p: p.name.lower())
    except OSError:
        return []

    for entry in entries:
        if not entry.name.startswith(name_prefix):
            continue
        candidate = f"{display_dir}{entry.name}"
        if entry.is_dir():
            candidate += "/"
        matches.append(candidate)
    return matches


def complete_candidates(
    line_buffer: str,
    text: str,
    *,
    model_dir: Optional[Path] = None,
    session_dir: Optional[Path] = None,
    presets: Optional[Iterable[str]] = None,
    branches: Optional[Iterable[str]] = None,
    prompt_dir: Optional[Path] = None,
    image_mode: bool = False,
) -> List[str]:
    """Compute context-aware completion candidates for the interactive chat prompt."""
    # NOTE: no image_gen import here — plain-chat Tab completion must never
    # pull in the native stable-diffusion/llama libraries (the REPL is the
    # documented fallback when those cannot load). The image import happens
    # inside the image_mode branch below, only when actually needed.
    stripped_left = line_buffer.lstrip()
    if not stripped_left.startswith("/"):
        if not image_mode and text.startswith("@") and len(text) >= 1:
            return [f"@{p}" for p in _complete_filesystem_paths(text[1:])]
        return []

    ends_with_space = line_buffer.endswith((" ", "\t"))
    tokens = stripped_left.split()

    active_commands = IMAGE_SLASH_COMMANDS if image_mode else SLASH_COMMANDS
    # Completing the slash command itself (e.g., "/mo" or "/")
    if len(tokens) == 0 or (len(tokens) == 1 and not ends_with_space):
        return [cmd for cmd in active_commands if cmd.startswith(text)]

    cmd = tokens[0].lower()
    arg_index = len(tokens) if ends_with_space else len(tokens) - 1

    if image_mode:
        from .image_gen import IMAGE_SAMPLERS, IMAGE_SCHEDULERS

        if cmd == "/set":
            if arg_index == 1:
                return [k for k in IMAGE_SET_PARAM_KEYS if k.startswith(text)]
            if arg_index == 2 and len(tokens) >= 2:
                subkey = tokens[1].lower().replace("-", "_")
                if subkey == "sampler":
                    return [s for s in IMAGE_SAMPLERS if s.startswith(text.lower())]
                if subkey == "scheduler":
                    return [s for s in IMAGE_SCHEDULERS if s.startswith(text.lower())]
                if subkey == "vae_tiling":
                    return [v for v in ("on", "off") if v.startswith(text.lower())]
            return []
        if cmd == "/sampler" and arg_index == 1:
            return [s for s in IMAGE_SAMPLERS if s.startswith(text.lower())]
        if cmd == "/scheduler" and arg_index == 1:
            return [s for s in IMAGE_SCHEDULERS if s.startswith(text.lower())]
        if cmd == "/size" and arg_index == 1:
            return [s for s in ("512x512", "768x512", "512x768", "768x768", "1024x1024") if s.startswith(text)]
        if cmd in ("/neg", "/negative") and arg_index == 1:
            return [w for w in ("clear",) if w.startswith(text.lower())]
        if cmd in ("/output", "/out"):
            return _complete_filesystem_paths(text)

    if cmd == "/set":
        if arg_index == 1:
            return [k for k in SET_PARAM_KEYS if k.startswith(text)]
        if arg_index == 2 and len(tokens) >= 2:
            subkey = tokens[1].lower().replace("-", "_")
            if subkey in ("chat_format", "format"):
                return [fmt for fmt in COMMON_CHAT_FORMATS if fmt.startswith(text)]
            if subkey == "kv_type":
                # Static names only: KV_TYPES lazily imports llama.cpp enums.
                return [
                    k
                    for k in ("f16", "q8_0", "q4_0")
                    if k in _runtime_settings._KV_TYPE_NAMES and k.startswith(text.lower())
                ]
            if subkey == "ctx_policy":
                return [p for p in CTX_POLICIES if p.startswith(text.lower())]
            if subkey == "numa":
                # Static names only: NUMA_MODES lazily imports llama.cpp.
                return [
                    n
                    for n in _runtime_settings._NUMA_MODE_NAMES
                    if n.startswith(text.lower())
                ]
            if subkey in ("markdown", "md", "speed", "mlock"):
                return [v for v in ("on", "off") if v.startswith(text.lower())]
        return []

    if cmd in ("/ctx-policy",) and arg_index == 1:
        return [p for p in CTX_POLICIES if p.startswith(text.lower())]

    if cmd in ("/markdown", "/md", "/speed", "/tools") and arg_index == 1:
        return [v for v in ("on", "off") if v.startswith(text)]

    if cmd == "/rag" and arg_index == 1:
        from .rag import list_indexes

        idx_names = [item["name"] for item in list_indexes()]
        candidates = ["on", "off", *idx_names]
        return [c for c in candidates if c.lower().startswith(text.lower())]

    if cmd == "/index" and arg_index == 1:
        sub = [w for w in ("list", "rm") if w.startswith(text.lower())]
        return [*sub, *_complete_filesystem_paths(text)]

    if cmd == "/preset" and arg_index == 1:
        preset_names = sorted({str(p) for p in (presets or ())})
        return [p for p in preset_names if p.startswith(text.lower())]

    if cmd in ("/model", "/m", "/info") and arg_index == 1:
        if any(marker in text for marker in ("/", "\\", "~")):
            return _complete_filesystem_paths(text)
        candidates: List[str] = []
        low = text.lower()
        if cmd == "/info" and "template".startswith(low):
            candidates.append("template")
        if model_dir is not None:
            manager = ModelManager(model_dir)
            names = [manager.display_name(p) for p in manager.list_models()]
            candidates.extend(
                n
                for n in names
                if n.lower().startswith(low) or Path(n).name.lower().startswith(low)
            )
        return candidates

    if cmd in ("/load", "/save") and arg_index == 1:
        if any(marker in text for marker in ("/", "\\", "~")):
            return _complete_filesystem_paths(text)
        if session_dir is not None and session_dir.exists():
            stems = sorted(
                p.stem for p in session_dir.glob("*.json") if not p.name.startswith(".")
            )
            return [s for s in stems if s.startswith(text)]
        return []

    if cmd in ("/charfile", "/cf", "/attach"):
        if cmd == "/attach" and arg_index == 1 and "clear".startswith(text.lower()):
            return ["clear", *_complete_filesystem_paths(text)]
        return _complete_filesystem_paths(text)

    if cmd in ("/switch", "/branch-rename", "/rename-branch", "/branch-delete", "/delete-branch") and arg_index == 1:
        branch_names = list(branches or ())
        return [b for b in branch_names if b.startswith(text)]

    if cmd == "/recover" and arg_index == 1:
        return [w for w in ("discard",) if w.startswith(text.lower())]

    if cmd == "/tag" and arg_index == 1:
        return [w for w in ("clear", "rm") if w.startswith(text.lower())]

    if cmd in ("/system", "/sys", "/char") and arg_index == 1:
        if text.startswith("@"):
            needle = text[1:].lower()
            profiles = [profile_display_name(p, prompt_dir) for p in list_prompt_profiles(prompt_dir)]
            return [f"@{name}" for name in profiles if name.lower().startswith(needle)]
        return [w for w in ("clear",) if w.startswith(text.lower())]

    return []


class ReadlineSession:
    """Manage readline prompt history, tab completion, bracketed paste, and keybindings."""

    def __init__(
        self,
        *,
        history_file: Optional[Path],
        model_dir_getter: Callable[[], Optional[Path]],
        session_dir_getter: Callable[[], Optional[Path]],
        presets_getter: Callable[[], Iterable[str]],
        branches_getter: Optional[Callable[[], Iterable[str]]] = None,
        prompt_dir_getter: Optional[Callable[[], Optional[Path]]] = None,
        image_mode_getter: Optional[Callable[[], bool]] = None,
    ) -> None:
        self.history_file = history_file
        self._model_dir_getter = model_dir_getter
        self._session_dir_getter = session_dir_getter
        self._presets_getter = presets_getter
        self._branches_getter = branches_getter or (lambda: ())
        self._prompt_dir_getter = prompt_dir_getter or (lambda: None)
        self._image_mode_getter = image_mode_getter or (lambda: False)
        self._readline: object = None
        self._old_completer: object = None
        self._old_delims: Optional[str] = None
        self._matches: List[str] = []

    def __enter__(self) -> "ReadlineSession":
        try:
            import readline
        except ImportError:
            return self

        self._readline = readline
        if self.history_file is not None:
            try:
                self.history_file.parent.mkdir(parents=True, exist_ok=True)
                if self.history_file.exists():
                    readline.read_history_file(self.history_file)
                readline.set_history_length(500)
            except OSError:
                self.history_file = None

        self._old_completer = readline.get_completer()
        self._old_delims = readline.get_completer_delims()
        readline.set_completer_delims(" \t\n")

        def _completer(text: str, state: int) -> Optional[str]:
            if state == 0:
                line_buf = readline.get_line_buffer()
                self._matches = complete_candidates(
                    line_buf,
                    text,
                    model_dir=self._model_dir_getter(),
                    session_dir=self._session_dir_getter(),
                    presets=self._presets_getter(),
                    branches=self._branches_getter(),
                    prompt_dir=self._prompt_dir_getter(),
                    image_mode=self._image_mode_getter(),
                )
            if state < len(self._matches):
                return self._matches[state]
            return None

        readline.set_completer(_completer)
        doc = getattr(readline, "__doc__", "") or ""
        if "libedit" in doc.lower():
            readline.parse_and_bind("bind ^I rl_complete")
        else:
            readline.parse_and_bind("tab: complete")
            # Enable bracketed paste and Alt+Enter newline insertion in the main prompt.
            readline.parse_and_bind("set enable-bracketed-paste on")
            readline.parse_and_bind(r'"\e\C-m": "\C-v\C-j"')
            readline.parse_and_bind(r'"\e\C-j": "\C-v\C-j"')

        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if self._readline is None:
            return
        readline = self._readline
        try:
            readline.set_completer(self._old_completer)  # type: ignore[attr-defined]
            if self._old_delims is not None:
                readline.set_completer_delims(self._old_delims)  # type: ignore[attr-defined]
        except Exception:
            pass
        if self.history_file is not None:
            try:
                readline.write_history_file(self.history_file)  # type: ignore[attr-defined]
            except OSError:
                pass


def _has_unclosed_code_fence(text: str) -> bool:
    """Return True if text has an odd number of markdown triple-backtick fences."""
    fence_count = 0
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            fence_count += 1
    return (fence_count % 2) == 1


def _has_trailing_continuation(line: str) -> bool:
    """Return True if line ends with an unescaped trailing backslash."""
    stripped = line.rstrip("\r\n")
    if not stripped.endswith("\\"):
        return False
    # Count consecutive trailing backslashes; odd count means continuation.
    slash_count = len(stripped) - len(stripped.rstrip("\\"))
    return (slash_count % 2) == 1


def read_chat_input(console: Console, *, prompt_label: str = "You") -> str:
    """
    Read chat input from the main prompt with seamless multi-line continuation.

    Supports bracketed paste and Alt+Enter (via GNU readline), plus trailing
    backslash (``\\``) continuation and unclosed ```` ``` ```` markdown fences.
    """
    first = Prompt.ask(f"\n[bold blue]{prompt_label}[/bold blue]", console=console)

    # Preserve single-shot non-interactive calls unless explicit continuation is used.
    lines: List[str] = []
    first_clean = first.rstrip("\r\n")
    continuing_backslash = _has_trailing_continuation(first_clean)
    lines.append(first_clean[:-1] if continuing_backslash else first_clean)

    while continuing_backslash or _has_unclosed_code_fence("\n".join(lines)):
        try:
            next_line = console.input("[dim]... [/dim]")
        except EOFError:
            break
        if next_line.strip().lower() == "/cancel":
            console.print("[yellow]Multi-line input cancelled[/yellow]")
            return ""
        next_clean = next_line.rstrip("\r\n")
        continuing_backslash = _has_trailing_continuation(next_clean)
        lines.append(next_clean[:-1] if continuing_backslash else next_clean)

    return "\n".join(lines)


def stream_assistant_output(
    console: Console,
    chunks: Iterable[str],
    *,
    markdown: bool = False,
) -> None:
    """Stream assistant output chunks as plain text or live Rich Markdown."""
    if not markdown:
        for chunk in chunks:
            console.print(chunk, end="", markup=False, highlight=False)
        console.print()
        return

    accumulated = ""
    live: Optional[Live] = None
    auto_refresh = bool(console.is_terminal and sys.stdout.isatty())
    with contextlib.ExitStack() as stack:
        try:
            for chunk in chunks:
                accumulated += chunk
                if live is None:
                    live = stack.enter_context(
                        Live(
                            Markdown(accumulated),
                            console=console,
                            auto_refresh=auto_refresh,
                            refresh_per_second=12,
                            vertical_overflow="visible",
                        )
                    )
                else:
                    live.update(Markdown(accumulated), refresh=False)
        finally:
            if live is not None:
                live.update(Markdown(accumulated), refresh=True)
