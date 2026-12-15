"""OpenCode / Claude Code style full-screen offline TUI powered by Textual."""

from __future__ import annotations

import asyncio
import difflib
import hashlib
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, ClassVar, Dict, List, Optional, Tuple

from rich.markup import escape
from rich.text import Text
from textual import events, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.message import Message
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    Collapsible,
    Footer,
    Label,
    ListItem,
    ListView,
    Markdown,
    OptionList,
    ProgressBar,
    Static,
    TextArea,
)
from textual.widgets.option_list import Option

from .agent_runner import run_agent_turn
from .agent_tools import (
    FileChangeRecord,
    build_agent_system_prompt,
    get_git_branch,
    revert_last_file_change,
    tool_requires_explicit_approval,
)
from .chat import ChatSession
from .info import extract_model_info, probe_gguf_kind
from .models import ModelManager
from .prompts import inject_attachments_into_message
from .session_store import inspect_session_file

# Max streaming repaint rate for assistant turn cards (~30 Hz).
_TURN_FLUSH_INTERVAL_S = 1.0 / 30.0

# Transcript child cap. Long sessions otherwise accumulate an unbounded
# number of mounted cards; the oldest are pruned (when the user is scrolled
# to the bottom, so reading history is never disturbed mid-scroll).
_TRANSCRIPT_MAX_CHILDREN = 400

SLASH_COMMANDS: List[Tuple[str, str]] = [
    ("/help", "Show commands and keyboard shortcuts"),
    ("/model", "Switch GGUF model (or /model <name|num>)"),
    ("/auto", "Toggle auto-accept for tool calls"),
    ("/think", "Toggle visibility of model thinking blocks"),
    ("/sidebar", "Toggle right info sidebar"),
    ("/compact", "Summarize conversation to free context"),
    ("/clear", "Clear conversation history"),
    ("/undo", "Revert last agent file edit/write"),
    ("/diff", "Show files modified in this session"),
    ("/resume", "Resume an autosaved TUI session (autosaves every turn)"),
    ("/exit", "Exit clichat"),
]


def default_tui_session_dir() -> Path:
    """Directory holding per-workspace TUI autosave files."""
    env = os.environ.get("CLICHAT_TUI_SESSION_DIR", "").strip()
    if env:
        return Path(env).expanduser()
    from ._paths import tui_session_dir as _default_tui_session_dir

    return _default_tui_session_dir()


def tui_workspace_slug(workspace_root: Path) -> str:
    """Stable, collision-resistant autosave file stem for a workspace path."""
    resolved = str(workspace_root.expanduser().resolve())
    base = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(resolved).name or "workspace").strip("-")
    digest = hashlib.sha1(resolved.encode("utf-8")).hexdigest()[:8]
    return f"{base or 'workspace'}-{digest}"

# Commands that take an argument: accepting a suggestion appends a space so
# the user can type the argument straight away (e.g. "/model <name>").
SLASH_COMMANDS_WITH_ARGS = {"/model"}

# Responsive layout thresholds (in terminal cells). The guest VGA terminal
# can be much narrower than a desktop terminal, where the fixed 34-wide
# sidebar used to squeeze the transcript to a few dozen columns.
SIDEBAR_AUTO_HIDE_WIDTH = 80
NARROW_LAYOUT_WIDTH = 80


def _sidebar_width_for_screen_width(width: int) -> int:
    """Sidebar width tier for a terminal ``width`` cells wide."""
    if width < 110:
        return 24
    if width < 150:
        return 30
    return 34


def slash_suggestions(text: str) -> List[Tuple[str, str]]:
    """Return ``(command, description)`` suggestions for partial slash input.

    Only the command token itself is completed: suggestions are offered while
    the composer holds a single ``/...`` token (no whitespace, no newline),
    which is the state the user is in before they have picked a command.
    Matching is case-insensitive prefix first, then substring fallback
    (``/odel`` -> ``/model``), preserving :data:`SLASH_COMMANDS` order.
    """
    if "\n" in text or "\r" in text:
        return []
    if text != text.rstrip():
        # Trailing whitespace: the command token is complete (the user is
        # onto arguments now), even though strip() would hide that.
        return []
    stripped = text.strip()
    if not stripped.startswith("/") or stripped.startswith("//"):
        return []
    if any(ch.isspace() for ch in stripped):
        return []
    token = stripped.lower()
    prefix = [(cmd, desc) for cmd, desc in SLASH_COMMANDS if cmd.startswith(token)]
    if prefix:
        return prefix
    needle = token[1:]
    return [(cmd, desc) for cmd, desc in SLASH_COMMANDS if needle and needle in cmd[1:]]


class PromptSubmitRequested(Message):
    """Emitted when the user presses Enter in the composer."""

    def __init__(self, text: str) -> None:
        super().__init__()
        self.text = text


class PromptTextArea(TextArea):
    """Multi-line input box where Enter submits and Ctrl+J / Shift+Enter inserts a newline."""

    _HISTORY_LIMIT = 100

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.prompt_history: List[str] = []
        self.prompt_history_idx: int = -1
        # Draft typed while browsing history, restored on wrap-around.
        self._history_draft: Optional[str] = None

    def _end_location(self) -> Tuple[int, int]:
        lines = self.text.splitlines()
        if not lines:
            return (0, 0)
        return (len(lines) - 1, len(lines[-1]))

    async def _on_key(self, event: events.Key) -> None:
        # Slash-command suggestions (when visible) get first refusal of
        # Tab/Enter/Up/Down/Escape; everything else falls through to the
        # history / submit handling below.
        #
        # NOTE: the private ``_on_key`` hook is deliberate. TextArea handles
        # printable keys inside its own ``_on_key``; overriding the public
        # ``on_key`` instead would run *after* TextArea's handling (or require
        # re-implementing it), so this subclass chains onto the same private
        # hook the base class uses.
        try:
            app: Any = self.app
        except Exception:
            app = None
        handler = getattr(app, "_handle_slash_suggestion_key", None) if app is not None else None
        if callable(handler) and handler(event.key):
            event.prevent_default()
            event.stop()
            return
        if event.key in ("ctrl+j", "shift+enter", "alt+enter"):
            event.prevent_default()
            event.stop()
            self.insert("\n")
            return
        if event.key == "enter":
            event.prevent_default()
            event.stop()
            text = self.text.strip()
            if text:
                if not self.prompt_history or self.prompt_history[-1] != text:
                    self.prompt_history.append(text)
                    if len(self.prompt_history) > self._HISTORY_LIMIT:
                        del self.prompt_history[: -self._HISTORY_LIMIT]
                self.prompt_history_idx = -1
                self._history_draft = None
                self.post_message(PromptSubmitRequested(self.text))
            return
        if event.key == "up" and self.cursor_location[0] == 0 and self.prompt_history:
            event.prevent_default()
            event.stop()
            if self.prompt_history_idx == -1:
                # Entering history browse: remember the in-progress draft.
                self._history_draft = self.text
                self.prompt_history_idx = len(self.prompt_history) - 1
            elif self.prompt_history_idx > 0:
                self.prompt_history_idx -= 1
            self.load_text(self.prompt_history[self.prompt_history_idx])
            self.move_cursor(self._end_location())
            return
        if event.key == "down" and self.prompt_history_idx != -1:
            # While browsing history, Down always walks back toward the
            # present (load_text parks the cursor on row 0, so a
            # cursor-position check would swallow multi-line entries).
            event.prevent_default()
            event.stop()
            if self.prompt_history_idx < len(self.prompt_history) - 1:
                self.prompt_history_idx += 1
                self.load_text(self.prompt_history[self.prompt_history_idx])
                self.move_cursor(self._end_location())
            else:
                self.prompt_history_idx = -1
                self.load_text(self._history_draft or "")
                self._history_draft = None
                self.move_cursor(self._end_location())
            return
        await super()._on_key(event)


class SessionPickerModal(ModalScreen[Optional[Path]]):
    """Shared chrome for the model/resume list-picker modals.

    Styling uses class selectors so subclasses keep their element ids
    (handlers and tests query e.g. ``#resume-modal-list``).
    """

    DEFAULT_CSS = """
    SessionPickerModal {
        align: center middle;
        background: rgba(10, 12, 16, 0.78);
    }
    SessionPickerModal .picker-box {
        width: 78%;
        max-width: 96;
        height: auto;
        max-height: 80%;
        background: #161b22;
        border: round #3b82f6;
        padding: 1 2;
    }
    SessionPickerModal .picker-title {
        text-style: bold;
        color: #e6edf3;
        margin-bottom: 1;
    }
    SessionPickerModal .picker-list {
        height: auto;
        max-height: 20;
        background: #0d1117;
        border: solid #30363d;
        margin-bottom: 1;
    }
    SessionPickerModal .picker-hint {
        color: #8b949e;
    }
    """

    BINDINGS: ClassVar[List[Binding]] = [
        Binding("escape", "cancel", "Cancel"),
    ]

    def action_cancel(self) -> None:
        self.dismiss(None)


class ModelSelectModal(SessionPickerModal):
    """Modal picker for selecting a local GGUF model.

    ``entries`` are ``(path, display_label)`` rows prebuilt off the UI
    thread (the size stat and GGUF kind probe are disk I/O).
    """

    def __init__(self, entries: List[Tuple[Path, str]]) -> None:
        super().__init__()
        self.entries = entries

    def compose(self) -> ComposeResult:
        with Vertical(id="model-modal-box", classes="picker-box"):
            yield Label("Select Local GGUF Model", id="model-modal-title", classes="picker-title")
            items: List[ListItem] = []
            for idx, (_path, label) in enumerate(self.entries, 1):
                items.append(ListItem(Label(Text(f"{idx}. {label}"))))
            yield ListView(*items, id="model-modal-list", classes="picker-list")
            yield Label("Enter: load model   Esc: cancel", id="model-modal-hint", classes="picker-hint")

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        lv = self.query_one("#model-modal-list", ListView)
        idx = lv.index
        if idx is not None and 0 <= idx < len(self.entries):
            self.dismiss(self.entries[idx][0])

    def action_cancel(self) -> None:
        self.dismiss(None)


class ResumeSelectModal(SessionPickerModal):
    """Modal picker for autosaved TUI sessions (newest first)."""

    def __init__(
        self,
        records: List[Dict[str, Any]],
        current_path: Optional[Path] = None,
    ) -> None:
        super().__init__()
        self.records = records
        self.current_path = current_path

    def compose(self) -> ComposeResult:
        with Vertical(id="resume-modal-box", classes="picker-box"):
            yield Label("Resume Autosaved TUI Session", id="resume-modal-title", classes="picker-title")
            items: List[ListItem] = []
            for rec in self.records:
                path = rec["path"]
                active = ""
                if self.current_path is not None:
                    try:
                        active = " (this workspace)" if path.resolve() == self.current_path.resolve() else ""
                    except OSError:
                        active = ""
                ts = str(rec.get("updated_at") or "")[:16].replace("T", " ")
                meta = f"{rec.get('model_name') or 'unknown'} · {rec.get('message_count', 0)} msgs"
                if ts:
                    meta += f" · {ts}"
                label = f"{rec.get('stem', path.stem)}{active}  ({meta})\n{rec.get('preview') or ''}"
                items.append(ListItem(Label(Text(label))))
            yield ListView(*items, id="resume-modal-list", classes="picker-list")
            yield Label("Enter: resume session   Esc: cancel", id="resume-modal-hint", classes="picker-hint")

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        lv = self.query_one("#resume-modal-list", ListView)
        idx = lv.index
        if idx is not None and 0 <= idx < len(self.records):
            self.dismiss(Path(self.records[idx]["path"]))

    def action_cancel(self) -> None:
        self.dismiss(None)


class UserMessageCard(Vertical):
    """Renders a user prompt card in the transcript."""

    DEFAULT_CSS = """
    UserMessageCard {
        background: #161b22;
        border-left: thick #3b82f6;
        padding: 0 1;
        margin: 1 0 0 0;
        height: auto;
    }
    UserMessageCard .msg-role {
        color: #60a5fa;
        text-style: bold;
    }
    UserMessageCard .msg-body {
        color: #e6edf3;
    }
    """

    def __init__(self, text: str) -> None:
        super().__init__()
        self._text = text

    def compose(self) -> ComposeResult:
        yield Static("You", classes="msg-role")
        yield Static(Text(self._text), classes="msg-body")


class ToolCallCard(Collapsible):
    """Collapsible card showing a single tool invocation and its output/diff."""

    DEFAULT_CSS = """
    ToolCallCard {
        background: #0d1117;
        border: round #30363d;
        margin: 0 0 0 2;
        padding: 0 1;
        height: auto;
    }
    ToolCallCard > Contents {
        padding: 0 1;
    }
    """

    def __init__(self, summary: str, preview: str = "") -> None:
        super().__init__(title=f"● {summary}  [running]", collapsed=True)
        self._summary = summary
        self._preview = preview
        self._body_widget: Optional[Static] = None

    def compose(self) -> ComposeResult:
        initial = self._preview or "Running..."
        self._body_widget = Static(Text(initial))
        yield self._body_widget

    def set_result(self, approved: bool, output: str) -> None:
        status = "done" if approved else "denied"
        if output.startswith("Tool error:"):
            status = "error"
        self.title = f"● {self._summary}  [{status}]"
        if self._body_widget is not None:
            self._body_widget.update(Text(output[:4000]))


class AssistantTurnCard(Vertical):
    """Renders a streaming assistant turn: optional collapsible thinking + Markdown body."""

    DEFAULT_CSS = """
    AssistantTurnCard {
        padding: 0 1;
        margin: 1 0 0 0;
        border-left: thick #10b981;
        height: auto;
    }
    AssistantTurnCard .turn-header {
        color: #34d399;
        text-style: bold;
    }
    AssistantTurnCard .think-box {
        background: #0d1117;
        border: solid #30363d;
        margin: 0 0 1 0;
        height: auto;
    }
    """

    def __init__(self, model_label: str, *, show_thinking: bool = True) -> None:
        super().__init__()
        self._model_label = model_label
        self._show_thinking = show_thinking
        self._thinking_buf: List[str] = []
        self._content_buf: List[str] = []
        self._header_widget: Optional[Static] = None
        self._think_collapsible: Optional[Collapsible] = None
        self._think_text: Optional[Static] = None
        self._md_widget: Optional[Markdown] = None
        self._md_stream: Any = None
        self._t_start = time.perf_counter()

        # Serialized markdown drain loop (H2), event-driven (no idle polling).
        # Writes are coalesced and rate-limited to ~30 Hz so per-token deltas
        # do not repaint the full Markdown widget on CPU-bound rigs; the
        # closing/finalize path bypasses the limit and always flushes.
        self._pending_md_chunks: List[str] = []
        self._stream_closing = False
        self._drain_task: Optional[asyncio.Task] = None
        self._md_wake: Optional[asyncio.Event] = None
        self._last_md_write_at = 0.0
        self._last_think_write_at = 0.0

    def compose(self) -> ComposeResult:
        self._header_widget = Static(Text(f"Assistant · {self._model_label}"), classes="turn-header")
        yield self._header_widget
        self._think_text = Static(Text(""))
        self._think_collapsible = Collapsible(
            self._think_text,
            title="Thinking...",
            collapsed=True,
            classes="think-box",
        )
        self._think_collapsible.display = False
        yield self._think_collapsible
        self._md_widget = Markdown("")
        yield self._md_widget

    def _flush_thinking_text(self) -> None:
        if self._think_text is None:
            return
        full = "".join(self._thinking_buf)
        if len(full) > 6000:
            full = "...\n" + full[-6000:]
        self._think_text.update(Text(full))
        self._last_think_write_at = time.monotonic()

    def append_thinking(self, delta: str) -> None:
        self._thinking_buf.append(delta)
        if self._think_collapsible is not None and self._show_thinking:
            self._think_collapsible.display = True
        # Rate-limit widget updates (~30 Hz); finalize() flushes the tail.
        if self._think_text is not None and (
            time.monotonic() - self._last_think_write_at >= _TURN_FLUSH_INTERVAL_S
        ):
            self._flush_thinking_text()

    def append_content(self, delta: str) -> None:
        self._content_buf.append(delta)
        if self._md_widget is not None:
            if self._md_stream is None:
                self._md_stream = Markdown.get_stream(self._md_widget)
            if self._md_wake is None:
                self._md_wake = asyncio.Event()
            # Queue delta for serialized drain loop
            self._pending_md_chunks.append(delta)
            self._md_wake.set()
            if self._drain_task is None or self._drain_task.done():
                self._drain_task = asyncio.create_task(self._drain_md_loop())

    async def _drain_md_loop(self) -> None:
        """Event-driven serialized async drain loop for markdown chunks."""
        wake = self._md_wake
        if wake is None:
            wake = asyncio.Event()
            self._md_wake = wake
        try:
            while True:
                wake.clear()
                while self._pending_md_chunks:
                    # Coalesce all pending chunks into a single write, at most
                    # ~30 writes/sec while streaming (finalize bypasses).
                    if not self._stream_closing and self._last_md_write_at:
                        delay = _TURN_FLUSH_INTERVAL_S - (time.monotonic() - self._last_md_write_at)
                        if delay > 0:
                            await asyncio.sleep(delay)
                    if not self._pending_md_chunks:
                        break
                    chunk = "".join(self._pending_md_chunks)
                    self._pending_md_chunks.clear()
                    self._last_md_write_at = time.monotonic()
                    if self._md_stream is not None and self.is_mounted:
                        transcript: Optional[VerticalScroll] = None
                        was_near_bottom = False
                        try:
                            transcript = self.app.query_one("#transcript", VerticalScroll)
                            was_near_bottom = transcript.scroll_y >= transcript.max_scroll_y - 5
                        except Exception:
                            transcript = None
                        await self._md_stream.write(chunk)
                        if transcript is not None and was_near_bottom:
                            transcript.scroll_end(animate=False)

                if self._stream_closing:
                    break

                await wake.wait()

            # Stop the stream after all chunks drained. Do this even when the
            # card was unmounted mid-drain: skipping the stop leaks the open
            # MarkdownStream and leaves self._md_stream set forever.
            if self._md_stream is not None:
                try:
                    await self._md_stream.stop()
                except Exception as stop_exc:
                    self.log(f"error stopping markdown stream: {stop_exc!r}")
                self._md_stream = None
        except Exception as exc:
            self.log(f"error draining markdown stream: {exc!r}")
            if self._md_stream is not None:
                try:
                    await self._md_stream.stop()
                except Exception:
                    pass
                self._md_stream = None

    def finalize(self, *, cancelled: bool = False, stats: Optional[Dict[str, Any]] = None) -> None:
        elapsed = time.perf_counter() - self._t_start
        if self._header_widget is not None and stats and stats.get("tokens_per_sec"):
            tps = float(stats["tokens_per_sec"])
            self._header_widget.update(Text(f"Assistant · {self._model_label} · {tps:.1f} tok/s"))
        if self._think_collapsible is not None and self._thinking_buf:
            self._think_collapsible.title = f"Thought ({elapsed:.1f}s)"
            self._think_collapsible.display = self._show_thinking
        # Flush any thinking text withheld by the ~30 Hz update throttle.
        self._flush_thinking_text()

        # Signal drain loop to finish and stop stream immediately
        self._stream_closing = True
        if self._md_wake is not None:
            self._md_wake.set()
        # If no drain task running, stop directly
        if self._md_stream is not None and (self._drain_task is None or self._drain_task.done()):
            # Schedule stop on event loop
            self.app.call_later(self._stop_stream_direct)
        elif self._md_widget is not None and not self._content_buf:
            msg = "*[Cancelled]*" if cancelled else "*[No response]*"
            self._md_widget.update(msg)

    async def _stop_stream_direct(self) -> None:
        """Direct stream stop when no drain loop is running."""
        if self._md_stream is not None:
            try:
                await self._md_stream.stop()
            except Exception as stop_exc:
                self.log(f"error stopping markdown stream: {stop_exc!r}")
            self._md_stream = None


class ClichatTUI(App[None]):
    """Full-screen OpenCode-style offline coding agent TUI."""

    TITLE = "clichat"
    CSS = """
    Screen {
        background: #0d1117;
        color: #e6edf3;
    }
    #header-bar {
        height: 1;
        background: #161b22;
        color: #e6edf3;
        padding: 0 2;
        border-bottom: solid #30363d;
    }
    #workspace-row {
        height: 1fr;
    }
    #main-pane {
        width: 1fr;
        height: 1fr;
    }
    #transcript {
        height: 1fr;
        padding: 0 2;
        scrollbar-size: 1 1;
    }
    #welcome-box {
        background: #161b22;
        border: round #30363d;
        padding: 1 2;
        margin: 1 0;
        height: auto;
    }
    #permission-bar {
        display: none;
        background: #1c2128;
        border: round #f59e0b;
        padding: 1 2;
        margin: 0 2 1 2;
        height: auto;
        max-height: 16;
    }
    #permission-title {
        color: #fbbf24;
        text-style: bold;
    }
    #permission-preview {
        max-height: 8;
        background: #0d1117;
        border: solid #30363d;
        padding: 0 1;
        margin: 1 0;
        color: #c9d1d9;
    }
    #permission-buttons {
        height: auto;
    }
    #permission-buttons Button {
        margin-right: 1;
    }
    #composer-wrap {
        height: auto;
        padding: 0 2 1 2;
    }
    #slash-suggestions {
        display: none;
        height: auto;
        max-height: 10;
        background: #161b22;
        border: round #3b82f6;
        margin: 0 0 1 0;
        padding: 0 1;
    }
    #slash-suggestions:focus {
        border: round #60a5fa;
    }
    #composer {
        height: 4;
        min-height: 3;
        max-height: 10;
        background: #161b22;
        border: round #30363d;
    }
    #composer:focus {
        border: round #3b82f6;
    }
    #sidebar {
        width: 34;
        background: #161b22;
        border-left: solid #30363d;
        padding: 1 2;
        height: 1fr;
    }
    .side-title {
        color: #8b949e;
        text-style: bold;
        margin-top: 1;
    }
    .side-val {
        color: #e6edf3;
    }
    #ctx-bar {
        margin: 0 0 1 0;
    }
    """

    BINDINGS: ClassVar[List[Binding]] = [
        Binding("ctrl+m", "choose_model", "Models", show=True),
        Binding("ctrl+b", "toggle_sidebar", "Sidebar", show=True),
        Binding("ctrl+a", "toggle_auto", "Auto-accept", show=True),
        Binding("ctrl+t", "toggle_thinking", "Thinking", show=True),
        Binding("ctrl+c", "cancel_or_quit", "Stop/Quit", show=True),
    ]

    def __init__(
        self,
        *,
        manager: ModelManager,
        workspace_root: Path,
        session_factory: Callable[[Path], ChatSession],
        initial_model: Optional[Path] = None,
        auto_approve: bool = False,
        show_thinking: bool = True,
        tui_session_dir: Optional[Path] = None,
    ) -> None:
        super().__init__()
        self.manager = manager
        self.workspace_root = workspace_root.expanduser().resolve()
        self.session_factory = session_factory
        self.initial_model = initial_model
        self.auto_approve = auto_approve
        self.show_thinking = show_thinking
        self.tui_session_dir = (
            tui_session_dir.expanduser()
            if tui_session_dir is not None
            else default_tui_session_dir()
        )

        self.session: Optional[ChatSession] = None
        self.active_model_path: Optional[Path] = None
        self.active_model_info: Optional[Dict[str, Any]] = None
        # Mutated by the turn worker (via run_agent_turn) while a turn runs;
        # readers (/undo, /diff, _refresh_sidebar) take snapshot copies under
        # _state_lock and are blocked from mutating while self._busy is set.
        self.undo_stack: List[FileChangeRecord] = []

        self._busy = False
        self._cancel_event: Optional[threading.Event] = None
        self._pending_approval_event: Optional[threading.Event] = None
        self._pending_approval_result: bool = False
        self._current_turn_card: Optional[AssistantTurnCard] = None
        self._current_tool_card: Optional[ToolCallCard] = None
        self._last_ctrl_c: float = 0.0

        # Thread-safety locks and state flags (H2)
        self._state_lock = threading.Lock()
        self._session_lock = threading.RLock()
        self._loading_model = False
        self._unmounting = False

        # Slash-command suggestion dropdown state (composer-local, UI thread only)
        self._slash_matches: List[Tuple[str, str]] = []
        self._slash_selected: int = 0
        self._slash_dismissed_text: Optional[str] = None

        # Responsive layout state: None = follow terminal width automatically,
        # True/False = user forced the sidebar visible/hidden via Ctrl+B//sidebar.
        self._sidebar_override: Optional[bool] = None
        self._narrow_layout: Optional[bool] = None

        # UI-thread caches. get_git_branch() and session.count_tokens() do
        # real work (subprocess / whole-history tokenization) and are hit on
        # every resize/refresh, so they are cached and invalidated explicitly.
        self._branch_cache: Tuple[float, Optional[str]] = (0.0, None)
        # (message count, used tokens, total tokens); None forces a recompute.
        # None (not a 0-count tuple) so a freshly loaded session with an
        # empty history still populates the context readout once.
        self._tok_cache: Optional[Tuple[int, int, int]] = None
        # Keep a strong reference so the resume re-render task is not GC'd.
        self._resume_render_task: Optional[asyncio.Task] = None

    def compose(self) -> ComposeResult:
        yield Static("clichat · offline coding agent", id="header-bar")
        with Horizontal(id="workspace-row"):
            with Vertical(id="main-pane"):
                with VerticalScroll(id="transcript"):
                    yield Static(self._welcome_markup(), id="welcome-box")
                with Vertical(id="permission-bar"):
                    yield Static("Permission Required", id="permission-title")
                    yield VerticalScroll(Static("", id="permission-preview-text"), id="permission-preview")
                    with Horizontal(id="permission-buttons"):
                        yield Button("Allow once (y)", id="btn-allow", variant="success")
                        yield Button("Auto-accept session (a)", id="btn-auto", variant="warning")
                        yield Button("Deny (n)", id="btn-deny", variant="error")
                with Vertical(id="composer-wrap"):
                    yield OptionList(id="slash-suggestions")
                    yield PromptTextArea(id="composer")
            with VerticalScroll(id="sidebar"):
                yield Static("MODEL", classes="side-title")
                yield Static("Loading...", id="side-model", classes="side-val")
                yield Static("CONTEXT", classes="side-title")
                yield Static("0 / 0 tokens", id="side-ctx-label", classes="side-val")
                yield ProgressBar(total=100, show_eta=False, show_percentage=False, id="ctx-bar")
                yield Static("WORKSPACE", classes="side-title")
                yield Static(Text(str(self.workspace_root)), id="side-cwd", classes="side-val")
                yield Static("AGENT", classes="side-title")
                yield Static("", id="side-agent", classes="side-val")
                yield Static("MODIFIED FILES", classes="side-title")
                yield Static("None yet", id="side-files", classes="side-val")
        yield Footer()

    def _git_branch_cached(self, *, max_age_s: float = 5.0) -> Optional[str]:
        """Cached :func:`get_git_branch` for refresh/resize paths.

        The underlying call spawns a ``git`` subprocess; running it on every
        resize event janks the UI, and the branch rarely changes mid-session.
        """
        now = time.monotonic()
        ts, branch = self._branch_cache
        if now - ts > max_age_s:
            branch = get_git_branch(self.workspace_root)
            self._branch_cache = (now, branch)
        return branch

    def _welcome_markup(self, *, compact: bool = False) -> str:
        if compact:
            # Narrow terminals: basename only and short tips, so the box
            # stays a few lines instead of wrapping off-screen.
            return (
                f"[bold]clichat[/bold] [dim]offline[/dim] · "
                f"[green]{escape(self.workspace_root.name)}[/green]\n"
                f"[cyan]/help[/cyan] commands · [cyan]Ctrl+M[/cyan] models · "
                f"[cyan]Ctrl+B[/cyan] sidebar"
            )
        branch = self._git_branch_cached()
        branch_txt = f"  ·  branch: [cyan]{escape(branch)}[/cyan]" if branch else ""
        return (
            f"[bold]clichat[/bold] [dim](100% offline · no network · no loopback)[/dim]\n"
            f"Workspace: [green]{escape(str(self.workspace_root))}[/green]{branch_txt}\n"
            f"Tips: [cyan]@path/to/file[/cyan] attaches files · [cyan]/help[/cyan] lists commands · "
            f"[cyan]Ctrl+M[/cyan] switches models"
        )

    def on_mount(self) -> None:
        self._apply_responsive_layout()
        self.query_one("#composer", PromptTextArea).focus()
        self._refresh_sidebar()
        if self.initial_model is not None:
            self._load_model_async(self.initial_model)
        else:
            # GGUF header probing reads disk; scan in a worker so the first
            # paint is never blocked by a large model directory.
            self._scan_text_models()

    @work(thread=True)
    def _scan_text_models(self) -> None:
        models = [
            m for m in self.manager.list_models()
            if probe_gguf_kind(m).get("model_kind") == "text"
        ]
        self._safe_call_from_thread(self._on_text_models_scanned, models)

    def _on_text_models_scanned(self, models: List[Path]) -> None:
        if self._unmounting:
            return
        if not models:
            self._post_system_note(
                f"No text GGUF models found in {self.manager.model_dir}. Press Ctrl+M to inspect."
            )
        elif len(models) == 1:
            self._load_model_async(models[0])
        else:
            self.action_choose_model()

    def _safe_call_from_thread(self, fn: Callable[..., None], *args: Any) -> None:
        """Safely call a UI function from a worker thread, checking mount state."""
        with self._state_lock:
            if self._unmounting or not self.is_running:
                return
        try:
            self.call_from_thread(fn, *args)
        except RuntimeError:
            # App is shutting down; ignore
            pass

    def _is_transcript_near_bottom(self) -> bool:
        transcript = self.query_one("#transcript", VerticalScroll)
        return transcript.scroll_y >= transcript.max_scroll_y - 5

    def _close_session_if_unmounting(self) -> None:
        """Close the active session while holding _session_lock if teardown started."""
        if self._unmounting and self.session is not None:
            try:
                self.session.close()
            finally:
                self.session = None

    def on_unmount(self) -> None:
        # Signal shutdown state first so any active worker unwinds promptly
        with self._state_lock:
            self._unmounting = True
            if self._cancel_event is not None:
                self._cancel_event.set()
            if self._pending_approval_event is not None:
                self._pending_approval_result = False
                self._pending_approval_event.set()

        # Close session non-blockingly so UI teardown never deadlocks with a worker
        # blocked in call_from_thread(); if a worker holds _session_lock, its
        # finally block closes the session via _close_session_if_unmounting().
        if self._session_lock.acquire(blocking=False):
            try:
                if self.session is not None:
                    try:
                        self.session.close()
                    finally:
                        self.session = None
            finally:
                self._session_lock.release()

    def _prune_transcript(self) -> None:
        """Drop the oldest transcript cards past _TRANSCRIPT_MAX_CHILDREN.

        Skipped while the user is scrolled away from the bottom so history
        reading is never disturbed; pruning resumes on the next mount.
        """
        try:
            transcript = self.query_one("#transcript", VerticalScroll)
        except NoMatches:
            return
        if not self._is_transcript_near_bottom():
            return
        overflow = len(transcript.children) - _TRANSCRIPT_MAX_CHILDREN
        if overflow <= 0:
            return
        removed = 0
        for child in list(transcript.children):
            if removed >= overflow:
                break
            if child.id == "welcome-box":
                continue
            child.remove()
            removed += 1

    def _post_system_note(self, text: str) -> None:
        transcript = self.query_one("#transcript", VerticalScroll)
        card = Static(Text(text, style="italic #8b949e"))
        transcript.mount(card)
        transcript.scroll_end(animate=False)
        self._prune_transcript()

    def _apply_responsive_layout(self, size: Any = None) -> None:
        """Adapt sidebar/padding/welcome to the current terminal size.

        Below ``SIDEBAR_AUTO_HIDE_WIDTH`` the sidebar is auto-hidden (the
        transcript gets the full width) unless the user explicitly toggled
        it; at/above that width its width tiers down (see
        ``_sidebar_width_for_screen_width``) instead of always taking 34
        cells. Narrow screens also get 1-cell transcript/composer padding
        and the compact welcome box; short screens cap the permission bar.
        Safe to call before mount completes (missing widgets are skipped).
        """
        # ``size`` is the incoming Resize event's size: during _on_resize
        # ``self.size`` still reports the old terminal size.
        width = size.width if size is not None else self.size.width
        height = size.height if size is not None else self.size.height
        if width <= 0:
            return
        narrow = width < NARROW_LAYOUT_WIDTH
        try:
            sb = self.query_one("#sidebar")
        except NoMatches:
            return
        if self._sidebar_override is None:
            sb.display = width >= SIDEBAR_AUTO_HIDE_WIDTH
        sb.styles.width = _sidebar_width_for_screen_width(width)
        if narrow != self._narrow_layout:
            self._narrow_layout = narrow
            padding = (0, 1, 0, 1) if narrow else (0, 2, 0, 2)
            for selector in ("#transcript", "#composer-wrap"):
                try:
                    self.query_one(selector).styles.padding = padding
                except Exception:
                    pass
            try:
                self.query_one("#welcome-box", Static).update(
                    self._welcome_markup(compact=narrow)
                )
            except Exception:
                pass
            try:
                self._refresh_header_and_sidebar(screen_width=width)
            except Exception:
                pass
        try:
            self.query_one("#permission-bar").styles.max_height = 8 if 0 < height < 24 else 16
        except Exception:
            pass

    async def _on_resize(self, event: events.Resize) -> None:
        # App._on_resize stops the event and only schedules the actual
        # resize, so a public on_resize either never runs or sees the old
        # size. Override the private handler, let App update its size
        # bookkeeping first, then apply layout from event.size.
        await super()._on_resize(event)
        self._apply_responsive_layout(size=event.size)

    def _invalidate_token_cache(self) -> None:
        """Force the sidebar context readout to re-tokenize on next refresh."""
        self._tok_cache = None

    def _refresh_header_and_sidebar(self, *, screen_width: Optional[int] = None) -> None:
        branch = self._git_branch_cached()
        branch_part = f" ({branch})" if branch else ""
        model_name = self.active_model_path.name if self.active_model_path else "no model"
        speed_part = ""
        if self.session and self.session.last_stats:
            tps = self.session.last_stats.get("tokens_per_sec", 0.0)
            speed_part = f" · {tps:.1f} tok/s"
        header_width = screen_width if screen_width is not None else self.size.width
        if header_width and header_width < NARROW_LAYOUT_WIDTH:
            header_text = f"clichat · {model_name}"
        else:
            header_text = (
                f"clichat · {self.workspace_root.name}{branch_part} · {model_name}{speed_part}"
            )
        self.query_one("#header-bar", Static).update(Text(header_text))
        self._refresh_sidebar()

    def _refresh_sidebar(self) -> None:
        if self.active_model_path and self.session:
            arch = (self.active_model_info or {}).get("architecture") or "?"
            quant = (self.active_model_info or {}).get("quantization") or "?"
            tps_line = ""
            if self.session.last_stats:
                tps_line = f"\nSpeed: {self.session.last_stats.get('tokens_per_sec', 0.0):.1f} tok/s"
            self.query_one("#side-model", Static).update(
                Text(
                    f"{self.active_model_path.name}\n{arch} · {quant} · KV {self.session.kv_type}{tps_line}"
                )
            )
            if self._session_lock.acquire(blocking=False):
                try:
                    if self.session is not None:
                        # count_tokens() tokenizes the whole history; only
                        # recompute when the message count changed (invalidated
                        # explicitly on model swap / resume / compaction).
                        msg_count = len(getattr(self.session, "messages", []) or [])
                        if self._tok_cache is None or msg_count != self._tok_cache[0]:
                            tok_info = self.session.count_tokens()
                            used = tok_info.get("used", 0)
                            total = tok_info.get("ctx_size", self.session.ctx_size) or 1
                            self._tok_cache = (msg_count, used, total)
                        _count, used, total = self._tok_cache
                        pct = min(100, int((used / total) * 100))
                        self.query_one("#side-ctx-label", Static).update(
                            f"{used:,} / {total:,} ({pct}%)"
                        )
                        bar = self.query_one("#ctx-bar", ProgressBar)
                        bar.total = total
                        bar.progress = min(used, total)
                except Exception:
                    pass
                finally:
                    self._session_lock.release()
        else:
            self.query_one("#side-model", Static).update("No model loaded\nPress Ctrl+M")

        with self._state_lock:
            undo_snapshot = list(self.undo_stack)

        auto_txt = "ON" if self.auto_approve else "OFF"
        think_txt = "ON" if self.show_thinking else "OFF"
        self.query_one("#side-agent", Static).update(
            f"Auto-accept: {auto_txt}\nThinking: {think_txt}\nUndoable edits: {len(undo_snapshot)}"
        )

        if undo_snapshot:
            seen: List[str] = []
            for rec in undo_snapshot:
                if rec.rel_path not in seen:
                    seen.append(rec.rel_path)
            self.query_one("#side-files", Static).update(
                Text("\n".join(f"• {p}" for p in seen[-10:]))
            )
        else:
            self.query_one("#side-files", Static).update("None yet")

    @work(thread=True)
    def _load_model_async(self, model_path: Path) -> None:
        with self._state_lock:
            if self._unmounting:
                return
            self._loading_model = True

        new_session = None
        info = None
        loaded = False
        try:
            try:
                self._safe_call_from_thread(self._post_system_note, f"Loading {model_path.name}...")
                new_session = self.session_factory(model_path)
                new_session.set_system_prompt(build_agent_system_prompt(self.workspace_root))
                info = extract_model_info(
                    getattr(new_session, "llm", None),
                    model_path,
                    target_ctx=getattr(new_session, "ctx_size", 4096),
                    kv_type=getattr(new_session, "kv_type", "f16"),
                )
            except Exception as exc:
                self._safe_call_from_thread(
                    self._post_system_note,
                    f"Failed to load {model_path.name}: {exc}",
                )
                if new_session is not None:
                    new_session.close()
                return

            with self._session_lock:
                if self._unmounting:
                    if new_session is not None:
                        new_session.close()
                    return

                old = self.session
                if old is not None:
                    try:
                        # Preserve conversation history when hot-swapping models
                        new_session.messages = [
                            m for m in old.messages if m.get("role") != "system"
                        ]
                        new_session._ensure_system_message()
                    except Exception:
                        pass
                    old.close()

                self.session = new_session
                self.active_model_path = model_path
                self.active_model_info = info
                self._invalidate_token_cache()
                loaded = True
        finally:
            with self._state_lock:
                self._loading_model = False

        if loaded:
            self._safe_call_from_thread(self._on_model_loaded, model_path)

    def _on_model_loaded(self, model_path: Path) -> None:
        self._post_system_note(f"Ready: {model_path.name} (ctx={self.session.ctx_size if self.session else '?'})")
        self._refresh_header_and_sidebar()

    def action_choose_model(self) -> None:
        if self._gate_busy("Wait for current generation to finish before switching models."):
            return
        models = self.manager.list_models()
        if not models:
            self._post_system_note(f"No GGUF models found in {self.manager.model_dir}")
            return
        # Label building (stat + GGUF header probe per model) is disk I/O;
        # build the rows in a worker and open the modal when ready.
        self._build_model_modal_rows(models)

    @work(thread=True)
    def _build_model_modal_rows(self, models: List[Path]) -> None:
        active = self.active_model_path
        entries: List[Tuple[Path, str]] = []
        for m in models:
            try:
                size_gb = m.stat().st_size / (1024**3)
            except OSError:
                size_gb = 0.0
            kind_info = probe_gguf_kind(m)
            kind = kind_info.get("model_kind", "text")
            badge = ""
            if kind == "image":
                badge = f" [image: {kind_info.get('image_arch') or 'sd'}]"
            elif kind == "audio":
                badge = " [audio]"
            try:
                is_active = bool(active is not None and m.resolve() == active.resolve())
            except OSError:
                is_active = False
            label = (
                f"{self.manager.display_name(m)} ({size_gb:.1f} GB){badge}"
                + (" (active)" if is_active else "")
            )
            entries.append((m, label))
        self._safe_call_from_thread(self._show_model_modal, entries)

    def _show_model_modal(self, entries: List[Tuple[Path, str]]) -> None:
        if self._unmounting:
            return
        self.push_screen(ModelSelectModal(entries), callback=self._on_modal_model_chosen)

    def _on_modal_model_chosen(self, chosen: Optional[Path]) -> None:
        if chosen is None:
            return
        kind = probe_gguf_kind(chosen).get("model_kind")
        if kind != "text":
            self._post_system_note(f"{chosen.name} is a {kind} model; select a text LLM GGUF.")
            return
        self._load_model_async(chosen)

    def action_toggle_sidebar(self) -> None:
        sb = self.query_one("#sidebar")
        sb.display = not sb.display
        # Remember the explicit choice: responsive auto-hide/show on the
        # next terminal resize must not override the user.
        self._sidebar_override = bool(sb.display)

    def action_toggle_auto(self) -> None:
        self.auto_approve = not self.auto_approve
        self._refresh_sidebar()
        self._post_system_note(f"Auto-accept tools: {'ON' if self.auto_approve else 'OFF'}")

    def action_toggle_thinking(self) -> None:
        self.show_thinking = not self.show_thinking
        for card in self.query("AssistantTurnCard"):
            card._show_thinking = self.show_thinking
            if card._think_collapsible is not None and card._thinking_buf:
                card._think_collapsible.display = self.show_thinking
        self._refresh_sidebar()

    def action_cancel_or_quit(self) -> None:
        cancelled_active = False
        with self._state_lock:
            if self._busy and self._cancel_event is not None:
                self._cancel_event.set()
                if self._pending_approval_event is not None:
                    self._pending_approval_result = False
                    self._pending_approval_event.set()
                cancelled_active = True
        if cancelled_active:
            try:
                self.query_one("#permission-bar").display = False
            except Exception:
                pass
            self._post_system_note("Stopping generation...")
            return
        now = time.monotonic()
        if now - self._last_ctrl_c < 1.5:
            self.exit()
        else:
            self._last_ctrl_c = now
            self._post_system_note("Press Ctrl+C again to exit (or type /exit).")

    # -- Slash-command suggestions ---------------------------------------
    # Typing a lone "/..." token in the composer opens an OptionList above
    # it with matching commands. Up/Down move the highlight, Tab (or Enter
    # when the highlighted command differs from the typed token) accepts,
    # Escape dismisses until the text changes, and Enter on an exact match
    # submits as before. Focus stays in the composer throughout.

    def _slash_option_list(self) -> Optional[OptionList]:
        try:
            return self.query_one("#slash-suggestions", OptionList)
        except NoMatches:
            return None

    def _slash_dropdown_visible(self) -> bool:
        opt = self._slash_option_list()
        return bool(opt is not None and opt.display and self._slash_matches)

    def _hide_slash_suggestions(self) -> None:
        self._slash_matches = []
        self._slash_selected = 0
        opt = self._slash_option_list()
        if opt is not None:
            opt.display = False

    def _sync_slash_highlight(self) -> None:
        opt = self._slash_option_list()
        if opt is None or not self._slash_matches:
            return
        self._slash_selected = max(0, min(self._slash_selected, len(self._slash_matches) - 1))
        opt.highlighted = self._slash_selected
        opt.scroll_to_highlight()

    def _update_slash_suggestions(self, text: str) -> None:
        opt = self._slash_option_list()
        if opt is None:
            return
        if text == self._slash_dismissed_text:
            self._hide_slash_suggestions()
            return
        matches = slash_suggestions(text)
        if not matches:
            self._hide_slash_suggestions()
            return
        self._slash_matches = matches
        self._slash_selected = 0
        opt.clear_options()
        opt.add_options(
            [Option(Text(f"{cmd}  {desc}"), id=cmd) for cmd, desc in matches]
        )
        opt.display = True
        self._sync_slash_highlight()

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        if event.text_area.id != "composer":
            return
        self._update_slash_suggestions(event.text_area.text)

    def _accept_slash_suggestion(self, index: Optional[int] = None) -> bool:
        if not self._slash_matches:
            return False
        idx = self._slash_selected if index is None else index
        if not 0 <= idx < len(self._slash_matches):
            return False
        cmd = self._slash_matches[idx][0]
        try:
            composer = self.query_one("#composer", PromptTextArea)
        except Exception:
            return False
        completed = cmd + (" " if cmd in SLASH_COMMANDS_WITH_ARGS else "")
        composer.load_text(completed)
        composer.move_cursor((0, len(completed)))
        composer.focus()
        return True

    def _handle_slash_suggestion_key(self, key: str) -> bool:
        """Consume a key for the suggestion dropdown; True means handled.

        Called by :class:`PromptTextArea` before its own Enter/history
        handling. Enter returns False when the highlighted command is
        already typed exactly, so the composer submits normally.
        """
        if not self._slash_dropdown_visible():
            return False
        if key == "escape":
            try:
                text = self.query_one("#composer", PromptTextArea).text
            except Exception:
                text = ""
            self._slash_dismissed_text = text
            self._hide_slash_suggestions()
            return True
        if key in ("up", "down"):
            delta = 1 if key == "down" else -1
            self._slash_selected = (self._slash_selected + delta) % len(self._slash_matches)
            self._sync_slash_highlight()
            return True
        if key == "tab":
            return self._accept_slash_suggestion()
        if key == "enter":
            try:
                typed = self.query_one("#composer", PromptTextArea).text.strip().lower()
            except Exception:
                return False
            if self._slash_matches[self._slash_selected][0] == typed:
                return False
            return self._accept_slash_suggestion()
        return False

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option_list.id != "slash-suggestions":
            return
        cmd = event.option.id
        for idx, (name, _desc) in enumerate(self._slash_matches):
            if name == cmd:
                self._accept_slash_suggestion(idx)
                return
        if cmd:
            self._slash_matches = [(cmd, "")]
            self._slash_selected = 0
            self._accept_slash_suggestion()

    def on_option_list_option_highlighted(
        self, event: OptionList.OptionHighlighted
    ) -> None:
        if event.option_list.id != "slash-suggestions":
            return
        for idx, (name, _desc) in enumerate(self._slash_matches):
            if name == event.option.id:
                self._slash_selected = idx
                break

    def on_prompt_submit_requested(self, event: PromptSubmitRequested) -> None:
        raw = event.text.strip()
        if not raw:
            return
        composer = self.query_one("#composer", PromptTextArea)

        if raw.startswith("/") and not raw.startswith("//"):
            # Slash commands produce their own feedback; clear unconditionally.
            composer.load_text("")
            self._handle_slash_command(raw)
            return

        if raw.startswith("//"):
            raw = raw[1:]

        # Validation failures below keep the composer text so the user does
        # not lose a typed message; the composer is cleared only once the
        # turn is actually accepted.
        if self._loading_model:
            self._post_system_note("Model is still loading; please wait.")
            return
        if self._busy:
            self._post_system_note("Agent is currently running; press Ctrl+C to stop it first.")
            return
        if self.session is None:
            self._post_system_note("No model loaded yet. Press Ctrl+M to choose a model.")
            return

        display_text = raw
        try:
            expanded_text, attached_files = inject_attachments_into_message(raw, base_dir=self.workspace_root)
        except Exception as exc:
            self._post_system_note(f"File attachment error: {exc}")
            return

        composer.load_text("")

        transcript = self.query_one("#transcript", VerticalScroll)
        transcript.mount(UserMessageCard(display_text))
        if attached_files:
            names = ", ".join(str(item.get("label") or "") for item in attached_files)
            self._post_system_note(f"Attached: {names}")

        model_label = self.active_model_path.name if self.active_model_path else "model"
        turn_card = AssistantTurnCard(model_label, show_thinking=self.show_thinking)
        self._current_turn_card = turn_card
        transcript.mount(turn_card)
        transcript.scroll_end(animate=False)
        self._prune_transcript()

        cancel_ev = threading.Event()
        with self._state_lock:
            self._busy = True
            self._cancel_event = cancel_ev
        self._run_turn_worker(expanded_text, turn_card, cancel_ev)

    def _gate_busy(self, message: str = "Wait for current operation to finish.") -> bool:
        """Post ``message`` and return True while a turn or model load runs."""
        if self._busy or self._loading_model:
            self._post_system_note(message)
            return True
        return False

    def _handle_slash_command(self, raw: str) -> None:
        parts = raw.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in ("/exit", "/quit", "/q"):
            self.exit()
            return
        if cmd == "/help":
            lines = (
                ["Commands:"]
                + [f"  {c:<10} {desc}" for c, desc in SLASH_COMMANDS]
                + [
                    "",
                    "Shortcuts:",
                    "  /                  Slash-command suggestions (↑/↓ + Tab/Enter to complete, Esc to dismiss)",
                    "  Enter              Send message (turns autosave; /resume restores them)",
                    "  Shift/Alt+Enter    Insert newline (or Ctrl+J)",
                    "  Up / Down          Browse prompt history (when no suggestions are showing)",
                    "  Ctrl+M             Switch model",
                    "  Ctrl+B             Toggle info sidebar",
                    "  Ctrl+A             Toggle auto-accept for file tools",
                    "  Ctrl+T             Toggle thinking blocks",
                    "  Ctrl+C             Stop generation (or press twice to exit)",
                ]
            )
            self._post_system_note("\n".join(lines))
            return
        if cmd == "/model":
            if self._gate_busy():
                return
            if not arg:
                self.action_choose_model()
                return
            try:
                target = self.manager.resolve_model(arg)
            except Exception as exc:
                self._post_system_note(f"Model error: {exc}")
                return
            kind = probe_gguf_kind(target).get("model_kind")
            if kind != "text":
                self._post_system_note(f"{target.name} is a {kind} model; select a text LLM GGUF.")
                return
            self._load_model_async(target)
            return
        if cmd == "/auto":
            self.action_toggle_auto()
            return
        if cmd == "/think":
            self.action_toggle_thinking()
            return
        if cmd == "/sidebar":
            self.action_toggle_sidebar()
            return
        if cmd == "/clear":
            if self._gate_busy():
                return
            if self.session:
                self.session.clear_history()
            self._invalidate_token_cache()
            self._clear_transcript()
            self._refresh_header_and_sidebar()
            self._post_system_note("Conversation cleared.")
            self._autosave_tui_session()
            return
        if cmd == "/compact":
            if self._gate_busy():
                return
            if self.session is None:
                self._post_system_note("No model loaded yet. Press Ctrl+M to choose a model.")
                return
            with self._state_lock:
                self._busy = True
                self._cancel_event = threading.Event()
            self._post_system_note("Compacting conversation history...")
            self._run_compact_worker()
            return
        if cmd == "/undo":
            if self._gate_busy():
                return
            try:
                with self._state_lock:
                    msg = revert_last_file_change(self.undo_stack)
            except Exception as exc:
                self._post_system_note(f"Undo failed: {exc}")
                return
            self._post_system_note(msg or "Nothing to undo.")
            self._refresh_sidebar()
            return
        if cmd == "/diff":
            if self._gate_busy():
                return
            with self._state_lock:
                if not self.undo_stack:
                    self._post_system_note("No files modified in this session yet.")
                    return
                shown = self.undo_stack[-5:]
                diffs = "\n\n".join(rec.diff_text or rec.rel_path for rec in shown)
                total = len(self.undo_stack)
            if total > len(shown):
                diffs += (
                    f"\n\n(Showing last {len(shown)} of {total} modified files; "
                    f"/undo reverts one step at a time.)"
                )
            self._post_system_note(diffs)
            return
        if cmd == "/resume":
            if self._gate_busy():
                return
            if arg:
                self._resume_tui_session_arg(arg)
            else:
                self.action_resume_session()
            return
        close = difflib.get_close_matches(
            cmd, [name for name, _ in SLASH_COMMANDS] + ["/quit", "/q"], n=1, cutoff=0.6
        )
        hint = f" Did you mean {close[0]}?" if close else ""
        self._post_system_note(f"Unknown command: {cmd}.{hint} (type /help)")

    # -- TUI autosave / resume -------------------------------------------
    # After every completed turn (and compaction/undoable state change) the
    # session is atomically saved to <tui_session_dir>/<workspace-slug>.json
    # via ChatSession.save_session, so exiting or crashing never loses the
    # conversation. /clear prunes the snapshot. /resume loads a snapshot in
    # a worker thread because ChatSession.load_session may reload the model
    # (saved model/ctx/runtime) before mutating anything.

    def _tui_autosave_path(self) -> Path:
        return self.tui_session_dir / f"{tui_workspace_slug(self.workspace_root)}.json"

    def _session_has_recoverable_state(self) -> bool:
        session = self.session
        if session is None:
            return False
        try:
            branches = getattr(session, "branches", {}) or {}
            if len(branches) > 1:
                return True
            messages = getattr(session, "messages", []) or []
            return any(
                isinstance(m, dict) and m.get("role") != "system" for m in messages
            )
        except Exception:
            return False

    def _autosave_tui_session(self) -> bool:
        """Persist the current session snapshot; prune it when history is empty."""
        if self.session is None or self._unmounting:
            return False
        path = self._tui_autosave_path()
        if not self._session_has_recoverable_state():
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            return False
        if not self._session_lock.acquire(blocking=False):
            return False  # a worker owns the session; its finish handler re-saves
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.session.save_session(path, backup=False)
        except Exception as exc:
            try:
                self._post_system_note(f"Autosave failed: {exc}")
            except Exception:
                pass
            return False
        finally:
            self._session_lock.release()
        return True

    def _list_tui_sessions(self) -> List[Dict[str, Any]]:
        """Inspect autosaved TUI sessions, newest first (pinned first)."""
        if not self.tui_session_dir.is_dir():
            return []
        records: List[Dict[str, Any]] = []
        for f in self.tui_session_dir.glob("*.json"):
            if f.name.startswith("."):
                continue
            rec = inspect_session_file(f)
            if rec is not None:
                records.append(rec)
            else:
                records.append(
                    {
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
                    }
                )
        records.sort(
            key=lambda r: (bool(r.get("pinned")), str(r.get("updated_at") or ""), str(r.get("stem", "")).lower()),
            reverse=True,
        )
        return records

    def _resolve_resume_path(self, arg: str) -> Optional[Path]:
        """Resolve a /resume argument (stem, filename, or explicit path)."""
        cleaned = arg.strip()
        if not cleaned:
            return None
        is_path_like = (
            "/" in cleaned
            or "\\" in cleaned
            or cleaned.startswith(("~", "./", "../"))
            or cleaned.lower().endswith(".json")
        )
        if is_path_like:
            candidate = Path(cleaned).expanduser()
            if candidate.exists():
                return candidate
            if not candidate.suffix:
                with_json = candidate.with_suffix(".json")
                if with_json.exists():
                    return with_json
            if "/" not in cleaned and "\\" not in cleaned:
                stem = cleaned[:-5] if cleaned.lower().endswith(".json") else cleaned
                named = self.tui_session_dir / f"{stem}.json"
                if named.exists():
                    return named
            # candidate was already checked above and does not exist.
            return None
        base_dir = self.tui_session_dir.resolve()
        resolved = (self.tui_session_dir / f"{cleaned}.json").resolve()
        if not resolved.is_relative_to(base_dir):
            return None
        named = self.tui_session_dir / f"{cleaned}.json"
        return named if named.exists() else None

    def _clear_transcript(self) -> List[Any]:
        """Remove all transcript children except the welcome box.

        Returns the pending ``AwaitRemove`` handles so async callers can
        await them before mounting replacements (avoids old and new cards
        overlapping for a frame).
        """
        transcript = self.query_one("#transcript", VerticalScroll)
        return [
            child.remove()
            for child in list(transcript.children)
            if child.id != "welcome-box"
        ]

    async def _clear_and_render_resumed(self, messages: List[Dict[str, Any]]) -> None:
        """Await transcript removals, then render the resumed history."""
        removals = self._clear_transcript()
        if removals:
            await asyncio.gather(*removals)
        self._render_resumed_messages(messages)

    def action_resume_session(self) -> None:
        if self._gate_busy():
            return
        if self.session is None:
            self._post_system_note("No model loaded yet. Press Ctrl+M to choose a model, then /resume.")
            return
        records = self._list_tui_sessions()
        if not records:
            self._post_system_note(
                "No autosaved TUI sessions yet — they are written after each completed turn."
            )
            return
        modal = ResumeSelectModal(records, current_path=self._tui_autosave_path())
        self.push_screen(modal, callback=self._on_resume_modal_chosen)

    def _on_resume_modal_chosen(self, chosen: Optional[Path]) -> None:
        if chosen is not None:
            self._resume_tui_session(chosen)

    def _resume_tui_session_arg(self, arg: str) -> None:
        if self.session is None:
            self._post_system_note("No model loaded yet. Press Ctrl+M to choose a model, then /resume.")
            return
        path = self._resolve_resume_path(arg)
        if path is None:
            self._post_system_note(
                f"No autosaved TUI session named '{arg}'. Type /resume to pick one."
            )
            return
        self._resume_tui_session(path)

    def _resume_tui_session(self, path: Path) -> None:
        if self._gate_busy():
            return
        if self.session is None:
            self._post_system_note("No model loaded yet. Press Ctrl+M to choose a model, then /resume.")
            return
        if inspect_session_file(path) is None:
            self._post_system_note(f"Saved session is unreadable or corrupted: {path}")
            return
        with self._state_lock:
            self._busy = True
            self._cancel_event = threading.Event()
        self._post_system_note(f"Resuming saved session {path.stem}...")
        self._resume_worker(path)

    @work(thread=True)
    def _resume_worker(self, path: Path) -> None:
        info: Dict[str, Any] = {}
        error: Optional[str] = None
        model_path: Optional[Path] = None
        extracted: Optional[Dict[str, Any]] = None
        with self._session_lock:
            if self._unmounting or self.session is None:
                self._close_session_if_unmounting()
                return
            try:
                info = self.session.load_session(path) or {}
                # load_session restores the saved system prompt; the TUI needs
                # its own workspace agent prompt on top of the resumed history.
                self.session.set_system_prompt(build_agent_system_prompt(self.workspace_root))
                try:
                    model_path = Path(self.session.model_path)
                except Exception:
                    model_path = self.active_model_path
                try:
                    extracted = extract_model_info(
                        getattr(self.session, "llm", None),
                        model_path,
                        target_ctx=getattr(self.session, "ctx_size", 4096),
                        kv_type=getattr(self.session, "kv_type", "f16"),
                    )
                except Exception:
                    extracted = None
            except Exception as exc:
                error = str(exc)
            finally:
                self._close_session_if_unmounting()
        if self._unmounting:
            with self._state_lock:
                self._busy = False
                self._cancel_event = None
            return
        self._safe_call_from_thread(
            self._on_resume_finished, path, info, model_path, extracted, error
        )

    def _on_resume_finished(
        self,
        path: Path,
        info: Dict[str, Any],
        model_path: Optional[Path],
        extracted: Optional[Dict[str, Any]],
        error: Optional[str],
    ) -> None:
        with self._state_lock:
            self._busy = False
            self._cancel_event = None
        if error:
            self._post_system_note(f"Failed to resume session: {error}")
            self.query_one("#composer", PromptTextArea).focus()
            return
        if model_path is not None:
            self.active_model_path = model_path
        if extracted is not None:
            self.active_model_info = extracted
        with self._state_lock:
            self.undo_stack.clear()
        self._invalidate_token_cache()
        messages = list(getattr(self.session, "messages", []) or []) if self.session else []
        # Clear + re-render as one awaited job so old cards are fully
        # removed before the resumed history is mounted.
        self._resume_render_task = asyncio.create_task(
            self._clear_and_render_resumed(messages)
        )
        self._refresh_header_and_sidebar()
        notes = [f"Resumed saved session {path.stem} ({len(messages)} messages)."]
        if info.get("recovered_from_backup"):
            notes.append("Primary file was corrupted; recovered from backup.")
        missing = info.get("model_missing")
        if missing:
            notes.append(
                f"Saved model not found ({Path(str(missing)).name}); "
                f"kept {self.active_model_path.name if self.active_model_path else 'current model'}."
            )
        notes.append("Undo history is not restored across sessions.")
        self._post_system_note(" ".join(notes))
        self._autosave_tui_session()
        self.query_one("#composer", PromptTextArea).focus()

    def _render_resumed_messages(self, messages: List[Dict[str, Any]]) -> None:
        transcript = self.query_one("#transcript", VerticalScroll)
        model_label = self.active_model_path.name if self.active_model_path else "model"
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = msg.get("role")
            content = str(msg.get("content") or "")
            if role == "system":
                continue
            if role == "user":
                if content.strip():
                    transcript.mount(UserMessageCard(content))
            elif role == "assistant":
                tool_calls = msg.get("tool_calls") or []
                if content.strip():
                    card = AssistantTurnCard(model_label, show_thinking=self.show_thinking)
                    transcript.mount(card)
                    try:
                        card.append_content(content)
                        card.finalize(cancelled=False, stats=None)
                    except Exception:
                        self._post_system_note(content.strip()[:2000])
                elif tool_calls:
                    names = ", ".join(
                        str((tc.get("function") or {}).get("name") or "tool")
                        for tc in tool_calls
                        if isinstance(tc, dict)
                    )
                    self._post_system_note(f"Assistant requested tool call(s): {names or 'tool'}")
            elif role == "tool":
                name = str(msg.get("name") or "tool")
                preview = " ".join(content.split())[:500]
                self._post_system_note(f"Tool result ({name}): {preview}")
            elif content.strip():
                self._post_system_note(content.strip()[:1000])
        transcript.scroll_end(animate=False)

    @work(thread=True)
    def _run_compact_worker(self) -> None:
        msg = "Not enough conversation history to compact."
        try:
            with self._session_lock:
                if self._unmounting or self.session is None:
                    self._close_session_if_unmounting()
                    return
                try:
                    res = self.session.compact_history()
                    if res is not None:
                        msg = (
                            f"Compacted: {res.get('tokens_before')} -> "
                            f"{res.get('tokens_after')} tokens."
                        )
                except Exception as exc:
                    msg = f"Compact failed: {exc}"
                finally:
                    self._close_session_if_unmounting()
        finally:
            if self._unmounting:
                with self._state_lock:
                    self._busy = False
                    self._cancel_event = None
        self._safe_call_from_thread(self._on_compact_finished, msg)

    def _on_compact_finished(self, msg: str) -> None:
        with self._state_lock:
            self._busy = False
            self._cancel_event = None
        self._invalidate_token_cache()
        self._post_system_note(msg)
        self._refresh_header_and_sidebar()
        self._autosave_tui_session()

    @work(thread=True)
    def _run_turn_worker(
        self,
        prompt_text: str,
        turn_card: AssistantTurnCard,
        cancel_event: threading.Event,
    ) -> None:
        def _approval_fn(name: str, args: Dict[str, Any], summary: str, preview: str) -> bool:
            if self.auto_approve and not tool_requires_explicit_approval(name, args):
                return True
            if cancel_event.is_set():
                return False

            # Register approval event atomically under lock, abort if cancelled/unmounting
            ev = threading.Event()
            with self._state_lock:
                if cancel_event.is_set() or self._unmounting:
                    return False
                self._pending_approval_event = ev
                self._pending_approval_result = False

            # Show the prompt, then block until the UI resolves. Every cancel
            # path (Ctrl+C stop, unmount) sets this same event with a False
            # result, so a plain wait suffices -- no polling needed.
            self._safe_call_from_thread(self._show_permission_prompt, summary, preview)
            ev.wait()

            with self._state_lock:
                self._pending_approval_event = None
                return self._pending_approval_result

        def _on_thinking(delta: str) -> None:
            self._safe_call_from_thread(self._append_thinking_ui, turn_card, delta)

        def _on_content(delta: str) -> None:
            self._safe_call_from_thread(self._append_content_ui, turn_card, delta)

        def _on_tool_start(name: str, args: Dict[str, Any], summary: str, preview: str) -> None:
            self._safe_call_from_thread(self._mount_tool_card, summary, preview)

        def _on_tool_end(name: str, approved: bool, output: str) -> None:
            self._safe_call_from_thread(self._finish_tool_card, approved, output)

        result: Dict[str, Any] = {"cancelled": False}
        error_msg: Optional[str] = None
        with self._session_lock:
            if self._unmounting or self.session is None:
                self._close_session_if_unmounting()
                with self._state_lock:
                    self._busy = False
                    self._cancel_event = None
                return
            try:
                result = run_agent_turn(
                    self.session,
                    prompt_text,
                    workspace_root=self.workspace_root,
                    approval_fn=_approval_fn,
                    on_thinking_delta=_on_thinking,
                    on_content_delta=_on_content,
                    on_tool_start=_on_tool_start,
                    on_tool_end=_on_tool_end,
                    # Appends here are safe to read concurrently via
                    # _state_lock snapshots (CPython list.append is atomic);
                    # UI mutation of this stack is gated on self._busy.
                    undo_stack=self.undo_stack,
                    cancel_event=cancel_event,
                )
            except Exception as exc:
                error_msg = str(exc)
            finally:
                self._close_session_if_unmounting()

        self._safe_call_from_thread(
            self._on_turn_finished,
            turn_card,
            bool(result.get("cancelled")),
            error_msg,
        )

    def _append_thinking_ui(self, turn_card: AssistantTurnCard, delta: str) -> None:
        near_bottom = self._is_transcript_near_bottom()
        turn_card.append_thinking(delta)
        if near_bottom:
            self.query_one("#transcript", VerticalScroll).scroll_end(animate=False)

    def _append_content_ui(self, turn_card: AssistantTurnCard, delta: str) -> None:
        # AssistantTurnCard._drain_md_loop scrolls post-write when already near bottom
        turn_card.append_content(delta)

    def _mount_tool_card(self, summary: str, preview: str) -> None:
        transcript = self.query_one("#transcript", VerticalScroll)
        near_bottom = self._is_transcript_near_bottom()
        card = ToolCallCard(summary, preview)
        self._current_tool_card = card
        transcript.mount(card)
        if near_bottom:
            transcript.scroll_end(animate=False)
        self._prune_transcript()

    def _finish_tool_card(self, approved: bool, output: str) -> None:
        if self._current_tool_card is not None:
            self._current_tool_card.set_result(approved, output)
            self._current_tool_card = None
        self._refresh_sidebar()

    def _show_permission_prompt(self, summary: str, preview: str) -> None:
        bar = self.query_one("#permission-bar")
        self.query_one("#permission-title", Static).update(Text(f"Allow tool: {summary}?"))
        self.query_one("#permission-preview-text", Static).update(Text(preview or "(no diff preview)"))
        bar.display = True
        self.query_one("#btn-allow", Button).focus()

    def _resolve_permission(self, allowed: bool, *, auto_all: bool = False) -> None:
        if auto_all:
            self.auto_approve = True
        self.query_one("#permission-bar").display = False
        with self._state_lock:
            self._pending_approval_result = allowed
            if self._pending_approval_event is not None:
                self._pending_approval_event.set()
        self.query_one("#composer", PromptTextArea).focus()
        self._refresh_sidebar()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid == "btn-allow":
            self._resolve_permission(True)
        elif bid == "btn-auto":
            self._resolve_permission(True, auto_all=True)
        elif bid == "btn-deny":
            self._resolve_permission(False)

    def on_key(self, event: events.Key) -> None:
        try:
            perm_visible = bool(self.query_one("#permission-bar").display)
        except NoMatches:
            return
        if perm_visible:
            if event.key == "y":
                event.prevent_default()
                self._resolve_permission(True)
            elif event.key == "a":
                event.prevent_default()
                self._resolve_permission(True, auto_all=True)
            elif event.key in ("n", "escape"):
                event.prevent_default()
                self._resolve_permission(False)

    def _on_turn_finished(
        self,
        turn_card: AssistantTurnCard,
        cancelled: bool,
        error_msg: Optional[str],
    ) -> None:
        with self._state_lock:
            self._busy = False
            self._cancel_event = None
        try:
            self.query_one("#permission-bar").display = False
        except Exception:
            pass
        near_bottom = self._is_transcript_near_bottom()
        stats = self.session.last_stats if self.session else None
        turn_card.finalize(cancelled=cancelled, stats=stats)
        if error_msg:
            self._post_system_note(f"Error: {error_msg}")
        self._refresh_header_and_sidebar()
        if near_bottom:
            self.query_one("#transcript", VerticalScroll).scroll_end(animate=False)
        self._autosave_tui_session()
        self.query_one("#composer", PromptTextArea).focus()
