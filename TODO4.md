What makes Claude Code / Antigravity feel like a "program" rather than a chat window is a control layer between the model and the UI: an explicit agent state (task list, checkpoints, run mode) that persists across turns and drives the UI independently of any single prompt. Your architecture already has the right seams for this — `ChatSession` (model layer), `agent_runner.run_agent_turn` (control layer), `tui.py` (view layer). Here's how I'd extend each, additively:

## 1. Make the agent loop emit structured events

Right now the runner exposes `on_thinking_delta`, `on_content_delta`, `on_tool_start`, `on_tool_end`. Claude Code's feel comes from richer events. Extend `run_agent_turn`'s callback surface to something like:

```python
run_agent_turn(
    session, prompt_text,
    ...,
    on_task_event=lambda event: ...,   # {"type": "add|update|complete", "id": ..., "title": ..., "status": ...}
    on_phase=lambda phase: ...,        # "planning" | "acting" | "verifying" | "summarizing"
    on_checkpoints=lambda cps: ...,    # file snapshots taken this turn
    cancel_event=cancel_event,
)
```

The TUI then renders an **Agent Tasks panel** (a `ListView` under the sidebar or above the composer) that lives across turns — this is the single biggest "feels like a program" change. Add a `TaskStore` class owned by `ClichatTUI` (not the session), with `/tasks` to view/clear.

## 2. Plan mode / run modes

Antigravity/Claude Code distinguish "figure out what to do" from "do it." Add a mode flag on the TUI:

- `/plan` — switches the agent to read-only mode: `agent_tools` gains `READ_ONLY_TOOLS`; the approval function hard-denies anything that mutates (`tool_requires_explicit_approval` already exists as the hook). The turn ends with a plan rendered as a checklist.
- `/execute` (or approving the plan) — flips back to write mode; optionally auto-feeds the plan back as the next prompt so the agent executes its own plan.

This is ~30 lines in `_handle_slash_command` plus one boolean threaded into the system prompt builder and approval gate.

## 3. Auto-continue until done

Currently one user prompt = one turn. Add an `auto_continue` option where `run_agent_turn`, on finishing with tool calls still pending or with incomplete tasks in the `TaskStore`, loops back and issues another model turn automatically (bounded by `max_rounds`, cancellable via the existing `cancel_event`). Expose as `/auto-run` toggle. The UI shows phase in the header bar (`clichat · planning · 3/7 tasks`), which you already update in `_refresh_header_and_sidebar`.

## 4. Real checkpoints, not just undo-last

Your `FileChangeRecord` + `undo_stack` is the foundation. Generalize it into a **checkpoint list**: before each write/edit batch, snapshot; keep N checkpoints (like Claude Code's rewind). Then:

- `/rewind` — pick from a modal (reuse `ModelSelectModal` pattern) showing checkpoint summaries: turn number, files touched, timestamp.
- Sidebar "MODIFIED FILES" already exists; add a checkpoint count next to it.

Purely additive to `agent_tools` — `revert_last_file_change` becomes `revert_to_checkpoint(undo_stack, n)`.

## 5. Session persistence and resume

This is where the earlier `chat.py` suggestions pay off directly: `ChatSession.save_session`/`load_session` already exist and are transactionally safe. Add to the TUI:

- Auto-save the session to `~/.local/share/clichat/tui/<slug>.json` after every completed turn (cheap — it's just JSON).
- `/resume` — modal listing saved TUI sessions (reuse `inspect_session_file` for metadata), loads messages back into the current `ChatSession` via `load_session`, and restores the sidebar.
- Persist `TaskStore` and `undo_stack` (including diffs) into a sidecar file so rewind survives restarts.

This gives you crash recovery *and* multi-day agent projects.

## 6. Pending-changes review (the Antigravity flow)

Instead of approving each tool call one at a time mid-stream, add an optional **batch review mode**: tool calls that modify files get collected into a pending set, the turn pauses, and the TUI shows a review card (list of files + diffs from `rec.diff_text`) with Allow/Deny per file or all-at-once. This is a different `approval_fn` implementation — the seam already exists, you're just swapping the policy. `/review-mode on|off` toggles it.

## 7. Subagents

Since sessions are mmap'd and constructible via your `session_factory`, spawning a focused subagent is viable even on CPU: `spawn_subagent(prompt)` creates a fresh `ChatSession` on the same model with a narrow system prompt, runs in a worker thread, and streams into a collapsible `ToolCallCard`-style "Subagent" card. Limit concurrency to 1–2 to keep CPU contention sane, and inherit `cancel_event`.

## 8. Small UI polish that sells "program, not chat"

- **Phase + task progress in the header bar** (you already re-render it each turn — add `TaskStore.summary()`).
- **A persistent footer/status line** showing ctx usage (you have the progress bar — mirror it in the footer when sidebar is hidden).
- **Transcript virtualization**: for long agent runs, mount cards lazily or cap rendered cards (e.g. collapse turns older than N into a summary card). Textual handles a few hundred widgets fine, but agent runs generate thousands of tokens across dozens of tool cards.
- **Ctrl+R to regenerate** the last turn (maps to `session.regenerate_last`), which already exists in `chat.py`.

## Suggested build order

1. Task events + Agent Tasks panel + phase in header (biggest feel change, ~1 day)
2. Plan mode (small, high value for coding use)
3. Auto-continue (medium)
4. Checkpoints/rewind modal (medium, builds on existing undo)
5. Auto-save + `/resume` (small once you lean on existing session serialization)
6. Review mode and subagents (nice-to-haves)

The key architectural point: **don't put agent state in `ChatSession`**. Keep it as the model/history layer; add a `AgentState` object (tasks, checkpoints, mode, subagent handles) owned by `ClichatTUI` and passed into `run_agent_turn`. That way the CLI chat mode, batch mode, and TUI all keep working unchanged, and the TUI becomes the first "agent program" frontend rather than a special case.
