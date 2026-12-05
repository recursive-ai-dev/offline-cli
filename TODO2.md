## Chat / Session (extends `chat.py`)

1. **Conversation pinning / favorites** — sessions already have tags; add a `pinned` flag to the session metadata and show pinned sessions first in `/load`. Purely additive to `inspect_session_file` and `_render_saved_sessions`.
2. **Token budget warnings during conversation** — you already compute token counts in `/tokens`; add an optional config-driven threshold (e.g. `warn_at_pct = 80`) that surfaces a one-line notice in `_print_turn_notices`, right next to the existing context notice.
3. **Draft message editing in `/edit`** — `/edit` already supports inline and prompted replacement; adding an option to write the new content into `$EDITOR` would fit the existing `_handle_edit` flow.
4. **Per-branch tags** — branches exist; tagging branches (bugfix, experiment) would make `/branches` much more useful for long sessions.

## Ask / One-shot (extends `ask`)

5. **`--template-file` / prompt from stdin is there, but add saved prompt shortcuts** — you already have named profiles (`prompts.py`, `@name` resolution in chat). Extend that to `clichat ask`, so `ask "@reviewer" <file>` works. Reuses `resolve_prompt_profile` verbatim.
6. **`--max-tokens` default from config** — `resolved` already flows through `resolve_runtime_settings`; just add `max_tokens` lookup to config defaults like `ctx_size` does.

## RAG (extends `rag.py`)

7. **Hybrid score display / threshold config** — `query_index` already returns mode and results; add `--rag-min-score` and surface it in the existing `[dim]RAG (...)[/dim]` notice.
8. **Incremental reindex** — `build_index` rebuilds whole directories; a `mtime`-based delta update would help large codebases. The index schema in `rag.py` would just need a `file_mtime` column.
9. **RAG citation hover/source snippets in `/history`** — you already format citations; adding the retrieved chunk text to the session JSON is additive and helps `/edit` after RAG turns.

## Bench (extends `bench.py`)

10. **Memory-bandwidth-oriented presets** — a `--quick` flag that runs one ctx/threads combo with `repeats=1` for a fast sanity check, since you already accept comma-separated sweep lists.
11. **Comparative delta view** — when benchmarking 2+ models, printing relative % differences alongside the existing table costs nothing and is very useful.

## Image gen (extends `image_gen.py`)

12. **Prompt history file** — ImageSession keeps in-memory `history`; persisting it to `~/.local/share/clichat/image_history.json` makes `/history` survive restarts.
13. **Style/preset prompts** — same `@profile` mechanism as chat; `--style @anime` mapping to negative prompt + sampler + cfg.

## Robustness / UX (small, contained changes)

14. **Crash recovery already exists** — extend the same atomic-write pattern to RAG indexes during rebuild, so an interrupted `index` never leaves a corrupt DB.
15. **A `/doctor` command** — aggregates: model dir permissions, config parse status, session dir writability, RAG index integrity, recovery snapshot presence. Each check is already a one-liner from existing functions.
16. **Shell completions** — `add_completion=False` is set; shipping a generated completion script would help discoverability without changing runtime code.

## Things I'd deprioritize

- Async/multiprocessing for `bench` sweeps (llama.cpp already saturates cores per process).
- Anything that changes `ChatSession`'s constructor signature — every command funnels through `_build_session_from_settings`, so keep new options flowing through `resolved` settings instead.

The highest value-per-effort ones are **#5 (profiles in ask)**, **#14/#15 (doctor command)**, and **#8 (incremental reindex)** — they reuse existing modules directly.

Want me to sketch the actual implementation for any of these?
