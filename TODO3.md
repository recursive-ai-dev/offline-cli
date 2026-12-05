## `chat.py` — ChatSession

1. **Restore RAG / tools / attachments in `load_session`** — this is the most impactful gap I see. `to_dict()` saves branches but *strips* `pending_attachments` from them, and neither save nor load persists `rag_index`, `rag_enabled`, `rag_top_k`, `rag_embed_model`, or `tools_enabled`/`tools_root`. So a saved session quietly loses its RAG setup and queued attachments. All fields already exist on the instance; this is pure serialization work in `to_dict` / `load_session` (with the same validation discipline you already use — validate before mutating `self`).

2. **Add the missing runtime setters** — `_reload()` already accepts `batch_size`, `ubatch_size`, `mlock`, and `numa`, but there are no `set_*` methods and `/set` can't reach them. Four thin wrappers would let users tune batch/NUMA live without a model swap being forced through `set_kv_type`-style paths.

3. **Prompt tokens in `last_stats`** — `_record_stats` only tracks completion tokens. You already tokenize prompts in `_count_messages_tokens`; adding `prompt_tokens` and even a pp/tg split (TTFT vs decode time is already measured) would make `/speed` and `ask --stats` much more useful for benchmarking-adjacent debugging.

4. **Session pinning** — add `pinned: bool` to `to_dict()`, surface it in `inspect_session_file()`, and sort pinned-first in `/load`. Trivial, and composes with the existing tag system.

5. **Near-limit watermark notice** — `_prepare_context_for_chat` only speaks up on overflow. A config-driven threshold (e.g. `ctx_warn_pct = 85`) that sets `last_context_notice` when `used/budget` crosses it would give users earlier warning, printed by the existing `_print_turn_notices` with zero new plumbing.

6. **Branch rename / delete** — `fork_branch`/`switch_branch`/`list_branches` exist but branches can never be renamed or pruned. `rename_branch`/`delete_branch` are small additive methods (delete just needs to refuse the active branch and reparent children).

7. **`to_markdown(include_branches=True)`** — currently exports only the active branch; an optional all-branches export costs a loop over `self.branches`.

8. **Autosave cadence** — the crash-recovery checkpoint in `main.py` writes every turn; a `autosave_every_n_turns` config key would let long sessions persist to their named file periodically via the existing atomic `save_session`.

## `config.py`

1. **New default keys, no new plumbing** — `DEFAULT_SETTINGS` is the single source of truth for what `resolve_runtime_settings` will accept, so adding these makes them configurable everywhere for free:
   - `rag_top_k`, `rag_index` (RAG defaults — currently only reachable via CLI)
   - `tools` (default opt-in state), `tools_root`
   - `image_guidance`, `image_clip_skip`, `image_batch_count` — `guidance` is currently hardcoded to 3.5 in `main.py`, which is exactly the kind of thing config should own
   - `ctx_warn_pct` (to feed idea #5 above)

2. **Warn on unknown config keys** — `_extract_defaults_dict` silently drops keys not in `DEFAULT_SETTINGS`, so a typo like `temperatures = 0.7` fails invisibly. Collecting unknown keys and surfacing them as warnings in `clichat config` (and maybe stderr on load) is a small change with real diagnostic value.

3. **Round out `render_default_config_toml`** — add commented `[rag]` and `[tools]` blocks so `--init` produces a genuinely complete starter file; right now users have to discover those options from `--help`.

## One cross-cutting note

`_normalize_numa` / NUMA normalization logic is effectively duplicated between `chat.py` and `config.py`. Not asking you to remove anything — but having `chat.py` import the canonical version from `config.py` (or vice versa) would prevent the two drifting apart as new modes get added. Optional cleanup, not architecture change.

**Highest value-per-effort from this batch:** #1 (restore RAG/tools/attachments on load — it's a real silent data loss), #2 (missing setters), and config #1 + #2 (unknown-key warnings will save users hours).
