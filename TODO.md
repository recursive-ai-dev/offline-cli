# TODO.md — completed (air-gapped / no-modules hardening pass)

This file originally held structural recommendations derived from a
`dump.zip` manifest (sizes only, no source). Each bullet was audited against
the real code, implemented where it was a genuine gap, and verified where it
was already handled. Status per item below; new coverage lives in
`tests/test_airgap_hardening.py` (12 tests, 225 total passing, ruff clean).

## 1. Harden for No Networking & No Kernel Modules

- [x] **Guard against `CONFIG_NET=n`** — *Verified + closed the gaps.* The
  runtime source contains no `socket`, `urllib.request`, `http.client`, or
  `multiprocessing` usage at all (AST-scanned by
  `test_no_socket_or_multiprocessing_imports_in_src`; the only `urllib` use is
  `urllib.parse.quote` for SQLite URI path quoting in `rag.py`, pure string
  work). The last `multiprocessing` uses (`cpu_count()` in `chat.py` /
  `image_gen.py`) were replaced with socket-free
  `os.sched_getaffinity`/`os.cpu_count()` via `_platform.available_cpu_count()`
  (falls back to 1, never `None`). No `gethostname`/`getfqdn`/`127.0.0.1`/
  `socketpair` anywhere. Caveat, documented in README: the Textual TUI needs a
  working asyncio loop; on a kernel where asyncio cannot start, use the
  classic socket-free REPL (`clichat chat`) — same tools/session machinery.
- [x] **Fail gracefully without `modprobe` / `/proc/modules` / GPU drivers** —
  *Correction to the original assumption:* `info.py` never probed sysfs/procfs
  or GPUs; it is GGUF header inspection with a pure-Python fallback, and
  `n_gpu_layers=0` is hard-coded everywhere. Real gaps closed:
  `bench.read_memory_metrics()` now treats `resource` as optional and wraps
  `getrusage` (missing `/proc` + missing rusage ⇒ zeros, not a crash);
  `info.inspect_gguf`/`probe_gguf_kind`, `rag` embedding, and `_llama_compat`
  now tolerate a missing/unloadable llama.cpp native library (lazy import ⇒
  pure-Python header path still works, FTS-only RAG still works).
- [x] **Hard-lock libraries to offline mode** — `clichat/__init__.py` calls
  `_platform.apply_offline_env_defaults()` before any inference import:
  `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`,
  `SENTENCE_TRANSFORMERS_OFFLINE=1`, `NO_PROXY=*`/`no_proxy=*` (setdefault —
  explicit user settings win). `run_command` children additionally get proxy
  vars (`HTTP_PROXY`/`HTTPS_PROXY`/`ALL_PROXY`/`FTP_PROXY`) and
  loader-injection vars (`LD_*`, `DYLD_*`, …) stripped from the inherited env
  (`agent_tools._tool_run_command`), on top of the existing binary/subcommand
  blocklists and netns wrapping.
- [x] **Strip unreachable tools from the model's context** — *Verified none
  existed* (the registries in `tools.py`/`agent_tools.py` only ever contained
  local filesystem/compute/exec tools; network binaries are blocked in
  `run_command`). Added the requested capability flags anyway:
  `TOOL_CAPABILITIES` / `AGENT_TOOL_CAPABILITIES` (`offline` + `read`/`write`/
  `exec`/`filesystem`/`compute`) and
  `tools.filter_tool_schemas(..., exclude_capabilities=...)` so capability
  classes can be removed from the advertised schemas entirely.
- [~] **Eliminate external runtime dependencies / vendoring** — *Addressed via
  offline artifacts, not in-tree vendoring:* llama.cpp/stable-diffusion native
  wheels are arch/glibc-specific, so vendoring them into the repo would bloat
  it and go stale. Instead: `pip download . -d wheelhouse` +
  `pip install --no-index --find-links wheelhouse clichat` (or
  `./install.sh --wheels`) is documented in README, and lean installs now work
  (`--no-deps` without `textual`/`stable-diffusion-cpp-python`: core commands
  run, TUI exits with a hint — see §4 tiers).

## 2. Optimize Startup Latency, Memory, and Disk I/O

- [x] **Strict lazy loading behind the entry point** — measured on this
  machine: `import clichat.main` 4.0 s → ~0.4 s wall, `clichat --version`
  2.95 s → ~0.4 s, and a fresh `import clichat.main` loads **none** of
  `llama_cpp`, `stable_diffusion_cpp`, `textual`, `numpy`, `clichat.chat`,
  `clichat.bench`, `clichat.tui`, `clichat.image_gen`, `clichat.terminal`
  (asserted by `test_main_import_loads_no_native_libraries`). How:
  `_llama_compat` and `info` lazy-load llama.cpp; `runtime_settings` resolves
  KV/NUMA enums lazily (so `config.py` is stdlib-light again);
  `cli_helpers`/`cli_slash_*`/`session`/`terminal` defer heavy imports to
  call sites (annotations via `TYPE_CHECKING`); `main.py` resolves
  `ChatSession`, `ImageSession`, `inspect_gguf`, `probe_gguf_kind`, bench/rag/
  terminal names through a PEP 562 lazy map + `_lazy()` resolver, so existing
  re-exports and `patch("clichat.main.ChatSession")`-style test interception
  keep working unchanged. Remaining ~0.4 s is Typer+Rich themselves.
- [~] **Isolate heavy workloads in ephemeral workers** — subprocess isolation
  was *not* adopted (it would re-pay multi-second model loads per generation
  and llama.cpp contexts are in-process by design; `bench` already closes each
  session per config). The TODO's stated alternative was implemented instead:
  `ChatSession.close()` and `ImageSession.close()` now call
  `_platform.release_unused_memory()` (`gc.collect()` + glibc
  `malloc_trim(0)`, best-effort/no-op on musl/non-Linux), so model swaps in
  long-lived REPL/TUI processes return heap pages to the OS.
- [x] **Minimize disk churn** — *Verified already correct:* the crash-recovery
  checkpoint is written once per turn (`main.py` after dispatch returns) and
  the TUI autosaves per turn; no per-token atomic rewrites exist in the
  streaming paths. Added the requested bytecode policy: importing `clichat`
  sets `sys.dont_write_bytecode` + `PYTHONDONTWRITEBYTECODE=1` by default
  (`CLICHAT_WRITE_BYTECODE=1` opts back in), so read-only/stick installs do no
  `.pyc` writes.
- [x] **Profile/batch TUI redraws** — `AssistantTurnCard` markdown writes and
  thinking-block updates are now coalesced and rate-limited to ~30 Hz
  (`_TURN_FLUSH_INTERVAL_S`), with the finalize path bypassing the limit and
  flushing any withheld thinking text. The pre-existing event-driven drain
  loop remains (no idle polling).

## 3. Clean Up Packaging and Path Management

- [x] **Relocatable resolution (`CLICHAT_HOME` / XDG)** — new stdlib-only
  `_paths.py`: `CLICHAT_HOME` > `$XDG_DATA_HOME`/`$XDG_CONFIG_HOME` >
  historical defaults, evaluated at call time; per-feature overrides
  (`CLICHAT_CONFIG`, `CLICHAT_MODEL_DIR`, `CLICHAT_PROMPT_DIR`,
  `CLICHAT_INDEX_DIR`, `CLICHAT_TUI_SESSION_DIR`) still win in their getters.
  `main.MODEL_DIR`/`SESSION_DIR`, `config.CONFIG_PATH`, `prompts.PROMPT_DIR`,
  `rag.INDEX_DIR`, and the TUI session dir all resolve through it, with
  byte-identical defaults when no env is set (tests pin this).
  `install.sh`/`update-paths.sh` were **kept deliberately**: they are
  install/USB-stick *sync* tools (documented workflow, covered by
  `tests/test_update_paths.py`), not runtime path patching — runtime code no
  longer needs them to relocate.
- [x] **Clean, reproducible offline artifacts** — added `MANIFEST.in`
  (`global-exclude *.py[cod]`, prune `__pycache__`/egg-info/build dirs).
  Verified by building locally: wheel = 37 files with zero
  `__pycache__`/`*.pyc`/egg-info entries; sdist = 64 entries with zero
  bytecode caches (setuptools' single generated `SOURCES.txt` remains, as
  required for sdist installs). README documents the wheelhouse flow.

## 4. Consolidate Oversized Modules & Feature Tiers

| File | Original target | Outcome |
|---|---|---|
| `tui.py` (74.8 KB) | Split layout/input/streaming | [~] Throttle + lazy isolation done in place; a mechanical widget extraction (`AssistantTurnCard` → `tui_widgets.py`) was deferred — churn/risk outweighs benefit now that the TUI is an optional, lazily-imported module. |
| `main.py` (68.9 KB) | Extract parsing/dispatch/setup | [x] Already largely done before this TODO (`cli_helpers`, `cli_slash_chat/session/image`, `session`); this pass additionally removed all heavy top-level imports (PEP 562 lazy map). Remaining bulk is Typer command bodies. |
| `tools.py` + `agent_tools.py` (93.6 KB) | Single registry + capability flags | [~] Capability unification done (`TOOL_CAPABILITIES`/`AGENT_TOOL_CAPABILITIES` + `filter_tool_schemas`); the files stay separate on purpose — read-only sandboxed tools vs. coding-agent tools with undo/netns policy are different trust domains, and merging would not change behavior. |
| `chat.py` + `cli_slash_chat.py` (95.4 KB) | Separate core loop from slash handlers | [x] Already done before this TODO (`chat_templates.py`, `context_window.py`, `session_store.py`, `tool_loop.py`, `cli_slash_*`); this pass lightened their import graphs. |
| `info.py` (46.6 KB) | Split static diagnostics from probes | [~] Deferred as a file split (a `gguf_header.py` extraction is mechanical); the *goal* was met instead — native/llama probes are now isolated and optional, pure-Python header inspection is the always-available path. |
| `parsers.py` + `cli_helpers.py` (83.5 KB) | Audit overlap | [x] Audited: no overlap — `parsers.py` is stream/tool-call parsing, `cli_helpers.py` is CLI settings/builders/rendering. |

- [x] **Feature tiers** — achieved through lazy/tolerant imports rather than
  compile-out flags: lean core (`chat`/`ask`/`list`/`config`/`info`
  header-only) works without `textual` or `stable-diffusion-cpp-python`;
  `tui`/`imagine` degrade with a clear message instead of an import traceback.
  `pyproject.toml` gained a `tui` extra documenting that tier.

## Verification

- `.venv/bin/python -m pytest -q` — **225 passed** (213 pre-existing + 12 new
  in `tests/test_airgap_hardening.py`), `.venv/bin/ruff check src tests` —
  **0 errors**, `.venv/bin/python -m pip check` — clean.
- Startup: `import clichat.main` ~0.4 s (was ~4.0 s cold / 2.0 s importtime
  cumulative); `clichat --version` ~0.4 s (was ~3.0 s); native libs absent
  from `sys.modules` after main import until actually needed.
- Artifacts: wheel and sdist built locally contain no `__pycache__`, `*.pyc`,
  or egg-info payloads (see §3).
- Live entry points: `clichat --version`, `--help`, `list`, `config --path`
  all exercised.

## Final polish pass (2026-12-15) — addendum

- RAG chunker de-duplicates identical ranges (blank-trim + overlap rewind
  could re-emit the same chunk). `get_git_branch` resolves worktree/submodule
  `.git` pointer files in pure Python and sanitizes the fallback subprocess
  env. All production `assert`s replaced with explicit guards (`python -O`
  safe). In-memory `md5` fingerprints → `sha256`. Version single-sourced
  from `clichat.__version__`. Details in CHANGELOG.md.
- Verification: **297 passed** (225 + 12 new in `tests/test_final_polish.py` +
  concurrent pass-2 tests, also green under `python -O`), ruff clean, `pip check` clean,
  `pip-audit` — no known vulnerabilities; wheel/sdist rebuild clean;
  editable reinstall + `clichat --version/--help/list` smoke-tested.

## Second production polish pass (2026-12-15) — closing record

Three independent logic-chain audits (CLI/chat/tools, RAG/bench/image,
packaging/config/sessions) plus a recursive re-sweep of the anchor
(`main.py`) and the top chains. Implemented: KeyboardInterrupt-safe
tool-turn rollback; malformed text tool-call args → `args_error`; tool-loop
empty-finalize stop-note; crash-checkpoint fingerprinting (no redundant
rewrites); single prompt-token counting; bounded `ask` stdin/grammar/schema
reads; pre-load `--tools-root` validation; stale config `rag_embed_model`
tolerance; agent undo retention + `.git` revert guard; bench/batch
per-model failure isolation with streamed, validated, capped datasets;
image parameter upper bounds + non-clobbering exclusive outputs; RAG
corrupt-vector/DB tolerance + embedding bisection + `top_k` cap; GGUF
header bounds; session semantic pre-validation with `.bak` recovery +
version/branch/model/tools_root load gates; config/preset/card range
validation; dependency upper bounds + declared PyYAML; version
single-sourcing; atomic-write mode/symlink preservation; call-time paths;
native-free terminal completion; case-insensitive `.GGUF` discovery;
deterministic prompt profiles; `install.sh` venv probe + native-failure
exit; `update-paths.sh` USB-transport + post-mount verification and
full top-level-file checking. 63 new tests in
`tests/test_polish_pass2.py`. Full detail in ROADMAP.md H8 and CHANGELOG.md.

- Verification: **300 passed** (225 base + 12 final-polish + 63 pass-2),
  ruff clean, `pip check` clean, `pip-audit` — only the known transitive
  `diskcache` finding (no fix release; unreachable from clichat);
  wheel (37 files) + sdist (67 entries) rebuild leak-free; live
  `--version/--help/list/config --path` smoke-tested; `import clichat.main`
  loads no native libraries.
- Deliberately deferred (see ROADMAP H8): streaming RAG build into SQLite
  in bounded batches; SD-to-extra-only packaging; session-file size caps;
  embedding-model instance caching. Long-line chunk splitting was
  evaluated and reverted — it breaks the chunker's unique-range invariant
  (`tests/test_final_polish.py`).
