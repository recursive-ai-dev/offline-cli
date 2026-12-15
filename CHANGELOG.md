# Changelog

## 0.1.0 (unreleased polish pass)
- Polished logic chains (chat, agent tools, RAG, image gen, TUI): efficiency, robustness, responsive TUI and image progress.
- Air-gap hardening (no socket/multiprocessing; see TODO.md).
- Packaging: pyproject/MANIFEST refreshed; wheel builds cleanly.
- Verified: 225 tests pass, ruff clean, `pip check` clean.

## Second production polish pass (2026-12-15)
- KeyboardInterrupt-safe tool-turn rollback; malformed text tool-call args surface as `args_error` fed back to the model; tool-loop empty-finalize stop-note; agent undo retains its record on failure (`.git` guard on revert).
- Efficiency: crash-recovery checkpoint fingerprinting (no redundant full-session rewrites); prompt tokens counted once per turn.
- Bounded `ask` stdin/grammar/schema reads (4 MiB); pre-load `--tools-root` validation; stale config `rag_embed_model` no longer blocks plain chat; image parameter upper bounds + truly non-clobbering outputs.
- Bench/batch per-model failure isolation (error rows/records, sweep continues); streamed + validated batch datasets with size/row caps; honest process-peak RSS labeling.
- RAG corrupt-vector/DB tolerance, embedding bisection, `top_k` cap; GGUF header hardening.
- Session semantic pre-validation with `.bak` recovery (version/roles/branches), load-time gates for model path and `tools_root`; config/preset/card range validation at load.
- Packaging: dependency upper bounds everywhere, declared PyYAML, single-sourced version, atomic-write mode/symlink preservation, call-time paths, native-free REPL completion, safer `install.sh`/`update-paths.sh`.
- Verified: 300 tests pass, ruff clean, `pip check` clean; wheel + sdist leak-free. Full detail in ROADMAP H8.

## Final polish pass (2026-12-15)
- **RAG chunking**: `chunk_text_with_lines` no longer re-emits an identical
  chunk when blank-line trimming + overlap rewind reproduce the same range —
  duplicate chunks wasted embedding/index space and produced duplicate
  citations.
- **`get_git_branch` (worktrees/submodules)**: resolves the `.git` pointer
  file (`gitdir: <path>`, absolute or relative) and reads that gitdir's
  `HEAD` in pure Python — no subprocess fork on TUI refreshes (20 calls:
  ~54 ms → ~2 ms) — and the `git` fallback now runs under a sanitized env
  (loader/proxy/config vars and gitdir-redirection vars such as `GIT_DIR`
  stripped), so a polluted parent env can no longer break or misdirect it.
- **Production `assert`s removed** (chat stream, tool loop, image load,
  edit-file, session payload, REPL loop): replaced with explicit
  `RuntimeError`/graceful-exit guards so behaviour is identical under
  `python -O` (asserts previously vanished, deferring to obscure crashes).
- **Hash fingerprints**: in-memory-only `md5` uses (tool-loop outcome
  hashes, message-token cache key) switched to `sha256` — same truncated
  fingerprints, no insecure-hash audit noise, no FIPS-mode failure. The
  TUI workspace slug deliberately keeps `sha1`: changing it would orphan
  existing per-workspace autosave files.
- **Packaging**: version single-sourced from `clichat.__version__`
  (setuptools dynamic attr); wheel + sdist verified clean (37 wheel files,
  version resolves from both, editable install works offline).
- Also reviewed and verified in the same tree: prompt-token hint passthrough
  (no double tokenization), crash-checkpoint fingerprint (skips redundant
  fsync rewrites on no-op REPL iterations), fail-fast `--tools-root`
  validation before model load, bounded piped-stdin/grammar reads in `ask`,
  fd-ownership fix in file search, `Ctrl-C` rollback in tool loops,
  symlink/mode-preserving atomic writes, ASCII-only digit parsing.
- Verified: 297 tests pass (incl. 12 new in `tests/test_final_polish.py`,
  also under `python -O`, plus concurrent pass-2 coverage), ruff clean, `pip check` clean.

## Audit (follow-up)
- `pip-audit` re-run 2026-12-15: **no known vulnerabilities found** in the
  venv. (Earlier finding — transitive `diskcache 5.6.3` PYSEC-2026-2447 via
  llama-cpp-python, unreachable as clichat never imports it or enables
  llama's disk cache — no longer reported against the current env; keep
  re-checking on dependency updates.)

## tui.py sweep
- Narrowed three widget-lookup `except Exception` guards to `NoMatches` so real bugs are no longer swallowed. Remaining broad catches are intentional cleanup/defensive paths.

## image_gen.py sweep
- Deduplicated the auto-named output path logic in `_resolve_output_targets` (identical behaviour). Reviewed progress-callback locking, atomic saves, model reload rollback: no defects found.
