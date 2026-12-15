# Changelog

## 0.1.0 (unreleased polish pass)
- Polished logic chains (chat, agent tools, RAG, image gen, TUI): efficiency, robustness, responsive TUI and image progress.
- Air-gap hardening (no socket/multiprocessing; see TODO.md).
- Packaging: pyproject/MANIFEST refreshed; wheel builds cleanly.
- Verified: 225 tests pass, ruff clean, `pip check` clean.

## Audit (follow-up)
- `pip-audit`: only finding is transitive `diskcache 5.6.3` (PYSEC-2026-2447, no fixed release), pulled in by llama-cpp-python. clichat does not import it or enable llama's disk cache, so it is not reachable; revisit when a fix ships.
- All other installed packages: no known vulnerabilities.

## tui.py sweep
- Narrowed three widget-lookup `except Exception` guards to `NoMatches` so real bugs are no longer swallowed. Remaining broad catches are intentional cleanup/defensive paths.

## image_gen.py sweep
- Deduplicated the auto-named output path logic in `_resolve_output_targets` (identical behaviour). Reviewed progress-callback locking, atomic saves, model reload rollback: no defects found.
