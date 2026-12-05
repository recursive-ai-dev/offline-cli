# TODO5.md — `clichat` Architecture, Modularization & Release Hygiene

## 1. Repository & Packaging Hygiene (Immediate)
- [ ] **Purge build artifacts from source control / release archives:** Remove `build/`, `src/clichat.egg-info/`, root `clichat.egg-info/`, and `__pycache__/` (`*.cpython-314*.pyc`) via `.gitignore` and `.dockerignore` / build scripts.
- [ ] **Resolve dual `.egg-info` metadata drift:** Notice `src/clichat.egg-info/PKG-INFO` (14,661 bytes, `requires.txt` 220 bytes) vs. root `clichat.egg-info/PKG-INFO` (3,342 bytes, `requires.txt` 108 bytes). Standardize on `src/` layout exclusively in `pyproject.toml`.
- [ ] **Verify root `clichat` wrapper script (308 bytes):** Confirm whether this standalone entrypoint duplicates `[project.scripts]` in `pyproject.toml` and deprecate if redundant.
- [ ] **Consolidate active task trackers:** Archive or merge `TODO2.md`, `TODO3.md`, `TODO4.md`, and `TODO-NOW.md` (28 KB) into `ROADMAP.md` and `TODO5.md` so active engineering priorities have a single source of truth.

## 2. Monolith Decomposition (`main.py` & `chat.py`)
- [ ] **Break up `src/clichat/main.py` (~171 KB):** Extract CLI argument parsing, slash-command dispatch handlers, session lifecycle management, and startup/model-loading orchestration into dedicated modules (e.g., `cli.py`, `commands.py`, `session.py`).
- [ ] **Decompose `src/clichat/chat.py` (~106 KB):** Separate streaming token loops, context-window/history pruning, system prompt assembly, and tool-call execution hooks from core inference state.
- [ ] **Audit `tools.py` (51 KB) vs. `agent_tools.py` (43 KB):** Deduplicate overlapping tool schemas, sandboxing/validation wrappers, and execution dispatch between interactive chat tools and autonomous `agent_runner.py` (21 KB).
- [ ] **Split `info.py` (45 KB) and `tui.py` (41 KB):** Isolate system/hardware diagnostics and model metadata inspection (`info.py`) from terminal rendering widgets and layout state (`tui.py` / `terminal.py`).

## 3. Core Subsystem Hardening & Performance
- [ ] **Inference & Compatibility Layer (`_llama_compat.py`, `models.py`, `bench.py`):**
  - [ ] Audit fallback paths and version shims in `_llama_compat.py` (15 KB) against current `llama-cpp-python` / local GGUF runtime APIs.
  - [ ] Standardize atomic state persistence via `_atomic.py` across config writes (`config.py`), chat history, and RAG index updates (`rag.py`).
- [ ] **RAG & Local Retrieval (`rag.py`, 27 KB):**
  - [ ] Benchmark chunking, embedding/lexical indexing, and context injection latency on large local repositories.
  - [ ] Enforce strict file-size, binary-file, and path-traversal guards during directory ingestion.
- [ ] **Agent Loop & Output Parsing (`agent_runner.py`, `parsers.py`):**
  - [ ] Harden `parsers.py` (23 KB) against malformed tool-call JSON/XML blocks, partial streaming tags, and reasoning-token leakage.
  - [ ] Add iteration caps, loop-detection heuristics, and deterministic error recovery in `agent_runner.py`.
- [ ] **Local Image Generation (`image_gen.py`, 29 KB):**
  - [ ] Verify VRAM/RAM offloading and model teardown so image generation does not starve active LLM context memory.

## 4. Test Suite Expansion & CI Enforcement
- [ ] **Add targeted unit tests for underserved modules:** Current tests cover `commands`, `agent_tui`, `image_gguf`, `reliability_milestone`, and `roadmap_features`/`horizon2`/`horizon3`, but lack dedicated suites for `rag.py`, `parsers.py`, `_atomic.py`, `_llama_compat.py`, and `bench.py`.
- [ ] **Add regression tests for `main.py` / `chat.py` refactoring:** Lock down CLI flags, slash commands, and streaming tool-call roundtrips before splitting the monoliths.
