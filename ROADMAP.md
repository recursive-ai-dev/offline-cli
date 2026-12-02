# clichat Roadmap

A time-agnostic roadmap for evolving `clichat` while preserving its core principles: **pure CPU inference**, **zero networking**, **GGUF-first simplicity**, and **clean terminal ergonomics**.

Items are organized by dependency order and impact rather than calendar dates. Scope and ordering may shift based on user feedback and `llama.cpp` / `llama-cpp-python` capabilities.

---

## Guiding Principles

1. **Offline by default** — No network calls, telemetry, or external API dependencies at runtime.
2. **Predictable CPU & RAM usage** — Expose clear levers over memory footprint, context limits, and thread scheduling.
3. **Scriptable & interactive parity** — Features useful in automation belong in `clichat ask`; features useful for exploration belong in `clichat chat`.
4. **Recoverable state** — Never silently corrupt chat history, configuration, or saved sessions on interrupts or model load failures.

---

## Horizon 1: Core Robustness & Inference Control

Foundational improvements to context safety, CPU tuning, configuration, and output formatting.

### Context Window Protection
- [x] **Pre-flight overflow policies**: Check prompt token usage via `count_tokens()` before inference and support configurable policies (`--ctx-policy error|trim|compact`) instead of failing when history exceeds `ctx_size`.
- [x] **Smart history trimming**: Automatically drop oldest non-system turns while preserving `system_prompt` and reserving output headroom (`--max-tokens` or a default reserve).
- [x] **Interactive `/compact`**: Summarize earlier turns locally into a condensed context block using the active model.

### CPU & Memory Performance Tuning
- [x] **Expanded `llama.cpp` runtime flags**: Expose `--threads-batch`, `--batch-size` (`n_batch`), `--ubatch-size` (`n_ubatch`), `--mlock`, `--flash-attn`, and `--numa`.
- [x] **KV cache quantization**: Support `--kv-type` (`f16`, `q8_0`, `q4_0`) so longer context windows fit comfortably in CPU RAM.
- [x] **GGUF inspection (`clichat info` & `/info`)**: Inspect model metadata using `vocab_only=True` (architecture, quantization, training context length `n_ctx_train`, parameter count, embedded chat template, and estimated memory usage at a target `--ctx`).

### Persistent Configuration & Presets
- [x] **User config file**: Support `~/.config/clichat/config.toml` (overridable via CLI flags) for defaults like `model_dir`, `ctx_size`, `threads`, `show_speed`, and preferred sampling settings.
- [x] **Sampling presets**: Add built-in and custom named presets (`--preset precise|balanced|creative|coding` and `/preset`) bundling `temperature`, `top_p`, `top_k`, `min_p`, and `repeat_penalty`.

### Terminal Output & Input Polish
- [x] **Optional Markdown streaming**: Add `--markdown` and `/markdown [on|off]` in `chat` mode using Rich live Markdown/code-block rendering while keeping `ask` plain-text by default.
- [x] **Tab completion**: Add `readline` completion (or optional `prompt_toolkit` backend) for slash commands, `/set` keys, model selectors, saved session names, and file paths.
- [x] **Seamless multi-line editing**: Support bracketed paste and keybindings for multi-line composition directly in the main prompt without explicitly entering `/multiline`.

---

## Horizon 2: Scripting Power & Conversation Workflows

Making `clichat` a first-class Unix tool and a flexible local workbench.

### Unix Composability in `ask`
- [x] **Stdin & file context**: Support piped input (`cat app.log | clichat ask "Find errors"`) and explicit context attachments (`--file path` / multiple files).
- [x] **Structured & constrained outputs**: Expose `--stop` sequences, `--json` mode, and `--grammar <gbnf_path>` / `--json-schema <path>` via `llama.cpp` grammars for deterministic downstream scripts.
- [x] **Metadata & exit codes**: Optional `--stats` on `stderr` in `ask` mode and consistent non-zero exit codes for scripted pipelines.

### Conversation Branching & Editing
- [x] **Message editing & replay**: Add `/edit <index>` to revise an earlier user or assistant message and regenerate downstream turns.
- [x] **Conversation forks**: Support `/fork <name>`, `/branches`, and `/switch <name>` stored within session files so users can explore alternative answers without losing the original thread.
- [x] **Session search & metadata**: Store timestamps, tags, and model names in session JSON; enhance `/load` with previews and filtering.

### Prompt & Character Library
- [x] **Named prompt profiles**: Discover reusable system/character prompts from `~/.local/share/clichat/prompts/` via `--system @name`, `--char @name`, `/system @name`, and `/char @name`.
- [x] **Structured card formats**: Support YAML/Markdown frontmatter and community JSON character card fields (mapping default system prompt, persona, greeting, and recommended sampling params).
- [x] **Inline file injection**: Support `@path/to/file` or `/attach <path>` in chat turns to pull local files/snippets into the current message cleanly.

---

## Horizon 3: Local Retrieval, Benchmarking & Tooling

High-leverage local capabilities that maintain the strict zero-network guarantee.

### Offline Local RAG (Zero-Network Knowledge Base)
- [x] **Local embedding & hybrid index**: Build local file/directory indexes (`.md`, `.txt`, source code) using `llama.cpp` embedding mode (`embedding=True`) paired with local SQLite FTS + vector similarity in `~/.local/share/clichat/indexes/`.
- [x] **Interactive & CLI retrieval**: Add `/index <dir>`, `/rag [on|off]`, and `clichat ask --index <name>` with inline source citations.

### Opt-In Local Tool Calling
- [x] **Sandboxed local tools**: For models with tool-capable chat templates, support opt-in local tools (`--tools`, e.g., read-only file search/read, math evaluation) gated by explicit per-call user approval before execution.

### Benchmarking & Batch Evaluation
- [x] **`clichat bench`**: Measure prompt-processing (`pp tok/s`), generation (`tg tok/s`), TTFT, and peak memory across models, thread counts, and context sizes on the local machine.
- [x] **`clichat batch`**: Process `.jsonl` / `.csv` prompt datasets offline with fixed seeds and structured output for reproducible prompt and quantization comparisons.

---

## Cross-Cutting Engineering & Distribution

Ongoing quality and maintenance tracks across all horizons.

- **Automated CI verification**: Run unit tests, `typer.testing.CliRunner` integration tests, `ruff`, static type checks (`mypy` / `pyright`), and package build checks across Linux, macOS, and Windows.
- **Real-GGUF smoke suite**: Optional test target exercising tiny test GGUFs end-to-end (template detection, `count_tokens`, `n_ctx` clamping, KV reload, streaming interrupt).
- **Shell completions & packaging**: Document/generate shell completion scripts (`bash`, `zsh`, `fish`) and keep dependencies minimal so `clichat` remains lightweight to install via `pip`, `pipx`, or `uv`.
