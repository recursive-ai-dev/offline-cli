# clichat

Local LLM chat CLI — runs GGUF models from `~/Downloads` purely on CPU, no networking required.

## Features

- **Pure CPU inference** — Uses `llama.cpp` (`n_gpu_layers=0`) for LLMs and `stable-diffusion.cpp` on CPU for diffusion image GGUFs, no GPU needed
- **No networking** — No downloads, no API calls, no loopback connections
- **OpenCode / Claude Code style TUI (`clichat` / `clichat tui`)** — Full-screen Textual interface with streaming Markdown, collapsible thinking blocks (`<think>` / Gemma 4 channels), approval-gated coding tools (`read_file`, `write_file`, `edit_file`, `list_files`, `search_files`, `run_command`, `calc`) with diff previews, `/undo`, `@file` attachments, and a live context/model sidebar
- **Recursive GGUF discovery & inspection** — Scans `~/Downloads` (or `--model-dir`), classifies text vs image-generation GGUFs (`SD 1.x`, `SD 2.x`, `SDXL`, `FLUX`, `SD3`, etc.), and estimates RAM via `vocab_only=True` or pure-Python header parsing
- **Context window protection** — Pre-flight token counting with `error`, `trim`, or `compact` overflow policies and local `/compact` summarization
- **CPU & KV cache tuning** — `--threads-batch`, `--batch-size`, `--ubatch-size`, `--kv-type` (`f16`, `q8_0`, `q4_0`), `--mlock`, `--flash-attn`, and `--numa`
- **Persistent config & presets** — `~/.config/clichat/config.toml` defaults + built-in (`precise`, `balanced`, `creative`, `coding`) and custom presets
- **Interactive REPL** — Tab completion, bracketed paste & `Alt+Enter` multi-line editing, optional live Markdown streaming, message editing (`/edit`), conversation forks (`/fork`, `/switch`), session tags & search (`/load`), prompt/character cards (`@name`), inline `@file` / `/attach` injection, offline RAG (`/index`, `/rag`), and approval-gated local tools (`/tools`) whose exchanges persist (bounded) into session history so later turns remember what the tools did
- **Offline RAG, Benchmarking & Batch Eval** — Hybrid SQLite FTS5 + `llama.cpp` embedding indexes (`clichat index`), CPU sweeps (`clichat bench`), and reproducible `.jsonl`/`.csv` dataset runs (`clichat batch`)
- **Offline image generation (`imagine` & auto-routing)** — When `clichat` picks up an image-gen GGUF (in `list`, `info`, `chat`, `ask`, or `imagine`), generates images locally on CPU with zero network calls (supports full checkpoints and standalone UNet/DiT GGUFs with local `--vae`/`--clip-l`/`--clip-g`/`--t5xxl`)
- **Unix-composable `ask`** — Piped `stdin`, `--file` context, `--stop`, `--json`, `--grammar`, `--json-schema`, `--stats` on `stderr`

## Installation

```bash
pip install -e .
```

Or install with pipx for isolated environment:

```bash
pipx install -e .
```

Or use the bundled updater script — creates/updates `.venv`, pulls the repo,
optionally rebuilds `llama-cpp-python`/`stable-diffusion-cpp-python` from source
with native CPU flags, installs clichat editable (+ dev extras), regenerates
shell completions, symlinks `.venv/bin/clichat` into `~/.local/bin/clichat` (so
bare `clichat` works in a fresh shell; `~/.local/bin` must be on your `PATH`),
and prints a health report. On an already-installed airgapped machine (e.g.
booted from the USB stick) `./install.sh --no-pull --skip-native` re-runs fully
offline — pip-upgrade failures are non-fatal and the editable reinstall uses
the venv’s local build deps — and `./update-paths.sh` from the host is how the
stick copies normally receive new code:

```bash
./install.sh            # update everything (clichat only)
./install.sh --check    # version/health report only, changes nothing
./install.sh --help     # options: --wheels, --no-dev, --test, --with-system, …
```

With clichat also installed on a USB stick (a `~/clitool` clone plus the
`/opt/clichat` install behind `/usr/local/bin/clichat`), `./update-paths.sh`
syncs this repo to every copy on the stick — `src/` plus top-level project
files, venvs untouched, each target's `src/` backed up first. It works from
the host with the stick plugged in (`--mount` mounts it if needed) or booted
from the stick, and fully offline:

```bash
./update-paths.sh --check --mount   # report which copies are stale
./update-paths.sh --apply --mount   # update them all
```

### Air-gapped & relocatable installs

clichat is built for machines with **no networking** (including kernels built
with `CONFIG_NET=n`) and **no loadable kernel modules**:

- **Zero socket code** — the runtime source contains no `socket`,
  `urllib.request`, `http.client`, or `multiprocessing` usage; CPU counts come
  from `os.sched_getaffinity`/`os.cpu_count()` with a `1`-core fallback, and
  memory probes (`/proc/self/status`, `getrusage`) degrade to `0` instead of
  crashing when procfs or rusage is unavailable.
- **Offline hard-lock** — importing `clichat` sets `HF_HUB_OFFLINE=1`,
  `TRANSFORMERS_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`, `NO_PROXY=*` (existing
  user values win) and disables `.pyc` writes (`CLICHAT_WRITE_BYTECODE=1`
  opts back in), so no code path attempts DNS, version checks, or downloads.
  `run_command` children additionally have proxy/loader-injection env vars
  stripped and run under a network namespace where available.
- **No network tools are ever advertised** — every tool schema carries a
  capability set (`offline` + `filesystem`/`compute`/`exec`/`read`/`write`);
  `clichat.tools.filter_tool_schemas(..., exclude_capabilities={"exec"})`
  strips capability classes from the model's context entirely.
- **Lazy native imports** — `clichat --help`, `--version`, `list`, and
  `config` never load llama.cpp/stable-diffusion.cpp/Textual; those load only
  when the subcommand that needs them runs. A lean `--no-deps` install without
  `textual`/`stable-diffusion-cpp-python` still supports `chat`/`ask`/`list`
  (the TUI command then exits with a hint instead of a traceback), and GGUF
  header inspection works even if the llama.cpp native library is missing.
- **Relocatable state** — no path-patching scripts are needed at runtime:

  | Var | Effect |
  |---|---|
  | `CLICHAT_HOME` | Root for sessions/prompts/indexes/tui + `config.toml` (+ `models/` when present) |
  | `XDG_DATA_HOME` / `XDG_CONFIG_HOME` | Standard XDG roots (default `~/.local/share`, `~/.config`) |
  | `CLICHAT_CONFIG` | Explicit config *file* path |
  | `CLICHAT_MODEL_DIR` | GGUF discovery directory (beats `~/Downloads`) |
  | `CLICHAT_PROMPT_DIR`, `CLICHAT_INDEX_DIR`, `CLICHAT_TUI_SESSION_DIR` | Per-feature directory overrides |
  | `CLICHAT_WRITE_BYTECODE=1` | Re-enable `.pyc` writes on the target filesystem |

  With none of these set, all paths are exactly the historical defaults.
  `install.sh`/`update-paths.sh` remain only as install/USB-stick sync tools.

- **Offline release artifacts** — build a wheelhouse on a connected machine
  (`pip download . -d wheelhouse` plus its dependencies, or
  `./install.sh --wheels`), then install on the target with
  `pip install --no-index --find-links wheelhouse clichat`. Source
  distributions exclude `__pycache__`, `*.pyc`, and local build trees
  (see `MANIFEST.in`; setuptools' generated `src/clichat.egg-info/SOURCES.txt`
  stub is the sole exception); wheels contain only the `clichat` package.
  The package version is single-sourced from `clichat.__version__`.

Note: the Textual TUI needs a working asyncio loop; on a `CONFIG_NET=n`
kernel where asyncio cannot start, use the classic socket-free REPL
(`clichat chat`), which shares the same tools/session machinery.

## Usage

### 1. Download a GGUF model

Download any GGUF model to `~/Downloads` (top-level or in a subdirectory). Good sources:
- [TheBloke on Hugging Face](https://huggingface.co/TheBloke)
- [bartowski on Hugging Face](https://huggingface.co/bartowski) (newer, better quantizations)

Example:
```bash
# Using hf (if installed)
hf download bartowski/Llama-3.2-3B-Instruct-GGUF --local-dir ~/Downloads/Llama-3.2-3B-Instruct-GGUF

# Or manually download .gguf file to ~/Downloads
```

### 2. List & inspect available models

```bash
clichat list
clichat list --model-dir /path/to/models

# Inspect metadata, training context, embedded chat template & RAM estimate
clichat info
clichat info 1 --ctx 8192 --kv-type q8_0 --template
```

### 3. Start the offline coding-agent TUI (`clichat`)

```bash
clichat                             # Full-screen OpenCode-style TUI
clichat tui 2 --ctx 8192            # Launch TUI with a specific model & context
clichat code --auto-approve         # Alias with auto-accepted file tools (run_command still prompts)
```

TUI shortcuts: `Ctrl+M` switch model, `Ctrl+B` sidebar, `Ctrl+A` auto-accept file tools, `Ctrl+T` thinking blocks, `Ctrl+C` stop/exit, `Shift+Enter` / `Alt+Enter` / `Ctrl+J` newline. The layout adapts automatically to narrow terminals (hiding the sidebar below 80 columns and tiering its width at 80/110/150 columns; manual `Ctrl+B` toggles stick across resizes). Typing `/` in the composer opens slash-command suggestions (↑/↓ + Tab/Enter to complete, Esc to dismiss). The TUI autosaves the session after every turn to `~/.local/share/clichat/tui/<workspace>.json` (override with `CLICHAT_TUI_SESSION_DIR`); `/resume` reopens those snapshots in a picker (file-change undo history is not restored across sessions). TUI commands: `/help`, `/model`, `/auto`, `/think`, `/sidebar`, `/compact`, `/clear`, `/undo`, `/diff`, `/resume`, `/exit`.

### 4. Start classic inline REPL (`chat`)

```bash
clichat chat                        # Interactive model selection
clichat chat 1                      # Use model #1 from list
clichat chat model.gguf             # Use specific model by filename
clichat chat /path/to/model.gguf    # Use explicit path to a GGUF file
clichat chat --markdown --preset coding --kv-type q8_0 --ctx 8192
```

### 5. Single-shot Unix-composable prompts (`ask`)

Model output is printed cleanly to `stdout`, while diagnostics and `--stats` go to `stderr`:

```bash
clichat ask "Explain quantum computing in simple terms"
clichat ask -m 2 -s "Be concise." "Write a Python function for fibonacci"
clichat ask --max-tokens 256 "Summarize REST vs GraphQL" > summary.txt

# Pipe stdin and attach local files
cat app.log | clichat ask "List the top errors"
clichat ask -f src/app.py -f tests/test_app.py "Identify edge cases"

# Constrained structured output for scripts
clichat ask --json --preset precise --stats "Return {status, count} for: ok ok fail"
clichat ask --json-schema ./schema.json "Extract entities from: ..."
clichat ask --grammar ./reply.gbnf --stop "\n" "Answer yes or no"
```

Piped stdin and `--grammar`/`--json-schema` files are read through the same 4 MiB bounded, UTF-8-checked reader as `--file` attachments — an oversize or binary pipe exits cleanly with an error instead of consuming unbounded memory.

### 6. Persistent Configuration & Presets

Create and inspect `~/.config/clichat/config.toml` (override path via `CLICHAT_CONFIG`; unknown keys produce a startup warning):

```bash
clichat config --init
clichat config
```

Example `config.toml`:
```toml
ctx_size = 8192
ctx_policy = "trim"
ctx_warn_pct = 85
kv_type = "q8_0"
preset = "balanced"
markdown = true
show_speed = true

[presets.story]
temperature = 0.95
top_k = 60
min_p = 0.02
repeat_penalty = 1.15
```

CLI flags always override `config.toml` and presets. Config, preset, and prompt-card sampling values are range- and finiteness-checked at load (e.g. `temperature` 0–2, `top_p`/`min_p` 0–1, positive `ctx_size`, `ubatch_size ≤ batch_size`, valid `ctx_policy`/`kv_type`): an invalid value fails with a `Config '<key>' ...` error naming the key instead of exploding later or being silently clamped.

## Interactive Commands

| Command | Description |
|---------|-------------|
| `/help`, `/h` | Show help |
| `/exit`, `/quit`, `/q` | Exit chat |
| `/multiline`, `/ml` | Enter multi-line input (`/end` or Ctrl+D to send, `/cancel` to abort) |
| `//text` | Send a literal message starting with `/` |
| `/history [n]` | Show conversation history (or last `n` messages) |
| `/edit [--replay\|--truncate] <idx> [text]` | Edit message `#idx` and regenerate/replay downstream turns |
| `/undo`, `/back [n]` | Remove last `n` turns (default `1`) |
| `/regen`, `/retry` | Regenerate the last assistant response |
| `/compact [all\|focus]` | Summarize earlier turns locally into a compact context block |
| `/fork <name>` | Fork the current conversation into a named branch |
| `/branches` | List all branches stored in the active session |
| `/switch <name>` | Switch to another branch in the active session |
| `/branch-rename <old> <new>` | Rename a conversation branch |
| `/branch-delete <name>` | Delete a non-active conversation branch |
| `/clear` | Clear conversation history |
| `/prompts` | List named prompt/character profiles in `~/.local/share/clichat/prompts` |
| `/system [@name\|prompt\|clear]` | Set, load `@profile`, view, or clear top-level system prompt |
| `/char [@name\|prompt\|clear]` | Set, load `@profile`, view, or clear character prompt |
| `/charfile <path>` | Load plain text, YAML/Markdown frontmatter, or JSON character card |
| `/attach <path[:start-end]\|clear>` | Attach local file/snippet to the next turn (or use `@path` inline) |
| `/index <dir\|list\|rm>` | Build, list, or remove local RAG knowledge indexes |
| `/rag [on\|off\|index]` | View, toggle, or switch active local RAG index |
| `/tools [on\|off]` | Toggle sandboxed local tools (per-call approval required) |
| `/model [num\|name]` | List models or switch model mid-chat |
| `/info [model\|template]` | Inspect GGUF metadata, template, and RAM estimate |
| `/context [size\|+n\|-n]` | Show, extend, or shorten context size and reload model |
| `/ctx-policy [mode]` | View or set overflow policy (`error`, `trim`, `compact`) |
| `/tokens`, `/usage` | Show token usage vs context window |
| `/params` | Show current sampling and session parameters |
| `/preset [name]` | List or apply sampling presets (`precise`, `balanced`, `creative`, `coding`, custom) |
| `/set <param> <value>` | Set `temp`, `top_p`, `top_k`, `min_p`, `rp`, `max_tokens`, `seed`, `threads`, `threads_batch`, `batch_size`, `ubatch_size`, `kv_type`, `mlock`, `numa`, `ctx_policy`, `ctx_warn_pct`, `markdown`, `speed`, or `chat_format` |
| `/markdown [on\|off]`, `/md` | Toggle Rich live Markdown rendering |
| `/speed [on\|off]`, `/stats` | Toggle or display generation speed (`tok/s`, TTFT) |
| `/tag [tags...\|rm\|clear]` | View or update session tags |
| `/pin` | Pin or unpin the active session (pinned sessions sort first in `/load`) |
| `/save <name\|path>` | Save session JSON (including branches/metadata) or export `.md` |
| `/load [name\|search <q>\|tag:<t>]` | List with previews, search/filter, or restore saved sessions |
| `/recover [discard]` | Restore or discard the crash-recovery checkpoint |

Main prompt shortcuts: `Tab` completes commands, `/set` keys, presets, models, branches, `@profiles`, sessions, and file paths; `Alt+Enter`, trailing `\`, unclosed ```` ``` ```` fences, and bracketed paste allow direct multi-line input.

### 7. Prompt & Character Cards and Inline Attachments

Place reusable `.md`, `.txt`, `.yaml`, or `.json` (including V1/V2 character cards) profiles in `~/.local/share/clichat/prompts/` (or `$CLICHAT_PROMPT_DIR`), then load them with `--system @name`, `--char @name`, `/system @name`, or `/char @name`. Card sampling settings apply automatically unless overridden by CLI flags.

During chat, pull local files or line slices directly into your turn:
- Inline: `Review @src/app.py:10-40 for race conditions`
- Queued: `/attach logs/error.log:1-80` then send your prompt

### 8. Offline Local RAG, Sandboxed Tools, Benchmarking & Batch Eval

```bash
# Build a local hybrid index (SQLite FTS5 + llama.cpp embedding=True)
clichat index ./docs --name docs
clichat ask --index docs "How are sessions saved?"

# Opt-in read-only local tools (requires per-call confirmation)
clichat chat --tools --tools-root .
clichat ask --tools --tools-root . "Find TODOs in clichat/"

# Benchmark CPU pp/tg speed, TTFT, and peak RSS across ctx & threads
# (one unloadable model/config yields an error row; the sweep continues.
# "Peak RSS (proc.)" is the process high-water mark; per-row rss_delta_bytes
# in --json-out is the per-config delta.)
clichat bench 1 --ctx 2048,4096 --threads 4,8 --json-out bench.json

# Run reproducible dataset evaluation across models/quantizations
clichat batch eval.jsonl -m model-q4.gguf -m model-q8.gguf --seed 42 -o out.jsonl
```

### 9. Offline Image Generation (Image-Gen GGUFs)

When `clichat` discovers an image-generation GGUF (such as SD 1.x/2.x, SDXL, SD3, or FLUX GGUFs), `clichat list` and `clichat info` classify it automatically, and `imagine`, `chat`, and `ask` run it locally on CPU via `stable-diffusion.cpp` with zero networking:

```bash
# Single-shot image generation (prints saved PNG path to stdout)
clichat imagine "a cozy cabin in snowy mountains" -o cabin.png --steps 20 --seed 42 --stats

# ask and chat also auto-detect image-gen GGUFs
clichat ask -m picx_real_q8_0.gguf -o fox.png "a red fox in pine forest"
clichat chat picx_real_q8_0.gguf

# Standalone UNet/DiT GGUFs work offline with local companion files
clichat imagine "neon cyberpunk street" -m flux-Q4_K.gguf \
  --vae ae.safetensors --clip-l clip_l.safetensors --t5xxl t5xxl.gguf
```

Image mode interactive commands: `/neg`, `/size <WxH>`, `/steps`, `/cfg`, `/sampler`, `/scheduler`, `/seed`, `/output`, `/set`, `/params`, `/history`, `/regen`, `/info`, `/model` (supports switching between LLM and image GGUFs mid-session), `/exit`. Generation reports per-step sampling and VAE decode progress (using a live progress bar on interactive terminals and line-by-line step output on non-interactive or dumb terminals).

Generation parameters are bounded (dimension ≤ 4096 and ≤ 8.4 MP total, steps ≤ 200, batch ≤ 16, cfg/guidance ≤ 50, clip-skip −1…24) so a typo fails validation instead of OOM-ing the native backend, and outputs are non-clobbering: an explicit `-o` path that already exists (or appears during generation) is preserved and a `_2`/`_3` sibling is written instead.

## Options

| Option | Description | Default |
|--------|-------------|---------|
| `--model`, `-m` (`ask`) | Model filename, path, or list index | First discovered model |
| `--model-dir` | Directory to scan (`CLICHAT_MODEL_DIR` env var) | `~/Downloads` |
| `--ctx`, `-c` | Context window size | `4096` |
| `--ctx-policy` | Pre-flight overflow policy (`error`, `trim`, `compact`) | `trim` |
| `--threads`, `-t` | CPU threads (`0` = auto) | `0` |
| `--threads-batch` | CPU threads for batch processing (`0` = auto) | `0` |
| `--batch-size` | Logical batch size (`n_batch`) | `512` |
| `--ubatch-size` | Physical micro-batch size (`n_ubatch`) | `512` |
| `--kv-type` | KV cache type (`f16`, `q8_0`, `q4_0`) | `f16` |
| `--mlock` / `--no-mlock` | Lock model weights in RAM | `False` |
| `--flash-attn` / `--no-flash-attn` | Enable flash attention (auto-enabled for quantized KV) | Auto/`False` |
| `--numa` | NUMA policy (`disabled`, `distribute`, `isolate`, `numactl`, `mirror`) | `disabled` |
| `--preset` | Sampling preset (`precise`, `balanced`, `creative`, `coding`, or custom) | None |
| `--temp` | Sampling temperature | `0.7` |
| `--top-p` | Top-p sampling | `0.95` |
| `--top-k` | Top-k sampling | `40` |
| `--min-p` | Min-p sampling | `0.05` |
| `--repeat-penalty` | Repeat penalty | `1.1` |
| `--max-tokens` | Max tokens per response | Unlimited |
| `--seed` | Random seed (`-1` = random) | `-1` |
| `--system`, `-s` | System prompt | None |
| `--char` | Character prompt prepended to prompt | None |
| `--charfile` | Load character prompt from file | None |
| `--chat-format` | Override `llama.cpp` chat format | Auto from GGUF |
| `--speed` (`chat`) | Show generation speed metrics | `False` |
| `--markdown` (`chat`) | Stream replies as live Rich Markdown | `False` |
| `--file`, `-f` (`ask`) | Attach local file(s) as context (repeatable) | None |
| `--stop` (`ask`) | Stop sequence (repeatable) | None |
| `--json` (`ask`) | Constrain output to valid JSON | `False` |
| `--grammar` (`ask`) | Path to GBNF grammar file | None |
| `--json-schema` (`ask`) | Path to JSON schema file | None |
| `--stats` (`ask`) | Print generation stats to `stderr` | `False` |
| `--index` (`chat`, `ask`) | Enable offline RAG retrieval from named index | None |
| `--rag-top-k` (`chat`, `ask`) | Number of local RAG chunks to retrieve | `4` |
| `--embed-model` (`chat`, `ask`, `index`) | Dedicated GGUF model for local embeddings | Auto/active model |
| `--tools` (`chat`, `ask`) | Enable opt-in sandboxed local tools (per-call approval) | `False` |
| `--tools-root` (`chat`, `ask`) | Workspace directory for sandboxed local tools | Current dir |
| `--version`, `-V` | Show version and exit | — |

## Requirements

- Python 3.10+
- ~2-8 GB RAM depending on model size
- No GPU, no internet connection required

## How it works

1. Scans `~/Downloads` recursively (or `--model-dir`) for `.gguf` files
2. Inspects GGUF headers to distinguish text LLMs from diffusion image-generation GGUFs
3. Loads LLMs with `llama-cpp-python` (`n_gpu_layers=0`) and image-gen GGUFs with `stable-diffusion-cpp-python` on CPU
4. No network calls — model weights and tokenizers run from local files/built-in C++ vocabularies only
5. Uses `mmap` for efficient memory mapping of model files

## License

MIT — see [LICENSE](LICENSE).
