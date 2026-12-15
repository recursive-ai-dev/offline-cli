# TODO.md — clichat improvement backlog (air-gapped / no kernel modules)

This is the forward-looking improvement backlog for `clichat`, a strictly
offline, CPU-only GGUF chat CLI. The hardening work that made it safe for
`CONFIG_NET=n` / no-loadable-kernel-modules targets is complete and documented
in `CHANGELOG.md` and `ROADMAP.md` (Horizons 1–8); this file tracks what is
left to improve.

Every item below must respect the core constraints:

- No networking at runtime — no `socket`, `urllib.request`, `http.client`,
  `requests`, `httpx`, `ftplib`, `smtplib`, `telnetlib`, `multiprocessing`,
  DNS lookups, version checks, or downloads. Offline env lock:
  `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `SENTENCE_TRANSFORMERS_OFFLINE=1`,
  `NO_PROXY=*`, `no_proxy=*`, `PYTHONDONTWRITEBYTECODE=1` (set in
  `clichat/__init__.py`).
- No loadable kernel modules — no `/proc/modules`, `modprobe`, sysfs GPU
  probes, `gethostname`/`getfqdn`, or `AF_UNIX`/`socketpair`. Degrade to safe
  fallbacks (CPU count → `1`, memory metrics → `0`) instead of crashing.

---

## P0 — Verify the offline guarantee at runtime (highest value)

- [x] Add a `clichat doctor` / `--verify-offline` subcommand that self-audits
      the running environment and reports PASS/FAIL for the offline guarantee:
      - offline env vars are set (`HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`,
        `SENTENCE_TRANSFORMERS_OFFLINE`, `NO_PROXY=*`, `no_proxy=*`,
        `PYTHONDONTWRITEBYTECODE`)
      - no banned module is importable in the current process
        (`socket`, `multiprocessing`, `http.client`, `urllib.request`,
        `ftplib`, `smtplib`, `telnetlib`) — third-party libs must fail,
        stdlib modules warn only
      - `run_command` network isolation status (`unshare -Urn` available /
        enforced / unavailable), via `network_isolation_status()`
      - Textual asyncio loop can start (TUI), otherwise the `chat` REPL
        fallback works
      - native libs (llama-cpp-python, stable-diffusion-cpp-python) are
        present/importable, or a clear "lean install" hint
      Exit non-zero on FAIL so it can run in air-gapped install smoke tests.
    Files: new `src/clichat/doctor.py` + `main.py` command +
           `tests/test_doctor.py`.

- [x] Add a self-test for `run_command` network isolation that actually
      exercises the netns: run a tiny command inside `unshare -Urn` and confirm
      outbound name resolution/connect fails inside the namespace while
      loopback works. Surface through `network_isolation_status()` and `doctor`.
    Files: `src/clichat/agent_tools.py` (`network_isolation_status()`),
           new `tests/test_network_isolation.py`.
      (Skipped on systems without unshare -Urn support)

---

## P1 — Harden `run_command` further

- [x] Add an allowlist mode for `run_command` executables
      (`CLICHAT_RUN_COMMAND_ALLOWLIST` / config `run_command.allowlist`):
      when set, only listed binaries (by resolved basename) may run; the
      existing blocklist still applies on top. Useful on highly locked-down
      air-gapped hosts where even `git`/`make`/`pytest` should be restricted.
    Files: `src/clichat/agent_tools.py` (`_validate_command_stage`, `set_run_command_allowlist`),
           `src/clichat/config.py` (config section `[run_command]`),
           `src/clichat/cli_helpers.py` (apply on config load),
           `tests/test_run_command_allowlist.py`.

- [x] Lock down inherited `PATH` for `run_command` children: optionally
      replace the user's `PATH` with a minimal, clichat-controlled set (e.g.
      only the venv `bin` + `/usr/bin` + `/bin`) so a model cannot trick a
      child into picking up a rogue `python`/`git` earlier in `PATH`. Opt-in
      via `CLICHAT_RUN_COMMAND_MINIMAL_PATH=1`.
    Files: `src/clichat/agent_tools.py` (`_tool_run_command` env build),
           `tests/test_run_command_allowlist.py`.

- [ ] Document the exact threat model of `run_command` in `README.md` (or a
      new `SECURITY.md`): defence-in-depth (blocklist + explicit per-call
      approval + optional netns), not a true sandbox; `python3 script.py`,
      `make`, `pytest` can still execute arbitrary local code by design, so
      `run_command` always requires explicit human approval.
    Files: `README.md` (or new `SECURITY.md`).

---

## P1 — Model provenance & trust (offline)

- [ ] Add optional GGUF provenance verification before loading: a model
      allowlist (`clichat config --set model_allowlist=...`) and/or SHA-256
      fingerprint check against a recorded manifest, so an air-gapped host
      never executes a tampered or unexpected GGUF. Fail fast with a clear
      message on mismatch.
    Files: `src/clichat/models.py` (`ModelManager`/`resolve_model`),
           `src/clichat/info.py` (hash),
           `tests/test_model_provenance.py` (or `tests/test_image_gguf.py`).

- [ ] `clichat info` / `list`: show a per-model "trusted / untrusted" flag
      derived from the allowlist/hash manifest.
    Files: `src/clichat/cli_helpers.py` (`_render_model_list`).

---

## P2 — Observability & offline runbooks

- [ ] Write a single air-gapped install/runbook document (`AIRGAP.md` or a
      dedicated README section) consolidating:
      - offline wheelhouse build (`pip download . -d wheelhouse` +
        `pip install --no-index --find-links wheelhouse clichat`)
      - `install.sh --no-pull --skip-native` on the stick
      - `update-paths.sh --apply --mount` for syncing stick copies
      - `CLICHAT_*` env var reference (all overrides)
      - `doctor --verify-offline` smoke test
    Files: new `AIRGAP.md` (+ cross-link from `README.md`).

- [ ] `clichat bench` / `batch`: add an offline-only mode flag that refuses to
      run if any dependency would reach the network, reinforcing the guarantee
      in sweep/reproducible-eval contexts.
    Files: `src/clichat/bench.py`, `src/clichat/main.py` (`batch_command`).

---

## P2 — Kernel-module-free platform hardening

- [ ] `release_unused_memory()` uses `ctypes.CDLL("libc.so.6")` (glibc-only);
      confirm it stays a silent no-op on musl/non-Linux, with a test that
      imports `_platform` with `ctypes.CDLL` mocked to raise.
    Files: `src/clichat/_platform.py`,
           `tests/test_airgap_hardening.py`.

- [ ] Audit that `bench.read_memory_metrics()` and `/proc/self/status` reads
      degrade gracefully (to `0`) when `/proc` is unavailable or unreadable,
      with a test stubbing `open`/`resource.getrusage` to raise.
    Files: `src/clichat/bench.py`,
           `tests/test_airgap_hardening.py`.

---

## P3 — TUI / asyncio on constrained kernels

- [ ] The Textual TUI needs a working asyncio loop; on a `CONFIG_NET=n`
      kernel where asyncio cannot start, `clichat`/`clichat tui` should detect
      this at launch and fall back to `clichat chat` (or print a clear hint)
      instead of a traceback. Add a launch-time asyncio probe.
    Files: `src/clichat/main.py` (`_launch_tui`), `src/clichat/tui.py`,
           `tests/test_tui_layout.py`.

- [ ] Keep all heavy imports (llama.cpp, stable-diffusion, Textual, numpy)
      lazy so `clichat --version`/`--help`/`list`/`config`/`doctor` start in
      ~0.4 s with zero native libraries loaded; guard with a test.
    Files: `src/clichat/main.py` (PEP 562 lazy map), tests (existing pattern).

---

## Packaging & CI (maintain the offline property)

- [ ] Keep dependency upper bounds enclosing tested versions; re-run
      `pip-audit` on each dependency bump; keep the transitive `diskcache`
      finding (unreachable from clichat) as a known-accepted risk.
    Files: `pyproject.toml`, `CHANGELOG.md`.

- [ ] Add CI: an offline job that installs from a local wheelhouse
      (`--no-index --find-links wheelhouse`) and runs the test suite with
      network blocked, plus `doctor --verify-offline` as a smoke test. Keep
      `ruff check src tests` at 0 errors and `pip check` clean.
    Files: new `.github/workflows/*.yml`, `install.sh`.

---

### How to use this file

Tick items off as they are implemented, and record the test count / ruff /
`pip check` result in the "Verification" section below after each pass.

## Verification (fill in per pass)

- [ ] `.venv/bin/python -m pytest -q` — all green
- [ ] `.venv/bin/ruff check src tests` — 0 errors
- [ ] `.venv/bin/python -m pip check` — clean
- [ ] `clichat --version` / `--help` / `list` / `config --path` smoke-tested
- [ ] `doctor --verify-offline` PASS on the air-gapped target
- [ ] Wheel + sdist build leak-free (no `__pycache__`/`*.pyc`/egg-info)
