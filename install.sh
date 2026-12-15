#!/usr/bin/env bash
# clichat installer/updater.
#
# Default run (./install.sh) updates clichat only:
#   1. git pull --ff-only (skipped with --no-pull, or if the tree is dirty)
#   2. creates/updates ./.venv and upgrades pip
#   3. updates llama-cpp-python + stable-diffusion-cpp-python, rebuilt from
#      source with native CPU flags (GGML_NATIVE=ON) by default;
#      use --wheels for prebuilt wheels, --skip-native to leave them alone.
#      A failed native build falls back to wheels with a warning.
#   4. pip install -e . (+ .[dev] unless --no-dev)
#   5. regenerates shell completions (bash/zsh/fish)
#   6. symlinks .venv/bin/clichat into ~/.local/bin/clichat, so bare
#      `clichat` works in a fresh shell without activating the venv
#   7. prints a version/health report
#
# Everything is idempotent: re-running only downloads/builds what's outdated.
# Needs network access for pip/git (clichat itself runs fully offline).
# Re-running on an already-installed airgapped machine also works offline
# (e.g. booted from the USB stick): use --no-pull --skip-native; the pip
# upgrade is then non-fatal and the editable reinstall falls back to the
# venv's local setuptools build deps (--no-build-isolation), keeping the
# existing install if even that is unavailable.
#
# Options:
#   --check          health/version report only; change nothing
#   --no-pull        do not git pull
#   --wheels         prebuilt wheels for the native libs instead of rebuilding
#   --skip-native    do not touch llama-cpp-python / stable-diffusion-cpp-python
#   --no-dev         skip the .[dev] extras (pytest, ruff)
#   --test           run the test suite (pytest -q) after updating
#   --with-system    ALSO update system packages (apt/dnf/pacman/brew) and,
#                    if needed, install build tools (cmake/compilers).
#                    Off by default; asks for confirmation unless --yes.
#   -y, --yes        assume yes to prompts
#   -h, --help       show this help

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"
VPY="$REPO_ROOT/.venv/bin/python"
VPIP="$REPO_ROOT/.venv/bin/pip"

MODE_CHECK=0
DO_PULL=1
NATIVE_MODE="rebuild"   # rebuild | wheels | skip
DO_DEV=1
DO_TEST=0
WITH_SYSTEM=0
ASSUME_YES=0
NATIVE_FAILED=0

log()  { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m!!\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31mXX\033[0m %s\n' "$*" >&2; exit 1; }

usage() { awk 'NR<3{next} /^$/{exit} {sub(/^# ?/,""); print}' "${BASH_SOURCE[0]}"; }

while [ $# -gt 0 ]; do
  case "$1" in
    --check)       MODE_CHECK=1 ;;
    --no-pull)     DO_PULL=0 ;;
    --wheels)      NATIVE_MODE="wheels" ;;
    --skip-native) NATIVE_MODE="skip" ;;
    --no-dev)      DO_DEV=0 ;;
    --test)        DO_TEST=1 ;;
    --with-system) WITH_SYSTEM=1 ;;
    -y|--yes)      ASSUME_YES=1 ;;
    -h|--help)     usage; exit 0 ;;
    *)             die "Unknown option: $1 (try --help)" ;;
  esac
  shift
done

confirm() { # confirm "question"
  [ "$ASSUME_YES" -eq 1 ] && return 0
  local reply
  printf '%s [y/N] ' "$1"
  read -r reply || return 1
  case "$reply" in y|Y|yes|YES) return 0 ;; *) return 1 ;; esac
}

parallel_jobs() {
  if command -v nproc >/dev/null 2>&1; then nproc
  elif command -v sysctl >/dev/null 2>&1; then sysctl -n hw.ncpu
  else echo 4; fi
}

# ---------------------------------------------------------------- system ---
update_system_packages() {
  log "Updating system packages (--with-system)"
  if [ "$(id -u)" -ne 0 ] && ! command -v sudo >/dev/null 2>&1; then
    warn "sudo not found; skipping system update"
    return 0
  fi
  # shellcheck disable=SC2016  # $SUDO intentionally word-split
  local SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"
  if command -v apt-get >/dev/null 2>&1; then
    $SUDO apt-get update || warn "apt-get update failed (offline?); continuing"
    $SUDO apt-get upgrade -y || warn "apt-get upgrade failed; continuing"
    $SUDO apt-get install -y build-essential cmake || warn "build tools install failed"
  elif command -v dnf >/dev/null 2>&1; then
    $SUDO dnf upgrade -y || warn "dnf upgrade failed; continuing"
    $SUDO dnf install -y gcc-c++ cmake make || warn "build tools install failed"
  elif command -v pacman >/dev/null 2>&1; then
    $SUDO pacman -Syu --noconfirm || warn "pacman -Syu failed; continuing"
    $SUDO pacman -S --noconfirm --needed base-devel cmake || warn "build tools install failed"
  elif command -v brew >/dev/null 2>&1; then
    brew update || warn "brew update failed; continuing"
    brew upgrade || warn "brew upgrade failed; continuing"
    brew install cmake || warn "cmake install failed"
  else
    warn "No known system package manager (apt/dnf/pacman/brew); skipping"
  fi
}

# ------------------------------------------------------------ preflight ----
check_python() {
  command -v python3 >/dev/null 2>&1 || die "python3 not found. Install Python >= 3.10 first."
  python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' \
    || die "Python >= 3.10 required, found: $(python3 --version 2>&1)"
}

native_toolchain_ok() {
  command -v cmake >/dev/null 2>&1 && { command -v c++ >/dev/null 2>&1 || command -v g++ >/dev/null 2>&1; }
}

toolchain_hint() {
  cat >&2 <<'EOF'
  Native rebuild needs CMake + a C++ compiler. Install with e.g.:
    Debian/Ubuntu: sudo apt-get install -y build-essential cmake
    Fedora:        sudo dnf install -y gcc-c++ cmake make
    Arch:          sudo pacman -S base-devel cmake
    macOS:         brew install cmake   (plus Xcode Command Line Tools)
  ...or re-run with --wheels to use prebuilt packages.
EOF
}

# ----------------------------------------------------------------- venv ----
ensure_venv() {
  # Probe must cover the real requirements (Python >= 3.10 and a working
  # pip): a venv created by an older Python would otherwise be reused and
  # fail later with a confusing requires-python / missing-pip error.
  if [ -x "$VPY" ] && "$VPY" -c 'import sys, pip; sys.exit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
    log "Using existing venv: $REPO_ROOT/.venv"
    "$VPIP" install --upgrade pip \
      || warn "pip upgrade failed (offline?); continuing with existing pip"
    return 0
  fi
  if [ -e "$REPO_ROOT/.venv" ]; then
    local bak="$REPO_ROOT/.venv.bak.$(date +%Y%m%d%H%M%S)"
    warn "Existing .venv is broken; moving it aside to $bak"
    mv "$REPO_ROOT/.venv" "$bak"
  fi
  log "Creating venv with $(python3 --version 2>&1)"
  python3 -m venv "$REPO_ROOT/.venv" \
    || die "venv creation failed (Debian/Ubuntu: sudo apt-get install -y python3-venv)"
  log "Upgrading pip"
  "$VPIP" install --upgrade pip \
    || warn "pip upgrade failed (offline?); continuing with bundled pip"
}

# ------------------------------------------------------- clichat (editable) -
install_clichat() {
  local spec="."
  [ "$DO_DEV" -eq 1 ] && spec=".[dev]"
  log "Installing clichat (editable)$( [ "$DO_DEV" -eq 1 ] && echo ' + dev extras')"
  # Fast path that also works fully offline: build with the venv's own
  # setuptools/wheel instead of downloading build deps into an isolated env.
  if "$VPY" -c 'import setuptools, wheel, sys; sys.exit(0 if int(setuptools.__version__.split(".")[0]) >= 77 else 1)' >/dev/null 2>&1; then
    log "Using local build deps (--no-build-isolation)"
    if "$VPIP" install -e "$spec" --no-build-isolation; then
      return 0
    fi
    warn "Local-build install failed; trying standard install..."
  fi
  if "$VPIP" install -e "$spec"; then
    return 0
  fi
  warn "Standard install failed (offline?); trying --no-build-isolation --no-deps..."
  if "$VPIP" install -e "$spec" --no-build-isolation --no-deps; then
    return 0
  fi
  # Airgapped re-run on an already-installed venv: the previous editable
  # install (entry point + .pth into src/) is still valid -- synced code in
  # src/ takes effect through it without any reinstall.
  if [ -x "$REPO_ROOT/.venv/bin/clichat" ]; then
    warn "Editable reinstall failed (offline?); keeping existing install: $REPO_ROOT/.venv/bin/clichat"
    return 0
  fi
  die "clichat install failed and no existing .venv/bin/clichat to fall back on (network is needed at least once to fetch build deps/dependencies, or seed setuptools+wheel into the venv)"
}

# ------------------------------------------------------------- native libs -
install_native() {
  [ "$NATIVE_MODE" = "skip" ] && { log "Skipping native libraries (--skip-native)"; return 0; }

  if [ "$NATIVE_MODE" = "rebuild" ]; then
    if ! native_toolchain_ok; then
      warn "CMake/C++ compiler not found; falling back to prebuilt wheels."
      toolchain_hint
      NATIVE_MODE="wheels"
    fi
  fi

  if [ "$NATIVE_MODE" = "rebuild" ]; then
    log "Updating llama-cpp-python + stable-diffusion-cpp-python (native build, GGML_NATIVE=ON)"
    local cmake_args="${CMAKE_ARGS:--DGGML_NATIVE=ON}"
    case "$cmake_args" in *GGML_NATIVE*) ;; *) cmake_args="$cmake_args -DGGML_NATIVE=ON" ;; esac
    if CMAKE_ARGS="$cmake_args" CMAKE_BUILD_PARALLEL_LEVEL="$(parallel_jobs)" \
         "$VPIP" install --upgrade --no-binary llama-cpp-python \
                         --no-binary stable-diffusion-cpp-python \
                         llama-cpp-python stable-diffusion-cpp-python; then
      return 0
    fi
    warn "Native build failed; falling back to prebuilt wheels."
    toolchain_hint
  fi

  log "Installing prebuilt wheels for llama-cpp-python + stable-diffusion-cpp-python"
  "$VPIP" install --upgrade llama-cpp-python stable-diffusion-cpp-python \
    || { warn "Native wheel install failed (image gen / LLM may be unavailable; see pip output above)"; NATIVE_FAILED=1; }
}

# ------------------------------------------------------------- completions -
install_completions() {
  log "Regenerating shell completions"
  "$VPY" - <<'PY' || warn "Completion generation failed (non-fatal)"
import os
from pathlib import Path
from typer.completion import get_completion_script

home = Path.home()
targets = {
    "bash": home / ".local/share/bash-completion/completions/clichat",
    "zsh": home / ".zsh/completions/_clichat",
    "fish": home / ".config/fish/completions/clichat.fish",
}
for shell, path in targets.items():
    # Only write zsh/fish files when those shells are present; bash-completion
    # paths are harmless to create unconditionally.
    if shell == "zsh" and not (home / ".zsh").exists():
        continue
    if shell == "fish" and not (home / ".config/fish").exists():
        continue
    try:
        script = get_completion_script(
            prog_name="clichat", complete_var="_CLICHAT_COMPLETE", shell=shell
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(script)
        print(f"  {shell}: {path}")
    except Exception as e:  # completion is best-effort
        print(f"  {shell}: skipped ({e})")
PY
}

# -------------------------------------------------------------- PATH link --
# A venv-local `pip install -e .` puts the entry point in ./.venv/bin, which
# is NOT on $PATH in a fresh shell. Without a link, bare `clichat` dies with
# "command not found" as soon as the venv is deactivated / a new terminal is
# opened (previously ~/.local/bin/clichat came from a one-off
# `pip install --user` whose script used a Python under /mnt/a that is not
# always mounted, and whose package copy then went stale). Symlink the venv
# entry point into ~/.local/bin instead, so the editable .venv install stays
# the single source of truth.
install_path_link() {
  local target="$REPO_ROOT/.venv/bin/clichat"
  [ -n "${HOME:-}" ] || { warn "PATH link skipped: \$HOME is unset"; return 0; }
  local link_dir="$HOME/.local/bin"
  local link="$link_dir/clichat"
  [ -x "$target" ] || { warn "PATH link skipped: $target not executable (install failed?)"; return 0; }
  mkdir -p "$link_dir"
  if [ -L "$link" ]; then
    if [ "$(readlink "$link")" = "$target" ]; then
      log "PATH link already correct: $link -> $target"
    else
      log "Updating PATH link: $link -> $target (was: $(readlink "$link"))"
      ln -sfn "$target" "$link"
    fi
  elif [ -e "$link" ]; then
    if [ -d "$link" ]; then
      warn "PATH link skipped: $link is a directory; move it aside and re-run"
      return 0
    fi
    local bak="$link.bak.$(date +%Y%m%d%H%M%S)"
    warn "Moving existing $link aside to $bak (stale pip --user script?)"
    mv "$link" "$bak"
    ln -s "$target" "$link"
  else
    ln -s "$target" "$link"
    log "PATH link created: $link -> $target"
  fi
  case ":$PATH:" in
    *":$link_dir:"*) ;;
    *) warn "$link_dir is not on your PATH; add e.g. to ~/.bashrc / ~/.profile:"
       warn '  export PATH="$HOME/.local/bin:$PATH"' ;;
  esac
}

# ---------------------------------------------------------------- report ---
report() {
  echo
  log "clichat health report"
  local commit="n/a"
  if git rev-parse --short HEAD >/dev/null 2>&1; then
    commit="$(git rev-parse --short HEAD) ($(git branch --show-current 2>/dev/null || echo detached))"
  fi
  printf '  repo:        %s @ %s\n' "$REPO_ROOT" "$commit"
  [ -x "$VPY" ] || { warn "  venv: missing (run ./install.sh without --check)"; return 0; }
  printf '  python:      %s\n' "$("$VPY" --version 2>&1)"
  printf '  pip:         %s\n' "$("$VPIP" --version 2>/dev/null | cut -d' ' -f1-2)"
  printf '  clichat:     %s\n' "$("$REPO_ROOT/.venv/bin/clichat" --version 2>/dev/null || echo 'not installed')"
  local _link="${HOME:-}/.local/bin/clichat" _target="$REPO_ROOT/.venv/bin/clichat"
  if [ -L "$_link" ] && [ "$(readlink "$_link")" = "$_target" ]; then
    printf '  PATH link:   %s -> %s\n' "$_link" "$_target"
  elif [ -e "$_link" ] || [ -L "$_link" ]; then
    warn "  PATH link:   $_link exists but does not point at $_target (run ./install.sh)"
  else
    warn "  PATH link:   missing ($_link); bare 'clichat' will fail in a fresh shell (run ./install.sh)"
  fi
  if command -v clichat >/dev/null 2>&1; then
    printf '  on PATH:     %s\n' "$(command -v clichat)"
  else
    warn "  on PATH:     clichat not found (venv not activated and no working PATH link?)"
  fi
  "$VPIP" show clichat 2>/dev/null | grep -E '^Location:|^Editable' | sed 's/^/  /' || true
  "$VPY" - <<'PY'
import importlib.metadata as md

def ver(name):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return "not installed"

print(f"  llama-cpp:   {ver('llama-cpp-python')}")
print(f"  sd-cpp:      {ver('stable-diffusion-cpp-python')}")
print(f"  textual:     {ver('textual')}")
print(f"  typer:       {ver('typer')}")
print(f"  rich:        {ver('rich')}")
print(f"  pytest:      {ver('pytest')}")
print(f"  ruff:        {ver('ruff')}")
print(f"  hf:          {ver('huggingface_hub')}")
PY
  if "$VPY" -c 'import llama_cpp' >/dev/null 2>&1; then
    echo "  llama import: OK"
  else
    warn "  llama import: FAILED (LLM inference unavailable)"
  fi
  if "$VPY" -c 'import stable_diffusion_cpp' >/dev/null 2>&1; then
    echo "  sd import:    OK"
  else
    warn "  sd import:    unavailable (image generation disabled)"
  fi
  if [ -r /proc/cpuinfo ]; then
    local flags
    flags="$(grep -m1 '^flags' /proc/cpuinfo | grep -oE 'avx ?512|avx2' | sort -u | tr '\n' ' ')"
    [ -n "$flags" ] && printf '  cpu flags:   %s\n' "$flags"
  fi
  printf '  models:      '
  "$REPO_ROOT/.venv/bin/clichat" list 2>/dev/null | grep -cE '^\s*[0-9]+\.' | tr -d '\n' || true
  echo " GGUF(s) found in the default model dir"
}

# ------------------------------------------------------------------- main --
log "clichat install/update in $REPO_ROOT"
check_python

if [ "$MODE_CHECK" -eq 1 ]; then
  report
  exit 0
fi

if [ "$WITH_SYSTEM" -eq 1 ]; then
  if confirm "Update ALL system packages (apt/dnf/pacman/brew upgrade)?"; then
    update_system_packages
  else
    warn "Skipping system package update"
  fi
fi

# git pull (fast-forward only; never touches a dirty/diverged tree)
if [ "$DO_PULL" -eq 1 ] && git rev-parse --git-dir >/dev/null 2>&1; then
  if [ -n "$(git status --porcelain)" ]; then
    warn "Working tree has uncommitted changes; skipping git pull (your changes are preserved)."
  else
    log "git pull --ff-only"
    git pull --ff-only || warn "git pull failed (offline/diverged?); continuing with local code"
  fi
fi

ensure_venv
install_native

install_clichat

install_completions
install_path_link

if [ "$DO_TEST" -eq 1 ]; then
  log "Running test suite"
  "$REPO_ROOT/.venv/bin/pytest" -q || warn "Tests failed (see output above)"
fi

report

if [ "$NATIVE_FAILED" -eq 1 ]; then
  die "Native inference libraries failed to install (see report above); clichat will be missing LLM/image functionality until they install successfully"
fi

echo
log "Done. Run clichat via:  clichat   (or: $REPO_ROOT/.venv/bin/clichat)"
echo "  Completions: bash needs bash-completion installed; zsh needs ~/.zsh/completions in fpath."
echo "  Re-run anytime to update. Options: --help"
