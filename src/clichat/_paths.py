"""Relocatable path resolution for clichat state (stdlib only).

Precedence (highest first), evaluated at call time so tests/users can set env
vars before a command runs:

* Data dir (sessions, prompts, RAG indexes, TUI snapshots):
  ``CLICHAT_HOME`` > ``$XDG_DATA_HOME/clichat`` > ``~/.local/share/clichat``
* Config dir: ``CLICHAT_HOME`` (``<home>/config.toml``) >
  ``$XDG_CONFIG_HOME/clichat`` > ``~/.config/clichat``
  (a ``CLICHAT_CONFIG`` *file* override is handled by ``config.get_config_path``)
* Model dir default: ``CLICHAT_MODEL_DIR`` > ``CLICHAT_HOME/models`` (only when
  that directory exists) > ``~/Downloads``
  (``--model-dir`` / config.toml still win at the CLI layer)

Per-feature env overrides (``CLICHAT_PROMPT_DIR``, ``CLICHAT_INDEX_DIR``,
``CLICHAT_TUI_SESSION_DIR``, ``CLICHAT_CONFIG``, ``CLICHAT_MODEL_DIR``) remain
available in their respective getters and take precedence over these defaults.
With no env vars set every path is byte-identical to the historical defaults.
"""

import os
from pathlib import Path
from typing import Optional


def _env_path(name: str) -> Optional[Path]:
    raw = os.environ.get(name, "").strip()
    return Path(raw).expanduser() if raw else None


def _xdg_path(name: str) -> Optional[Path]:
    """XDG base-dir vars: per spec, relative values must be ignored."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    path = Path(raw).expanduser()
    return path if path.is_absolute() else None


def clichat_home() -> Optional[Path]:
    """Return the ``CLICHAT_HOME`` override root, or None when unset."""
    return _env_path("CLICHAT_HOME")


def data_dir() -> Path:
    """Root for mutable clichat data (sessions/prompts/indexes/tui)."""
    home = clichat_home()
    if home is not None:
        return home
    xdg = _xdg_path("XDG_DATA_HOME")
    if xdg is not None:
        return xdg / "clichat"
    return Path.home() / ".local" / "share" / "clichat"


def config_dir() -> Path:
    """Directory containing ``config.toml`` (absent a CLICHAT_CONFIG file)."""
    home = clichat_home()
    if home is not None:
        return home
    xdg = _xdg_path("XDG_CONFIG_HOME")
    if xdg is not None:
        return xdg / "clichat"
    return Path.home() / ".config" / "clichat"


def config_file() -> Path:
    """Default config file path (CLICHAT_CONFIG handled by config.py)."""
    return config_dir() / "config.toml"


def session_dir() -> Path:
    return data_dir() / "sessions"


def prompts_dir() -> Path:
    return data_dir() / "prompts"


def indexes_dir() -> Path:
    return data_dir() / "indexes"


def tui_session_dir() -> Path:
    return data_dir() / "tui"


def default_model_dir() -> Path:
    """Default GGUF discovery directory when --model-dir/config do not specify one."""
    env_dir = _env_path("CLICHAT_MODEL_DIR")
    if env_dir is not None:
        return env_dir
    home = clichat_home()
    if home is not None:
        models = home / "models"
        if models.is_dir():
            return models
    return Path.home() / "Downloads"
