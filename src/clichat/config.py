"""Persistent user configuration and sampling presets for clichat."""

import copy
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import tomllib  # type: ignore[import-not-found]
except ModuleNotFoundError:  # pragma: no cover - Python < 3.11 fallback
    try:
        import tomli as tomllib  # type: ignore[import-not-found,no-redef]
    except ModuleNotFoundError:
        tomllib = None  # type: ignore[assignment]

from ._paths import config_file as _default_config_file
from .runtime_settings import _normalize_ctx_policy as _normalize_ctx_policy_config
from .runtime_settings import _normalize_kv_type as _normalize_kv_type_config
from .runtime_settings import _normalize_numa as _normalize_numa_config

# Inclusive (min, max) ranges enforced at config load so invalid values fail
# with a clear "Config 'key' ..." error instead of exploding inside the
# session setters or being silently clamped there. Upper None = unbounded.
_SAMPLING_RANGES: Dict[str, Tuple[float, Optional[float]]] = {
    "temperature": (0.0, 2.0),
    "top_p": (0.0, 1.0),
    "min_p": (0.0, 1.0),
    "repeat_penalty": (0.0, None),
}
_INT_RANGES: Dict[str, Tuple[int, Optional[int]]] = {
    "ctx_size": (1, None),
    "threads": (0, None),
    "threads_batch": (0, None),
    "batch_size": (1, None),
    "ubatch_size": (1, None),
    "top_k": (0, None),
    "seed": (-1, 2_147_483_647),
    "image_steps": (1, 200),
    "rag_top_k": (1, 100),
}


def _validated_sampling_number(key: str, val: float, *, context: str) -> float:
    """Return ``val`` if finite and in the key's range, else raise ValueError."""
    number = float(val)
    if not math.isfinite(number):
        raise ValueError(f"{context} '{key}' must be a finite number (got {val!r})")
    low, high = _SAMPLING_RANGES[key]
    if number < low or (high is not None and number > high):
        bound = f">= {low:g}" if high is None else f"between {low:g} and {high:g}"
        raise ValueError(f"{context} '{key}' must be {bound} (got {val!r})")
    return number


def _validated_int_range(key: str, val: int, *, context: str) -> int:
    low, high = _INT_RANGES[key]
    if val < low or (high is not None and val > high):
        bound = f">= {low}" if high is None else f"between {low} and {high}"
        raise ValueError(f"{context} '{key}' must be {bound} (got {val})")
    return int(val)

CONFIG_PATH = _default_config_file()

BUILTIN_PRESETS: Dict[str, Dict[str, Any]] = {
    "precise": {
        "temperature": 0.2,
        "top_p": 0.85,
        "top_k": 20,
        "min_p": 0.05,
        "repeat_penalty": 1.1,
    },
    "balanced": {
        "temperature": 0.7,
        "top_p": 0.95,
        "top_k": 40,
        "min_p": 0.05,
        "repeat_penalty": 1.1,
    },
    "creative": {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 60,
        "min_p": 0.02,
        "repeat_penalty": 1.15,
    },
    "coding": {
        "temperature": 0.15,
        "top_p": 0.9,
        "top_k": 30,
        "min_p": 0.05,
        "repeat_penalty": 1.05,
    },
}

DEFAULT_SETTINGS: Dict[str, Any] = {
    "model_dir": None,
    "model": None,
    "ctx_size": 4096,
    "ctx_policy": "trim",
    "ctx_warn_pct": 85,
    "threads": 0,
    "threads_batch": 0,
    "batch_size": 512,
    "ubatch_size": 512,
    "kv_type": "f16",
    "mlock": False,
    "flash_attn": False,
    "numa": "disabled",
    "temperature": 0.7,
    "top_p": 0.95,
    "top_k": 40,
    "min_p": 0.05,
    "repeat_penalty": 1.1,
    "max_tokens": None,
    "seed": -1,
    "system": None,
    "char": None,
    "chat_format": None,
    "show_speed": False,
    "markdown": False,
    "preset": None,
    "image_output_dir": None,
    "image_width": None,
    "image_height": None,
    "image_steps": 20,
    "image_cfg_scale": None,
    "image_sampler": "default",
    "image_scheduler": "default",
    "image_negative_prompt": "",
    "rag_index": None,
    "rag_top_k": 4,
    "rag_embed_model": None,
    "tools": False,
    "tools_root": None,
    "run_command_allowlist": None,
}

_CONFIG_SECTION_KEYS: Dict[str, Dict[str, str]] = {
    "rag": {
        "index": "rag_index",
        "top_k": "rag_top_k",
        "embed_model": "rag_embed_model",
    },
    "tools": {
        "enabled": "tools",
        "root": "tools_root",
    },
    "run_command": {
        "allowlist": "run_command_allowlist",
    },
}

_KEY_ALIASES: Dict[str, str] = {
    "ctx": "ctx_size",
    "context": "ctx_size",
    "temp": "temperature",
    "rp": "repeat_penalty",
    "speed": "show_speed",
    "system_prompt": "system",
    "char_prompt": "char",
    "n_batch": "batch_size",
    "n_ubatch": "ubatch_size",
    "n_threads": "threads",
    "n_threads_batch": "threads_batch",
    "use_mlock": "mlock",
    "cfg": "image_cfg_scale",
    "cfg_scale": "image_cfg_scale",
    "sampler": "image_sampler",
    "scheduler": "image_scheduler",
    "negative_prompt": "image_negative_prompt",
}

_PRESET_ALLOWED_KEYS = {
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repeat_penalty",
    "max_tokens",
    "seed",
}


def get_config_path(config_path: Optional[Path] = None) -> Path:
    """Return the active config file path, honoring CLICHAT_CONFIG if set."""
    if config_path is not None:
        return config_path.expanduser()
    env_path = os.environ.get("CLICHAT_CONFIG", "").strip()
    if env_path:
        return Path(env_path).expanduser()
    # Call-time resolution: CLICHAT_HOME/XDG set after import must take
    # effect (CONFIG_PATH remains an import-time snapshot for compat).
    return _default_config_file()


def _normalize_key(raw_key: str) -> str:
    """Normalize config key names and aliases to canonical setting keys."""
    key = raw_key.strip().lower().replace("-", "_")
    return _KEY_ALIASES.get(key, key)


def _normalize_preset_values(raw: Dict[str, Any], name: str) -> Dict[str, Any]:
    """Validate and normalize a preset mapping."""
    normalized: Dict[str, Any] = {}
    for raw_k, val in raw.items():
        key = _normalize_key(str(raw_k))
        if key not in _PRESET_ALLOWED_KEYS:
            continue
        if key in ("temperature", "top_p", "min_p", "repeat_penalty"):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"Preset '{name}' field '{key}' must be a number")
            normalized[key] = _validated_sampling_number(
                key, float(val), context=f"Preset '{name}' field"
            )
        elif key in ("top_k", "seed"):
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"Preset '{name}' field '{key}' must be an integer")
            normalized[key] = _validated_int_range(
                key, int(val), context=f"Preset '{name}' field"
            )
        elif key == "max_tokens":
            if val is None:
                normalized[key] = None
            elif isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"Preset '{name}' field 'max_tokens' must be an integer")
            else:
                normalized[key] = int(val) if val > 0 else None
    if not normalized:
        raise ValueError(f"Preset '{name}' defines no valid sampling settings")
    return normalized


def _extract_defaults_dict(data: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten top-level, [defaults], and [sampling] settings with validation."""
    merged_raw: Dict[str, Any] = {}
    for section_name in ("defaults", "sampling"):
        section = data.get(section_name)
        if section is not None:
            if not isinstance(section, dict):
                raise ValueError(f"Config section [{section_name}] must be a table")
            for k, v in section.items():
                merged_raw[_normalize_key(str(k))] = v

    for section_name, section_keys in _CONFIG_SECTION_KEYS.items():
        section = data.get(section_name)
        if section is not None:
            if not isinstance(section, dict):
                raise ValueError(f"Config section [{section_name}] must be a table")
            for k, v in section.items():
                normalized = _normalize_key(str(k))
                merged_raw[section_keys.get(normalized, f"{section_name}_{normalized}")] = v

    for k, v in data.items():
        if k in ("defaults", "sampling", "presets", *_CONFIG_SECTION_KEYS):
            continue
        merged_raw[_normalize_key(str(k))] = v

    defaults: Dict[str, Any] = {}
    for key, val in merged_raw.items():
        if key not in DEFAULT_SETTINGS:
            continue
        if key in ("model_dir", "image_output_dir", "tools_root"):
            if val is not None:
                if not isinstance(val, str) or not val.strip():
                    raise ValueError(f"Config '{key}' must be a non-empty string")
                defaults[key] = Path(val).expanduser()
        elif key in (
            "model", "system", "char", "chat_format", "preset",
            "rag_index", "rag_embed_model",
        ):
            if val is None:
                defaults[key] = None
            elif isinstance(val, str):
                defaults[key] = val.strip() or None
            else:
                raise ValueError(f"Config '{key}' must be a string")
        elif key == "run_command_allowlist":
            if val is None:
                defaults[key] = None
            elif isinstance(val, str):
                # Comma-separated string
                defaults[key] = [item.strip() for item in val.split(",") if item.strip()]
            elif isinstance(val, list):
                # List of strings
                cleaned = []
                for item in val:
                    if isinstance(item, str):
                        s = item.strip()
                        if s:
                            cleaned.append(s)
                    else:
                        raise ValueError("Config 'run_command_allowlist' must contain strings")
                defaults[key] = cleaned
            else:
                raise ValueError("Config 'run_command_allowlist' must be a comma-separated string or a list of strings")
        elif key == "image_negative_prompt":
            if val is None:
                defaults[key] = ""
            elif isinstance(val, str):
                defaults[key] = val.strip()
            else:
                raise ValueError("Config 'image_negative_prompt' must be a string")
        elif key in ("ctx_policy", "kv_type"):
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"Config '{key}' must be a string")
            try:
                defaults[key] = (
                    _normalize_ctx_policy_config(val)
                    if key == "ctx_policy"
                    else _normalize_kv_type_config(val)
                )
            except ValueError as e:
                raise ValueError(f"Config '{key}': {e}") from e
        elif key in ("image_sampler", "image_scheduler"):
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"Config '{key}' must be a string")
            cleaned = val.strip().lower()
            from .image_gen import IMAGE_SAMPLERS, IMAGE_SCHEDULERS

            allowed = IMAGE_SAMPLERS if key == "image_sampler" else IMAGE_SCHEDULERS
            if cleaned != "auto" and cleaned not in allowed:
                raise ValueError(
                    f"Config '{key}' must be one of: auto, {', '.join(allowed)} (got '{cleaned}')"
                )
            defaults[key] = cleaned
        elif key == "ctx_warn_pct":
            if isinstance(val, bool) or not isinstance(val, int) or not 1 <= val <= 100:
                raise ValueError("Config 'ctx_warn_pct' must be an integer between 1 and 100")
            defaults[key] = int(val)
        elif key == "numa":
            defaults[key] = _normalize_numa_config(val)
        elif key in ("mlock", "flash_attn", "show_speed", "markdown", "tools"):
            if not isinstance(val, bool):
                raise ValueError(f"Config '{key}' must be a boolean")
            defaults[key] = val
        elif key in (
            "ctx_size", "threads", "threads_batch", "batch_size", "ubatch_size",
            "top_k", "seed", "image_steps", "rag_top_k",
        ):
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"Config '{key}' must be an integer")
            defaults[key] = _validated_int_range(key, int(val), context="Config")
        elif key in ("image_width", "image_height"):
            if val is None:
                defaults[key] = None
            elif isinstance(val, bool) or not isinstance(val, int) or val <= 0 or val > 4096:
                raise ValueError(
                    f"Config '{key}' must be a positive integer no greater than 4096"
                )
            else:
                defaults[key] = int(val)
        elif key == "image_cfg_scale":
            if val is None:
                defaults[key] = None
            elif (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
                or float(val) < 0
                or float(val) > 50
            ):
                raise ValueError(
                    "Config 'image_cfg_scale' must be a finite number between 0 and 50"
                )
            else:
                defaults[key] = float(val)
        elif key == "max_tokens":
            if val is None:
                defaults[key] = None
            elif isinstance(val, bool) or not isinstance(val, int):
                raise ValueError("Config 'max_tokens' must be an integer")
            else:
                defaults[key] = int(val) if val > 0 else None
        elif key in ("temperature", "top_p", "min_p", "repeat_penalty"):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"Config '{key}' must be a number")
            defaults[key] = _validated_sampling_number(key, float(val), context="Config")

    if (
        "batch_size" in defaults
        and "ubatch_size" in defaults
        and defaults["ubatch_size"] > defaults["batch_size"]
    ):
        raise ValueError(
            f"Config 'ubatch_size' ({defaults['ubatch_size']}) must not exceed "
            f"'batch_size' ({defaults['batch_size']})"
        )

    return defaults


def _collect_unknown_config_keys(data: Dict[str, Any]) -> List[str]:
    """Return dotted names of config keys that will be ignored by the loader."""
    unknown: List[str] = []

    for section_name in ("defaults", "sampling"):
        section = data.get(section_name)
        if isinstance(section, dict):
            for raw_key in section:
                if _normalize_key(str(raw_key)) not in DEFAULT_SETTINGS:
                    unknown.append(f"{section_name}.{raw_key}")

    for section_name, section_keys in _CONFIG_SECTION_KEYS.items():
        section = data.get(section_name)
        if isinstance(section, dict):
            for raw_key in section:
                normalized = _normalize_key(str(raw_key))
                if section_keys.get(normalized, f"{section_name}_{normalized}") not in DEFAULT_SETTINGS:
                    unknown.append(f"{section_name}.{raw_key}")

    for raw_key in data:
        if raw_key in ("defaults", "sampling", "presets", *_CONFIG_SECTION_KEYS):
            continue
        if _normalize_key(str(raw_key)) not in DEFAULT_SETTINGS:
            unknown.append(str(raw_key))

    raw_presets = data.get("presets")
    if isinstance(raw_presets, dict):
        for preset_name, body in raw_presets.items():
            if not isinstance(body, dict):
                continue
            for raw_key in body:
                if _normalize_key(str(raw_key)) not in _PRESET_ALLOWED_KEYS:
                    unknown.append(f"presets.{preset_name}.{raw_key}")

    return sorted(set(unknown))


def load_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """
    Load user configuration and presets from config.toml.

    Returns:
        Dict with keys: ``path`` (Path), ``exists`` (bool),
        ``defaults`` (dict), ``presets`` (dict of preset_name -> dict).
    """
    path = get_config_path(config_path)
    presets: Dict[str, Dict[str, Any]] = copy.deepcopy(BUILTIN_PRESETS)

    if not path.exists():
        return {
            "path": path,
            "exists": False,
            "defaults": {},
            "presets": presets,
            "warnings": [],
        }

    if tomllib is None:
        raise RuntimeError(
            f"Cannot parse {path}: Python 3.11+ tomllib or 'tomli' package is required"
        )

    try:
        raw_text = path.read_text(encoding="utf-8")
        data = tomllib.loads(raw_text)
    except Exception as e:
        raise ValueError(f"Invalid TOML in config file {path}: {e}") from e

    if not isinstance(data, dict):
        raise ValueError(f"Config file {path} must define a TOML table")

    defaults = _extract_defaults_dict(data)

    raw_presets = data.get("presets")
    if raw_presets is not None:
        if not isinstance(raw_presets, dict):
            raise ValueError("Config section [presets] must be a table")
        for preset_name, preset_body in raw_presets.items():
            if not isinstance(preset_body, dict):
                raise ValueError(f"Preset '{preset_name}' must be a TOML table")
            norm_name = str(preset_name).strip().lower()
            if not norm_name:
                raise ValueError("Preset name cannot be empty")
            base = copy.deepcopy(presets.get(norm_name, {}))
            base.update(_normalize_preset_values(preset_body, norm_name))
            presets[norm_name] = base

    return {
        "path": path,
        "exists": True,
        "defaults": defaults,
        "presets": presets,
        "warnings": _collect_unknown_config_keys(data),
    }


def resolve_preset(name: str, presets: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Look up a sampling preset case-insensitively."""
    table = presets if presets is not None else BUILTIN_PRESETS
    key = name.strip().lower()
    if key not in table:
        available = ", ".join(sorted(table.keys()))
        raise ValueError(f"Unknown preset '{name}'. Available presets: {available}")
    return copy.deepcopy(table[key])


def resolve_runtime_settings(
    *,
    cli_values: Dict[str, Any],
    cli_sources: Dict[str, bool],
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Merge built-in defaults, config.toml defaults, presets, and explicit CLI flags.

    Precedence (lowest to highest):
      1. DEFAULT_SETTINGS
      2. config.toml preset (if ``preset`` is configured)
      3. config.toml explicit keys
      4. CLI ``--preset`` (if explicitly passed)
      5. Explicit CLI flags / env vars (where ``cli_sources[key]`` is True)
    """
    resolved = copy.deepcopy(DEFAULT_SETTINGS)
    presets = config.get("presets", BUILTIN_PRESETS)
    cfg_defaults = dict(config.get("defaults", {}))

    cfg_preset_name = cfg_defaults.get("preset")
    if isinstance(cfg_preset_name, str) and cfg_preset_name:
        resolved.update(resolve_preset(cfg_preset_name, presets))

    for key, val in cfg_defaults.items():
        if key in resolved:
            resolved[key] = val

    if cli_sources.get("preset") and cli_values.get("preset"):
        preset_name = str(cli_values["preset"]).strip()
        resolved.update(resolve_preset(preset_name, presets))
        resolved["preset"] = preset_name.lower()

    for key, val in cli_values.items():
        if key == "preset":
            continue
        if cli_sources.get(key, False) and key in resolved:
            resolved[key] = val

    return resolved


def render_default_config_toml() -> str:
    """Return a clean starter config.toml template with comments."""
    return (
        "# clichat user configuration (purely offline, no network calls)\n"
        "# CLI flags always override settings in this file.\n\n"
        "# model_dir = \"~/Downloads\"\n"
        "# model = \"Llama-3.2-3B-Instruct-Q4_K_M.gguf\"\n"
        "ctx_size = 4096\n"
        "ctx_policy = \"trim\"       # error | trim | compact\n"
        "ctx_warn_pct = 85         # show a notice above this % of the prompt budget\n"
        "threads = 0               # 0 = auto\n"
        "threads_batch = 0         # 0 = auto\n"
        "batch_size = 512\n"
        "ubatch_size = 512\n"
        "kv_type = \"f16\"           # f16 | q8_0 | q4_0\n"
        "mlock = false\n"
        "# flash_attn = false      # auto-enabled when kv_type != f16\n"
        "numa = \"disabled\"         # disabled | distribute | isolate | numactl | mirror\n"
        "show_speed = false\n"
        "markdown = false\n"
        "# preset = \"balanced\"     # precise | balanced | creative | coding\n\n"
        "[sampling]\n"
        "temperature = 0.7\n"
        "top_p = 0.95\n"
        "top_k = 40\n"
        "min_p = 0.05\n"
        "repeat_penalty = 1.1\n"
        "# max_tokens = 1024\n"
        "seed = -1\n\n"
        "# Example custom preset:\n"
        "# [presets.story]\n"
        "# temperature = 0.95\n"
        "# top_p = 0.95\n"
        "# top_k = 60\n"
        "# min_p = 0.02\n"
        "# repeat_penalty = 1.15\n\n"
        "# Optional offline RAG defaults:\n"
        "# [rag]\n"
        "# index = \"my-project\"     # built index name\n"
        "# top_k = 4\n"
        "# embed_model = \"nomic-embed-text.gguf\"\n\n"
        "# Optional sandboxed local tools defaults:\n"
        "# [tools]\n"
        "# enabled = false\n"
        "# root = \"~/projects/my-app\"\n\n"
        "# Optional run_command allowlist (defence-in-depth):\n"
        "# [run_command]\n"
        "# allowlist = [\"git\", \"python3\", \"pytest\", \"make\"]  # only these binaries may run\n\n"
        "# Optional image-generation GGUF defaults:\n"
        "# image_output_dir = \"~/Pictures/clichat\"\n"
        "# image_width = 512\n"
        "# image_height = 512\n"
        "image_steps = 20\n"
        "# image_cfg_scale = 7.0\n"
        "image_sampler = \"default\"\n"
        "image_scheduler = \"default\"\n"
    )
