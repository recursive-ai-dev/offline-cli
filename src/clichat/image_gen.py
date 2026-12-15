"""Offline CPU image generation engine for diffusion GGUF models (zero networking)."""

import ctypes
import math
import os
import secrets
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from ._atomic import _fsync_dir
from ._platform import available_cpu_count, release_unused_memory
from .info import probe_gguf_kind

try:
    import stable_diffusion_cpp as _sd_cpp
    from stable_diffusion_cpp import StableDiffusion
except ImportError:  # pragma: no cover - optional runtime dependency fallback
    _sd_cpp = None  # type: ignore[assignment]
    StableDiffusion = None  # type: ignore[assignment,misc]

_REAL_SD_CLS = StableDiffusion

IMAGE_SAMPLERS: Tuple[str, ...] = (
    "default",
    "euler",
    "euler_a",
    "heun",
    "dpm2",
    "dpm++2s_a",
    "dpm++2m",
    "dpm++2mv2",
    "ipndm",
    "ipndm_v",
    "lcm",
    "ddim_trailing",
    "tcd",
    "res_multistep",
    "res_2s",
    "er_sde",
)

IMAGE_SCHEDULERS: Tuple[str, ...] = (
    "default",
    "discrete",
    "karras",
    "exponential",
    "ays",
    "gits",
    "sgm_uniform",
    "simple",
    "smoothstep",
    "kl_optimal",
    "lcm",
    "bong_tangent",
)

IMAGE_RNG_TYPES: Tuple[str, ...] = ("cuda", "default", "cpu")

_PROGRESS_LOCK = threading.Lock()
_PROGRESS_HANDLER: Optional[Callable[[int, int, float], None]] = None
_PROGRESS_CB_REGISTERED = False
_GLOBAL_PROGRESS_CB_REF: Any = None


def _ensure_progress_callback_registered() -> None:
    """Register one persistent ctypes progress callback to avoid GC dangling-pointer crashes.

    Uses double-checked locking to ensure the callback is registered exactly once
    even under concurrent thread contention.
    """
    global _PROGRESS_CB_REGISTERED, _GLOBAL_PROGRESS_CB_REF
    # Fast path: already registered
    if _PROGRESS_CB_REGISTERED:
        return
    # Slow path: acquire lock and check again
    with _PROGRESS_LOCK:
        if _PROGRESS_CB_REGISTERED or _sd_cpp is None or StableDiffusion is not _REAL_SD_CLS:
            return

        @_sd_cpp.sd_progress_callback
        def _trampoline(step: int, steps: int, elapsed: float, _data: ctypes.c_void_p) -> None:
            handler = _PROGRESS_HANDLER
            if handler is not None:
                try:
                    handler(int(step), int(steps), float(elapsed))
                except Exception:
                    pass

        _GLOBAL_PROGRESS_CB_REF = _trampoline
        _sd_cpp.sd_set_progress_callback(_GLOBAL_PROGRESS_CB_REF, ctypes.c_void_p(0))
        _PROGRESS_CB_REGISTERED = True


def is_image_backend_available() -> bool:
    """Return True if stable-diffusion-cpp-python is installed or mocked."""
    return StableDiffusion is not None


def _require_image_backend() -> None:
    """Ensure the offline image backend is available before loading a diffusion GGUF."""
    if StableDiffusion is None:
        raise RuntimeError(
            "Image generation requires 'stable-diffusion-cpp-python'. "
            "Install it with: pip install stable-diffusion-cpp-python"
        )


def _is_finite_number(value: Any) -> bool:
    """Return True if value is a finite int or float (excluding bool)."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _default_resolution_for_arch(image_arch: Optional[str]) -> Tuple[int, int]:
    """Return sensible default (width, height) for the detected diffusion architecture."""
    arch_low = (image_arch or "").strip().lower()
    if any(
        tok in arch_low
        for tok in ("sdxl", "flux", "sd3", "qwen", "z-image", "chroma", "ovis", "ernie", "anima", "flex")
    ):
        return 1024, 1024
    return 512, 512


def _default_cfg_for_arch(image_arch: Optional[str]) -> float:
    """Return sensible default CFG scale for the detected diffusion architecture."""
    arch_low = (image_arch or "").strip().lower()
    if any(tok in arch_low for tok in ("flux", "z-image", "chroma")):
        return 1.0
    return 7.0


# Upper bounds for diffusion parameters: accidental huge values otherwise
# reach the native backend and OOM/hang the process instead of failing
# cleanly at validation time. Generous vs. any sane CPU generation.
_MAX_IMAGE_DIMENSION = 4096
_MAX_IMAGE_PIXELS = 8_388_608
_MAX_IMAGE_STEPS = 200
_MAX_IMAGE_BATCH_COUNT = 16
_MAX_IMAGE_SCALE = 50.0
_MIN_CLIP_SKIP = -1
_MAX_CLIP_SKIP = 24


def _validate_dimension(value: int, label: str) -> int:
    """Validate an image width/height in pixel space."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    if value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    if value > _MAX_IMAGE_DIMENSION:
        raise ValueError(f"{label} must be at most {_MAX_IMAGE_DIMENSION} (got {value})")
    if value % 8 != 0:
        raise ValueError(f"{label} must be a multiple of 8 (got {value})")
    return int(value)


def _validate_pixel_count(width: int, height: int) -> None:
    if width * height > _MAX_IMAGE_PIXELS:
        raise ValueError(
            f"Image size {width}x{height} exceeds the maximum of "
            f"{_MAX_IMAGE_PIXELS} pixels; reduce width/height"
        )


def _validate_steps(value: int) -> int:
    if isinstance(value, bool) or int(value) < 1:
        raise ValueError("steps must be a positive integer")
    if int(value) > _MAX_IMAGE_STEPS:
        raise ValueError(f"steps must be at most {_MAX_IMAGE_STEPS} (got {value})")
    return int(value)


def _validate_batch_count(value: int) -> int:
    if isinstance(value, bool) or int(value) < 1:
        raise ValueError("batch_count must be at least 1")
    if int(value) > _MAX_IMAGE_BATCH_COUNT:
        raise ValueError(f"batch_count must be at most {_MAX_IMAGE_BATCH_COUNT} (got {value})")
    return int(value)


def _validate_scale(value: float, label: str) -> float:
    if not _is_finite_number(value) or float(value) < 0.0:
        raise ValueError(f"{label} must be a finite non-negative number")
    if float(value) > _MAX_IMAGE_SCALE:
        raise ValueError(f"{label} must be at most {_MAX_IMAGE_SCALE:g} (got {value})")
    return float(value)


def _validate_clip_skip(value: int) -> int:
    clipped = int(value)
    if clipped < _MIN_CLIP_SKIP or clipped > _MAX_CLIP_SKIP:
        raise ValueError(
            f"clip_skip must be between {_MIN_CLIP_SKIP} and {_MAX_CLIP_SKIP} (got {value})"
        )
    return clipped


def _validate_optional_local_path(raw: Optional[str], label: str, *, expect_dir: bool = False) -> str:
    """Validate an optional local file or directory path without touching any network."""
    if not raw or not str(raw).strip():
        return ""
    p = Path(str(raw).strip()).expanduser()
    if expect_dir:
        if not p.is_dir():
            raise FileNotFoundError(f"{label} directory not found: {p}")
    else:
        if not p.is_file():
            raise FileNotFoundError(f"{label} file not found: {p}")
    return str(p)


def _resolve_output_targets(
    output_arg: Optional[Path],
    *,
    output_dir: Path,
    batch_count: int,
    seed: int,
) -> List[Path]:
    """Resolve one or more non-clobbering local output image file paths."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    supported_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}

    def _auto_names(base: Path) -> List[Path]:
        targets: List[Path] = []
        for idx in range(batch_count):
            img_seed = seed + idx if batch_count > 1 else seed
            suffix_idx = "" if batch_count == 1 else f"_{idx + 1}"
            candidate = base / f"clichat_{ts}_{img_seed}{suffix_idx}.png"
            counter = 2
            while candidate.exists() or candidate in targets:
                candidate = base / f"clichat_{ts}_{img_seed}{suffix_idx}_{counter}.png"
                counter += 1
            targets.append(candidate)
        return targets

    if output_arg is None:
        return _auto_names(output_dir.expanduser())

    expanded = output_arg.expanduser()
    if expanded.is_dir() or str(output_arg).endswith(("/", "\\")):
        return _auto_names(expanded)

    ext = expanded.suffix.lower()
    if not ext:
        expanded = expanded.with_suffix(".png")
    elif ext not in supported_exts:
        raise ValueError(
            f"Unsupported image extension '{ext}'. Use one of: {', '.join(sorted(supported_exts))}"
        )

    def _uniquified(candidate: Path, taken: List[Path]) -> Path:
        counter = 2
        while candidate.exists() or candidate in taken:
            candidate = expanded.with_name(
                f"{candidate.stem}_{counter}{candidate.suffix}"
                if candidate != expanded
                else f"{expanded.stem}_{counter}{expanded.suffix}"
            )
            counter += 1
        return candidate

    if batch_count == 1:
        # Explicit paths are non-clobbering too: an existing file at the
        # requested path is preserved and a _2/_3 sibling is used instead.
        return [_uniquified(expanded, [])]

    targets: List[Path] = []
    for idx in range(batch_count):
        candidate = expanded.with_name(f"{expanded.stem}_{idx + 1}{expanded.suffix}")
        targets.append(_uniquified(candidate, targets))
    return targets


def _save_image_atomic(image: Any, target_path: Path) -> Path:
    """Atomically write a PIL Image (or bytes-backed image object) to disk."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    ext = target_path.suffix.lower() or ".png"
    fmt_map = {
        ".png": "PNG",
        ".jpg": "JPEG",
        ".jpeg": "JPEG",
        ".webp": "WEBP",
        ".bmp": "BMP",
        ".tiff": "TIFF",
    }
    pil_fmt = fmt_map.get(ext, "PNG")

    to_save = image
    if pil_fmt in ("JPEG", "BMP") and getattr(image, "mode", None) in ("RGBA", "LA", "P"):
        to_save = image.convert("RGB")

    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target_path.parent,
            prefix=f".{target_path.name}.",
            suffix=ext,
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            to_save.save(tmp, format=pil_fmt)
            tmp.flush()
            os.fsync(tmp.fileno())
        # Exclusive publish: link(2) atomically fails if the destination
        # appeared during generation, in which case retry at the next
        # _2/_3 sibling instead of clobbering the racing file. Fall back
        # to replace only where hard links are unavailable.
        published = target_path
        for _attempt in range(1000):
            try:
                os.link(tmp_path, published)
                break
            except FileExistsError:
                stem = target_path.stem
                suffix = target_path.suffix
                counter = 2
                candidate = target_path.with_name(f"{stem}_{counter}{suffix}")
                while candidate.exists():
                    counter += 1
                    candidate = target_path.with_name(f"{stem}_{counter}{suffix}")
                published = candidate
            except OSError:
                os.replace(tmp_path, published)
                break
        else:  # pragma: no cover - 1000 collisions is pathological
            raise FileExistsError(f"Could not find a free output path near {target_path}")
        tmp_path.unlink(missing_ok=True)
        _fsync_dir(target_path.parent)
        return published
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _parse_size_spec(spec: str) -> Tuple[int, int]:
    """Parse ``WxH`` size specification into validated (width, height)."""
    cleaned = spec.strip().lower().replace("*", "x")
    if "x" not in cleaned:
        raise ValueError("Size must use WxH format (e.g. 512x512)")
    w_raw, h_raw = cleaned.split("x", 1)
    if not (w_raw.strip().isascii() and w_raw.strip().isdigit()) or not (h_raw.strip().isascii() and h_raw.strip().isdigit()):
        raise ValueError("Width and height must be positive integers (e.g. 512x512)")
    width = _validate_dimension(int(w_raw.strip()), "width")
    height = _validate_dimension(int(h_raw.strip()), "height")
    _validate_pixel_count(width, height)
    return width, height


class ImageSession:
    """Manages an offline CPU image generation session backed by stable-diffusion.cpp."""

    def __init__(
        self,
        model_path: str,
        *,
        threads: int = 0,
        width: Optional[int] = None,
        height: Optional[int] = None,
        steps: int = 20,
        cfg_scale: Optional[float] = None,
        guidance: float = 3.5,
        sample_method: str = "default",
        scheduler: str = "default",
        rng_type: str = "cuda",
        negative_prompt: str = "",
        seed: int = -1,
        clip_skip: int = -1,
        batch_count: int = 1,
        strength: float = 0.75,
        flash_attn: bool = False,
        vae_tiling: bool = False,
        mmap: bool = True,
        vae_path: Optional[str] = None,
        clip_l_path: Optional[str] = None,
        clip_g_path: Optional[str] = None,
        t5xxl_path: Optional[str] = None,
        llm_path: Optional[str] = None,
        taesd_path: Optional[str] = None,
        lora_dir: Optional[str] = None,
        control_net_path: Optional[str] = None,
        upscaler_path: Optional[str] = None,
        output_dir: Optional[Path] = None,
    ) -> None:
        _require_image_backend()
        if threads < 0:
            raise ValueError("Threads must be 0 (auto) or positive")

        model_file = Path(model_path).expanduser()
        kind_info = probe_gguf_kind(model_file)
        if kind_info.get("is_image_companion"):
            comps = ", ".join(kind_info.get("image_components") or ["component"])
            raise ValueError(
                f"'{model_file.name}' is a companion image component ({comps}), not a runnable diffusion model"
            )

        self.model_path = str(model_file)
        self.image_arch: Optional[str] = kind_info.get("image_arch")
        self.image_components: List[str] = list(kind_info.get("image_components") or [])
        self.is_standalone_diffusion: bool = bool(kind_info.get("is_standalone_diffusion", False))

        default_w, default_h = _default_resolution_for_arch(self.image_arch)
        default_cfg = _default_cfg_for_arch(self.image_arch)

        self.threads = int(threads)
        self.width = _validate_dimension(default_w if width is None else int(width), "width")
        self.height = _validate_dimension(default_h if height is None else int(height), "height")
        self.steps = 20
        self.cfg_scale = default_cfg
        self.guidance = 3.5
        self.sample_method = "default"
        self.scheduler = "default"
        self.rng_type = "cuda"
        self.negative_prompt = str(negative_prompt or "")
        self.seed = int(seed) if seed >= 0 else -1
        self.clip_skip = int(clip_skip)
        self.batch_count = 1
        self.strength = 0.75
        self.flash_attn = bool(flash_attn)
        self.vae_tiling = bool(vae_tiling)
        self.mmap = bool(mmap)

        self.set_steps(steps)
        self.set_cfg_scale(default_cfg if cfg_scale is None else cfg_scale)
        self.set_guidance(guidance)
        self.set_sampler(sample_method)
        self.set_scheduler(scheduler)
        self.set_rng_type(rng_type)
        self.set_batch_count(batch_count)
        self.set_strength(strength)

        self.vae_path = _validate_optional_local_path(vae_path, "VAE")
        self.clip_l_path = _validate_optional_local_path(clip_l_path, "CLIP-L")
        self.clip_g_path = _validate_optional_local_path(clip_g_path, "CLIP-G")
        self.t5xxl_path = _validate_optional_local_path(t5xxl_path, "T5-XXL")
        self.llm_path = _validate_optional_local_path(llm_path, "LLM text encoder")
        self.taesd_path = _validate_optional_local_path(taesd_path, "TAESD")
        self.lora_dir = _validate_optional_local_path(lora_dir, "LoRA", expect_dir=True)
        self.control_net_path = _validate_optional_local_path(control_net_path, "ControlNet")
        self.upscaler_path = _validate_optional_local_path(upscaler_path, "Upscaler")

        self.output_dir = (output_dir or Path.cwd()).expanduser()
        self.last_stats: Optional[Dict[str, Any]] = None
        self.history: List[Dict[str, Any]] = []
        self.last_prompt: Optional[str] = None

        self.sd: Any = None
        self._load_model()

    def _effective_threads(self) -> int:
        if self.threads > 0:
            return self.threads
        return max(available_cpu_count() // 2, 1)

    def _build_sd_kwargs(self) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {
            "n_threads": self._effective_threads(),
            "enable_mmap": self.mmap,
            "offload_params_to_cpu": False,
            "flash_attn": self.flash_attn,
            "diffusion_flash_attn": self.flash_attn,
            "rng_type": self.rng_type,
            "sampler_rng_type": self.rng_type,
            "verbose": False,
        }
        if self.is_standalone_diffusion:
            kwargs["diffusion_model_path"] = self.model_path
        else:
            kwargs["model_path"] = self.model_path
        if self.vae_path:
            kwargs["vae_path"] = self.vae_path
        if self.clip_l_path:
            kwargs["clip_l_path"] = self.clip_l_path
        if self.clip_g_path:
            kwargs["clip_g_path"] = self.clip_g_path
        if self.t5xxl_path:
            kwargs["t5xxl_path"] = self.t5xxl_path
        if self.llm_path:
            kwargs["llm_path"] = self.llm_path
        if self.taesd_path:
            kwargs["taesd_path"] = self.taesd_path
        if self.lora_dir:
            kwargs["lora_model_dir"] = self.lora_dir
        if self.control_net_path:
            kwargs["control_net_path"] = self.control_net_path
        if self.upscaler_path:
            kwargs["upscaler_path"] = self.upscaler_path
        return kwargs

    def _load_model(self) -> None:
        _require_image_backend()  # raises unless StableDiffusion is available
        if self.is_standalone_diffusion and not (
            self.vae_path
            or self.taesd_path
            or self.clip_l_path
            or self.clip_g_path
            or self.t5xxl_path
            or self.llm_path
        ):
            raise RuntimeError(
                f"'{Path(self.model_path).name}' is a standalone diffusion UNet/DiT GGUF without "
                "embedded text encoder/VAE. Pass local companion paths with --vae and "
                "--clip-l / --clip-g / --t5xxl / --llm."
            )
        kwargs = self._build_sd_kwargs()
        try:
            self.sd = StableDiffusion(**kwargs)
        except Exception as exc:
            if self.is_standalone_diffusion:
                raise RuntimeError(
                    f"Failed to load standalone diffusion GGUF '{Path(self.model_path).name}': {exc}. "
                    "Ensure required local companion files (--vae, --clip-l, --clip-g, --t5xxl, --llm) are provided."
                ) from exc
            raise

    def close(self) -> None:
        """Free the loaded diffusion context from memory."""
        sd = getattr(self, "sd", None)
        if sd is not None:
            if hasattr(sd, "close"):
                try:
                    sd.close()
                except Exception:
                    pass
            self.sd = None
            # Diffusion contexts are large; return heap pages to the OS so a
            # long-lived chat can switch models without permanent RSS growth.
            release_unused_memory()

    def __enter__(self) -> "ImageSession":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def set_model(self, model_path: str) -> None:
        """Reload with a different local image generation GGUF model."""
        new_file = Path(model_path).expanduser()
        kind_info = probe_gguf_kind(new_file)
        if kind_info.get("is_image_companion"):
            raise ValueError(f"'{new_file.name}' is a companion image component, not runnable")

        old_state = {
            "model_path": self.model_path,
            "image_arch": self.image_arch,
            "image_components": list(self.image_components),
            "is_standalone_diffusion": self.is_standalone_diffusion,
        }
        self.close()
        self.model_path = str(new_file)
        self.image_arch = kind_info.get("image_arch")
        self.image_components = list(kind_info.get("image_components") or [])
        self.is_standalone_diffusion = bool(kind_info.get("is_standalone_diffusion", False))
        try:
            self._load_model()
        except Exception:
            self.model_path = old_state["model_path"]
            self.image_arch = old_state["image_arch"]
            self.image_components = old_state["image_components"]
            self.is_standalone_diffusion = old_state["is_standalone_diffusion"]
            try:
                self._load_model()
            except Exception:
                self.sd = None
            raise

    def set_width(self, value: int) -> int:
        self.width = _validate_dimension(int(value), "width")
        return self.width

    def set_height(self, value: int) -> int:
        self.height = _validate_dimension(int(value), "height")
        return self.height

    def set_size(self, spec: str) -> Tuple[int, int]:
        w, h = _parse_size_spec(spec)
        self.width = w
        self.height = h
        return w, h

    def set_steps(self, value: int) -> int:
        self.steps = _validate_steps(value)
        return self.steps

    def set_cfg_scale(self, value: float) -> float:
        self.cfg_scale = _validate_scale(value, "cfg_scale")
        return self.cfg_scale

    def set_guidance(self, value: float) -> float:
        self.guidance = _validate_scale(value, "guidance")
        return self.guidance

    def set_sampler(self, value: str) -> str:
        cleaned = value.strip().lower()
        if cleaned == "auto":
            cleaned = "default"
        if cleaned not in IMAGE_SAMPLERS:
            raise ValueError(f"Unsupported sampler '{value}'. Choose from: {', '.join(IMAGE_SAMPLERS)}")
        self.sample_method = cleaned
        return self.sample_method

    def set_scheduler(self, value: str) -> str:
        cleaned = value.strip().lower()
        if cleaned == "auto":
            cleaned = "default"
        if cleaned not in IMAGE_SCHEDULERS:
            raise ValueError(
                f"Unsupported scheduler '{value}'. Choose from: {', '.join(IMAGE_SCHEDULERS)}"
            )
        self.scheduler = cleaned
        return self.scheduler

    def set_rng_type(self, value: str) -> str:
        cleaned = value.strip().lower()
        if cleaned not in IMAGE_RNG_TYPES:
            raise ValueError(f"Unsupported rng_type '{value}'. Choose from: {', '.join(IMAGE_RNG_TYPES)}")
        self.rng_type = cleaned
        return self.rng_type

    def set_seed(self, value: int) -> int:
        self.seed = int(value) if int(value) >= 0 else -1
        return self.seed

    def set_threads(self, value: int) -> int:
        if isinstance(value, bool) or int(value) < 0:
            raise ValueError("Threads must be 0 (auto) or positive")
        new_threads = int(value)
        if new_threads != self.threads:
            old_threads = self.threads
            self.threads = new_threads
            if self.sd is not None:
                self.close()
                try:
                    self._load_model()
                except Exception:
                    self.threads = old_threads
                    try:
                        self._load_model()
                    except Exception:
                        self.sd = None
                    raise
        return self.threads

    def set_clip_skip(self, value: int) -> int:
        self.clip_skip = _validate_clip_skip(value)
        return self.clip_skip

    def set_batch_count(self, value: int) -> int:
        self.batch_count = _validate_batch_count(value)
        return self.batch_count

    def set_strength(self, value: float) -> float:
        if not _is_finite_number(value) or not (0.0 <= float(value) <= 1.0):
            raise ValueError("strength must be in [0.0, 1.0]")
        self.strength = float(value)
        return self.strength

    def set_negative_prompt(self, value: Optional[str]) -> str:
        self.negative_prompt = value.strip() if isinstance(value, str) else ""
        return self.negative_prompt

    def get_params(self) -> Dict[str, Any]:
        """Return current image generation parameters."""
        return {
            "model": Path(self.model_path).name,
            "model_kind": "image",
            "image_arch": self.image_arch or "Stable Diffusion",
            "width": self.width,
            "height": self.height,
            "steps": self.steps,
            "cfg_scale": self.cfg_scale,
            "guidance": self.guidance,
            "sample_method": self.sample_method,
            "scheduler": self.scheduler,
            "rng_type": self.rng_type,
            "negative_prompt": self.negative_prompt,
            "seed": self.seed,
            "clip_skip": self.clip_skip,
            "batch_count": self.batch_count,
            "strength": self.strength,
            "threads": self.threads,
            "flash_attn": self.flash_attn,
            "vae_tiling": self.vae_tiling,
            "mmap": self.mmap,
            "output_dir": str(self.output_dir),
        }

    def generate(
        self,
        prompt: str,
        *,
        negative_prompt: Optional[str] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        steps: Optional[int] = None,
        cfg_scale: Optional[float] = None,
        guidance: Optional[float] = None,
        sample_method: Optional[str] = None,
        scheduler: Optional[str] = None,
        seed: Optional[int] = None,
        clip_skip: Optional[int] = None,
        batch_count: Optional[int] = None,
        init_image: Optional[Path] = None,
        mask_image: Optional[Path] = None,
        strength: Optional[float] = None,
        control_image: Optional[Path] = None,
        control_strength: float = 0.9,
        output_path: Optional[Path] = None,
        progress_callback: Optional[Callable[[int, int, float], None]] = None,
    ) -> Dict[str, Any]:
        """Generate one or more images locally on CPU and save them atomically."""
        if self.sd is None:
            raise RuntimeError("Image model is not loaded")

        clean_prompt = prompt.strip()
        if not clean_prompt:
            raise ValueError("Prompt cannot be empty")

        eff_neg = self.negative_prompt if negative_prompt is None else str(negative_prompt)
        eff_w = self.width if width is None else _validate_dimension(int(width), "width")
        eff_h = self.height if height is None else _validate_dimension(int(height), "height")
        eff_steps = self.steps if steps is None else _validate_steps(steps)
        _validate_pixel_count(eff_w, eff_h)
        if cfg_scale is None:
            eff_cfg = self.cfg_scale
        else:
            eff_cfg = _validate_scale(cfg_scale, "cfg_scale")
        if guidance is None:
            eff_guidance = self.guidance
        else:
            eff_guidance = _validate_scale(guidance, "guidance")
        if sample_method is None:
            eff_sampler = self.sample_method
        else:
            eff_sampler = sample_method.strip().lower()
            if eff_sampler == "auto":
                eff_sampler = "default"
            if eff_sampler not in IMAGE_SAMPLERS:
                raise ValueError(
                    f"Unsupported sampler '{sample_method}'. Choose from: {', '.join(IMAGE_SAMPLERS)}"
                )
        if scheduler is None:
            eff_sched = self.scheduler
        else:
            eff_sched = scheduler.strip().lower()
            if eff_sched == "auto":
                eff_sched = "default"
            if eff_sched not in IMAGE_SCHEDULERS:
                raise ValueError(
                    f"Unsupported scheduler '{scheduler}'. Choose from: {', '.join(IMAGE_SCHEDULERS)}"
                )
        eff_clip_skip = self.clip_skip if clip_skip is None else _validate_clip_skip(clip_skip)
        eff_batch = self.batch_count if batch_count is None else _validate_batch_count(batch_count)
        if strength is None:
            eff_strength = self.strength
        else:
            if not _is_finite_number(strength) or not (0.0 <= float(strength) <= 1.0):
                raise ValueError("strength must be in [0.0, 1.0]")
            eff_strength = float(strength)
        if not _is_finite_number(control_strength) or float(control_strength) < 0.0:
            raise ValueError("control_strength must be a finite non-negative number")

        raw_seed = self.seed if seed is None else int(seed)
        actual_seed = raw_seed if raw_seed >= 0 else secrets.randbelow(2**31 - 1)

        init_str: Optional[str] = None
        if init_image is not None:
            init_p = init_image.expanduser()
            if not init_p.is_file():
                raise FileNotFoundError(f"Init image not found: {init_p}")
            init_str = str(init_p)

        mask_str: Optional[str] = None
        if mask_image is not None:
            if init_str is None:
                raise ValueError("--mask-image requires --init-image")
            mask_p = mask_image.expanduser()
            if not mask_p.is_file():
                raise FileNotFoundError(f"Mask image not found: {mask_p}")
            mask_str = str(mask_p)

        control_str: Optional[str] = None
        if control_image is not None:
            ctrl_p = control_image.expanduser()
            if not ctrl_p.is_file():
                raise FileNotFoundError(f"Control image not found: {ctrl_p}")
            control_str = str(ctrl_p)

        target_paths = _resolve_output_targets(
            output_path,
            output_dir=self.output_dir,
            batch_count=eff_batch,
            seed=actual_seed,
        )

        gen_kwargs: Dict[str, Any] = {
            "prompt": clean_prompt,
            "negative_prompt": eff_neg,
            "clip_skip": eff_clip_skip,
            "width": eff_w,
            "height": eff_h,
            "cfg_scale": eff_cfg,
            "guidance": eff_guidance,
            "scheduler": eff_sched,
            "sample_method": eff_sampler,
            "sample_steps": eff_steps,
            "strength": eff_strength,
            "seed": actual_seed,
            "batch_count": eff_batch,
            "vae_tiling": self.vae_tiling,
            "upscale_factor": 2 if self.upscaler_path else 1,
        }
        if init_str is not None:
            gen_kwargs["init_image"] = init_str
        if mask_str is not None:
            gen_kwargs["mask_image"] = mask_str
        if control_str is not None:
            gen_kwargs["control_image"] = control_str
            gen_kwargs["control_strength"] = float(control_strength)

        global _PROGRESS_HANDLER
        t_start = time.perf_counter()
        if StableDiffusion is _REAL_SD_CLS:
            # Register outside the lock: it acquires _PROGRESS_LOCK itself and
            # the lock is non-reentrant, so calling it under the lock deadlocks.
            _ensure_progress_callback_registered()
            with _PROGRESS_LOCK:
                _PROGRESS_HANDLER = progress_callback
                try:
                    images = self.sd.generate_image(**gen_kwargs)
                finally:
                    _PROGRESS_HANDLER = None
        else:
            if progress_callback is not None:
                gen_kwargs["progress_callback"] = progress_callback
            images = self.sd.generate_image(**gen_kwargs)
        gen_time_s = max(time.perf_counter() - t_start, 1e-9)

        if not images:
            raise RuntimeError("Diffusion backend returned no images")

        saved_paths: List[Path] = []
        for idx, img in enumerate(images):
            dest = (
                target_paths[idx]
                if idx < len(target_paths)
                else target_paths[-1].with_name(f"{target_paths[-1].stem}_{idx + 1}{target_paths[-1].suffix}")
            )
            saved_paths.append(_save_image_atomic(img, dest))

        record: Dict[str, Any] = {
            "prompt": clean_prompt,
            "negative_prompt": eff_neg,
            "width": eff_w,
            "height": eff_h,
            "steps": eff_steps,
            "cfg_scale": eff_cfg,
            "guidance": eff_guidance,
            "sample_method": eff_sampler,
            "scheduler": eff_sched,
            "seed": actual_seed,
            "batch_count": len(saved_paths),
            "gen_time_s": gen_time_s,
            "output_paths": [str(p) for p in saved_paths],
        }
        self.last_prompt = clean_prompt
        self.last_stats = record
        self.history.append(record)
        return record
