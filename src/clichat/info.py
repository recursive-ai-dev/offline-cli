"""GGUF metadata inspection and CPU memory estimation via vocab_only loading or GGUF header."""

import re
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ._llama_compat import create_llama_instance, suppress_stdout_stderr

# ``llama_cpp`` / ``Llama`` / ``_REAL_LLAMA_CLS`` are resolved lazily (PEP 562
# plus the helpers below) so pure-Python GGUF header probing — ``clichat list``
# filtering, model-kind classification — works without loading the native
# library, and degrades gracefully when it is missing/unloadable (e.g. an
# air-gapped kernel with no loadable modules for its GPU/accelerator stack).
_llama_import_cache: List[Any] = []


def _import_llama() -> Tuple[Any, Any]:
    """Import (llama_cpp module, Llama class) once; (None, None) if unavailable."""
    if not _llama_import_cache:
        try:
            import llama_cpp as _mod
            from llama_cpp import Llama as _cls
        except Exception:
            _mod, _cls = None, None  # type: ignore[assignment]
        _llama_import_cache.append((_mod, _cls))
    return _llama_import_cache[0]


def _resolve_llama() -> Tuple[Any, Any, Any]:
    """Return (llama_cpp, Llama, _REAL_LLAMA_CLS) honouring module-global patches."""
    mod = globals().get("llama_cpp")
    cls = globals().get("Llama")
    real = globals().get("_REAL_LLAMA_CLS")
    if mod is None or cls is None or real is None:
        loaded_mod, loaded_cls = _import_llama()
        if mod is None:
            mod = loaded_mod
            globals()["llama_cpp"] = mod
        if cls is None:
            cls = loaded_cls
            globals()["Llama"] = cls
        if real is None:
            real = loaded_cls
            globals()["_REAL_LLAMA_CLS"] = real
    return mod, cls, real


def __getattr__(name: str) -> Any:
    if name == "llama_cpp":
        return _resolve_llama()[0]
    if name == "Llama":
        return _resolve_llama()[1]
    if name == "_REAL_LLAMA_CLS":
        return _resolve_llama()[2]
    if name == "GGUF_FILE_TYPES":
        return _ftype_map()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

KV_CACHE_BYTES_PER_ELEMENT: Dict[str, float] = {
    "f16": 2.0,
    "q8_0": 34.0 / 32.0,
    "q4_0": 18.0 / 32.0,
}

# GGML block size & block byte size for quantized KV cache row alignment.
_KV_BLOCK_SPEC: Dict[str, Tuple[int, int]] = {
    "f16": (1, 2),
    "q8_0": (32, 34),
    "q4_0": (32, 18),
}

# Standard GGML tensor types (id -> (block_size, bytes_per_block)) for header size sums.
_GGML_TENSOR_TYPES: Dict[int, Tuple[int, int]] = {
    0: (1, 4),     # F32
    1: (1, 2),     # F16
    2: (32, 18),   # Q4_0
    3: (32, 20),   # Q4_1
    6: (32, 22),   # Q5_0
    7: (32, 24),   # Q5_1
    8: (32, 34),   # Q8_0
    9: (32, 36),   # Q8_1
    10: (256, 84),   # Q2_K
    11: (256, 110),  # Q3_K
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    15: (256, 292),  # Q8_K
    16: (256, 50),   # IQ2_XXS
    17: (256, 66),   # IQ2_XS
    18: (256, 110),  # IQ3_XXS
    19: (256, 50),   # IQ1_S
    20: (32, 18),    # IQ4_NL
    21: (256, 110),  # IQ3_S
    22: (256, 82),   # IQ2_S
    23: (256, 136),  # IQ4_XS
    24: (1, 1),      # I8
    25: (1, 2),      # I16
    26: (1, 4),      # I32
    27: (1, 8),      # I64
    28: (1, 8),      # F64
    29: (256, 56),   # IQ1_M
    30: (1, 2),      # BF16
}

_GGML_TYPE_NAMES: Dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    29: "IQ1_M",
    30: "BF16",
}

_IMAGE_GEN_ARCH_NAMES = {
    "sd1",
    "sd2",
    "sdxl",
    "sd3",
    "flux",
    "flux2",
    "wan",
    "z_image",
    "qwen_image",
    "chroma",
    "auraflow",
    "lumina2",
    "stable-diffusion",
    "stable_diffusion",
}

_AUDIO_ARCH_NAMES = {"kokoro", "bark", "parler", "musicgen"}

_FILENAME_QUANT_RE = re.compile(
    r"(?<![A-Za-z0-9])(IQ[1-4]_[A-Z0-9_]+|TQ[12]_[0-9]+|Q[1-8]_[A-Z0-9_]+|MXFP4(?:_MOE)?|NVFP4|BF16|F16|F32)(?![A-Za-z0-9])",
    re.IGNORECASE,
)


def _classify_tensors_and_arch(
    metadata: Dict[str, Any],
    signals: Dict[str, Any],
) -> Dict[str, Any]:
    """Classify GGUF model kind (text/image/audio) and diffusion subtype from header signals."""
    raw_arch = metadata.get("general.architecture")
    arch_str = str(raw_arch).strip().lower() if isinstance(raw_arch, str) else ""
    raw_tags = metadata.get("general.tags")
    tags_low = (
        {str(t).strip().lower() for t in raw_tags if isinstance(t, str)}
        if isinstance(raw_tags, list)
        else set()
    )

    has_denoiser = bool(signals.get("has_denoiser"))
    has_clip = bool(signals.get("has_clip"))
    has_vae = bool(signals.get("has_vae"))
    has_llm = bool(signals.get("has_llm"))

    if not has_denoiser and not has_clip and not has_vae:
        if arch_str in _AUDIO_ARCH_NAMES or "text-to-speech" in tags_low:
            return {
                "model_kind": "audio",
                "image_arch": None,
                "image_components": [],
                "is_standalone_diffusion": False,
                "is_image_companion": False,
            }
        if arch_str in _IMAGE_GEN_ARCH_NAMES:
            return {
                "model_kind": "image",
                "image_arch": str(raw_arch).strip(),
                "image_components": ["denoiser"],
                "is_standalone_diffusion": True,
                "is_image_companion": False,
            }
        return {
            "model_kind": "text",
            "image_arch": None,
            "image_components": [],
            "is_standalone_diffusion": False,
            "is_image_companion": False,
        }

    # Avoid misclassifying pure LLM GGUFs that happen to contain no diffusion tensors.
    if has_llm and not has_denoiser and not has_vae:
        return {
            "model_kind": "text",
            "image_arch": None,
            "image_components": [],
            "is_standalone_diffusion": False,
            "is_image_companion": False,
        }

    components: List[str] = []
    if has_clip:
        components.append("clip")
    if has_denoiser:
        components.append("denoiser")
    if has_vae:
        components.append("vae")

    is_image_companion = not has_denoiser and (has_clip or has_vae)
    is_standalone_diffusion = has_denoiser and not (has_clip and has_vae)

    if not has_denoiser:
        arch_label = "VAE" if has_vae and not has_clip else ("CLIP/Text Encoder" if has_clip else "Image Component")
        return {
            "model_kind": "image",
            "image_arch": arch_label,
            "image_components": components,
            "is_standalone_diffusion": False,
            "is_image_companion": is_image_companion,
        }

    # Mirror stable-diffusion.cpp ModelLoader::get_sd_version() detection logic.
    token_emb_dim = signals.get("token_emb_dim")
    cross_attn_dim = signals.get("cross_attn_dim")
    input_in_channels = signals.get("input_in_channels")
    img_in_dim = signals.get("img_in_dim")
    patch_emb_channels = signals.get("patch_emb_channels")
    is_inpaint = input_in_channels == 9
    is_ip2p = input_in_channels == 8

    image_arch = "Stable Diffusion"
    if signals.get("is_chroma_radiance"):
        image_arch = "Chroma Radiance"
    elif signals.get("is_sd3"):
        image_arch = "SD3.x"
    elif signals.get("is_qwen_image"):
        image_arch = "Qwen Image"
    elif signals.get("is_anima"):
        image_arch = "Anima"
    elif signals.get("is_ovis_image"):
        image_arch = "Ovis Image"
    elif signals.get("is_z_image"):
        image_arch = "Z-Image"
    elif signals.get("is_ernie_image"):
        image_arch = "Ernie Image"
    elif signals.get("is_svd"):
        image_arch = "SVD"
    elif signals.get("is_wan"):
        if patch_emb_channels == 184320 and not signals.get("has_img_emb"):
            image_arch = "Wan 2.2 I2V"
        elif patch_emb_channels == 147456 and not signals.get("has_img_emb"):
            image_arch = "Wan 2.2 TI2V"
        else:
            image_arch = "Wan 2.x"
    elif signals.get("is_flux2"):
        image_arch = "FLUX.2" if signals.get("has_single_block_47") else "FLUX.2 klein"
    elif signals.get("is_flux"):
        if img_in_dim == 384:
            image_arch = "FLUX Fill"
        elif img_in_dim == 128:
            image_arch = "FLUX Control"
        elif img_in_dim == 196:
            image_arch = "Flex.2"
        else:
            image_arch = "FLUX"
    elif (signals.get("is_unet") and signals.get("has_multiple_encoders")) or (
        signals.get("is_unet") and (signals.get("has_label_emb") or cross_attn_dim == 2048)
    ):
        if is_inpaint:
            image_arch = "SDXL Inpaint"
        elif is_ip2p:
            image_arch = "SDXL Instruct-Pix2Pix"
        elif not signals.get("has_middle_block_1"):
            image_arch = "SDXL (Vega)" if not signals.get("has_output_block_311") else "SDXL (SSD1B)"
        else:
            image_arch = "SDXL"
    elif token_emb_dim == 768 or cross_attn_dim == 768:
        if is_inpaint:
            image_arch = "SD 1.x Inpaint"
        elif is_ip2p:
            image_arch = "SD 1.x Instruct-Pix2Pix"
        elif not signals.get("has_middle_block_1") and signals.get("has_seen_middle_check"):
            image_arch = "SDXS (512-DS)" if not signals.get("has_output_block_71") else "SD 1.x Tiny UNet"
        else:
            image_arch = "SD 1.x"
    elif token_emb_dim == 1024 or cross_attn_dim == 1024:
        if is_inpaint:
            image_arch = "SD 2.x Inpaint"
        elif not signals.get("has_middle_block_1") and signals.get("has_seen_middle_check"):
            image_arch = "SDXS (09)" if signals.get("has_attn_1024") else "SD 2.x Tiny UNet"
        else:
            image_arch = "SD 2.x"
    elif arch_str in _IMAGE_GEN_ARCH_NAMES:
        image_arch = str(raw_arch).strip()

    return {
        "model_kind": "image",
        "image_arch": image_arch,
        "image_components": components,
        "is_standalone_diffusion": is_standalone_diffusion,
        "is_image_companion": is_image_companion,
    }


def _build_ftype_map() -> Dict[int, str]:
    """Build integer file_type -> human-readable quantization name map from llama_cpp."""
    llama_cpp_mod = _resolve_llama()[0]
    mapping: Dict[int, str] = {}
    if llama_cpp_mod is None:
        return mapping
    for attr in dir(llama_cpp_mod):
        if not attr.startswith("LLAMA_FTYPE_"):
            continue
        val = getattr(llama_cpp_mod, attr, None)
        if not isinstance(val, int) or isinstance(val, bool):
            continue
        short = attr.removeprefix("LLAMA_FTYPE_")
        if short == "ALL_F32":
            label = "F32"
        elif short == "GUESSED":
            label = "GUESSED"
        else:
            label = short.removeprefix("MOSTLY_")
        mapping[val] = label
    return mapping


def _ftype_map() -> Dict[int, str]:
    """Return the cached GGUF_FILE_TYPES map, building it (and llama_cpp) lazily."""
    cached = globals().get("GGUF_FILE_TYPES")
    if cached is None:
        cached = _build_ftype_map()
        globals()["GGUF_FILE_TYPES"] = cached
    return cached

_GGUF_SCALAR_STRUCTS: Dict[int, Tuple[str, int]] = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}


def read_gguf_header_metadata(model_path: Path) -> Optional[Dict[str, Any]]:
    """
    Parse GGUF v1/v2/v3 header metadata and tensor dimensions directly in pure Python.

    Returns None if the file is not a valid GGUF binary header (e.g., dummy test stubs).
    This enables inspecting GGUF arrays omitted by llama-cpp-python (such as
    ``sliding_window_pattern``, per-layer ``head_count_kv``, and ``tokenizer.ggml.tokens``)
    and provides full fallback inspection when ``Llama(vocab_only=True)`` fails on newer
    architectures.
    """
    if not model_path.is_file():
        return None
    try:
        file_size = model_path.stat().st_size
    except OSError:
        return None
    try:
        with model_path.open("rb") as fh:
            magic = fh.read(4)
            if magic != b"GGUF":
                return None
            version = struct.unpack("<I", fh.read(4))[0]
            if version not in (1, 2, 3):
                return None
            count_fmt = "<I" if version == 1 else "<Q"
            count_sz = 4 if version == 1 else 8

            def _read_u(fmt: str, sz: int) -> int:
                raw = fh.read(sz)
                if len(raw) != sz:
                    raise EOFError("Truncated GGUF header")
                return struct.unpack(fmt, raw)[0]

            def _read_str() -> str:
                n = _read_u(count_fmt, count_sz)
                if n > 16 * 1024 * 1024:
                    raise ValueError("GGUF string exceeds safe bound")
                raw = fh.read(n)
                if len(raw) != n:
                    raise EOFError("Truncated GGUF string")
                return raw.decode("utf-8", errors="replace")

            def _skip_str() -> None:
                n = _read_u(count_fmt, count_sz)
                if n > 16 * 1024 * 1024:
                    raise ValueError("GGUF string exceeds safe bound")
                fh.seek(n, 1)

            def _read_value(vtype: int, key: str) -> Any:
                if vtype in _GGUF_SCALAR_STRUCTS:
                    fmt, sz = _GGUF_SCALAR_STRUCTS[vtype]
                    raw = fh.read(sz)
                    if len(raw) != sz:
                        raise EOFError("Truncated GGUF scalar")
                    return struct.unpack(fmt, raw)[0]
                if vtype == 8:  # STRING
                    return _read_str()
                if vtype == 9:  # ARRAY
                    elem_type = _read_u("<I", 4)
                    arr_len = _read_u(count_fmt, count_sz)
                    # Record vocab length without keeping 200k+ strings in memory.
                    if key == "tokenizer.ggml.tokens":
                        for _ in range(arr_len):
                            if elem_type == 8:
                                _skip_str()
                            elif elem_type in _GGUF_SCALAR_STRUCTS:
                                fh.seek(_GGUF_SCALAR_STRUCTS[elem_type][1], 1)
                            else:
                                _read_value(elem_type, "")
                        return {"__gguf_array_len__": arr_len}
                    if arr_len > 1024:
                        if elem_type in _GGUF_SCALAR_STRUCTS:
                            fh.seek(arr_len * _GGUF_SCALAR_STRUCTS[elem_type][1], 1)
                        elif elem_type == 8:
                            for _ in range(arr_len):
                                _skip_str()
                        else:
                            for _ in range(arr_len):
                                _read_value(elem_type, "")
                        return None
                    return [_read_value(elem_type, "") for _ in range(arr_len)]
                raise ValueError(f"Unsupported GGUF metadata type: {vtype}")

            tensor_count = _read_u(count_fmt, count_sz)
            kv_count = _read_u(count_fmt, count_sz)
            # Generous vs. every real GGUF (hundreds of KV entries, ~1k
            # tensors), tight enough that a crafted header cannot make the
            # parser loop over attacker-chosen counts reading past EOF.
            if kv_count > 10_000 or tensor_count > 100_000:
                return None

            metadata: Dict[str, Any] = {}
            for _ in range(kv_count):
                k = _read_str()
                vtype = _read_u("<I", 4)
                val = _read_value(vtype, k)
                if k == "tokenizer.ggml.tokens" and isinstance(val, dict):
                    metadata["__gguf_vocab_size__"] = int(val.get("__gguf_array_len__", 0))
                elif val is not None:
                    metadata[k] = val

            total_params = 0
            total_tensor_bytes = 0
            dtype_bytes: Dict[int, int] = {}
            quant_dtype_bytes: Dict[int, int] = {}
            _NON_QUANT_TYPES = {0, 1, 24, 25, 26, 27, 28, 30}  # F32, F16, I8..F64, BF16
            signals: Dict[str, Any] = {
                "has_denoiser": False,
                "has_clip": False,
                "has_vae": False,
                "has_llm": False,
                "is_flux": False,
                "is_flux2": False,
                "has_single_block_47": False,
                "is_chroma_radiance": False,
                "is_sd3": False,
                "is_qwen_image": False,
                "is_anima": False,
                "is_ovis_image": False,
                "is_z_image": False,
                "is_ernie_image": False,
                "is_wan": False,
                "is_svd": False,
                "is_unet": False,
                "has_multiple_encoders": False,
                "has_middle_block_1": False,
                "has_seen_middle_check": False,
                "has_output_block_311": False,
                "has_output_block_71": False,
                "has_attn_1024": False,
                "has_img_emb": False,
                "has_label_emb": False,
                "token_emb_dim": None,
                "cross_attn_dim": None,
                "input_in_channels": None,
                "img_in_dim": None,
                "patch_emb_channels": None,
            }
            for _ in range(tensor_count):
                t_name = _read_str()
                n_dims = _read_u("<I", 4)
                if n_dims > 8:
                    # Corrupt header: refuse to classify from partial data.
                    return None
                dims = [_read_u(count_fmt, count_sz) for _ in range(n_dims)]
                ggml_type = _read_u("<I", 4)
                _read_u("<Q", 8)  # tensor offset
                elem_count = 1
                for d in dims:
                    elem_count *= d
                total_params += elem_count
                t_bytes = 0
                if ggml_type in _GGML_TENSOR_TYPES:
                    blk_sz, blk_bytes = _GGML_TENSOR_TYPES[ggml_type]
                    t_bytes = ((elem_count + blk_sz - 1) // blk_sz) * blk_bytes
                    total_tensor_bytes += t_bytes
                    if n_dims >= 2:
                        dtype_bytes[ggml_type] = dtype_bytes.get(ggml_type, 0) + t_bytes
                        if ggml_type not in _NON_QUANT_TYPES:
                            quant_dtype_bytes[ggml_type] = quant_dtype_bytes.get(ggml_type, 0) + t_bytes

                # Update diffusion/LLM tensor signatures
                if t_name.startswith(("blk.", "model.layers.", "transformer.h.")):
                    signals["has_llm"] = True
                if (
                    t_name.startswith((
                        "model.diffusion_model.",
                        "diffusion_model.",
                        "unet.",
                        "input_blocks.",
                        "middle_block.",
                        "output_blocks.",
                        "double_blocks.",
                        "single_blocks.",
                        "joint_blocks.",
                    ))
                    or "nerf_final_layer_conv." in t_name
                    or "cap_embedder.0.weight" in t_name
                    or "double_stream_modulation_img." in t_name
                    or "blocks.0.cross_attn.norm_k.weight" in t_name
                ):
                    signals["has_denoiser"] = True
                if t_name.startswith(
                    ("cond_stage_model.", "conditioner.embedders.", "text_encoders.", "te.text_model.")
                ) or t_name == "text_model.embeddings.token_embedding.weight":
                    signals["has_clip"] = True
                if t_name.startswith(("first_stage_model.", "vae.decoder.", "vae.encoder.")):
                    signals["has_vae"] = True

                if "double_blocks." in t_name:
                    signals["is_flux"] = True
                if "nerf_final_layer_conv." in t_name:
                    signals["is_chroma_radiance"] = True
                if "joint_blocks." in t_name:
                    signals["is_sd3"] = True
                if "transformer_blocks.0.img_mod.1.weight" in t_name:
                    signals["is_qwen_image"] = True
                if "llm_adapter.blocks.0.cross_attn.q_proj.weight" in t_name:
                    signals["is_anima"] = True
                if "double_stream_modulation_img.lin.weight" in t_name:
                    signals["is_flux2"] = True
                if "single_blocks.47.linear1.weight" in t_name:
                    signals["has_single_block_47"] = True
                if "double_blocks.0.img_mlp.gate_proj.weight" in t_name:
                    signals["is_ovis_image"] = True
                if "cap_embedder.0.weight" in t_name:
                    signals["is_z_image"] = True
                if "layers.0.adaLN_sa_ln.weight" in t_name:
                    signals["is_ernie_image"] = True
                if "blocks.0.cross_attn.norm_k.weight" in t_name:
                    signals["is_wan"] = True
                if "patch_embedding.weight" in t_name and len(dims) >= 4:
                    signals["patch_emb_channels"] = dims[3]
                if "img_emb" in t_name and "diffusion_model" in t_name:
                    signals["has_img_emb"] = True
                if (
                    "model.diffusion_model.input_blocks." in t_name
                    or "unet.down_blocks." in t_name
                    or t_name.startswith("input_blocks.")
                ):
                    signals["is_unet"] = True
                    signals["has_seen_middle_check"] = True
                if any(
                    marker in t_name
                    for marker in ("conditioner.embedders.1", "cond_stage_model.1", "te.1")
                ):
                    signals["has_multiple_encoders"] = True
                if "label_emb." in t_name:
                    signals["has_label_emb"] = True
                if "input_blocks.8.0.time_mixer.mix_factor" in t_name:
                    signals["is_svd"] = True
                if "middle_block.1." in t_name or "unet.mid_block.resnets.1." in t_name:
                    signals["has_middle_block_1"] = True
                if (
                    "output_blocks.3.1.transformer_blocks.1" in t_name
                    or "unet.up_blocks.1.attentions.0.transformer_blocks.1" in t_name
                ):
                    signals["has_output_block_311"] = True
                if "output_blocks.7.1" in t_name or "unet.up_blocks.2.attentions.1" in t_name:
                    signals["has_output_block_71"] = True
                    if (
                        "output_blocks.7.1.transformer_blocks.0.attn1.to_k.weight" in t_name
                        and dims
                        and dims[0] == 1024
                    ):
                        signals["has_attn_1024"] = True
                if t_name in (
                    "cond_stage_model.transformer.text_model.embeddings.token_embedding.weight",
                    "cond_stage_model.model.token_embedding.weight",
                    "text_model.embeddings.token_embedding.weight",
                    "te.text_model.embeddings.token_embedding.weight",
                    "conditioner.embedders.0.model.token_embedding.weight",
                    "conditioner.embedders.0.transformer.text_model.embeddings.token_embedding.weight",
                ) and dims:
                    signals["token_emb_dim"] = dims[0]
                if t_name in (
                    "model.diffusion_model.input_blocks.0.0.weight",
                    "input_blocks.0.0.weight",
                    "unet.conv_in.weight",
                ) and len(dims) >= 3:
                    signals["input_in_channels"] = dims[2]
                if t_name in (
                    "model.diffusion_model.img_in.weight",
                    "img_in.weight",
                ) and dims:
                    signals["img_in_dim"] = dims[0]
                if signals["cross_attn_dim"] is None and "attn2.to_k.weight" in t_name and dims:
                    signals["cross_attn_dim"] = dims[0]

            if tensor_count > 0:
                metadata["__gguf_tensor_count__"] = tensor_count
            if total_params > 0:
                metadata["__gguf_n_params__"] = total_params
            # A claimed tensor-byte total larger than the file itself is
            # untrusted (corrupt/crafted dims): drop it so RAM estimators
            # fall back to the real file size instead of absurd numbers.
            # Classification/param counts from tensor names/dims still stand
            # (header-only inspection of partial files relies on them).
            if total_tensor_bytes > 0 and total_tensor_bytes <= file_size:
                metadata["__gguf_tensor_bytes__"] = total_tensor_bytes
            dtype_pool = quant_dtype_bytes if quant_dtype_bytes else dtype_bytes
            if dtype_pool:
                dom_type = max(dtype_pool.items(), key=lambda kv: kv[1])[0]
                if dom_type in _GGML_TYPE_NAMES:
                    metadata["__gguf_dominant_dtype__"] = _GGML_TYPE_NAMES[dom_type]
            metadata.update(_classify_tensors_and_arch(metadata, signals))
            return metadata
    except Exception:
        return None


def _strict_pos_int(value: Any) -> Optional[int]:
    """Return value as int if it is a strict positive integer (not bool/mock)."""
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


def _meta_int(metadata: Dict[str, Any], *keys: str) -> Optional[int]:
    """Read a positive integer metadata value across candidate keys."""
    for key in keys:
        if key not in metadata:
            continue
        raw = metadata[key]
        if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
            return raw
        if isinstance(raw, str) and raw.strip().isascii() and raw.strip().isdigit():
            parsed = int(raw.strip())
            if parsed > 0:
                return parsed
    return None


def _meta_int_or_list(metadata: Dict[str, Any], *keys: str) -> Any:
    """Read a positive integer or per-layer int sequence from metadata."""
    for key in keys:
        if key not in metadata:
            continue
        raw = metadata[key]
        if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
            return raw
        if isinstance(raw, str) and raw.strip().isascii() and raw.strip().isdigit():
            parsed = int(raw.strip())
            if parsed > 0:
                return parsed
        if isinstance(raw, (list, tuple)) and raw:
            if all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in raw):
                if any(x > 0 for x in raw):
                    return [int(x) for x in raw]
    return None


def _meta_bool_list(metadata: Dict[str, Any], *keys: str) -> Optional[List[bool]]:
    """Read a sequence of booleans from GGUF metadata arrays."""
    for key in keys:
        raw = metadata.get(key)
        if isinstance(raw, (list, tuple)) and raw:
            if all(isinstance(x, bool) for x in raw):
                return list(raw)
    return None


def _infer_quantization(metadata: Dict[str, Any], model_path: Path) -> str:
    """Resolve GGUF quantization label from metadata general.file_type or filename."""
    raw_ftype = metadata.get("general.file_type")
    ftype_int: Optional[int] = None
    if isinstance(raw_ftype, int) and not isinstance(raw_ftype, bool):
        ftype_int = raw_ftype
    elif isinstance(raw_ftype, str) and raw_ftype.strip().isascii() and raw_ftype.strip().isdigit():
        ftype_int = int(raw_ftype.strip())

    ftype_map = _ftype_map()
    if ftype_int is not None and ftype_int in ftype_map:
        label = ftype_map[ftype_int]
        if label != "GUESSED":
            return label

    match = _FILENAME_QUANT_RE.search(model_path.stem)
    if match:
        return match.group(1).upper()

    dom_dtype = metadata.get("__gguf_dominant_dtype__")
    if isinstance(dom_dtype, str) and dom_dtype:
        return dom_dtype

    if ftype_int is not None:
        return f"ftype:{ftype_int}"
    return "unknown"


def _call_int_method(obj: Any, method_name: str) -> Optional[int]:
    """Safely invoke a zero-arg int method on Llama or LlamaModel."""
    if obj is None:
        return None
    fn = getattr(obj, method_name, None)
    if not callable(fn):
        return None
    try:
        return _strict_pos_int(fn())
    except Exception:
        return None


def format_bytes(num_bytes: Optional[int]) -> str:
    """Format byte count in human-readable binary units."""
    if num_bytes is None or num_bytes < 0:
        return "unknown"
    value = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024.0 or unit == "TiB":
            if unit == "B":
                return f"{int(value)} B"
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


def format_params(n_params: Optional[int]) -> str:
    """Format parameter count concisely (e.g. 3.08B or 82.0M)."""
    if n_params is None or n_params <= 0:
        return "unknown"
    if n_params >= 1_000_000_000:
        return f"{n_params / 1_000_000_000:.2f}B"
    if n_params >= 1_000_000:
        return f"{n_params / 1_000_000:.1f}M"
    if n_params >= 1_000:
        return f"{n_params / 1_000:.1f}K"
    return str(n_params)


def _kv_row_bytes(head_dim: int, norm_kv: str) -> int:
    """Return block-aligned bytes for one head_dim vector in the specified KV type."""
    block_elems, block_bytes = _KV_BLOCK_SPEC[norm_kv]
    if block_elems == 1:
        return head_dim * block_bytes
    blocks = (head_dim + block_elems - 1) // block_elems
    return blocks * block_bytes


def _resolve_swa_layer_flags(
    *,
    n_layers: int,
    sliding_window: Optional[int],
    sliding_window_pattern: Optional[Sequence[bool]],
    architecture: Optional[str],
) -> List[bool]:
    """Return per-layer boolean flags indicating whether each layer uses SWA."""
    if not sliding_window or sliding_window <= 0:
        return [False] * n_layers
    if sliding_window_pattern:
        pat = [bool(x) for x in sliding_window_pattern]
        return [pat[i % len(pat)] for i in range(n_layers)]
    arch_low = (architecture or "").strip().lower()
    if arch_low == "gemma2":
        return [(i % 2) == 0 for i in range(n_layers)]
    if arch_low in ("gemma3", "gemma3n"):
        return [(i % 6) != 5 for i in range(n_layers)]
    return [True] * n_layers


def estimate_kv_cache_bytes(
    *,
    target_ctx: int,
    kv_type: str,
    n_layers: Optional[int],
    n_heads_kv: Optional[Any],
    head_dim_k: Optional[int],
    head_dim_v: Optional[int],
    sliding_window: Optional[int] = None,
    sliding_window_pattern: Optional[Sequence[bool]] = None,
    ubatch_size: int = 512,
    swa_full: bool = False,
    architecture: Optional[str] = None,
) -> Optional[int]:
    """
    Estimate KV cache RAM footprint in bytes for a target context length and KV type.

    Accounts for:
    - GGML quantization block alignment (f16, q8_0, q4_0)
    - Heterogeneous per-layer ``head_count_kv`` arrays (e.g., GQA/hybrid models)
    - Sliding Window Attention (SWA) ring-buffer context caps and per-layer patterns
    """
    if target_ctx <= 0:
        return None
    norm_kv = kv_type.strip().lower()
    if norm_kv not in KV_CACHE_BYTES_PER_ELEMENT:
        raise ValueError(f"Unsupported kv_type '{kv_type}'. Choose from: f16, q8_0, q4_0")
    if not head_dim_k or not head_dim_v:
        return None

    per_layer_kv: List[int] = []
    if isinstance(n_heads_kv, (list, tuple)):
        raw_list = [max(0, int(x)) for x in n_heads_kv]
        if n_layers and n_layers > 0:
            per_layer_kv = [raw_list[i % len(raw_list)] for i in range(n_layers)]
        else:
            per_layer_kv = raw_list
    elif isinstance(n_heads_kv, int) and not isinstance(n_heads_kv, bool) and n_heads_kv > 0:
        if not n_layers or n_layers <= 0:
            return None
        per_layer_kv = [int(n_heads_kv)] * n_layers
    else:
        return None

    if not per_layer_kv or not any(h > 0 for h in per_layer_kv):
        return None

    swa_flags = _resolve_swa_layer_flags(
        n_layers=len(per_layer_kv),
        sliding_window=sliding_window,
        sliding_window_pattern=sliding_window_pattern,
        architecture=architecture,
    )
    swa_ctx = (
        min(target_ctx, sliding_window + max(0, int(ubatch_size)))
        if (sliding_window and sliding_window > 0 and not swa_full and sliding_window < target_ctx)
        else target_ctx
    )
    bytes_per_token_head = _kv_row_bytes(head_dim_k, norm_kv) + _kv_row_bytes(head_dim_v, norm_kv)

    total_bytes = 0
    for idx, heads_kv in enumerate(per_layer_kv):
        if heads_kv <= 0:
            continue
        eff_ctx = swa_ctx if swa_flags[idx] else target_ctx
        total_bytes += eff_ctx * heads_kv * bytes_per_token_head
    return total_bytes


def estimate_memory_breakdown(
    *,
    model_size_bytes: int,
    estimated_kv_bytes: Optional[int],
    target_ctx: int,
    batch_size: int,
    ubatch_size: int,
    flash_attn: bool,
    n_embd: Optional[int],
    n_heads: Optional[int],
    head_dim_k: Optional[int],
    head_dim_v: Optional[int],
    n_ff: Optional[int],
    vocab_size: Optional[int],
    sliding_window: Optional[int] = None,
    all_layers_swa: bool = False,
) -> Dict[str, Optional[int]]:
    """
    Estimate logits buffer, GGML CPU compute scratch, and peak CPU RAM in bytes.

    Includes llama-cpp-python's ``scores`` output buffer (``n_batch * n_vocab * 4``),
    prompt-eval activation/FFN buffers, and attention score matrix overhead when
    flash attention is disabled.
    """
    eff_batch = min(target_ctx, max(1, int(batch_size)))
    eff_ubatch = min(eff_batch, max(1, int(ubatch_size)))

    logits_bytes = 0
    if vocab_size and vocab_size > 0:
        # llama-cpp-python allocates scores[n_batch, n_vocab] (float32) + input_ids[n_ctx] (int32)
        logits_bytes = (eff_batch * vocab_size * 4) + (target_ctx * 4) + (vocab_size * 4)

    compute_bytes = 0
    if n_embd and n_embd > 0 and n_heads and n_heads > 0:
        eff_ff = n_ff if (n_ff and n_ff > 0) else (4 * n_embd)
        hdim = max(head_dim_k or 0, head_dim_v or 0, max(1, n_embd // n_heads))
        # Reusable single-graph CPU scratch: residual + QKV + FFN (gate/up/down)
        hidden_scratch = eff_ubatch * n_embd * 4 * 8
        ffn_scratch = eff_ubatch * eff_ff * 4 * 3
        max_attn_ctx = (
            min(target_ctx, sliding_window + eff_ubatch)
            if (all_layers_swa and sliding_window and sliding_window > 0)
            else target_ctx
        )
        if flash_attn:
            attn_scratch = n_heads * eff_ubatch * hdim * 4
        else:
            attn_scratch = n_heads * eff_ubatch * max_attn_ctx * 4
        runtime_base = 32 * 1024 * 1024 if model_size_bytes > 0 else 0
        compute_bytes = hidden_scratch + ffn_scratch + attn_scratch + runtime_base
    elif model_size_bytes > 0:
        compute_bytes = max(64 * 1024 * 1024, int(model_size_bytes * 0.05))

    overhead_bytes = compute_bytes + logits_bytes
    total_bytes: Optional[int] = None
    if model_size_bytes > 0:
        total_bytes = model_size_bytes + (estimated_kv_bytes or 0) + overhead_bytes

    return {
        "estimated_logits_bytes": logits_bytes,
        "estimated_compute_bytes": compute_bytes,
        "estimated_overhead_bytes": overhead_bytes,
        "estimated_total_bytes": total_bytes,
        "estimated_peak_ram_bytes": total_bytes,
    }


def extract_model_info(
    llm: Any,
    model_path: Path,
    *,
    target_ctx: int = 4096,
    kv_type: str = "f16",
    batch_size: int = 512,
    ubatch_size: int = 512,
    flash_attn: Optional[bool] = None,
    header_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Extract GGUF metadata, architecture, chat template, and RAM estimate from a Llama handle."""
    if target_ctx <= 0:
        raise ValueError("Target context size must be positive")
    if batch_size <= 0 or ubatch_size <= 0:
        raise ValueError("Batch and ubatch sizes must be positive")
    norm_kv = kv_type.strip().lower()
    if norm_kv not in KV_CACHE_BYTES_PER_ELEMENT:
        raise ValueError(f"Unsupported kv_type '{kv_type}'. Choose from: f16, q8_0, q4_0")

    raw_metadata = getattr(llm, "metadata", None) if llm is not None else None
    llama_meta: Dict[str, Any] = raw_metadata if isinstance(raw_metadata, dict) else {}
    if header_metadata is None and model_path.is_file():
        header_metadata = read_gguf_header_metadata(model_path)

    metadata: Dict[str, Any] = {}
    if header_metadata:
        metadata.update(header_metadata)
    metadata.update(llama_meta)

    model_obj = getattr(llm, "_model", None) if llm is not None else None

    model_kind = str(metadata.get("model_kind") or "text")
    image_arch = metadata.get("image_arch")
    image_components = list(metadata.get("image_components") or [])
    is_standalone_diffusion = bool(metadata.get("is_standalone_diffusion", False))
    is_image_companion = bool(metadata.get("is_image_companion", False))

    arch_raw = metadata.get("general.architecture")
    if isinstance(arch_raw, str) and arch_raw.strip():
        arch = arch_raw.strip()
    elif isinstance(image_arch, str) and image_arch.strip():
        arch = image_arch.strip()
    else:
        arch = "unknown"

    name_raw = metadata.get("general.name") or metadata.get("general.basename")
    name = str(name_raw).strip() if isinstance(name_raw, str) and name_raw.strip() else model_path.stem

    size_label_raw = metadata.get("general.size_label")
    size_label = (
        str(size_label_raw).strip()
        if isinstance(size_label_raw, str) and size_label_raw.strip()
        else None
    )

    file_size_bytes = model_path.stat().st_size if model_path.is_file() else 0
    model_size_bytes = (
        _call_int_method(model_obj, "size")
        or _strict_pos_int(metadata.get("__gguf_tensor_bytes__"))
        or file_size_bytes
    )
    n_params = (
        _call_int_method(model_obj, "n_params")
        or _meta_int(metadata, "general.parameter_count")
        or _strict_pos_int(metadata.get("__gguf_n_params__"))
    )

    n_ctx_train = (
        _meta_int(metadata, f"{arch}.context_length")
        or _call_int_method(model_obj, "n_ctx_train")
        or _call_int_method(llm, "n_ctx")
    )

    n_layers = _meta_int(metadata, f"{arch}.block_count")
    n_embd = _meta_int(metadata, f"{arch}.embedding_length") or _call_int_method(model_obj, "n_embd")
    n_ff = _meta_int(metadata, f"{arch}.feed_forward_length")
    n_heads = _meta_int(metadata, f"{arch}.attention.head_count")
    n_heads_kv_raw = _meta_int_or_list(metadata, f"{arch}.attention.head_count_kv")
    n_heads_kv_effective = n_heads_kv_raw if n_heads_kv_raw is not None else n_heads
    if isinstance(n_heads_kv_effective, list):
        non_zero_kv = [h for h in n_heads_kv_effective if h > 0]
        n_heads_kv_display: Optional[int] = (
            non_zero_kv[0] if len(set(non_zero_kv)) == 1 else (max(non_zero_kv) if non_zero_kv else None)
        )
    else:
        n_heads_kv_display = n_heads_kv_effective

    head_dim_k = _meta_int(metadata, f"{arch}.attention.key_length")
    if head_dim_k is None and n_embd and n_heads:
        head_dim_k = max(1, n_embd // n_heads)
    head_dim_v = _meta_int(metadata, f"{arch}.attention.value_length") or head_dim_k
    vocab_size = (
        _meta_int(metadata, f"{arch}.vocab_size")
        or _call_int_method(model_obj, "n_vocab")
        or _strict_pos_int(metadata.get("__gguf_vocab_size__"))
    )
    sliding_window = _meta_int(metadata, f"{arch}.attention.sliding_window")
    sliding_window_pattern = _meta_bool_list(metadata, f"{arch}.attention.sliding_window_pattern")

    chat_template_raw = metadata.get("tokenizer.chat_template")
    chat_template = (
        chat_template_raw if isinstance(chat_template_raw, str) and chat_template_raw else None
    )
    variants: List[str] = sorted(
        k.removeprefix("tokenizer.chat_template.")
        for k, v in metadata.items()
        if k.startswith("tokenizer.chat_template.") and isinstance(v, str) and v
    )

    chat_format_raw = getattr(llm, "chat_format", None) if llm is not None else None
    chat_format = (
        chat_format_raw if isinstance(chat_format_raw, str) and chat_format_raw else None
    )

    eff_flash_attn = True if norm_kv != "f16" else bool(flash_attn)
    swa_flags: List[bool] = []
    if model_kind == "image":
        estimated_kv_bytes = None
        if model_size_bytes > 0:
            compute_bytes = max(128 * 1024 * 1024, int(model_size_bytes * 0.25))
            breakdown = {
                "estimated_logits_bytes": 0,
                "estimated_compute_bytes": compute_bytes,
                "estimated_overhead_bytes": compute_bytes,
                "estimated_total_bytes": model_size_bytes + compute_bytes,
                "estimated_peak_ram_bytes": model_size_bytes + compute_bytes,
            }
        else:
            breakdown = {
                "estimated_logits_bytes": None,
                "estimated_compute_bytes": None,
                "estimated_overhead_bytes": None,
                "estimated_total_bytes": None,
                "estimated_peak_ram_bytes": None,
            }
    else:
        estimated_kv_bytes = estimate_kv_cache_bytes(
            target_ctx=target_ctx,
            kv_type=norm_kv,
            n_layers=n_layers,
            n_heads_kv=n_heads_kv_effective,
            head_dim_k=head_dim_k,
            head_dim_v=head_dim_v,
            sliding_window=sliding_window,
            sliding_window_pattern=sliding_window_pattern,
            ubatch_size=ubatch_size,
            architecture=arch,
        )

        swa_flags = (
            _resolve_swa_layer_flags(
                n_layers=n_layers,
                sliding_window=sliding_window,
                sliding_window_pattern=sliding_window_pattern,
                architecture=arch,
            )
            if n_layers
            else []
        )
        all_layers_swa = bool(swa_flags) and all(swa_flags)

        breakdown = estimate_memory_breakdown(
            model_size_bytes=model_size_bytes,
            estimated_kv_bytes=estimated_kv_bytes,
            target_ctx=target_ctx,
            batch_size=batch_size,
            ubatch_size=ubatch_size,
            flash_attn=eff_flash_attn,
            n_embd=n_embd,
            n_heads=n_heads,
            head_dim_k=head_dim_k,
            head_dim_v=head_dim_v,
            n_ff=n_ff,
            vocab_size=vocab_size,
            sliding_window=sliding_window,
            all_layers_swa=all_layers_swa,
        )

    return {
        "file_name": model_path.name,
        "file_path": str(model_path),
        "file_size_bytes": file_size_bytes,
        "model_size_bytes": model_size_bytes,
        "name": name,
        "model_kind": model_kind,
        "architecture": arch,
        "image_arch": image_arch,
        "image_components": image_components,
        "is_standalone_diffusion": is_standalone_diffusion,
        "is_image_companion": is_image_companion,
        "tensor_count": _strict_pos_int(metadata.get("__gguf_tensor_count__")),
        "size_label": size_label,
        "quantization": _infer_quantization(metadata, model_path),
        "n_params": n_params,
        "n_ctx_train": n_ctx_train,
        "vocab_size": vocab_size,
        "n_layers": n_layers,
        "n_embd": n_embd,
        "n_ff": n_ff,
        "n_heads": n_heads,
        "n_heads_kv": n_heads_kv_display,
        "sliding_window": sliding_window,
        "swa_layers": sum(1 for f in swa_flags if f) if sliding_window else 0,
        "chat_format": chat_format,
        "has_chat_template": bool(chat_template or variants),
        "chat_template": chat_template,
        "chat_template_variants": variants,
        "target_ctx": target_ctx,
        "kv_type": norm_kv,
        "batch_size": batch_size,
        "ubatch_size": ubatch_size,
        "flash_attn": eff_flash_attn,
        "estimated_kv_bytes": estimated_kv_bytes,
        "estimated_logits_bytes": breakdown["estimated_logits_bytes"],
        "estimated_compute_bytes": breakdown["estimated_compute_bytes"],
        "estimated_overhead_bytes": breakdown["estimated_overhead_bytes"],
        "estimated_total_bytes": breakdown["estimated_total_bytes"],
        "estimated_peak_ram_bytes": breakdown["estimated_peak_ram_bytes"],
        "inspection_source": "llama.cpp" if llm is not None else "gguf_header",
    }


_GGUF_KIND_CACHE: Dict[Tuple[str, int, int], Dict[str, Any]] = {}


def probe_gguf_kind(model_path: Path) -> Dict[str, Any]:
    """Fast pure-Python GGUF kind check (text/image/audio) without loading llama.cpp.

    Results are cached per ``(path, mtime_ns, size)`` so repeated checks across
    model listing, filtering, and TUI pickers avoid re-parsing GGUF headers while
    invalidating automatically if a file changes on disk.
    """
    default: Dict[str, Any] = {
        "model_kind": "text",
        "image_arch": None,
        "image_components": [],
        "is_standalone_diffusion": False,
        "is_image_companion": False,
    }
    cache_key: Optional[Tuple[str, int, int]] = None
    try:
        st = model_path.stat()
        cache_key = (str(model_path.resolve()), st.st_mtime_ns, st.st_size)
        cached = _GGUF_KIND_CACHE.get(cache_key)
        if cached is not None:
            return {**cached, "image_components": list(cached["image_components"])}
    except OSError:
        return default

    header_meta = read_gguf_header_metadata(model_path)
    if not header_meta:
        result = default
    else:
        result = {
            "model_kind": str(header_meta.get("model_kind") or "text"),
            "image_arch": header_meta.get("image_arch"),
            "image_components": list(header_meta.get("image_components") or []),
            "is_standalone_diffusion": bool(header_meta.get("is_standalone_diffusion", False)),
            "is_image_companion": bool(header_meta.get("is_image_companion", False)),
        }
    if cache_key is not None:
        if len(_GGUF_KIND_CACHE) >= 128:
            _GGUF_KIND_CACHE.clear()
        _GGUF_KIND_CACHE[cache_key] = {
            **result,
            "image_components": list(result["image_components"]),
        }
    return result


def inspect_gguf(
    model_path: Path,
    *,
    target_ctx: int = 4096,
    kv_type: str = "f16",
    batch_size: int = 512,
    ubatch_size: int = 512,
    flash_attn: Optional[bool] = None,
) -> Dict[str, Any]:
    """Inspect a GGUF file without loading model weights (vocab_only=True, with GGUF header fallback)."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not model_path.is_file():
        raise IsADirectoryError(f"Not a file: {model_path}")

    header_meta = read_gguf_header_metadata(model_path)
    if header_meta is not None and header_meta.get("model_kind") in ("image", "audio"):
        return extract_model_info(
            None,
            model_path,
            target_ctx=target_ctx,
            kv_type=kv_type,
            batch_size=batch_size,
            ubatch_size=ubatch_size,
            flash_attn=flash_attn,
            header_metadata=header_meta,
        )

    _, Llama, _REAL_LLAMA_CLS = _resolve_llama()
    if Llama is None:
        # Native llama.cpp unavailable (missing/unloadable): pure-Python header
        # inspection still works; without a header there is nothing to report.
        if header_meta is not None:
            return extract_model_info(
                None,
                model_path,
                target_ctx=target_ctx,
                kv_type=kv_type,
                batch_size=batch_size,
                ubatch_size=ubatch_size,
                flash_attn=flash_attn,
                header_metadata=header_meta,
            )
        raise RuntimeError(
            "llama-cpp-python is not available and the GGUF header could not be "
            f"parsed for {model_path.name}"
        )

    llm: Any = None
    load_kwargs = {
        "model_path": str(model_path),
        "vocab_only": True,
        "n_ctx": 1,
        "n_gpu_layers": 0,
        "verbose": False,
    }
    try:
        try:
            if Llama is _REAL_LLAMA_CLS:
                with suppress_stdout_stderr(disable=False):
                    llm = create_llama_instance(Llama, load_kwargs)
            else:
                llm = create_llama_instance(Llama, load_kwargs)
        except Exception:
            # Fall back to pure-Python GGUF header inspection if llama.cpp rejects the arch/version.
            if header_meta is not None and Llama is _REAL_LLAMA_CLS:
                return extract_model_info(
                    None,
                    model_path,
                    target_ctx=target_ctx,
                    kv_type=kv_type,
                    batch_size=batch_size,
                    ubatch_size=ubatch_size,
                    flash_attn=flash_attn,
                    header_metadata=header_meta,
                )
            raise

        return extract_model_info(
            llm,
            model_path,
            target_ctx=target_ctx,
            kv_type=kv_type,
            batch_size=batch_size,
            ubatch_size=ubatch_size,
            flash_attn=flash_attn,
            header_metadata=header_meta,
        )
    finally:
        if llm is not None and hasattr(llm, "close"):
            try:
                llm.close()
            except Exception:
                pass
