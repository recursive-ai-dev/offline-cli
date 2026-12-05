"""Tests for offline image-generation GGUF detection, CPU generation, and CLI routing."""

import socket
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image
from typer.testing import CliRunner

from clichat import config as cfg_mod
from clichat import main
from clichat.image_gen import ImageSession
from clichat.info import inspect_gguf, probe_gguf_kind, read_gguf_header_metadata
from clichat.terminal import complete_candidates


def _write_gguf_with_tensors(
    path: Path,
    tensors: list[tuple[str, list[int], int]],
    *,
    kvs: list[tuple[str, int, bytes]] | None = None,
) -> None:
    """Write a minimal valid GGUF v3 header + tensor table for offline tests."""
    buf = bytearray()

    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kv_list = kvs or []
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<I", 3))
    buf.extend(struct.pack("<Q", len(tensors)))
    buf.extend(struct.pack("<Q", len(kv_list)))
    for k, vtype, payload in kv_list:
        buf.extend(pack_str(k))
        buf.extend(struct.pack("<I", vtype))
        buf.extend(payload)

    offset = 0
    for name, dims, ggml_type in tensors:
        buf.extend(pack_str(name))
        buf.extend(struct.pack("<I", len(dims)))
        for d in dims:
            buf.extend(struct.pack("<Q", d))
        buf.extend(struct.pack("<I", ggml_type))
        buf.extend(struct.pack("<Q", offset))
        offset += 64

    path.write_bytes(bytes(buf))


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_sd15_gguf(path: Path) -> None:
    """Write a minimal SD 1.x full-checkpoint GGUF header (matching stable-diffusion.cpp)."""
    _write_gguf_with_tensors(
        path,
        [
            ("cond_stage_model.transformer.text_model.embeddings.token_embedding.weight", [768, 49408], 1),
            ("model.diffusion_model.input_blocks.0.0.weight", [3, 3, 4, 320], 1),
            ("model.diffusion_model.input_blocks.1.0.in_layers.2.weight", [3, 3, 320, 320], 8),
            ("model.diffusion_model.middle_block.1.proj_in.weight", [1, 1, 1280, 1280], 8),
            ("first_stage_model.decoder.conv_in.weight", [3, 3, 4, 512], 1),
        ],
    )


def _write_flux_unet_gguf(path: Path) -> None:
    """Write a minimal standalone FLUX DiT GGUF header."""
    _write_gguf_with_tensors(
        path,
        [
            ("img_in.weight", [3072, 64], 8),
            ("double_blocks.0.img_attn.qkv.weight", [3072, 9216], 8),
            ("single_blocks.0.linear1.weight", [3072, 21504], 8),
        ],
    )


def _write_sdxl_unet_gguf(path: Path) -> None:
    """Write a minimal standalone SDXL UNet GGUF header."""
    _write_gguf_with_tensors(
        path,
        [
            ("model.diffusion_model.input_blocks.0.0.weight", [3, 3, 4, 320], 1),
            ("model.diffusion_model.label_emb.0.0.weight", [1280, 2816], 8),
            ("model.diffusion_model.middle_block.1.transformer_blocks.0.attn2.to_k.weight", [2048, 1280], 8),
        ],
    )


def _write_llm_gguf(path: Path) -> None:
    """Write a minimal text LLM GGUF header."""
    _write_gguf_with_tensors(
        path,
        [("blk.0.attn_q.weight", [1024, 1024], 8)],
        kvs=[
            ("general.architecture", 8, _pack_gguf_str("llama")),
            ("general.name", 8, _pack_gguf_str("TinyLLM")),
            ("llama.block_count", 4, struct.pack("<I", 4)),
            ("llama.context_length", 4, struct.pack("<I", 4096)),
            ("llama.embedding_length", 4, struct.pack("<I", 1024)),
            ("llama.attention.head_count", 4, struct.pack("<I", 8)),
        ],
    )


def _make_fake_sd(color: tuple[int, int, int, int] = (40, 120, 200, 255)) -> MagicMock:
    """Create a mock StableDiffusion instance returning a real Pillow image."""
    sd = MagicMock()

    def fake_generate(**kwargs):
        w = int(kwargs.get("width", 512))
        h = int(kwargs.get("height", 512))
        count = int(kwargs.get("batch_count", 1))
        cb = kwargs.get("progress_callback")
        if callable(cb):
            cb(1, int(kwargs.get("sample_steps", 20)), 0.1)
        return [Image.new("RGBA", (w, h), color) for _ in range(count)]

    sd.generate_image.side_effect = fake_generate
    return sd


def _make_fake_llm(reply_text: str = "llm ok") -> MagicMock:
    llm = MagicMock()
    llm.create_chat_completion.side_effect = lambda **kw: iter([
        {"choices": [{"delta": {"content": reply_text}}]}
    ])
    llm.tokenize.side_effect = lambda b, add_bos=True, special=False: list(range(max(1, len(b) // 4)))
    return llm


class ImageGgufDetectionTests(unittest.TestCase):
    """Tests for pure-Python GGUF classification across text, image, companion, and audio GGUFs."""

    def test_detects_sd15_flux_sdxl_companion_audio_and_text_ggufs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            sd15 = tmp_dir / "picx_real.gguf"
            flux = tmp_dir / "flux_dev-Q8_0.gguf"
            sdxl = tmp_dir / "sdxl_unet.gguf"
            vae = tmp_dir / "sdxl_vae.gguf"
            tts = tmp_dir / "kokoro.gguf"
            llm = tmp_dir / "tiny_llama.gguf"

            _write_sd15_gguf(sd15)
            _write_flux_unet_gguf(flux)
            _write_sdxl_unet_gguf(sdxl)
            _write_gguf_with_tensors(vae, [("first_stage_model.decoder.conv_in.weight", [3, 3, 4, 512], 1)])
            _write_gguf_with_tensors(
                tts,
                [("bert.encoder.weight", [512, 512], 0)],
                kvs=[("general.architecture", 8, _pack_gguf_str("kokoro"))],
            )
            _write_llm_gguf(llm)

            sd15_kind = probe_gguf_kind(sd15)
            self.assertEqual(sd15_kind["model_kind"], "image")
            self.assertEqual(sd15_kind["image_arch"], "SD 1.x")
            self.assertEqual(sd15_kind["image_components"], ["clip", "denoiser", "vae"])
            self.assertFalse(sd15_kind["is_standalone_diffusion"])
            self.assertFalse(sd15_kind["is_image_companion"])

            flux_kind = probe_gguf_kind(flux)
            self.assertEqual(flux_kind["model_kind"], "image")
            self.assertEqual(flux_kind["image_arch"], "FLUX")
            self.assertTrue(flux_kind["is_standalone_diffusion"])

            sdxl_kind = probe_gguf_kind(sdxl)
            self.assertEqual(sdxl_kind["model_kind"], "image")
            self.assertEqual(sdxl_kind["image_arch"], "SDXL")
            self.assertTrue(sdxl_kind["is_standalone_diffusion"])

            vae_kind = probe_gguf_kind(vae)
            self.assertEqual(vae_kind["model_kind"], "image")
            self.assertTrue(vae_kind["is_image_companion"])

            self.assertEqual(probe_gguf_kind(tts)["model_kind"], "audio")
            self.assertEqual(probe_gguf_kind(llm)["model_kind"], "text")

            # Dominant tensor dtype resolves quantization even without general.file_type or filename tag.
            meta_sd15 = read_gguf_header_metadata(sd15)
            self.assertIsNotNone(meta_sd15)
            self.assertEqual(meta_sd15["__gguf_dominant_dtype__"], "Q8_0")

            with patch("clichat.info.Llama") as mock_llama:
                info = inspect_gguf(sd15)
            mock_llama.assert_not_called()
            self.assertEqual(info["model_kind"], "image")
            self.assertEqual(info["architecture"], "SD 1.x")
            self.assertEqual(info["quantization"], "Q8_0")
            self.assertEqual(info["tensor_count"], 5)
            self.assertIsNone(info["estimated_kv_bytes"])
            self.assertGreater(info["estimated_total_bytes"], 0)


class OfflineImageSessionTests(unittest.TestCase):
    """Tests for ImageSession CPU generation, atomic saving, and strict zero networking."""

    @patch("clichat.image_gen.StableDiffusion")
    def test_image_session_cpu_generation_atomic_save_and_zero_network(
        self, mock_sd_cls: MagicMock
    ) -> None:
        mock_sd_cls.return_value = _make_fake_sd()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model_file = tmp_dir / "picx_real_q8_0.gguf"
            _write_sd15_gguf(model_file)
            out_dir = tmp_dir / "out"

            with (
                patch.object(socket, "socket", side_effect=AssertionError("Network call forbidden")),
                patch.object(
                    socket,
                    "create_connection",
                    side_effect=AssertionError("Network call forbidden"),
                ),
            ):
                with ImageSession(str(model_file), threads=4, seed=42, output_dir=out_dir) as sess:
                    self.assertEqual(sess.width, 512)
                    self.assertEqual(sess.height, 512)
                    self.assertEqual(sess.cfg_scale, 7.0)
                    sd_kw = mock_sd_cls.call_args.kwargs
                    self.assertEqual(sd_kw["model_path"], str(model_file))
                    self.assertEqual(sd_kw["n_threads"], 4)
                    self.assertTrue(sd_kw["enable_mmap"])
                    self.assertFalse(sd_kw["offload_params_to_cpu"])

                    res = sess.generate("a red fox", output_path=tmp_dir / "fox.jpg", batch_count=2)
                    self.assertEqual(len(res["output_paths"]), 2)
                    for p_str in res["output_paths"]:
                        p = Path(p_str)
                        self.assertTrue(p.is_file())
                        with Image.open(p) as im:
                            self.assertEqual(im.size, (512, 512))
                            self.assertEqual(im.format, "JPEG")

                    # Invalid non-multiple-of-8 dimension raises ValueError
                    with self.assertRaises(ValueError):
                        sess.set_width(510)

            mock_sd_cls.return_value.close.assert_called_once()

    @patch("clichat.image_gen.StableDiffusion")
    def test_standalone_diffusion_gguf_uses_diffusion_model_path_and_requires_companions(
        self, mock_sd_cls: MagicMock
    ) -> None:
        mock_sd_cls.return_value = _make_fake_sd()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            flux = tmp_dir / "flux_dev.gguf"
            vae = tmp_dir / "ae.safetensors"
            clip_l = tmp_dir / "clip_l.safetensors"
            t5 = tmp_dir / "t5xxl.gguf"
            _write_flux_unet_gguf(flux)
            vae.write_bytes(b"vae")
            clip_l.write_bytes(b"clip")
            t5.write_bytes(b"t5")

            with self.assertRaises(RuntimeError) as ctx_err:
                ImageSession(str(flux))
            self.assertIn("standalone diffusion", str(ctx_err.exception))

            with ImageSession(
                str(flux),
                vae_path=str(vae),
                clip_l_path=str(clip_l),
                t5xxl_path=str(t5),
            ) as sess:
                self.assertEqual(sess.width, 1024)
                self.assertEqual(sess.height, 1024)
                self.assertEqual(sess.cfg_scale, 1.0)
                sd_kw = mock_sd_cls.call_args.kwargs
                self.assertEqual(sd_kw["diffusion_model_path"], str(flux))
                self.assertNotIn("model_path", sd_kw)
                self.assertEqual(sd_kw["vae_path"], str(vae))
                self.assertEqual(sd_kw["clip_l_path"], str(clip_l))
                self.assertEqual(sd_kw["t5xxl_path"], str(t5))


class ImageCliAndRoutingTests(unittest.TestCase):
    """End-to-end CLI tests for list, info, imagine, ask, chat, index, bench, and batch."""

    @patch("clichat.image_gen.StableDiffusion")
    @patch("clichat.chat.Llama")
    def test_cli_list_info_imagine_ask_and_auto_routing(
        self, mock_llama_cls: MagicMock, mock_sd_cls: MagicMock
    ) -> None:
        mock_llama_cls.return_value = _make_fake_llm("text reply")
        mock_sd_cls.return_value = _make_fake_sd()
        runner = CliRunner()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model_dir = tmp_dir / "models"
            model_dir.mkdir()
            # Name image model alphabetically BEFORE llm model to test auto-selection preference.
            img_gguf = model_dir / "aaa_picx.gguf"
            llm_gguf = model_dir / "zzz_llama.gguf"
            _write_sd15_gguf(img_gguf)
            _write_llm_gguf(llm_gguf)

            env = {
                "CLICHAT_CONFIG": str(tmp_dir / "none.toml"),
                "CLICHAT_INDEX_DIR": str(tmp_dir / "indexes"),
            }

            with (
                patch.object(socket, "socket", side_effect=AssertionError("Network call forbidden")),
                patch.object(
                    socket,
                    "create_connection",
                    side_effect=AssertionError("Network call forbidden"),
                ),
            ):
                # 1. list annotates image GGUF
                listed = runner.invoke(main.app, ["list", "--model-dir", str(model_dir)], env=env)
                self.assertEqual(listed.exit_code, 0)
                self.assertIn("[image: SD 1.x]", listed.stdout)

                # 2. info renders GGUF Image Model Info without loading Llama
                info_res = runner.invoke(
                    main.app, ["info", "aaa_picx.gguf", "--model-dir", str(model_dir)], env=env
                )
                self.assertEqual(info_res.exit_code, 0, msg=info_res.stderr)
                self.assertIn("GGUF Image Model Info", info_res.stdout)
                self.assertIn("clip, denoiser, vae", info_res.stdout)
                mock_llama_cls.assert_not_called()

                # 3. imagine auto-picks the image model and saves output atomically
                out_img = tmp_dir / "cabin.png"
                img_res = runner.invoke(
                    main.app,
                    [
                        "imagine",
                        "--model-dir",
                        str(model_dir),
                        "-o",
                        str(out_img),
                        "--width",
                        "256",
                        "--height",
                        "256",
                        "--steps",
                        "4",
                        "--seed",
                        "77",
                        "--stats",
                        "cozy cabin",
                    ],
                    env=env,
                )
                self.assertEqual(img_res.exit_code, 0, msg=img_res.stderr)
                self.assertEqual(img_res.stdout.strip(), str(out_img))
                self.assertTrue(out_img.is_file())
                self.assertIn("seed=77", img_res.stderr)

                # 4. ask without -m prefers text LLM even when image GGUF sorts first
                ask_txt = runner.invoke(
                    main.app,
                    ["ask", "--model-dir", str(model_dir), "hello"],
                    env=env,
                )
                self.assertEqual(ask_txt.exit_code, 0, msg=ask_txt.stderr)
                self.assertEqual(ask_txt.stdout.strip(), "text reply")

                # 5. ask with -m image.gguf auto-routes to ImageSession
                ask_out = tmp_dir / "asked.png"
                ask_img = runner.invoke(
                    main.app,
                    [
                        "ask",
                        "--model-dir",
                        str(model_dir),
                        "-m",
                        "aaa_picx.gguf",
                        "-o",
                        str(ask_out),
                        "--stats",
                        "a mountain lake",
                    ],
                    env=env,
                )
                self.assertEqual(ask_img.exit_code, 0, msg=ask_img.stderr)
                self.assertEqual(ask_img.stdout.strip(), str(ask_out))
                self.assertTrue(ask_out.is_file())

                # 6. ask rejects text-only constraint flags on image models
                bad_ask = runner.invoke(
                    main.app,
                    ["ask", "--model-dir", str(model_dir), "-m", "aaa_picx.gguf", "--json", "cat"],
                    env=env,
                )
                self.assertEqual(bad_ask.exit_code, 1)

                # 7. bench rejects explicit image GGUF cleanly
                bad_bench = runner.invoke(
                    main.app,
                    ["bench", "aaa_picx.gguf", "--model-dir", str(model_dir)],
                    env=env,
                )
                self.assertEqual(bad_bench.exit_code, 1)
                self.assertIn("image", bad_bench.stderr.lower())

                # 8. index rejects image GGUF as embed-model cleanly
                docs_dir = tmp_dir / "docs"
                docs_dir.mkdir()
                (docs_dir / "note.md").write_text("hello", encoding="utf-8")
                bad_idx = runner.invoke(
                    main.app,
                    ["index", str(docs_dir), "--model-dir", str(model_dir), "--embed-model", "aaa_picx.gguf"],
                    env=env,
                )
                self.assertEqual(bad_idx.exit_code, 1)

    @patch("clichat.image_gen.StableDiffusion")
    @patch("clichat.chat.Llama")
    def test_chat_enters_image_mode_and_switches_between_llm_and_image(
        self, mock_llama_cls: MagicMock, mock_sd_cls: MagicMock
    ) -> None:
        mock_llama_cls.return_value = _make_fake_llm("Back to LLM")
        mock_sd_cls.return_value = _make_fake_sd()
        runner = CliRunner()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model_dir = tmp_dir / "models"
            model_dir.mkdir()
            img_gguf = model_dir / "picx.gguf"
            llm_gguf = model_dir / "llama.gguf"
            out_dir = tmp_dir / "imgs"
            _write_sd15_gguf(img_gguf)
            _write_llm_gguf(llm_gguf)

            orig_session_dir = main.SESSION_DIR
            main.SESSION_DIR = tmp_dir / "sessions"
            try:
                env = {"CLICHAT_CONFIG": str(tmp_dir / "none.toml")}
                script = "\n".join([
                    "/help",
                    "/neg blurry, lowres",
                    "/size 256x256",
                    "/steps 4",
                    "/cfg 6.5",
                    "/sampler euler",
                    "/scheduler karras",
                    "/seed 42",
                    f"/output {out_dir}",
                    "/params",
                    "a snowy cabin",
                    "/history",
                    "/regen",
                    "/info",
                    f"/model {llm_gguf.name}",
                    "hello again",
                    f"/model {img_gguf.name}",
                    "/exit",
                ]) + "\n"

                res = runner.invoke(
                    main.app,
                    ["chat", str(img_gguf), "--model-dir", str(model_dir)],
                    input=script,
                    env=env,
                )
                self.assertEqual(res.exit_code, 0, msg=res.stderr)
                self.assertIn("Image generation mode", res.stdout)
                self.assertIn("Negative prompt set", res.stdout)
                self.assertIn("Set size = 256x256", res.stdout)
                self.assertIn("Saved:", res.stdout)
                self.assertIn("Generated Images", res.stdout)
                self.assertIn("Chat started", res.stdout)
                self.assertIn("Back to LLM", res.stdout)
                self.assertIn("Goodbye!", res.stdout)
                saved_pngs = list(out_dir.glob("*.png"))
                self.assertEqual(len(saved_pngs), 2)
            finally:
                main.SESSION_DIR = orig_session_dir

    def test_image_config_and_tab_completion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.toml"
            cfg_path.write_text(
                f'image_output_dir = "{tmp}/renders"\n'
                'image_width = 768\nimage_height = 512\nimage_steps = 15\n'
                'image_cfg_scale = 6.0\nimage_sampler = "euler"\n'
                'image_scheduler = "karras"\nimage_negative_prompt = "blurry"\n',
                encoding="utf-8",
            )
            loaded = cfg_mod.load_config(cfg_path)
            d = loaded["defaults"]
            self.assertEqual(d["image_width"], 768)
            self.assertEqual(d["image_height"], 512)
            self.assertEqual(d["image_steps"], 15)
            self.assertEqual(d["image_cfg_scale"], 6.0)
            self.assertEqual(d["image_sampler"], "euler")
            self.assertEqual(d["image_scheduler"], "karras")
            self.assertEqual(d["image_negative_prompt"], "blurry")

            self.assertIn("/sampler", complete_candidates("/sa", "/sa", image_mode=True))
            self.assertIn("euler_a", complete_candidates("/sampler eu", "eu", image_mode=True))
            self.assertIn("karras", complete_candidates("/set scheduler ka", "ka", image_mode=True))
            self.assertIn("512x512", complete_candidates("/size 5", "5", image_mode=True))


if __name__ == "__main__":
    unittest.main()
