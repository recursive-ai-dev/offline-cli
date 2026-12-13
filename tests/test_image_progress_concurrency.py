"""Tests for the image_gen progress-callback registration (H4c)."""

import threading
from pathlib import Path

import clichat.image_gen as ig


class _FakeSDModule:
    """Minimal stand-in for the stable_diffusion_cpp module."""

    def __init__(self):
        self.set_calls = []

    def sd_progress_callback(self, fn):
        return fn

    def sd_set_progress_callback(self, cb, data):
        self.set_calls.append(cb)


def test_ensure_progress_callback_registered_registers_exactly_once(monkeypatch):
    fake_sd = _FakeSDModule()
    monkeypatch.setattr(ig, "_sd_cpp", fake_sd)
    monkeypatch.setattr(ig, "StableDiffusion", fake_sd)
    monkeypatch.setattr(ig, "_REAL_SD_CLS", fake_sd)
    monkeypatch.setattr(ig, "_PROGRESS_CB_REGISTERED", False)
    monkeypatch.setattr(ig, "_GLOBAL_PROGRESS_CB_REF", None)

    ig._ensure_progress_callback_registered()
    assert len(fake_sd.set_calls) == 1
    assert ig._PROGRESS_CB_REGISTERED is True

    # Subsequent calls are no-ops.
    ig._ensure_progress_callback_registered()
    assert len(fake_sd.set_calls) == 1


def test_ensure_progress_callback_registered_single_call_under_contention(monkeypatch):
    fake_sd = _FakeSDModule()
    monkeypatch.setattr(ig, "_sd_cpp", fake_sd)
    monkeypatch.setattr(ig, "StableDiffusion", fake_sd)
    monkeypatch.setattr(ig, "_REAL_SD_CLS", fake_sd)
    monkeypatch.setattr(ig, "_PROGRESS_CB_REGISTERED", False)
    monkeypatch.setattr(ig, "_GLOBAL_PROGRESS_CB_REF", None)

    barrier = threading.Barrier(8)

    def worker():
        barrier.wait()
        ig._ensure_progress_callback_registered()

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(fake_sd.set_calls) == 1
    assert ig._PROGRESS_CB_REGISTERED is True


def test_generate_registers_progress_callback_without_holding_lock(monkeypatch):
    """Regression: generate() must not hold _PROGRESS_LOCK while calling
    _ensure_progress_callback_registered(), which acquires the same
    non-reentrant lock — the old ordering deadlocked the first generation."""
    sentinel_cls = type("RealSD", (), {})

    def fake_ensure():
        got = ig._PROGRESS_LOCK.acquire(blocking=False)
        if got:
            ig._PROGRESS_LOCK.release()
        assert got, "generate() held _PROGRESS_LOCK while registering the callback"
        raise RuntimeError("stop before backend call")

    monkeypatch.setattr(ig, "StableDiffusion", sentinel_cls)
    monkeypatch.setattr(ig, "_REAL_SD_CLS", sentinel_cls)
    monkeypatch.setattr(ig, "_ensure_progress_callback_registered", fake_ensure)

    sess = object.__new__(ig.ImageSession)
    sess.sd = object()  # real-class branch taken; never actually called
    for attr, val in (
        ("negative_prompt", ""), ("width", 256), ("height", 256),
        ("steps", 4), ("cfg_scale", 7.0), ("guidance", 3.5),
        ("sample_method", "euler_a"), ("scheduler", "default"),
        ("clip_skip", -1), ("batch_count", 1), ("strength", 0.75),
        ("seed", 42), ("upscaler_path", None), ("output_dir", Path(".")),
        ("mmap", True), ("vae_tiling", False), ("last_prompt", None), ("last_stats", None),
        ("history", []),
    ):
        setattr(sess, attr, val)
    try:
        sess.generate("a prompt")
    except RuntimeError as e:
        assert "stop before backend call" in str(e)
    else:
        raise AssertionError("generate() should have stopped at the sentinel")
