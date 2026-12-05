"""Tests for the image_gen progress-callback registration (H4c)."""

import threading
from unittest.mock import MagicMock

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
