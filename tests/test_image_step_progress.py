"""Progress for every step: per-step callbacks + interpolated ticker state."""

import io

from rich.console import Console

from clichat.cli_helpers import _generate_image_with_feedback, _StepProgressTracker


def test_tracker_reports_current_step_and_interpolates_within_step():
    t = _StepProgressTracker(total_steps=4)
    assert t.total_units == 5  # 4 sampling steps + 1 decode unit

    t.on_step(0, 4, now=100.0)
    completed, units, desc = t.snapshot(now=100.0)
    assert (completed, units, desc) == (0.0, 5, "Sampling step 1/4")

    # First step took 10s -> that becomes the per-step estimate.
    t.on_step(1, 4, now=110.0)
    completed, units, desc = t.snapshot(now=115.0)
    assert desc == "Sampling step 2/4"
    assert completed == 1.5  # halfway through step 2 by estimate
    assert units == 5

    # Interpolation is capped below the next authoritative step count.
    completed, _, _ = t.snapshot(now=1000.0)
    assert completed < 2.0


def test_tracker_decode_phase_after_last_step_and_finish():
    t = _StepProgressTracker(total_steps=4)
    t.on_step(0, 4, now=0.0)
    t.on_step(1, 4, now=10.0)
    t.on_step(4, 4, now=40.0)  # estimate updated from the 1->4 interval

    # Decode estimate = 2.5x step estimate; halfway through it here.
    t.on_step(4, 4, now=40.0)
    completed, units, desc = t.snapshot(now=40.0)
    assert desc == "Decoding image…"
    assert completed == 4.0
    assert units == 5

    completed, units, desc = t.finish()
    assert (completed, units) == (5.0, 5)


class _FakeImageSession:
    width = 64
    height = 64
    steps = 2

    def generate(self, prompt, *, progress_callback=None, **kwargs):
        assert progress_callback is not None
        for step in (0, 1, 2):
            progress_callback(step, 2, 0.0)
        return {"output_paths": ["fake.png"]}


def test_nonterminal_reports_every_step_and_decode():
    out = io.StringIO()
    diag = Console(file=out, force_terminal=False, width=80)
    res = _generate_image_with_feedback(_FakeImageSession(), "cat", diag=diag)
    assert res == {"output_paths": ["fake.png"]}
    text = out.getvalue()
    assert "Generating 64x64 (2 steps)..." in text
    assert "Sampling step 1/2" in text
    assert "Sampling step 2/2" in text
    assert "Decoding image…" in text


def test_terminal_reports_every_step(monkeypatch):
    monkeypatch.setenv("TERM", "xterm-256color")
    out = io.StringIO()
    diag = Console(file=out, force_terminal=True, force_interactive=True, width=80)
    res = _generate_image_with_feedback(_FakeImageSession(), "cat", diag=diag)
    assert res == {"output_paths": ["fake.png"]}
    text = out.getvalue()
    assert "Sampling step 1/2" in text
    assert "Sampling step 2/2" in text
    assert "Decoding image…" in text


def test_dumb_terminal_falls_back_to_plain_step_reporting(monkeypatch):
    monkeypatch.setenv("TERM", "dumb")
    out = io.StringIO()
    diag = Console(file=out, force_terminal=True, width=80)
    res = _generate_image_with_feedback(_FakeImageSession(), "cat", diag=diag)
    assert res == {"output_paths": ["fake.png"]}
    text = out.getvalue()
    assert "Generating 64x64 (2 steps)..." in text
    assert "Sampling step 1/2" in text
    assert "Sampling step 2/2" in text
    assert "Decoding image…" in text
