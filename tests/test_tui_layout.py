"""Responsive TUI layout for narrow/small guest terminals."""

import asyncio
from pathlib import Path
from unittest.mock import MagicMock

from clichat.models import ModelManager
from clichat.tui import ClichatTUI, _sidebar_width_for_screen_width


def _make_app(tmp_path: Path) -> ClichatTUI:
    model_dir = tmp_path / "models"
    model_dir.mkdir(exist_ok=True)
    fake_gguf = model_dir / "fake-model.gguf"
    fake_gguf.write_bytes(b"GGUF" + b"\x00" * 32)

    fake_session = MagicMock()
    fake_session.ctx_size = 4096
    fake_session.kv_type = "f16"
    fake_session.last_stats = {"tokens_per_sec": 24.5}
    fake_session.count_tokens.return_value = {"used": 100, "ctx_size": 4096}
    fake_session.messages = []

    return ClichatTUI(
        manager=ModelManager(model_dir),
        workspace_root=tmp_path,
        session_factory=lambda p: fake_session,
        initial_model=fake_gguf,
    )


def test_sidebar_width_tiers():
    assert _sidebar_width_for_screen_width(50) == 24
    assert _sidebar_width_for_screen_width(80) == 24
    assert _sidebar_width_for_screen_width(109) == 24
    assert _sidebar_width_for_screen_width(110) == 30
    assert _sidebar_width_for_screen_width(149) == 30
    assert _sidebar_width_for_screen_width(150) == 34
    assert _sidebar_width_for_screen_width(200) == 34


def test_narrow_terminal_hides_sidebar_and_compacts_welcome(tmp_path: Path):
    app = _make_app(tmp_path)

    async def _run() -> None:
        async with app.run_test(size=(60, 20)) as pilot:
            await app.workers.wait_for_complete()
            await pilot.pause()
            await pilot.pause()

            sidebar = app.query_one("#sidebar")
            transcript = app.query_one("#transcript")
            assert sidebar.display is False
            assert transcript.region.width == 60  # full width, was 26

            welcome = str(app.query_one("#welcome-box").content)
            assert "Ctrl+B" in welcome
            assert str(tmp_path) not in welcome  # basename only when compact

            header = str(app.query_one("#header-bar").content)
            assert "fake-model.gguf" in header

    asyncio.run(_run())


def test_standard_and_wide_terminal_sidebar_tiers(tmp_path: Path):
    for size, expected_sidebar_w in [((80, 24), 24), ((120, 35), 30), ((160, 45), 34)]:
        app = _make_app(tmp_path)
        expected_transcript_w = size[0] - expected_sidebar_w

        async def _run(app=app, size=size, exp_sb=expected_sidebar_w, exp_tr=expected_transcript_w) -> None:
            async with app.run_test(size=size) as pilot:
                await app.workers.wait_for_complete()
                await pilot.pause()
                await pilot.pause()
                assert app.query_one("#sidebar").display is True
                assert app.query_one("#sidebar").region.width == exp_sb
                assert app.query_one("#transcript").region.width == exp_tr

        asyncio.run(_run())


def test_resize_auto_hides_but_manual_toggle_sticks(tmp_path: Path):
    app = _make_app(tmp_path)

    async def _run() -> None:
        async with app.run_test(size=(120, 35)) as pilot:
            await app.workers.wait_for_complete()
            await pilot.pause()
            sidebar = app.query_one("#sidebar")
            assert sidebar.display is True

            # Auto: narrow hides, wide shows again.
            await pilot.resize_terminal(60, 20)
            await pilot.pause()
            await pilot.pause()
            assert sidebar.display is False
            await pilot.resize_terminal(120, 35)
            await pilot.pause()
            await pilot.pause()
            assert sidebar.display is True

            # Manual hide sticks across resizes.
            app.action_toggle_sidebar()
            assert sidebar.display is False
            await pilot.resize_terminal(160, 45)
            await pilot.pause()
            await pilot.pause()
            assert sidebar.display is False

            # Manual show sticks even when narrowed.
            app.action_toggle_sidebar()
            assert sidebar.display is True
            await pilot.resize_terminal(60, 20)
            await pilot.pause()
            await pilot.pause()
            assert sidebar.display is True

    asyncio.run(_run())
