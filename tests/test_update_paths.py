"""Tests for update-paths.sh (syncs every clichat copy on the USB stick)."""

import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "update-paths.sh"

pytestmark = pytest.mark.skipif(
    shutil.which("bash") is None or shutil.which("rsync") is None,
    reason="update-paths.sh needs bash and rsync",
)


def _fake_usb(root: Path) -> tuple[Path, Path]:
    """Build a fake USB system root with stale home-clone and /opt copies."""
    home = root / "home" / "woez" / "clitool"
    opt = root / "opt" / "clichat"
    for base, venv_scripts in ((home, ".venv/bin"), (opt, "venv/bin")):
        (base / "src" / "clichat").mkdir(parents=True)
        (base / "src" / "clichat" / "image_gen.py").write_text("stale\n")
        (base / "pyproject.toml").write_text("stale = true\n")
        exe_dir = base / venv_scripts
        exe_dir.mkdir(parents=True)
        exe = exe_dir / "clichat"
        exe.write_text("#!/bin/sh\necho 'clichat 0.1.0'\n")
        exe.chmod(0o755)
    # Home clone extras that must survive: .git, .venv payload, stray files.
    (home / ".git").mkdir()
    (home / ".venv" / "keep.txt").parent.mkdir(exist_ok=True)
    (home / ".venv" / "keep.txt").write_text("keep\n")
    (home / "stray.txt").write_text("keep\n")
    # Stale-only module in the install copy's src (must be deleted by sync).
    (opt / "src" / "clichat" / "old_only.py").write_text("gone\n")
    return home, opt


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(SCRIPT), *args],
        check=False,
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_script_syntax():
    res = subprocess.run(
        ["bash", "-n", str(SCRIPT)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr


def test_check_detects_stale_then_apply_syncs_all_paths(tmp_path):
    usb = tmp_path / "usb"
    home, opt = _fake_usb(usb)

    res = _run("--check", "--usb-root", str(usb))
    assert res.returncode != 0
    assert "OUTDATED" in res.stdout

    res = _run("--apply", "--usb-root", str(usb))
    assert res.returncode == 0, res.stdout + res.stderr

    current = (REPO / "src" / "clichat" / "image_gen.py").read_bytes()
    for base in (home, opt):
        # src synced to the source of truth; pyproject synced too.
        assert (base / "src" / "clichat" / "image_gen.py").read_bytes() == current
        assert (base / "pyproject.toml").read_bytes() == (REPO / "pyproject.toml").read_bytes()
        # The script itself is propagated.
        assert (base / "update-paths.sh").is_file()
        # A pre-sync backup of the target src was kept.
        backups = list((base / ".update-backups").glob("src-*.tar.gz"))
        assert len(backups) == 1

    # Mirrored src drops stale-only modules; clone extras are preserved.
    assert not (opt / "src" / "clichat" / "old_only.py").exists()
    assert (home / ".venv" / "keep.txt").read_text() == "keep\n"
    assert (home / "stray.txt").read_text() == "keep\n"

    # A target with current src/ but a missing script is still updated.
    (home / "update-paths.sh").unlink()
    res = _run("--apply", "--usb-root", str(usb))
    assert res.returncode == 0, res.stdout + res.stderr
    assert (home / "update-paths.sh").is_file()

    # --check now reports everything current.
    res = _run("--check", "--usb-root", str(usb))
    assert res.returncode == 0, res.stdout + res.stderr
    assert "CURRENT" in res.stdout
