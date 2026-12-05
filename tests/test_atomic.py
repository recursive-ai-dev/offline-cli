from pathlib import Path

import pytest

from clichat import _atomic
from clichat._atomic import atomic_write_text, get_backup_path


def test_write_creates_parents(tmp_path):
    p = tmp_path / "a" / "b.txt"
    atomic_write_text(p, "hi")
    assert p.read_text() == "hi"


def test_no_temp_files_left(tmp_path):
    p = tmp_path / "f.txt"
    atomic_write_text(p, "x")
    assert [c.name for c in tmp_path.iterdir()] == ["f.txt"]


def test_backup_keeps_previous(tmp_path):
    p = tmp_path / "f.txt"
    atomic_write_text(p, "old")
    atomic_write_text(p, "new", backup=True)
    assert p.read_text() == "new"
    assert get_backup_path(p).read_text() == "old"


def test_backup_skipped_when_invalid(tmp_path):
    p = tmp_path / "f.txt"
    atomic_write_text(p, "bad")
    atomic_write_text(p, "new", backup=True, validate_backup_fn=lambda s: False)
    assert not get_backup_path(p).exists()


def test_failure_preserves_original_and_cleans_tmp(tmp_path, monkeypatch):
    p = tmp_path / "f.txt"
    atomic_write_text(p, "orig")

    def boom(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(_atomic.os, "replace", boom)
    with pytest.raises(KeyboardInterrupt):
        atomic_write_text(p, "new")
    assert p.read_text() == "orig"
    assert [c.name for c in tmp_path.iterdir()] == ["f.txt"]
