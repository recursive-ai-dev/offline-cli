"""Model discovery and management."""

import re
from pathlib import Path
from typing import List, Optional

_SPLIT_SHARD_RE = re.compile(r"-(\d+)-of-(\d+)\.gguf$", re.IGNORECASE)


def _is_runnable_gguf(path: Path) -> bool:
    """Return True if path is a primary runnable GGUF model file (not mmproj or shard > 1)."""
    if not path.is_file():
        return False
    lower = path.name.lower()
    if lower.startswith("mmproj") or "-mmproj" in lower or ".mmproj" in lower:
        return False
    shard_match = _SPLIT_SHARD_RE.search(path.name)
    return not (shard_match and int(shard_match.group(1)) > 1)


class ModelManager:
    """Manages GGUF model discovery in a directory."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir

    def display_name(self, path: Path) -> str:
        """Return path relative to model_dir when inside it, otherwise full path."""
        try:
            return str(path.relative_to(self.model_dir))
        except ValueError:
            pass
        # Symlinked model_dir (or a path spelled through another alias)
        # must still produce short relative names for matching/display.
        try:
            return str(path.resolve().relative_to(self.model_dir.resolve()))
        except (ValueError, OSError):
            return str(path)

    def list_models(self) -> List[Path]:
        """List all runnable GGUF models recursively in model_dir, sorted by relative path."""
        if not self.model_dir.exists():
            return []

        # Case-insensitive suffix: rglob("*.gguf") misses MODEL.GGUF on
        # case-sensitive filesystems.
        models = [
            p
            for p in self.model_dir.rglob("*")
            if p.suffix.lower() == ".gguf" and _is_runnable_gguf(p)
        ]
        models.sort(key=lambda p: self.display_name(p).lower())
        return models

    def find_by_filename(self, filename: str) -> Optional[Path]:
        """Find a single matching model by filename in model_dir, if unambiguous."""
        matches = [p for p in self.list_models() if p.name == filename]
        if len(matches) == 1:
            return matches[0]
        return None

    def resolve_model(self, selector: str, models: Optional[List[Path]] = None) -> Path:
        """
        Resolve a 1-based list index, explicit file path, relative path, filename, or stem.

        Raises:
            ValueError: If a numeric index is out of range, selector is empty, or name is ambiguous.
            FileNotFoundError: If a named or explicit model file cannot be found.
        """
        cleaned = selector.strip()
        if not cleaned:
            raise ValueError("Model selector cannot be empty")

        available = models if models is not None else self.list_models()
        if cleaned.isascii() and cleaned.isdigit():
            idx = int(cleaned) - 1
            if idx < 0 or idx >= len(available):
                raise ValueError(f"Invalid model number: {cleaned}")
            return available[idx]

        # Check relative to model_dir first (including subdirectory paths), then explicit fs path.
        candidates = [
            self.model_dir / cleaned,
            self.model_dir / f"{cleaned}.gguf",
            Path(cleaned).expanduser(),
            Path(f"{cleaned}.gguf").expanduser(),
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate

        # Search discovered models (including subdirectories) by relative path, name, or stem.
        target_names = {cleaned, f"{cleaned}.gguf"}
        exact_matches = [
            p
            for p in available
            if self.display_name(p) in target_names
            or p.name in target_names
            or p.stem == cleaned
        ]
        if len(exact_matches) == 1:
            return exact_matches[0]
        if len(exact_matches) > 1:
            raise ValueError(
                f"Ambiguous model name '{cleaned}'; specify its relative path or list number"
            )

        lowered_targets = {t.lower() for t in target_names}
        ci_matches = [
            p
            for p in available
            if self.display_name(p).lower() in lowered_targets
            or p.name.lower() in lowered_targets
            or p.stem.lower() == cleaned.lower()
        ]
        if len(ci_matches) == 1:
            return ci_matches[0]
        if len(ci_matches) > 1:
            raise ValueError(
                f"Ambiguous model name '{cleaned}'; specify its relative path or list number"
            )

        raise FileNotFoundError(f"Model not found: {cleaned}")
