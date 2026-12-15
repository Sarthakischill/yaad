"""Where yaad keeps its library database, thumbnails and model files."""

from __future__ import annotations

import os
from pathlib import Path


def home() -> Path:
    """Root for the library and thumbnails. Override with YAAD_HOME."""
    root = os.environ.get("YAAD_HOME")
    if root:
        return Path(root).expanduser()
    return Path.home() / ".yaad"


def model_cache() -> Path:
    """Downloaded model files. Override with YAAD_MODELS."""
    root = os.environ.get("YAAD_MODELS")
    if root:
        return Path(root).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "yaad" / "models"


def default_db() -> Path:
    return home() / "library.db"


def thumbs_dir(db_path: Path) -> Path:
    """Thumbnails live next to the database they belong to."""
    return db_path.parent / (db_path.stem + "-thumbs")
