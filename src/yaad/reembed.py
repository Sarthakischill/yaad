"""Build a library for a different model from an existing library's stored previews.

No originals are read: every frame's preview is re-encoded, and everything else (files,
dates, places, text, categories) is copied. Useful to try a larger model, or to compare
models on exactly the same frames.
"""

from __future__ import annotations

import os
import shutil
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image

from yaad.model import Encoder
from yaad.paths import thumbs_dir
from yaad.store import Library

COPY_TABLES = ("media", "files", "texts", "passes", "tags", "errors")


def reembed(
    source: Library,
    out_path: Path,
    encoder: Encoder,
    batch: int = 32,
    progress: Callable[[str], None] | None = None,
) -> int:
    say = progress or (lambda msg: print(msg, file=sys.stderr, flush=True))
    if out_path.exists():
        raise SystemExit(f"{out_path} already exists; choose a new file.")
    src_thumbs = thumbs_dir(source.path)
    out = Library(out_path)
    out.check_model(encoder.id)
    with out.lock, out.db:
        out.db.execute("ATTACH DATABASE ? AS src", (source.path.resolve().as_uri() + "?mode=ro",))
        for table in COPY_TABLES:
            out.db.execute(f"INSERT INTO {table} SELECT * FROM src.{table}")
    out.db.execute("DETACH DATABASE src")

    # Share the previews instead of copying hundreds of megabytes.
    out_thumbs = thumbs_dir(out_path)
    if not out_thumbs.exists():
        try:
            os.symlink(src_thumbs.resolve(), out_thumbs, target_is_directory=True)
        except OSError:
            shutil.copytree(src_thumbs, out_thumbs)

    frames = source.db.execute(
        "SELECT media_id, pos, t FROM frames ORDER BY media_id, pos"
    ).fetchall()
    say(f"Re-encoding {len(frames)} frames with {encoder.id}...")
    started, last, done = time.monotonic(), time.monotonic(), 0
    for i in range(0, len(frames), batch):
        chunk = frames[i : i + batch]
        pixels = []
        for media_id, pos, _t in chunk:
            with Image.open(src_thumbs / f"{media_id}_{pos}.jpg") as im:
                pixels.append(encoder.prepare(im))
        vectors = encoder.encode_images(np.stack(pixels))
        with out.lock, out.db:
            out.db.executemany(
                "INSERT INTO frames VALUES (?, ?, ?, ?)",
                [
                    (m, p, t, v.astype(np.float32).tobytes())
                    for (m, p, t), v in zip(chunk, vectors, strict=True)
                ],
            )
        done += len(chunk)
        if time.monotonic() - last > 10:
            rate = done / (time.monotonic() - started)
            say(f"  {done}/{len(frames)} frames ({rate:.1f}/s)")
            last = time.monotonic()
    return done


def check_weights(weight: float, other_language_weight: float | None = None) -> None:
    """Blend weights: 0 < weight < 1; other-language weight in [0, 1) when given."""
    import math

    if not (math.isfinite(weight) and 0 < weight < 1):
        raise ValueError(f"weight must be between 0 and 1 (got {weight})")
    if other_language_weight is not None and not (
        math.isfinite(other_language_weight) and 0 <= other_language_weight < 1
    ):
        raise ValueError(
            f"other-language weight must be at least 0 and below 1 (got {other_language_weight})"
        )


def add_model(
    library: Library,
    encoder: Encoder,
    weight: float = 0.5,
    other_language_weight: float | None = None,
    batch: int = 32,
    progress: Callable[[str], None] | None = None,
) -> int:
    """Add a companion model to a library: encode its previews and blend it into search.

    Only frames that don't have this model's vector yet are encoded, so it is safe to rerun.
    """
    say = progress or (lambda msg: print(msg, file=sys.stderr, flush=True))
    check_weights(weight, other_language_weight)  # before writing anything
    if encoder.id == library.get_meta("model"):
        raise SystemExit("That is already this library's main model.")
    thumbs = thumbs_dir(library.path)
    todo = library.missing_extra(encoder.id)
    say(f"Encoding {len(todo)} frames with {encoder.id}...")
    for i in range(0, len(todo), batch):
        chunk = todo[i : i + batch]
        pixels = []
        for media_id, pos in chunk:
            with Image.open(thumbs / f"{media_id}_{pos}.jpg") as im:
                pixels.append(encoder.prepare(im))
        vectors = encoder.encode_images(np.stack(pixels))
        library.add_extra_vectors(
            encoder.id, [(m, p, v) for (m, p), v in zip(chunk, vectors, strict=True)]
        )
    library.set_companion(encoder.id, weight, other_language_weight)
    return len(todo)
