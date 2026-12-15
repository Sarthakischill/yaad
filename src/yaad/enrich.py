"""Optional passes that make text inside media searchable.

- `ocr`: reads text in photos and video frames (signs, menus, tickets). Needs the `ocr` extra.
- `speech`: transcribes what is said in videos, with timestamps. Needs the `speech` extra.

Both run locally and can be interrupted at any time; finished items are remembered.
"""

from __future__ import annotations

import os
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from yaad.paths import thumbs_dir
from yaad.store import Library

_NOISE = re.compile(r"^[\[(].*[\])]$")  # whisper's "[music]", "(laughs)"


def _ocr_reader():
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError as exc:
        raise SystemExit("OCR needs an extra: pip install 'yaad-search[ocr]'") from exc
    return RapidOCR(
        intra_op_num_threads=2,
        inter_op_num_threads=1,
        det_limit_side_len=640,
        det_limit_type="max",
        use_cls=False,
        text_score=0.7,
    )


def _speech_model(size: str):
    try:
        from pywhispercpp.model import Model
    except ImportError as exc:
        raise SystemExit("Speech needs an extra: pip install 'yaad-search[speech]'") from exc
    return Model(
        size,
        n_threads=max(2, min(8, (os.cpu_count() or 4) - 2)),
        print_progress=False,
        print_realtime=False,
        print_timestamps=False,
    )


def audio_16k(path: str, max_seconds: float = 600) -> np.ndarray:
    """Decode a video's first audio track to 16 kHz mono float32. Empty if it has none."""
    import av

    with av.open(path) as container:
        if not container.streams.audio:
            return np.zeros(0, np.float32)
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
        chunks, total = [], 0
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                data = out.to_ndarray().reshape(-1)
                chunks.append(data)
                total += len(data)
            if total > max_seconds * 16000:
                break
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        return np.zeros(0, np.float32)
    return np.concatenate(chunks).astype(np.float32) / 32768.0


_reader = None


HD_EDGE = 1600  # long edge used by `enrich ocr --hd` when reading photo originals


def _load_for_ocr(image: str, hd: bool):
    """A preview path as-is, or a photo original scaled to HD_EDGE (small text survives)."""
    if not hd:
        return image
    import numpy as np
    from PIL import Image, ImageOps

    import yaad.media  # noqa: F401  registers the HEIC opener

    with Image.open(image) as raw:
        raw.draft("RGB", (HD_EDGE, HD_EDGE))
        im = ImageOps.exif_transpose(raw).convert("RGB")
    im.thumbnail((HD_EDGE, HD_EDGE))
    return np.asarray(im)[:, :, ::-1]  # RapidOCR expects BGR arrays


def _ocr_item(media_id: str, images: list[tuple[int, str, bool]]) -> tuple[str, list]:
    """Runs in a worker process: read the text in up to 8 frames of one item."""
    global _reader
    if _reader is None:
        _reader = _ocr_reader()
    rows = []
    for pos, image, hd in images:
        found, _ = _reader(_load_for_ocr(image, hd))
        words = [r[1] for r in found or [] if len(r[1]) >= 3 and r[2] >= 0.7]
        if words:
            rows.append((pos, None, None, " ".join(words)[:500]))
    return media_id, rows


def run(
    library: Library,
    which: str,
    whisper_size: str = "base",
    progress: Callable[[str], None] | None = None,
    workers: int | None = None,
    hd: bool = False,
) -> int:
    say = progress or (lambda msg: print(msg, file=sys.stderr, flush=True))
    if which == "ocr":
        return _run_ocr(library, say, workers, hd)
    if which == "speech":
        return _run_speech(library, whisper_size, say)
    raise ValueError(which)


def _run_ocr(library: Library, say: Callable[[str], None], workers: int | None, hd: bool) -> int:
    """Read text in every item. With hd=True, photos are read from their originals at
    HD_EDGE pixels instead of the 640px previews (slower, finds much smaller text)."""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    _ocr_reader()  # fail fast with a helpful message if the extra is missing
    thumbs = thumbs_dir(library.path)
    pass_name = "ocr-hd" if hd else "ocr"
    todo = library.pending_pass(pass_name)
    kinds = dict(library.db.execute("SELECT id, kind FROM media").fetchall())
    say(f"{pass_name}: {len(todo)} items to read")
    jobs = []
    for media_id in todo:
        original = library.first_path(media_id) if hd and kinds.get(media_id) == "photo" else None
        if original:
            jobs.append((media_id, [(0, original, True)]))
            continue
        positions = [
            r[0]
            for r in library.db.execute(
                "SELECT pos FROM frames WHERE media_id=? ORDER BY pos LIMIT 8", (media_id,)
            )
        ]
        images = [(p, str(thumbs / f"{media_id}_{p}.jpg"), False) for p in positions]
        jobs.append((media_id, [(p, i, f) for p, i, f in images if Path(i).exists()]))
    done, last = 0, time.monotonic()
    workers = workers or max(2, min(8, (os.cpu_count() or 4) // 2))
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(_ocr_item, m, imgs) for m, imgs in jobs]
        for future in as_completed(futures):
            try:
                media_id, rows = future.result()
                library.set_texts(media_id, "ocr", rows, pass_name=pass_name)
                done += 1
            except Exception as exc:  # the item stays pending for a later run
                say(f"  skipped: {type(exc).__name__}: {str(exc)[:120]}")
            if time.monotonic() - last > 10:
                say(f"  ocr: {done}/{len(jobs)}")
                last = time.monotonic()
    return done


def _run_speech(library: Library, whisper_size: str, say: Callable[[str], None]) -> int:
    reader = _speech_model(whisper_size)
    todo = library.pending_pass("speech", kind="video")
    say(f"speech: {len(todo)} videos to transcribe")
    done, last = 0, time.monotonic()
    for media_id in todo:
        try:
            path = library.first_path(media_id)
            if not path:
                continue
            audio = audio_16k(path)
            rows = []
            if len(audio) > 8000 and float(np.max(np.abs(audio))) > 0.01:
                segments = reader.transcribe(audio, language="auto", no_context=True)
                for i, seg in enumerate(segments):
                    text = seg.text.strip()
                    if len(text) > 1 and not _NOISE.match(text):
                        rows.append((i, seg.t0 / 100, seg.t1 / 100, text))
            library.set_texts(media_id, "speech", rows)
            done += 1
        except Exception as exc:  # the item stays pending for a later run
            say(f"  skipped {media_id}: {type(exc).__name__}: {str(exc)[:120]}")
        if time.monotonic() - last > 10:
            say(f"  speech: {done}/{len(todo)}")
            last = time.monotonic()
    return done
