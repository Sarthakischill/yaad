"""Optional passes that make text inside media searchable.

- `ocr`: reads text in photos and video frames (signs, menus, tickets). Needs the `ocr` extra.
- `speech`: transcribes what is said in videos, with timestamps. Needs the `speech` extra.

Both run locally and can be interrupted at any time; finished items are remembered.
"""

from __future__ import annotations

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
        n_threads=4,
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


def run(
    library: Library,
    which: str,
    whisper_size: str = "base",
    progress: Callable[[str], None] | None = None,
) -> int:
    say = progress or (lambda msg: print(msg, file=sys.stderr, flush=True))
    thumbs = thumbs_dir(library.path)
    if which == "ocr":
        reader = _ocr_reader()
        todo = library.pending_pass("ocr")
    elif which == "speech":
        reader = _speech_model(whisper_size)
        todo = library.pending_pass("speech", kind="video")
    else:
        raise ValueError(which)
    say(f"{which}: {len(todo)} items to read")
    done, last = 0, time.monotonic()
    for media_id in todo:
        try:
            if which == "ocr":
                rows = []
                positions = [
                    r[0]
                    for r in library.db.execute(
                        "SELECT pos FROM frames WHERE media_id=? ORDER BY pos", (media_id,)
                    )
                ]
                for pos in positions[:8]:
                    image = thumbs / f"{media_id}_{pos}.jpg"
                    if not image.exists():
                        continue
                    found, _ = reader(str(image))
                    words = [r[1] for r in found or [] if len(r[1]) >= 3 and r[2] >= 0.7]
                    if words:
                        rows.append((pos, None, None, " ".join(words)[:500]))
                library.set_texts(media_id, "ocr", rows)
            else:
                path = library.first_path(media_id)
                if not path:
                    continue
                audio = audio_16k(path)
                rows = []
                if len(audio) > 8000 and float(np.max(np.abs(audio))) > 0.01:
                    for i, seg in enumerate(reader.transcribe(audio, no_context=True)):
                        text = seg.text.strip()
                        if len(text) > 1 and not _NOISE.match(text):
                            rows.append((i, seg.t0 / 100, seg.t1 / 100, text))
                library.set_texts(media_id, "speech", rows)
            done += 1
        except Exception as exc:  # keep going; the item stays pending for a later run
            say(f"  skipped {media_id}: {type(exc).__name__}: {str(exc)[:120]}")
        if time.monotonic() - last > 10:
            say(f"  {which}: {done}/{len(todo)}")
            last = time.monotonic()
    return done


def thumbs_for(library: Library) -> Path:
    return thumbs_dir(library.path)
