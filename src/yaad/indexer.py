"""Indexing: find media, read frames in parallel, embed them in batches, store results.

Re-running is cheap: files whose size and modification time haven't changed are skipped,
and identical copies of the same content are embedded only once.
"""

from __future__ import annotations

import os
import sys
import time
from collections import deque
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from yaad import media
from yaad.model import Encoder
from yaad.paths import thumbs_dir
from yaad.store import Library


@dataclass
class Report:
    seen: int = 0
    unchanged: int = 0
    duplicates: int = 0
    indexed: int = 0
    failed: int = 0
    seconds: float = 0.0


@dataclass
class _Job:
    path: Path
    size: int
    mtime_ns: int
    media_id: str


def _prepare(path: Path) -> tuple[Path, int, int]:
    st = path.stat()
    return path, st.st_size, st.st_mtime_ns


def _read(path: str, media_id: str, thumbs: str, shapes: list[tuple[int, bool]]):
    """Runs in a worker process: decode, save previews, return pixels for each model shape."""
    item = media.read(Path(path))
    frames, pixels = [], [[] for _ in shapes]
    for frame in item.frames:
        frame.image.save(Path(thumbs) / f"{media_id}_{frame.pos}.jpg", quality=82, optimize=True)
        for i, (size, crop) in enumerate(shapes):
            pixels[i].append(media.prepare_pixels(frame.image, size, crop))
        frames.append((frame.pos, frame.t))
    return item.kind, item.meta, frames, [np.stack(px) for px in pixels]


def index(
    library: Library,
    roots: Iterable[Path],
    encoder: Encoder,
    workers: int | None = None,
    progress: Callable[[str], None] | None = None,
    limit: int | None = None,
    source: str | None = None,
    live_clips: bool = False,
    processes: bool = True,
    exclude: Iterable[str] = (),
    companions: Iterable[Encoder] = (),
) -> Report:
    started = time.monotonic()
    say = progress or (lambda msg: print(msg, file=sys.stderr, flush=True))
    library.check_model(encoder.id)
    thumbs = thumbs_dir(library.path)
    thumbs.mkdir(parents=True, exist_ok=True)
    (thumbs / media.PREVIEWS_MARKER).touch()
    report = Report()
    roots = list(roots)
    skip = [thumbs, library.path]  # never index yaad's own previews

    # 1. Work out what is new. Fingerprints need a read of each new file's head and tail.
    todo: list[_Job] = []
    later: list[_Job] = []  # copies of content that is itself new in this run
    claimed: set[str] = set()
    for path in media.discover(roots, skip=skip, live_clips=live_clips, exclude=exclude):
        if limit and len(todo) >= limit:
            break
        report.seen += 1
        path, size, mtime_ns = _prepare(path)
        key = str(path)
        known = library.known_file(key)
        if known and known["size"] == size and known["mtime_ns"] == mtime_ns:
            report.unchanged += 1
            continue
        try:
            media_id = media.fingerprint(path, size)
        except OSError as exc:
            library.record_error(key, f"unreadable: {exc}")
            report.failed += 1
            continue
        job = _Job(path, size, mtime_ns, media_id)
        if library.has_media(media_id):
            library.link_file(key, media_id, size, mtime_ns, source)
            report.duplicates += 1
        elif media_id in claimed:
            later.append(job)
            report.duplicates += 1
        else:
            claimed.add(media_id)
            todo.append(job)
    say(
        f"Found {report.seen} files: {len(todo)} to index, "
        f"{report.unchanged} unchanged, {report.duplicates} duplicate copies."
    )

    # 2. Decode in worker processes (image and video decoding hold Python's GIL),
    #    embed in the main process in batches across items.
    cpu = os.cpu_count() or 4
    workers = workers or max(2, min(8, cpu // 2))
    encoders = [encoder, *companions]
    shapes = [e.input_shape for e in encoders]
    pool_cls = ProcessPoolExecutor if processes else ThreadPoolExecutor
    pending: deque[tuple[_Job, Future]] = deque()
    batch = _Batch(library, encoders, report, source)
    last_note = time.monotonic()
    with pool_cls(workers) as pool:
        for job in todo:
            future = pool.submit(_read, str(job.path), job.media_id, str(thumbs), shapes)
            pending.append((job, future))
            while len(pending) >= workers * 4 or (pending and pending[0][1].done()):
                batch.add(*pending.popleft())
            if time.monotonic() - last_note > 10:
                say(f"  {report.indexed}/{len(todo)} indexed, {report.failed} failed")
                last_note = time.monotonic()
        while pending:
            batch.add(*pending.popleft())
        batch.flush()

    # 3. Remember the extra copies, now that their content is in the library.
    for job in later:
        if library.has_media(job.media_id):
            library.link_file(str(job.path), job.media_id, job.size, job.mtime_ns, source)

    report.seconds = time.monotonic() - started
    return report


class _Batch:
    """Collects frames from several items so the model always sees full batches."""

    SIZE = 32

    def __init__(self, library: Library, encoders: list[Encoder], report: Report, source):
        self.library, self.encoders, self.report, self.source = library, encoders, report, source
        self.items: list[tuple[_Job, str, dict, list[tuple[int, float]], list[np.ndarray]]] = []
        self.frames = 0

    def add(self, job: _Job, future: Future) -> None:
        try:
            kind, meta, frames, pixels = future.result()
        except Exception as exc:  # one bad file must never stop the run
            self.library.record_error(str(job.path), f"{type(exc).__name__}: {exc}")
            self.report.failed += 1
            return
        self.items.append((job, kind, meta, frames, pixels))
        self.frames += len(frames)
        if self.frames >= self.SIZE:
            self.flush()

    def flush(self) -> None:
        if not self.items:
            return
        per_model = []
        for k, enc in enumerate(self.encoders):
            pixels = np.concatenate([it[4][k] for it in self.items])
            per_model.append(
                np.concatenate(
                    [
                        enc.encode_images(pixels[i : i + self.SIZE])
                        for i in range(0, len(pixels), self.SIZE)
                    ]
                )
            )
        vectors = per_model[0]
        offset = 0
        for job, kind, meta, frames, _px in self.items:
            vecs = vectors[offset : offset + len(frames)]
            extras = [m[offset : offset + len(frames)] for m in per_model[1:]]
            offset += len(frames)
            self.library.add_media(
                job.media_id,
                kind,
                meta,
                [(pos, t, v) for (pos, t), v in zip(frames, vecs, strict=True)],
                str(job.path),
                job.size,
                job.mtime_ns,
                self.source,
            )
            for enc, evecs in zip(self.encoders[1:], extras, strict=True):
                self.library.add_extra_vectors(
                    enc.id,
                    [(job.media_id, pos, v) for (pos, _t), v in zip(frames, evecs, strict=True)],
                )
            self.report.indexed += 1
        self.items, self.frames = [], 0
