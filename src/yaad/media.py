"""Reading photos and videos: discovery, fingerprints, metadata and frames.

Originals are only ever opened for reading. yaad never moves, renames or edits them.
"""

from __future__ import annotations

import fnmatch
import hashlib
import math
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:  # pragma: no cover - pillow-heif is a hard dependency, but stay robust
    pass

PHOTO_EXT = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".tif", ".tiff", ".bmp", ".gif"}
VIDEO_EXT = {".mov", ".mp4", ".m4v", ".mkv", ".webm", ".avi", ".3gp", ".mts"}
PREVIEWS_MARKER = ".yaad-previews"  # dropped into every previews folder yaad creates
THUMB_EDGE = 640  # long edge of the stored preview, enough for search results and OCR


@dataclass
class Frame:
    pos: int  # 0 for photos, frame index for videos
    t: float  # seconds into the video, 0 for photos
    image: Image.Image  # preview-sized RGB image


@dataclass
class Item:
    kind: str  # "photo" | "video"
    meta: dict = field(default_factory=dict)
    frames: list[Frame] = field(default_factory=list)


def kind_of(path: Path) -> str | None:
    ext = path.suffix.lower()
    if ext in PHOTO_EXT:
        return "photo"
    if ext in VIDEO_EXT:
        return "video"
    return None


def discover(
    roots: Iterable[Path],
    skip: Iterable[Path] = (),
    live_clips: bool = False,
    exclude: Iterable[str] = (),
) -> Iterator[Path]:
    """Yield every photo and video under the given folders (or files), skipping hidden files.

    The short motion clip of a Live Photo (IMG_1234.HEIC + IMG_1234.MOV) is skipped by
    default, since the still already represents it. Pass live_clips=True to keep them.
    `exclude` holds glob patterns matched against each path relative to its root, e.g.
    "360/*" or "*.insv"; a pattern without "/" also matches any single folder name.
    """
    skip = [s.resolve() for s in skip]
    exclude = list(exclude)
    for root in roots:
        root = root.expanduser().resolve()
        candidates = [root] if root.is_file() else sorted(root.rglob("*"))
        # Never index any yaad library's previews (marked folders, or <name>-thumbs that sit
        # next to <name>.db), even when several libraries share a photo folder.
        derived = {p.parent for p in candidates if p.name == PREVIEWS_MARKER}
        derived |= {
            p.parent / f"{p.stem}-thumbs"
            for p in candidates
            if p.suffix == ".db" and p.is_file() and is_yaad_library(p)
        }
        stills: set[tuple[Path, str]] = set()
        if not live_clips:
            stills = {
                (p.parent, p.stem.lower()) for p in candidates if p.suffix.lower() in PHOTO_EXT
            }
        for path in candidates:
            if path.name.startswith(".") or path.is_symlink() or not path.is_file():
                continue
            if any(part.startswith(".") for part in path.relative_to(root.parent).parts[:-1]):
                continue
            if any(s == path or s in path.parents for s in skip):
                continue
            if any(d in path.parents for d in derived):
                continue
            if exclude and _excluded(path, root, exclude):
                continue
            kind = kind_of(path)
            if kind == "video" and (path.parent, path.stem.lower()) in stills:
                continue
            if kind:
                yield path


def is_yaad_library(path: Path) -> bool:
    """True if this SQLite file was created by yaad (it has yaad's tables and model record)."""
    import sqlite3

    try:
        with path.open("rb") as fh:
            if fh.read(16) != b"SQLite format 3\x00":
                return False
        db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=1)
        try:
            tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not {"meta", "media", "files", "frames"} <= tables:
                return False
            return db.execute("SELECT 1 FROM meta WHERE key='model'").fetchone() is not None
        finally:
            db.close()
    except (OSError, sqlite3.Error):
        return False


def _excluded(path: Path, root: Path, patterns: list[str]) -> bool:
    rel = path.relative_to(root) if root != path else Path(path.name)
    for pattern in patterns:
        if fnmatch.fnmatch(rel.as_posix(), pattern) or fnmatch.fnmatch(path.name, pattern):
            return True
        if "/" not in pattern and any(fnmatch.fnmatch(part, pattern) for part in rel.parts[:-1]):
            return True
    return False


def fingerprint(path: Path, size: int) -> str:
    """A content ID: identical copies of a file anywhere get the same ID.

    Hashes the size plus the first and last 4 MiB. That is fast on large videos and,
    for camera originals, as good as a full hash in practice.
    """
    digest = hashlib.blake2b(digest_size=12)
    digest.update(str(size).encode())
    chunk = 4 << 20
    with path.open("rb") as fh:
        digest.update(fh.read(chunk))
        if size > 2 * chunk:
            fh.seek(-chunk, 2)
            digest.update(fh.read(chunk))
    return digest.hexdigest()


def prepare_pixels(image: Image.Image, size: int, crop: bool) -> np.ndarray:
    """Resize to a model's square input: center-crop (CLIP) or squash (SigLIP)."""
    image = image.convert("RGB")
    if crop:
        image = ImageOps.fit(image, (size, size), Image.Resampling.BICUBIC)
    else:
        image = image.resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.uint8)


def _shrink(image: Image.Image, edge: int) -> Image.Image:
    image = image.convert("RGB")
    image.thumbnail((edge, edge), Image.Resampling.LANCZOS)
    return image


# ---------------------------------------------------------------- photos

_GPS_IFD = 0x8825
_EXIF_IFD = 0x8769


def _exif_date(value) -> str | None:
    if not value:
        return None
    text = str(value).strip().replace("\x00", "")
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(text[:19], fmt).isoformat()
        except ValueError:
            continue
    return None


def _gps(exif) -> tuple[float, float] | None:
    try:
        gps = exif.get_ifd(_GPS_IFD)
        if not gps:
            return None

        def deg(values, ref) -> float:
            d, m, s = (float(v) for v in values)
            sign = -1.0 if str(ref).upper() in ("S", "W") else 1.0
            return sign * (d + m / 60 + s / 3600)

        lat, lon = deg(gps[2], gps[1]), deg(gps[4], gps[3])
        if abs(lat) + abs(lon) == 0 or math.isnan(lat) or math.isnan(lon):
            return None
        return round(lat, 6), round(lon, 6)
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None


def read_photo(path: Path) -> Item:
    with Image.open(path) as raw:
        meta: dict = {"width": raw.width, "height": raw.height}
        exif = raw.getexif()
        sub = exif.get_ifd(_EXIF_IFD) if exif else {}
        if exif:
            meta["taken"] = _exif_date(sub.get(36867) or exif.get(306))
            meta["camera"] = str(exif.get(272) or "").strip() or None
            location = _gps(exif)
            if location:
                meta["lat"], meta["lon"] = location
            if exif.get(274) in (5, 6, 7, 8):  # rotated 90 degrees: report upright size
                meta["width"], meta["height"] = meta["height"], meta["width"]
        raw.draft("RGB", (THUMB_EDGE * 2, THUMB_EDGE * 2))  # fast JPEG decode at reduced size
        preview = _shrink(ImageOps.exif_transpose(raw), THUMB_EDGE)
    return Item("photo", meta, [Frame(0, 0.0, preview)])


# ---------------------------------------------------------------- videos

_ISO6709 = re.compile(r"([+-]\d+(?:\.\d+)?)([+-]\d+(?:\.\d+)?)")


def _video_meta(container, stream) -> dict:
    import av

    tags = {k.lower(): v for k, v in (container.metadata or {}).items()}
    duration = 0.0
    if container.duration:
        duration = float(container.duration) / av.time_base
    elif stream.duration and stream.time_base:
        duration = float(stream.duration * stream.time_base)
    meta: dict = {
        "duration": round(duration, 3),
        "width": stream.codec_context.width,
        "height": stream.codec_context.height,
        "camera": tags.get("com.apple.quicktime.model") or None,
    }
    raw_date = tags.get("com.apple.quicktime.creationdate") or tags.get("creation_time")
    if raw_date:
        try:
            meta["taken"] = datetime.fromisoformat(raw_date.replace("Z", "+00:00")).isoformat()
        except ValueError:
            meta["taken"] = None
    for key, value in tags.items():
        if "location" in key:
            match = _ISO6709.match(str(value))
            if match:
                meta["lat"], meta["lon"] = float(match[1]), float(match[2])
                break
    return meta


def read_video(path: Path, max_frames: int = 32) -> Item:
    """Sample keyframes across the video, dropping near-identical consecutive ones.

    Short clips get a frame every ~0.5-1 s; long videos are spread out so no more than
    `max_frames` are kept. Each kept frame is searchable and remembers its timestamp.
    Frames are scaled down inside the decoder, which keeps 4K video fast.
    """
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 2
        stream.codec_context.skip_frame = "NONKEY"
        meta = _video_meta(container, stream)
        duration = meta["duration"] or 0.0
        min_gap = max(0.5, min(1.0, duration / 4)) if duration else 1.0
        min_gap = max(min_gap, duration / max_frames) if duration else min_gap
        start = float((stream.start_time or 0) * (stream.time_base or 0))
        frames: list[Frame] = []
        last_t = -math.inf
        last_sig: np.ndarray | None = None
        for frame in container.decode(stream):
            t = max(0.0, float(frame.time or 0.0) - start)
            if t - last_t < min_gap:
                continue
            scale = min(1.0, THUMB_EDGE / max(frame.width, frame.height, 1))
            image = frame.reformat(
                width=max(1, int(frame.width * scale)),
                height=max(1, int(frame.height * scale)),
                format="rgb24",
            ).to_image()
            rotation = int(getattr(frame, "rotation", 0) or 0)
            if rotation:
                image = image.rotate(rotation, expand=True)
            preview = image
            sig = np.asarray(preview.resize((12, 12)), dtype=np.float32)
            if last_sig is not None and np.mean(np.abs(sig - last_sig)) < 20 and frames:
                continue  # visually the same shot as the previous kept frame
            if not frames and rotation % 180:
                meta["width"], meta["height"] = meta["height"], meta["width"]
            frames.append(Frame(len(frames), round(t, 3), preview))
            last_t, last_sig = t, sig
            if len(frames) >= max_frames:
                break
    if not frames:
        raise ValueError("no decodable video frames")
    return Item("video", meta, frames)


def read(path: Path) -> Item:
    kind = kind_of(path)
    if kind == "photo":
        return read_photo(path)
    if kind == "video":
        return read_video(path)
    raise ValueError(f"unsupported file type: {path.suffix}")
