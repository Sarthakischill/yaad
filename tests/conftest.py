"""Test fixtures: generated photos and videos, plus a tiny deterministic encoder.

The fake encoder maps an image to its average colour and the words "red", "green" and
"blue" to the matching colour, so ranking can be checked without downloading a model.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from yaad.model import unit

COLORS = {"red": (220, 30, 30), "green": (30, 200, 40), "blue": (30, 40, 220)}


class FakeEncoder:
    id = "fake-rgb"
    dim = 8
    input_shape = (8, False)

    def prepare(self, image: Image.Image) -> np.ndarray:
        return np.asarray(image.convert("RGB").resize((8, 8)), dtype=np.uint8)

    def encode_images(self, pixels: np.ndarray) -> np.ndarray:
        rgb = pixels.reshape(len(pixels), -1, 3).mean(axis=1) / 255.0
        out = np.zeros((len(pixels), self.dim), np.float32)
        out[:, :3] = rgb - rgb.mean(axis=1, keepdims=True)
        out[:, 3] = 0.05
        return unit(out)

    def encode_text(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, np.float32)
        for word, rgb in COLORS.items():
            if word in text.lower():
                c = np.array(rgb, np.float32) / 255.0
                vec[:3] += c - c.mean()
        vec[3] = 0.05
        return unit(vec)


@pytest.fixture
def encoder() -> FakeEncoder:
    return FakeEncoder()


def make_photo(path: Path, color: str, size=(320, 240)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, COLORS[color]).save(path, quality=90)
    return path


def make_video(path: Path, colors: list[str], seconds_each: float = 2.0, fps: int = 10) -> Path:
    """A small H.264 video showing each colour in turn, a keyframe at every change."""
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=fps)
        stream.width, stream.height = 160, 120
        stream.pix_fmt = "yuv420p"
        stream.codec_context.gop_size = fps  # a keyframe every second
        stream.time_base = Fraction(1, fps)
        n = 0
        for color in colors:
            img = Image.new("RGB", (160, 120), COLORS[color])
            for _ in range(int(seconds_each * fps)):
                frame = av.VideoFrame.from_image(img)
                frame.pts = n
                n += 1
                for packet in stream.encode(frame):
                    out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    return path


@pytest.fixture
def library_dir(tmp_path: Path) -> Path:
    root = tmp_path / "Pictures"
    make_photo(root / "trip" / "red_wall.jpg", "red")
    make_photo(root / "trip" / "green_park.jpg", "green")
    make_photo(root / "trip" / "blue_sea.jpg", "blue")
    make_video(root / "trip" / "clip.mp4", ["red", "blue"])
    return root
