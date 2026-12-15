"""Image/text encoders, run locally with ONNX Runtime.

Two models are supported. Both are downloaded once on first use, verified by SHA-256,
and cached. Nothing is sent anywhere when you index or search.

- `siglip2` (default): Google's SigLIP 2 base/16, multilingual (search in Hindi,
  Vietnamese, Spanish...), clearly more accurate. Apache-2.0. About 410 MB.
  https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX
- `clip`: OpenAI's CLIP ViT-B/32. English only, smaller (about 155 MB) and faster.
  MIT. https://huggingface.co/Xenova/clip-vit-base-patch32

A library remembers which model built it; searches always use the same one.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import shutil
import sys
import tempfile
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image

from yaad.paths import model_cache


@dataclass(frozen=True)
class ModelFile:
    name: str
    url: str
    sha256: str
    size: int


@dataclass(frozen=True)
class ModelSpec:
    key: str  # what users type: --model siglip2
    id: str  # stored in the library; changes whenever vectors would change
    title: str
    license: str
    files: tuple[ModelFile, ...]
    dim: int
    size: int  # input edge in pixels
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    crop: bool  # center-crop (CLIP) or squash-resize (SigLIP)
    text_len: int
    pad_to_len: bool  # SigLIP was trained with text padded to a fixed length
    vision_file: str
    text_file: str


_X = "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main"
_S = "https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX/resolve/main"

MODELS: dict[str, ModelSpec] = {
    "siglip2": ModelSpec(
        key="siglip2",
        id="siglip2-b16-224-q8",
        title="SigLIP 2 base/16 (multilingual)",
        license="Apache-2.0",
        files=(
            ModelFile(
                "vision_model_quantized.onnx",
                f"{_S}/onnx/vision_model_quantized.onnx",
                "5f2b401c1a4fc095702a5d45348e17ad46c4f87064085365b43c6e8eaa5c0070",
                94_553_333,
            ),
            ModelFile(
                "text_model_quantized.onnx",
                f"{_S}/onnx/text_model_quantized.onnx",
                "3a0603d3a00c05a80a6ded4743c16aaac7b1e62cdcc7e362e7ce418659b96400",
                283_438_275,
            ),
            ModelFile(
                "tokenizer.json",
                f"{_S}/tokenizer.json",
                "cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322",
                34_363_039,
            ),
        ),
        dim=768,
        size=224,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        crop=False,
        text_len=64,
        pad_to_len=True,
        vision_file="vision_model_quantized.onnx",
        text_file="text_model_quantized.onnx",
    ),
    "clip": ModelSpec(
        key="clip",
        id="clip-vit-b32-xenova-q8",
        title="CLIP ViT-B/32 (English)",
        license="MIT",
        files=(
            ModelFile(
                "text_model_quantized.onnx",
                f"{_X}/onnx/text_model_quantized.onnx",
                "73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a",
                64_504_507,
            ),
            ModelFile(
                "vision_model_quantized.onnx",
                f"{_X}/onnx/vision_model_quantized.onnx",
                "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299",
                89_117_001,
            ),
            ModelFile(
                "tokenizer.json",
                f"{_X}/tokenizer.json",
                "f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd",
                2_224_119,
            ),
        ),
        dim=512,
        size=224,
        mean=(0.48145466, 0.4578275, 0.40821073),
        std=(0.26862954, 0.26130258, 0.27577711),
        crop=True,
        text_len=77,
        pad_to_len=False,
        vision_file="vision_model_quantized.onnx",
        text_file="text_model_quantized.onnx",
    ),
}


def _siglip2(key, repo_id, model_id, title, vision, text, dim, size) -> ModelSpec:
    base = f"https://huggingface.co/onnx-community/{repo_id}/resolve/main"
    tokenizer = MODELS["siglip2"].files[2]  # identical Gemma tokenizer across SigLIP 2 sizes
    return ModelSpec(
        key=key,
        id=model_id,
        title=title,
        license="Apache-2.0",
        files=(
            ModelFile(
                "vision_model_quantized.onnx", f"{base}/onnx/vision_model_quantized.onnx", *vision
            ),
            ModelFile("text_model_quantized.onnx", f"{base}/onnx/text_model_quantized.onnx", *text),
            ModelFile("tokenizer.json", f"{base}/tokenizer.json", tokenizer.sha256, tokenizer.size),
        ),
        dim=dim,
        size=size,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        crop=False,
        text_len=64,
        pad_to_len=True,
        vision_file="vision_model_quantized.onnx",
        text_file="text_model_quantized.onnx",
    )


MODELS["siglip2-large"] = _siglip2(
    "siglip2-large",
    "siglip2-large-patch16-256-ONNX",
    "siglip2-l16-256-q8",
    "SigLIP 2 large/16 (multilingual, larger and slower; not yet benchmarked here)",
    ("eac0705a7810a6518359899788c54e5be911be5b06591b47c1a9bfff9996c932", 319_618_816),
    ("e87f841fd9ceca9532f759e976d417374cd20dbe0290eb80203bdd3e001e0ac9", 568_343_664),
    1024,
    256,
)
MODELS["siglip2-so400m"] = _siglip2(
    "siglip2-so400m",
    "siglip2-so400m-patch16-256-ONNX",
    "siglip2-so400m-p16-256-q8",
    "SigLIP 2 so400m/16 (multilingual, largest and slowest; not yet benchmarked here)",
    ("af7e7692555e9e34d47bf637fc3628cd41c0652ecccd35aee74b1e2c1537a212", 432_227_061),
    ("189f41c153c7a914b67ee3f8aff2b90d6deacf280a504284b4004257cebf9066", 711_126_655),
    1152,
    256,
)
DEFAULT_MODEL = "siglip2"
# New libraries also store CLIP vectors and blend 50:50: better English results for
# about 25% more indexing time (see README, Performance).
DEFAULT_COMPANION = "clip"


def spec_for(key_or_id: str) -> ModelSpec:
    for spec in MODELS.values():
        if key_or_id in (spec.key, spec.id):
            return spec
    raise SystemExit(f"Unknown model {key_or_id!r}. Choose from: {', '.join(MODELS)}")


class Encoder(Protocol):
    """Anything that maps images and text into the same unit-length vector space."""

    id: str
    dim: int

    def prepare(self, image: Image.Image) -> np.ndarray:
        """Resize a preview image to this model's uint8 (H, W, 3) input."""
        ...

    def encode_images(self, pixels: np.ndarray) -> np.ndarray:
        """pixels: uint8 array (N, H, W, 3) from prepare(). Returns (N, dim) float32."""
        ...

    def encode_text(self, text: str) -> np.ndarray:
        """Returns a (dim,) float32 unit vector."""
        ...


def unit(x: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return (x / np.maximum(norm, 1e-8)).astype(np.float32)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(spec: ModelFile, dest: Path, quiet: bool) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{spec.name}.")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(spec.url, timeout=60) as resp:
            done = 0
            while chunk := resp.read(1 << 20):
                out.write(chunk)
                done += len(chunk)
                if not quiet:
                    pct = min(100, done * 100 // max(spec.size, 1))
                    print(f"\r  {spec.name}: {pct:3d}%", end="", file=sys.stderr, flush=True)
        if not quiet:
            print(file=sys.stderr)
        if _sha256(tmp) != spec.sha256:
            raise RuntimeError(f"Checksum mismatch for {spec.name}. Please try again.")
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


def model_dir(spec: ModelSpec) -> Path:
    return model_cache() / spec.id


def ensure_model(spec: ModelSpec, quiet: bool = False) -> Path:
    """Make sure the model files exist locally and are intact. Returns their folder."""
    root = model_dir(spec)
    missing = [f for f in spec.files if not (root / f.name).is_file()]
    if missing and not quiet:
        total = sum(f.size for f in missing) / 1e6
        print(f"Downloading {spec.title} once ({total:.0f} MB)...", file=sys.stderr)
    for f in missing:
        _download(f, root / f.name, quiet)
    return root


def install_from(spec: ModelSpec, folder: Path) -> Path:
    """Copy already-downloaded model files into the cache, verifying every checksum."""
    root = model_dir(spec)
    root.mkdir(parents=True, exist_ok=True)
    for f in spec.files:
        src = folder / f.name
        if not src.is_file():
            raise FileNotFoundError(src)
        if _sha256(src) != f.sha256:
            raise RuntimeError(f"{src} does not match the expected model file")
        if src.resolve() != (root / f.name).resolve():
            shutil.copyfile(src, root / f.name)
    return root


class OnnxEncoder:
    def __init__(self, spec: ModelSpec, root: Path | None = None, threads: int | None = None):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.spec = spec
        self.id = spec.id
        self.dim = spec.dim
        root = root or ensure_model(spec)
        with contextlib.suppress(AttributeError):
            ort.disable_telemetry_events()
        cpu = os.cpu_count() or 4

        def session(name: str, n: int):
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = n
            opts.log_severity_level = 3
            return ort.InferenceSession(
                str(root / name), sess_options=opts, providers=["CPUExecutionProvider"]
            )

        self._vision = session(spec.vision_file, threads or min(8, cpu))
        self._text = session(spec.text_file, 2)
        self._vision_in = self._vision.get_inputs()[0].name
        self._text_in = {i.name for i in self._text.get_inputs()}
        self._vision_out = _pooled_output(self._vision)
        self._text_out = _pooled_output(self._text)
        tok = Tokenizer.from_file(str(root / "tokenizer.json"))
        tok.enable_truncation(max_length=spec.text_len)
        if spec.pad_to_len:
            pad_id = tok.token_to_id("<pad>")
            tok.enable_padding(length=spec.text_len, pad_id=pad_id or 0, pad_token="<pad>")
        else:
            tok.no_padding()
        self._tok = tok
        self._mean = np.array(spec.mean, dtype=np.float32)
        self._std = np.array(spec.std, dtype=np.float32)
        self._lock = threading.Lock()
        self._cache: dict[str, np.ndarray] = {}

    @property
    def input_shape(self) -> tuple[int, bool]:
        """(edge, center_crop): lets worker processes prepare pixels without the model."""
        return self.spec.size, self.spec.crop

    def prepare(self, image: Image.Image) -> np.ndarray:
        from yaad.media import prepare_pixels

        return prepare_pixels(image, self.spec.size, self.spec.crop)

    def encode_images(self, pixels: np.ndarray) -> np.ndarray:
        x = pixels.astype(np.float32) / 255.0
        x = (x - self._mean) / self._std
        x = np.ascontiguousarray(x.transpose(0, 3, 1, 2))
        out = self._vision.run([self._vision_out], {self._vision_in: x})[0]
        return unit(out)

    def encode_text(self, text: str) -> np.ndarray:
        key = text.strip().lower()
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        enc = self._tok.encode(key)
        feeds = {"input_ids": np.array([enc.ids], dtype=np.int64)}
        if "attention_mask" in self._text_in:
            feeds["attention_mask"] = np.array([enc.attention_mask], dtype=np.int64)
        with self._lock:
            out = self._text.run([self._text_out], feeds)[0]
        vec = unit(out)[0]
        if len(self._cache) < 4096:
            self._cache[key] = vec
        return vec


def _pooled_output(session) -> str:
    names = [o.name for o in session.get_outputs()]
    for preferred in ("text_embeds", "image_embeds", "pooler_output"):
        if preferred in names:
            return preferred
    return names[0]


_encoders: dict[str, OnnxEncoder] = {}
_encoders_lock = threading.Lock()


def get_encoder(key_or_id: str = DEFAULT_MODEL) -> OnnxEncoder:
    spec = spec_for(key_or_id)
    with _encoders_lock:
        if spec.id not in _encoders:
            _encoders[spec.id] = OnnxEncoder(spec)
        return _encoders[spec.id]


def default_encoder() -> OnnxEncoder:
    return get_encoder(DEFAULT_MODEL)
