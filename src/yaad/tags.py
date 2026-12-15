"""Automatic categories, assigned by comparing every frame with short label descriptions.

This is zero-shot classification: no training, the same model that powers search decides
which of these labels fit. Edit LABELS to suit your library and run `yaad tag` again.
"""

from __future__ import annotations

import numpy as np

from yaad.model import Encoder, unit
from yaad.store import Library

# label -> descriptions. Several phrasings per label make the decision steadier.
LABELS: dict[str, tuple[str, ...]] = {
    "beach": ("a beach with sand and sea", "people at the beach"),
    "sea & boats": ("a boat on the water", "a view of the sea from a boat"),
    "mountains": ("mountains and valleys", "a mountain landscape"),
    "waterfall": ("a waterfall",),
    "lake & river": ("a river or lake", "a riverside"),
    "forest & nature": ("a forest with trees", "green nature and plants"),
    "sunset & sunrise": ("a sunset sky", "a sunrise over the horizon"),
    "night": ("a city street at night", "night lights"),
    "city & streets": ("a busy city street", "buildings in a city"),
    "traffic & scooters": ("scooters and motorbikes on the road", "busy traffic"),
    "market": ("a street market with stalls", "a local market"),
    "temple & heritage": ("a temple", "an old historic monument"),
    "food": ("a plate of food", "a meal on a table"),
    "street food": ("street food being cooked", "a street food stall"),
    "drinks & cafe": ("coffee or drinks in a cafe", "a cafe interior"),
    "group photo": ("a group of friends posing together for a photo", "a group selfie"),
    "people": ("a person posing for a photo", "a portrait of a person", "a selfie"),
    "party & nightlife": ("a party with people dancing", "a bar at night"),
    "hotel & room": ("a hotel room", "a bedroom interior"),
    "pool": ("a swimming pool",),
    "airport & travel": ("an airport terminal", "inside an airplane"),
    "transport": ("a bus or train", "a car on a road trip"),
    "animals": ("an animal", "a pet"),
    "flowers": ("flowers",),
    "rain": ("a rainy day with wet streets",),
    "documents & screenshots": ("a screenshot of a phone", "a document or receipt", "a ticket"),
    "signs & text": ("a sign with text", "a menu board"),
    "art & museum": ("art in a museum", "a painting or sculpture"),
    "sports & adventure": ("people doing an adventure sport", "hiking on a trail"),
}

# Generic descriptions that absorb ordinary photos, so that a weak match to some real
# label isn't forced. They are never shown as categories.
DECOYS: dict[str, tuple[str, ...]] = {
    "_photo": ("a photo", "a picture"),
    "_people": ("a photo of people", "people standing"),
    "_scene": ("an everyday scene",),
}

MIN_PROB = 0.30  # keep any label at least this likely
MIN_TOP = 0.15  # always keep the best label if it reaches this
SHARPNESS = 3.0  # softmax sharpness, applied to library-normalized scores (model-independent)


def label_matrix(encoder: Encoder) -> tuple[list[str], np.ndarray]:
    labels = {**LABELS, **DECOYS}
    names = list(labels)
    vecs = np.stack(
        [unit(np.mean([encoder.encode_text(d) for d in labels[n]], axis=0)) for n in names]
    )
    return names, vecs


def classify(vectors: np.ndarray, label_vecs: np.ndarray, sharpness: float = SHARPNESS):
    """Softmax over labels for each row: (rows, labels) probabilities.

    Similarities are first standardized over the whole matrix, because models differ a lot
    in their raw score range (CLIP vs SigLIP).
    """
    sims = vectors @ label_vecs.T
    logits = (sims - sims.mean()) / (sims.std() or 1.0) * sharpness
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    return probs / probs.sum(axis=1, keepdims=True)


def tag_library(library: Library, encoder: Encoder) -> list[tuple[str, int]]:
    ids, _pos, _t, mat = library.vectors()
    if not len(ids):
        return []
    names, label_vecs = label_matrix(encoder)
    probs = classify(mat, label_vecs)
    per_item: dict[str, np.ndarray] = {}
    for row, media_id in enumerate(ids):
        cur = per_item.get(media_id)
        per_item[media_id] = probs[row] if cur is None else np.maximum(cur, probs[row])
    rows: list[tuple[str, str, float]] = []
    for media_id, p in per_item.items():
        real = [i for i in np.argsort(-p) if not names[i].startswith("_")]
        keep = [i for i in real if p[i] >= MIN_PROB]
        if not keep and p[real[0]] >= MIN_TOP:
            keep = [real[0]]
        rows.extend((media_id, names[i], round(float(p[i]), 4)) for i in keep[:3])
    library.set_tags(rows)
    return library.tag_counts()
