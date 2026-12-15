"""Searching: rank every frame against a query, then return the best frame per item.

Scores combine visual similarity (CLIP) with matches in text found inside the media
(OCR of signs and menus, speech in videos) when those passes have been run.
"""

from __future__ import annotations

import re
import sys
import threading
import unicodedata
from dataclasses import asdict, dataclass, field

import numpy as np

from yaad.model import Encoder, unit
from yaad.store import Library

PROMPTS = ("{}", "a photo of {}")
# Scores are put on a common scale before combining: visual similarity becomes a z-score
# across the library, so these weights mean the same thing for every model.
TEXT_WEIGHT = 2.5  # bonus for a full word match in OCR or speech text, in z units
FRAME_PENALTY = 0.15  # times log(frame count): long videos get many chances to match
_SUBJECT = r"(?:someone|somebody|anyone|a guy|a girl|a man|a woman|we|they|i|he|she|you)"
_SAID = (
    r"(?:said|saying|says|say|shouted|shouting|yelled|yelling|screamed|screaming|"
    r"sang|singing|whispered|asked|talking about|talked about|mentioned|mentions)"
)
_THING = (
    r"(?:sign|signboard|board|menu|poster|billboard|banner|label|ticket|receipt|"
    r"note|t-shirt|shirt|wall|screen|page|text)"
)
_READS = (
    r"(?:that (?:says|said|reads|read)|saying|reading|which says|with the (?:word|words|text)|"
    r"with (?:the )?words|written)"
)
# (source, pattern): the captured group is the exact text to look for.
_PATTERNS = (
    (
        "speech",
        rf"(?:(?:the )?(?:video|clip) (?:of |where |when )?|when |where )?"
        rf"(?:{_SUBJECT} )?{_SAID} (?:that )?(.+)",
    ),
    ("ocr", rf"(?:(?:a|the|that) )?{_THING} {_READS} (.+)"),
    ("ocr", r"(?:text|words?) (?:that says|saying|reading) (.+)"),
)
_QUOTED = re.compile(r"[\"“”«](.+?)[\"“”»]")


def norm(text: str) -> str:
    """Case-fold, unify apostrophes and keep letters, digits and combining marks.

    Combining marks matter for Indic scripts (and Vietnamese tones), so this does not
    strip accents; it only makes the same text compare equal however it was typed.
    """
    text = unicodedata.normalize("NFKC", text).casefold()
    text = text.replace("’", "'").replace("‘", "'")
    out, word = [], []
    for ch in text:
        if unicodedata.category(ch)[0] in "LMN" or (ch == "'" and word):
            word.append(ch)
        elif word:
            out.append("".join(word).strip("'"))
            word = []
    if word:
        out.append("".join(word).strip("'"))
    return " ".join(w for w in out if w)


def parse(query: str) -> tuple[str | None, str] | None:
    """Spot queries that ask for exact words: what someone said, or text on a sign.

    Returns (source, phrase) where source is "speech", "ocr" or None (either), or None
    when the query is an ordinary description.
    """
    q = " ".join(query.casefold().split())
    quoted = _QUOTED.search(query)
    for source, pattern in _PATTERNS:
        m = re.fullmatch(pattern, q)
        if m:
            phrase = norm(quoted[1]) if quoted else norm(m[1])
            if phrase:
                return source, phrase
    if quoted and norm(quoted[1]):
        return None, norm(quoted[1])
    return None


def looks_english(text: str) -> bool:
    """True unless the query has a non-ASCII letter or accent mark.

    Curly quotes, dashes and emoji don't count. A cheap proxy for "English": it treats
    accent-free Vietnamese ("bai bien") as English.
    """
    return not any(ord(ch) > 127 and unicodedata.category(ch)[0] in "LM" for ch in text)


def _contains(body_norm: str, phrase: str) -> bool:
    return f" {phrase} " in f" {body_norm} "


@dataclass
class Hit:
    id: str
    kind: str
    score: float
    pos: int  # best matching frame
    t: float  # its timestamp in seconds (videos)
    path: str | None
    taken: str | None = None
    lat: float | None = None
    lon: float | None = None
    duration: float | None = None
    tags: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    text: str | None = None  # the OCR/speech snippet that matched, if any
    match: str = "visual"  # "speech" or "ocr" when the words were found, else "visual"

    def to_dict(self) -> dict:
        return asdict(self)


class Searcher:
    """Holds the library's vectors in memory. Cheap to query, reload after indexing."""

    def __init__(
        self,
        library: Library,
        encoder: Encoder,
        companion_encoders: dict[str, Encoder] | None = None,
    ):
        self.library = library
        self.encoder = encoder
        self.companion_encoders = companion_encoders or {}
        self._lock = threading.Lock()
        self.partners: list[tuple[Searcher, float, str, float | None]] = []
        self.reload()

    def reload(self) -> None:
        ids, pos, t, mat = self.library.vectors()
        kinds = {
            r[0]: r[1] for r in self.library.db.execute("SELECT id, kind FROM media").fetchall()
        }
        with self._lock:
            self.ids = np.array(ids, dtype=object)
            self.pos, self.t, self.mat = pos, t, mat
            self.kinds = kinds
            counts: dict[str, int] = {}
            for media_id in ids:
                counts[media_id] = counts.get(media_id, 0) + 1
            self.frame_counts = counts
            self.frame_times: dict[str, list[tuple[int, float]]] = {}
            for media_id, p, tt in zip(ids, pos.tolist(), t.tolist(), strict=True):
                self.frame_times.setdefault(media_id, []).append((p, tt))
            # media id -> [(source, pos, t0, body, normalized body)]
            self.builtin = self._load_companions()
            self.texts: dict[str, list[tuple[str, int, float | None, str, str]]] = {}
            for row in self.library.texts():
                self.texts.setdefault(row["media_id"], []).append(
                    (row["source"], row["pos"], row["t0"], row["body"], norm(row["body"]))
                )

    def _load_companions(self) -> list[tuple[Searcher, float, str, float | None]]:
        """Companion models stored in the library (see `yaad add-model`), ready to blend."""
        out = []
        for entry in self.library.companions():
            ids, pos, mat = self.library.extra_matrix(entry["model"])
            if (
                len(ids) != len(self.ids)
                or list(ids) != list(self.ids)
                or not np.array_equal(pos, self.pos)
            ):
                print(
                    f"Note: {entry['model']} vectors are incomplete; run "
                    f"`yaad add-model {entry['model']}` to finish them. Not blending it for now.",
                    file=sys.stderr,
                )
                continue
            encoder = self.companion_encoders.get(entry["model"])
            if encoder is None:
                from yaad.model import get_encoder

                encoder = get_encoder(entry["model"])
            twin = Searcher.__new__(Searcher)
            twin.library, twin.encoder, twin.companion_encoders = self.library, encoder, {}
            twin.ids, twin.pos, twin.t, twin.mat = self.ids, self.pos, self.t, mat
            twin.frame_counts, twin.partners, twin.builtin = self.frame_counts, [], []
            twin._lock = threading.Lock()
            out.append((twin, float(entry["weight"]), "frame", entry.get("other_language_weight")))
        return out

    def __len__(self) -> int:
        return len(self.kinds)

    def query_vector(
        self, query: str, prompts: tuple[str, ...] | None = None, expand: float = 0.0
    ) -> np.ndarray:
        """Embedding of the query over the prompt templates.

        With expand > 0, everyday variants of known concepts (see concepts.py) are averaged
        in with that total weight, e.g. 0.5 gives the variants as much say as the query.
        """
        templates = prompts or PROMPTS
        base = unit(
            np.stack([self.encoder.encode_text(p.format(query)) for p in templates]).mean(0)
        )
        if expand <= 0:
            return base
        from yaad.concepts import expand as variants

        alts = variants(query)
        if not alts:
            return base
        alt = unit(
            np.stack([self.encoder.encode_text(p.format(a)) for a in alts for p in templates]).mean(
                0
            )
        )
        return unit((1 - expand) * base + expand * alt)

    def _feedback(self, vec: np.ndarray, scores: np.ndarray, k: int, weight: float) -> np.ndarray:
        """Pseudo-relevance feedback: nudge the query toward its own top-k distinct items."""
        top, seen = [], set()
        for row in np.argsort(-scores):
            media_id = self.ids[row]
            if media_id in seen:
                continue
            seen.add(media_id)
            top.append(row)
            if len(top) >= k:
                break
        centroid = unit(self.mat[top].mean(axis=0))
        return unit(vec + weight * centroid)

    def similar_vector(self, media_id: str) -> np.ndarray:
        rows = self.ids == media_id
        if not rows.any():
            raise KeyError(media_id)
        return unit(self.mat[rows].mean(axis=0))

    def _frame_z(self, query, like, prompts, feedback, feedback_weight, expand=0.0) -> np.ndarray:
        """Similarity of every frame to the query, as z-scores across the library."""
        vec = self.similar_vector(like) if like else self.query_vector(query, prompts, expand)
        scores = self.mat @ vec
        if feedback and not like:
            vec = self._feedback(vec, scores, feedback, feedback_weight)
            scores = self.mat @ vec
        return (scores - scores.mean()) / (float(scores.std()) or 1.0)

    def _items(self, z: np.ndarray) -> tuple[dict[str, float], dict[str, int]]:
        """Best frame per item, and its score minus the frame-count penalty."""
        best: dict[str, int] = {}
        for row in np.argsort(-z):
            media_id = self.ids[row]
            if media_id not in best:
                best[media_id] = row
        visual = {
            m: float(z[r]) - FRAME_PENALTY * float(np.log(self.frame_counts.get(m, 1)))
            for m, r in best.items()
        }
        return visual, best

    def add_partner(
        self,
        other: Searcher,
        weight: float,
        mode: str = "frame",
        other_language_weight: float | None = None,
    ) -> None:
        """Blend in another library made from the same frames with a different model.

        The libraries must hold exactly the same frames (e.g. one made with `yaad reembed`);
        anything else is refused. In "frame" mode, each frame's z-score is blended first and
        the best blended frame is picked per item, so a video opens on the frame that matched.
        "item" mode blends each library's per-item best score instead (the earlier method).

        `other_language_weight` applies instead of `weight` when the query isn't plain
        English (see looks_english); 0 means use this library alone for those queries.
        That suits pairing a multilingual model with an English-only one such as CLIP.
        """
        if not 0 < weight < 1:
            raise ValueError("weight must be between 0 and 1")
        if other_language_weight is not None and not 0 <= other_language_weight < 1:
            raise ValueError("other_language_weight must be in [0, 1)")
        if mode not in ("frame", "item"):
            raise ValueError("mode must be 'frame' or 'item'")
        same = (
            len(self.ids) == len(other.ids)
            and bool(np.all(self.ids == other.ids))
            and bool(np.array_equal(self.pos, other.pos))
            and bool(np.allclose(self.t, other.t))
        )
        if not same:
            raise ValueError(
                "the other library doesn't hold the same frames; build it with `yaad reembed`"
            )
        self.partners.append((other, weight, mode, other_language_weight))

    def search(
        self,
        query: str | None = None,
        *,
        like: str | None = None,
        kind: str | None = None,
        tag: str | None = None,
        source: str | None = None,
        after: str | None = None,
        before: str | None = None,
        limit: int = 40,
        min_score: float = -1e9,
        prompts: tuple[str, ...] | None = None,
        feedback: int = 0,
        feedback_weight: float = 0.5,
        expand: float = 0.0,
    ) -> list[Hit]:
        """Rank the library for a text query (or `like`, an item id).

        `prompts` overrides the query templates, `feedback` > 0 turns on pseudo-relevance
        feedback over that many top items. Both are experimental and off by default.
        """
        if not query and not like:
            raise ValueError("give a text query or an item to find similar ones")
        with self._lock:
            if not len(self.mat):
                return []
            args = (query, like, prompts, feedback, feedback_weight, expand)
            z = self._frame_z(*args)
            item_partners = []
            english = looks_english(query or "")
            for partner, weight, mode, other_language_weight in [*self.builtin, *self.partners]:
                if not english and other_language_weight is not None and not like:
                    weight = other_language_weight
                if weight == 0:
                    continue
                if mode == "frame":
                    z = (1 - weight) * z + weight * partner._frame_z(*args)
                else:
                    item_partners.append((partner, weight))
            visual, best = self._items(z)
            for partner, weight in item_partners:
                other, _ = partner._items(partner._frame_z(*args))
                visual = {m: (1 - weight) * v + weight * other[m] for m, v in visual.items()}
            # media id -> (exact?, pos, t, snippet, source)
            matches: dict[str, tuple[bool, int, float, str, str]] = {}
            if query:
                wanted = parse(query)
                if wanted:
                    matches = self._exact(wanted[1], wanted[0], exact=True)
                else:
                    phrase = norm(query)
                    if len(phrase) >= 4:
                        matches = self._exact(phrase, None, exact=False)

        allowed = self._filter(kind, tag, source, after, before)
        ranked: list[tuple[int, float, str]] = []
        for media_id, score in visual.items():
            if allowed is not None and media_id not in allowed:
                continue
            if like and media_id == like:
                continue
            match = matches.get(media_id)
            if match and match[0]:
                ranked.append((1, score, media_id))  # exact text hits always come first
            else:
                ranked.append((0, score + (TEXT_WEIGHT if match else 0.0), media_id))
        ranked.sort(reverse=True)
        if ranked and ranked[0][0] == 1:
            # The query asked for exact words and they were found: return only those.
            # Padding with visual guesses would bury them. If nothing matched, the
            # visual ranking below is still the best answer we have.
            ranked = [r for r in ranked if r[0] == 1]

        hits = []
        for exact, total, media_id in ranked[:limit]:
            if total < min_score and not exact:
                break
            row = best[media_id]
            item = self.library.media(media_id) or {}
            pos, t, text, how = int(self.pos[row]), float(self.t[row]), None, "visual"
            if media_id in matches:
                # the frame showing the text, or the moment it was said
                _, pos, t, text, how = matches[media_id]
            hits.append(
                Hit(
                    id=media_id,
                    kind=self.kinds.get(media_id, "photo"),
                    score=round(total, 4),
                    pos=pos,
                    t=round(t, 2),
                    path=self.library.first_path(media_id),
                    taken=item.get("taken"),
                    lat=item.get("lat"),
                    lon=item.get("lon"),
                    duration=item.get("duration"),
                    tags=item.get("tags", []),
                    sources=item.get("sources", []),
                    text=text,
                    match=how,
                )
            )
        return hits

    def _exact(
        self, phrase: str, source: str | None, exact: bool
    ) -> dict[str, tuple[bool, int, float, str, str]]:
        """Items whose OCR or speech text contains the whole phrase, word for word."""
        out: dict[str, tuple[bool, int, float, str, str]] = {}
        for media_id, entries in self.texts.items():
            hit = None
            for src, pos, t0, body, body_norm in entries:
                if source and src != source:
                    continue
                if not _contains(body_norm, phrase):
                    continue
                if src == "speech":
                    when = float(t0 or 0.0)
                    frame = self._nearest_frame(media_id, when)
                else:
                    frame = pos
                    when = dict(self.frame_times.get(media_id, [])).get(pos, 0.0)
                if hit is None or when < hit[2]:
                    hit = (exact, frame, when, body[:200], src)
            if hit:
                out[media_id] = hit
        return out

    def _nearest_frame(self, media_id: str, when: float) -> int:
        frames = self.frame_times.get(media_id) or [(0, 0.0)]
        return min(frames, key=lambda f: abs(f[1] - when))[0]

    def _filter(self, kind, tag, source, after, before) -> set[str] | None:
        clauses, args = [], []
        if kind:
            clauses.append("kind = ?")
            args.append(kind)
        if after:
            clauses.append("taken >= ?")
            args.append(after)
        if before:
            clauses.append("taken < ?")
            args.append(before)
        if tag:
            clauses.append("id IN (SELECT media_id FROM tags WHERE label = ?)")
            args.append(tag)
        if source:
            clauses.append("id IN (SELECT media_id FROM files WHERE source = ?)")
            args.append(source)
        if not clauses:
            return None
        sql = "SELECT id FROM media WHERE " + " AND ".join(clauses)
        return {r[0] for r in self.library.db.execute(sql, args)}
