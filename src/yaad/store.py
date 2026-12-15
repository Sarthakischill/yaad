"""The library: a single SQLite file holding metadata, vectors and extracted text."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterable
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);

-- One row per distinct piece of content (identical copies share a row).
CREATE TABLE IF NOT EXISTS media (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    taken TEXT,
    lat REAL,
    lon REAL,
    width INTEGER,
    height INTEGER,
    duration REAL,
    camera TEXT,
    indexed_at TEXT DEFAULT (datetime('now'))
);

-- Every path where that content was found. Used to skip unchanged files on re-index.
CREATE TABLE IF NOT EXISTS files (
    path TEXT PRIMARY KEY,
    media_id TEXT NOT NULL REFERENCES media(id) ON DELETE CASCADE,
    size INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    source TEXT  -- optional label for where it came from, e.g. a friend's name
);
CREATE INDEX IF NOT EXISTS files_media ON files(media_id);

-- One embedding per searchable frame (photos have one, videos have several).
CREATE TABLE IF NOT EXISTS frames (
    media_id TEXT NOT NULL REFERENCES media(id) ON DELETE CASCADE,
    pos INTEGER NOT NULL,
    t REAL NOT NULL,
    vec BLOB NOT NULL,
    PRIMARY KEY (media_id, pos)
);

-- Text found in the media: "ocr" per frame, "speech" segments with times.
CREATE TABLE IF NOT EXISTS texts (
    media_id TEXT NOT NULL REFERENCES media(id) ON DELETE CASCADE,
    source TEXT NOT NULL,
    pos INTEGER NOT NULL,
    t0 REAL,
    t1 REAL,
    body TEXT NOT NULL,
    PRIMARY KEY (media_id, source, pos)
);

-- Which enrichment passes have already looked at an item (so empty results are not redone).
CREATE TABLE IF NOT EXISTS passes (
    media_id TEXT NOT NULL REFERENCES media(id) ON DELETE CASCADE,
    pass TEXT NOT NULL,
    PRIMARY KEY (media_id, pass)
);

-- Automatic categories.
CREATE TABLE IF NOT EXISTS tags (
    media_id TEXT NOT NULL REFERENCES media(id) ON DELETE CASCADE,
    label TEXT NOT NULL,
    score REAL NOT NULL,
    PRIMARY KEY (media_id, label)
);
CREATE INDEX IF NOT EXISTS tags_label ON tags(label);

-- Vectors from companion models, aligned with frames (e.g. CLIP next to SigLIP 2).
CREATE TABLE IF NOT EXISTS extra_vectors (
    model TEXT NOT NULL,
    media_id TEXT NOT NULL REFERENCES media(id) ON DELETE CASCADE,
    pos INTEGER NOT NULL,
    vec BLOB NOT NULL,
    PRIMARY KEY (model, media_id, pos)
);

CREATE TABLE IF NOT EXISTS errors (
    path TEXT PRIMARY KEY,
    reason TEXT,
    at TEXT DEFAULT (datetime('now'))
);
"""

PAGE_SIZE = 16384  # for new libraries; existing ones keep theirs

MEDIA_COLUMNS = ("taken", "lat", "lon", "width", "height", "duration", "camera")


class Library:
    def __init__(self, path: Path, readonly: bool = False):
        self.path = Path(path)
        if not readonly:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        is_new = not readonly and not self.path.exists()
        uri = self.path.resolve().as_uri() + ("?mode=ro" if readonly else "")
        self.db = sqlite3.connect(uri, uri=True, timeout=60, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        if not readonly:
            if is_new:
                # Larger pages store the ~2-3 KB vector rows with much less overhead
                # (about 30% smaller libraries). Only possible before the first table exists.
                self.db.execute(f"PRAGMA page_size={PAGE_SIZE}")
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA foreign_keys=ON")
            self.db.executescript(SCHEMA)

    # ------------------------------------------------------------ meta
    def get_meta(self, key: str) -> str | None:
        row = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (key, value))

    def check_model(self, model_id: str) -> None:
        current = self.get_meta("model")
        if current is None:
            self.set_meta("model", model_id)
        elif current != model_id:
            raise RuntimeError(
                f"This library was indexed with {current}, not {model_id}. "
                "Use a separate --db or re-index from scratch."
            )

    # ------------------------------------------------------------ files
    def known_file(self, path: str) -> sqlite3.Row | None:
        return self.db.execute(
            "SELECT media_id, size, mtime_ns FROM files WHERE path=?", (path,)
        ).fetchone()

    def has_media(self, media_id: str) -> bool:
        return self.db.execute("SELECT 1 FROM media WHERE id=?", (media_id,)).fetchone() is not None

    def link_file(
        self, path: str, media_id: str, size: int, mtime_ns: int, source: str | None = None
    ) -> None:
        with self.lock, self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO files VALUES (?, ?, ?, ?, ?)",
                (path, media_id, size, mtime_ns, source),
            )
            self.db.execute("DELETE FROM errors WHERE path=?", (path,))

    def add_media(
        self,
        media_id: str,
        kind: str,
        meta: dict,
        frames: list[tuple[int, float, np.ndarray]],
        path: str,
        size: int,
        mtime_ns: int,
        source: str | None = None,
    ) -> None:
        values = [meta.get(c) for c in MEDIA_COLUMNS]
        with self.lock, self.db:
            self.db.execute(
                f"INSERT OR REPLACE INTO media (id, kind, {', '.join(MEDIA_COLUMNS)}) "
                f"VALUES (?, ?, {', '.join('?' * len(MEDIA_COLUMNS))})",
                (media_id, kind, *values),
            )
            self.db.execute("DELETE FROM frames WHERE media_id=?", (media_id,))
            self.db.execute("DELETE FROM extra_vectors WHERE media_id=?", (media_id,))
            self.db.executemany(
                "INSERT INTO frames VALUES (?, ?, ?, ?)",
                [(media_id, pos, t, vec.astype(np.float32).tobytes()) for pos, t, vec in frames],
            )
            self.db.execute(
                "INSERT OR REPLACE INTO files VALUES (?, ?, ?, ?, ?)",
                (path, media_id, size, mtime_ns, source),
            )
            self.db.execute("DELETE FROM errors WHERE path=?", (path,))

    def record_error(self, path: str, reason: str) -> None:
        with self.lock, self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO errors (path, reason) VALUES (?, ?)", (path, reason[:300])
            )

    def prune(self, roots: Iterable[Path]) -> int:
        """Forget files under the given roots that no longer exist. Returns how many."""
        removed = 0
        prefixes = [str(Path(r).expanduser().resolve()) for r in roots]
        rows = self.db.execute("SELECT path FROM files").fetchall()
        with self.lock, self.db:
            for (path,) in rows:
                if any(path.startswith(p) for p in prefixes) and not Path(path).exists():
                    self.db.execute("DELETE FROM files WHERE path=?", (path,))
                    removed += 1
            self.db.execute("DELETE FROM media WHERE id NOT IN (SELECT media_id FROM files)")
        return removed

    # ------------------------------------------------------------ reads
    def vectors(self) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
        """All frame vectors: (media ids per row, positions, timestamps, matrix)."""
        rows = self.db.execute(
            "SELECT media_id, pos, t, vec FROM frames ORDER BY media_id, pos"
        ).fetchall()
        if not rows:
            return [], np.zeros(0, np.int32), np.zeros(0, np.float32), np.zeros((0, 0), np.float32)
        ids = [r[0] for r in rows]
        pos = np.array([r[1] for r in rows], dtype=np.int32)
        t = np.array([r[2] for r in rows], dtype=np.float32)
        mat = np.frombuffer(b"".join(r[3] for r in rows), dtype=np.float32).reshape(len(rows), -1)
        return ids, pos, t, mat

    # ------------------------------------------------------------ companion models
    def companions(self) -> list[dict]:
        """Companion models blended into search: [{model, weight, other_language_weight}]."""
        raw = self.get_meta("companions")
        return json.loads(raw) if raw else []

    def set_companion(
        self, model_id: str, weight: float, other_language_weight: float | None = None
    ) -> None:
        from yaad.reembed import check_weights

        check_weights(weight, other_language_weight)
        if model_id == self.get_meta("model"):
            raise ValueError("a library's main model can't also be its companion")
        entries = [c for c in self.companions() if c["model"] != model_id]
        entries.append(
            {"model": model_id, "weight": weight, "other_language_weight": other_language_weight}
        )
        self.set_meta("companions", json.dumps(entries))

    def add_extra_vectors(self, model_id: str, rows: list[tuple[str, int, np.ndarray]]) -> None:
        with self.lock, self.db:
            self.db.executemany(
                "INSERT OR REPLACE INTO extra_vectors VALUES (?, ?, ?, ?)",
                [(model_id, m, p, v.astype(np.float32).tobytes()) for m, p, v in rows],
            )

    def missing_extra(self, model_id: str) -> list[tuple[str, int]]:
        """Frames that don't have a vector from this companion model yet."""
        return self.db.execute(
            "SELECT f.media_id, f.pos FROM frames f LEFT JOIN extra_vectors e "
            "ON e.model=? AND e.media_id=f.media_id AND e.pos=f.pos "
            "WHERE e.media_id IS NULL ORDER BY f.media_id, f.pos",
            (model_id,),
        ).fetchall()

    def extra_matrix(self, model_id: str) -> tuple[list[str], np.ndarray, np.ndarray]:
        rows = self.db.execute(
            "SELECT media_id, pos, vec FROM extra_vectors WHERE model=? ORDER BY media_id, pos",
            (model_id,),
        ).fetchall()
        if not rows:
            return [], np.zeros(0, np.int32), np.zeros((0, 0), np.float32)
        mat = np.frombuffer(b"".join(r[2] for r in rows), dtype=np.float32).reshape(len(rows), -1)
        return [r[0] for r in rows], np.array([r[1] for r in rows], dtype=np.int32), mat

    def media(self, media_id: str) -> dict | None:
        row = self.db.execute("SELECT * FROM media WHERE id=?", (media_id,)).fetchone()
        if not row:
            return None
        item = dict(row)
        item["paths"] = [
            r[0] for r in self.db.execute("SELECT path FROM files WHERE media_id=?", (media_id,))
        ]
        item["sources"] = sorted(
            {
                r[0]
                for r in self.db.execute(
                    "SELECT source FROM files WHERE media_id=? AND source IS NOT NULL", (media_id,)
                )
            }
        )
        item["tags"] = [
            r[0]
            for r in self.db.execute(
                "SELECT label FROM tags WHERE media_id=? ORDER BY score DESC", (media_id,)
            )
        ]
        return item

    def texts(self, source: str | None = None) -> list[sqlite3.Row]:
        if source:
            return self.db.execute(
                "SELECT media_id, source, pos, t0, t1, body FROM texts WHERE source=?", (source,)
            ).fetchall()
        return self.db.execute("SELECT media_id, source, pos, t0, t1, body FROM texts").fetchall()

    def set_texts(
        self,
        media_id: str,
        source: str,
        rows: list[tuple[int, float | None, float | None, str]],
        pass_name: str | None = None,
    ) -> None:
        with self.lock, self.db:
            self.db.execute("DELETE FROM texts WHERE media_id=? AND source=?", (media_id, source))
            self.db.executemany(
                "INSERT INTO texts VALUES (?, ?, ?, ?, ?, ?)",
                [(media_id, source, p, t0, t1, body) for p, t0, t1, body in rows if body.strip()],
            )
            for name in {source, pass_name or source}:
                self.db.execute("INSERT OR IGNORE INTO passes VALUES (?, ?)", (media_id, name))

    def pending_pass(self, name: str, kind: str | None = None) -> list[str]:
        query = "SELECT id FROM media WHERE id NOT IN (SELECT media_id FROM passes WHERE pass=?)"
        args: tuple = (name,)
        if kind:
            query += " AND kind=?"
            args += (kind,)
        return [r[0] for r in self.db.execute(query, args)]

    def set_tags(self, rows: list[tuple[str, str, float]]) -> None:
        with self.lock, self.db:
            self.db.execute("DELETE FROM tags")
            self.db.executemany("INSERT INTO tags VALUES (?, ?, ?)", rows)

    def tag_counts(self) -> list[tuple[str, int]]:
        return [
            (r[0], r[1])
            for r in self.db.execute(
                "SELECT label, COUNT(*) FROM tags GROUP BY label ORDER BY COUNT(*) DESC"
            )
        ]

    def source_counts(self) -> list[tuple[str, int]]:
        return [
            (r[0], r[1])
            for r in self.db.execute(
                "SELECT source, COUNT(DISTINCT media_id) FROM files WHERE source IS NOT NULL "
                "GROUP BY source ORDER BY COUNT(DISTINCT media_id) DESC"
            )
        ]

    def tagged(self, label: str) -> set[str]:
        return {r[0] for r in self.db.execute("SELECT media_id FROM tags WHERE label=?", (label,))}

    def first_path(self, media_id: str) -> str | None:
        for (path,) in self.db.execute("SELECT path FROM files WHERE media_id=?", (media_id,)):
            if Path(path).exists():
                return path
        return None

    def stats(self) -> dict:
        one = lambda q: self.db.execute(q).fetchone()[0]  # noqa: E731
        return {
            "photos": one("SELECT COUNT(*) FROM media WHERE kind='photo'"),
            "videos": one("SELECT COUNT(*) FROM media WHERE kind='video'"),
            "files": one("SELECT COUNT(*) FROM files"),
            "frames": one("SELECT COUNT(*) FROM frames"),
            "ocr": one("SELECT COUNT(DISTINCT media_id) FROM texts WHERE source='ocr'"),
            "speech": one("SELECT COUNT(DISTINCT media_id) FROM texts WHERE source='speech'"),
            "errors": one("SELECT COUNT(*) FROM errors"),
            "model": self.get_meta("model"),
        }


def dumps(value) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)
