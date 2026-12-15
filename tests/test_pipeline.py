from __future__ import annotations

import json
import shutil
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from conftest import make_photo

from yaad import media
from yaad.indexer import index
from yaad.search import Searcher
from yaad.server import make_handler
from yaad.store import Library
from yaad.tags import classify


def build(tmp_path: Path, roots, encoder, **kw) -> Library:
    lib = Library(tmp_path / "db" / "library.db")
    index(lib, roots, encoder, workers=2, progress=lambda _m: None, processes=False, **kw)
    return lib


def test_index_and_search_photos(tmp_path, library_dir, encoder):
    lib = build(tmp_path, [library_dir], encoder)
    stats = lib.stats()
    assert stats["photos"] == 3
    assert stats["videos"] == 1
    hits = Searcher(lib, encoder).search("something blue", kind="photo", limit=3)
    assert Path(hits[0].path).name == "blue_sea.jpg"


def test_video_hit_points_at_the_right_moment(tmp_path, library_dir, encoder):
    lib = build(tmp_path, [library_dir], encoder)
    searcher = Searcher(lib, encoder)
    blue = searcher.search("blue", kind="video", limit=1)[0]
    red = searcher.search("red", kind="video", limit=1)[0]
    assert blue.t >= 1.5  # the blue half starts at 2 s
    assert red.t < 2.0


def test_reindex_skips_unchanged_and_counts_copies_once(tmp_path, library_dir, encoder):
    lib = build(tmp_path, [library_dir], encoder)
    shutil.copy(library_dir / "trip" / "red_wall.jpg", library_dir / "copy_of_red.jpg")
    report = index(lib, [library_dir], encoder, progress=lambda _m: None, processes=False)
    assert report.indexed == 0
    assert report.unchanged == 4
    assert report.duplicates == 1
    assert lib.stats()["photos"] == 3
    assert lib.stats()["files"] == 5


def test_live_photo_motion_clip_is_skipped(tmp_path, encoder):
    from conftest import make_video

    root = tmp_path / "live"
    make_photo(root / "IMG_0001.JPG", "green")
    make_video(root / "IMG_0001.MOV", ["green"], seconds_each=1)
    found = [p.name for p in media.discover([root])]
    assert found == ["IMG_0001.JPG"]
    assert sorted(p.name for p in media.discover([root], live_clips=True)) == [
        "IMG_0001.JPG",
        "IMG_0001.MOV",
    ]


def test_sources_label_and_filter(tmp_path, encoder):
    mine, friend = tmp_path / "mine", tmp_path / "friend"
    make_photo(mine / "a.jpg", "red")
    make_photo(friend / "b.jpg", "red", size=(300, 300))
    lib = Library(tmp_path / "db" / "library.db")
    index(lib, [mine], encoder, source="Me", progress=lambda _m: None, processes=False)
    index(lib, [friend], encoder, source="Sam", progress=lambda _m: None, processes=False)
    hits = Searcher(lib, encoder).search("red", source="Sam")
    assert [Path(h.path).name for h in hits] == ["b.jpg"]
    assert hits[0].sources == ["Sam"]


def test_text_match_lifts_result(tmp_path, library_dir, encoder):
    lib = build(tmp_path, [library_dir], encoder)
    green = next(
        r[0] for r in lib.db.execute("SELECT media_id, path FROM files") if "green" in r[1]
    )
    lib.set_texts(green, "ocr", [(0, None, None, "PHO 24 noodle house")])
    hits = Searcher(lib, encoder).search("noodle house", kind="photo", limit=3)
    assert Path(hits[0].path).name == "green_park.jpg"
    assert "noodle" in hits[0].text


def test_prune_forgets_deleted_files(tmp_path, library_dir, encoder):
    lib = build(tmp_path, [library_dir], encoder)
    (library_dir / "trip" / "green_park.jpg").unlink()
    assert lib.prune([library_dir]) == 1
    assert lib.stats()["photos"] == 2


def test_model_mismatch_is_refused(tmp_path, library_dir, encoder):
    lib = build(tmp_path, [library_dir], encoder)
    try:
        lib.check_model("some-other-model")
    except RuntimeError as exc:
        assert "fake-rgb" in str(exc)
    else:
        raise AssertionError("expected a mismatch error")


def test_classify_is_a_distribution():
    import numpy as np

    vecs = np.eye(4, dtype=np.float32)[:2]
    probs = classify(vecs, np.eye(4, dtype=np.float32))
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert probs[0].argmax() == 0


def test_server_search_thumb_and_range(tmp_path, library_dir, encoder):
    lib = build(tmp_path, [library_dir], encoder)
    searcher = Searcher(lib, encoder)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(searcher))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        hits = json.load(urllib.request.urlopen(f"{base}/api/search?q=blue&limit=2"))
        assert hits
        thumb = urllib.request.urlopen(f"{base}/thumb/{hits[0]['id']}/{hits[0]['pos']}")
        assert thumb.headers["Content-Type"] == "image/jpeg"
        video = next(
            h for h in json.load(urllib.request.urlopen(f"{base}/api/search?q=blue&kind=video"))
        )
        req = urllib.request.Request(f"{base}/media/{video['id']}", headers={"Range": "bytes=0-99"})
        part = urllib.request.urlopen(req)
        assert part.status == 206
        assert len(part.read()) == 100
        page = urllib.request.urlopen(base + "/").read()
        assert b"yaad" in page
        try:
            urllib.request.urlopen(f"{base}/media/../../etc/passwd")
        except urllib.error.HTTPError as exc:
            assert exc.code == 404
    finally:
        httpd.shutdown()


def test_explicit_word_query_returns_only_exact_matches(tmp_path, library_dir, encoder):
    lib = build(tmp_path, [library_dir], encoder)
    green = next(
        r[0] for r in lib.db.execute("SELECT media_id, path FROM files") if "green" in r[1]
    )
    lib.set_texts(green, "ocr", [(0, None, None, "WELCOME TO HOI AN")])
    searcher = Searcher(lib, encoder)
    hits = searcher.search("a sign that says welcome to hoi an", limit=10)
    assert [h.match for h in hits] == ["ocr"]
    assert Path(hits[0].path).name == "green_park.jpg"
    # nothing transcribed says this: fall back to the visual ranking, marked as such
    fallback = searcher.search("when someone said red", limit=3)
    assert fallback and all(h.match == "visual" for h in fallback)


def test_moving_files_relinks_without_reindexing(tmp_path, library_dir, encoder):
    lib = build(tmp_path, [library_dir], encoder)
    moved = tmp_path / "Media"
    shutil.move(str(library_dir), str(moved))
    report = index(lib, [moved], encoder, progress=lambda _m: None, processes=False)
    assert report.indexed == 0 and report.duplicates == 4
    assert lib.prune([library_dir]) == 4
    assert lib.stats()["files"] == 4 and lib.stats()["photos"] == 3


def test_exclude_patterns(tmp_path):
    root = tmp_path / "lib"
    make_photo(root / "keep.jpg", "red")
    make_photo(root / "360" / "pano.jpg", "red")
    make_photo(root / "a" / "b.insp.jpg", "red")
    found = sorted(p.name for p in media.discover([root], exclude=["360", "*.insp.jpg"]))
    assert found == ["keep.jpg"]


def test_library_inside_the_photo_folder_still_indexes_photos(tmp_path, encoder):
    root = tmp_path / "trip"
    make_photo(root / "photos" / "a.jpg", "red")
    lib = Library(root / "library.db")
    index(lib, [root], encoder, progress=lambda _m: None, processes=False)
    assert lib.stats()["photos"] == 1  # the photo, but none of yaad's own previews
    index(lib, [root], encoder, progress=lambda _m: None, processes=False)
    assert lib.stats()["files"] == 1


def test_two_libraries_in_one_folder_never_index_each_others_previews(tmp_path, encoder):
    root = tmp_path / "shared"
    make_photo(root / "photos" / "a.jpg", "red")
    first = Library(root / "first.db")
    index(first, [root], encoder, progress=lambda _m: None, processes=False)
    second = Library(root / "second.db")
    index(second, [root], encoder, progress=lambda _m: None, processes=False)
    assert first.stats()["files"] == 1
    assert second.stats()["files"] == 1  # not first-thumbs/*.jpg
    # previews from older versions have no marker; the <name>-thumbs pattern still applies
    (root / "first-thumbs" / ".yaad-previews").unlink()
    third = Library(tmp_path / "elsewhere" / "third.db")
    index(third, [root], encoder, progress=lambda _m: None, processes=False)
    assert third.stats()["files"] == 1


def test_unrelated_db_next_to_a_media_folder_does_not_hide_it(tmp_path, encoder):
    import sqlite3

    root = tmp_path / "old-drive"
    make_photo(root / "photos-thumbs" / "real.jpg", "blue")  # a genuine media folder
    sqlite3.connect(root / "photos.db").execute("CREATE TABLE notes (x)").connection.close()
    lib = Library(tmp_path / "lib" / "library.db")
    index(lib, [root], encoder, progress=lambda _m: None, processes=False)
    assert lib.stats()["files"] == 1


def test_reembed_copies_library_onto_another_model(tmp_path, library_dir, encoder):
    from yaad.reembed import reembed

    class OtherEncoder(type(encoder)):
        id = "fake-rgb-v2"

    src = build(tmp_path, [library_dir], encoder)
    out = reembed(src, tmp_path / "db" / "other.db", OtherEncoder(), progress=lambda _m: None)
    copy = Library(tmp_path / "db" / "other.db")
    assert out == src.stats()["frames"]
    assert copy.get_meta("model") == "fake-rgb-v2"
    assert copy.stats()["photos"] == 3 and copy.stats()["files"] == 4
    hits = Searcher(copy, OtherEncoder()).search("blue", kind="photo", limit=1)
    assert Path(hits[0].path).name == "blue_sea.jpg"


def test_feedback_and_prompts_options_run(tmp_path, library_dir, encoder):
    lib = build(tmp_path, [library_dir], encoder)
    s = Searcher(lib, encoder)
    plain = s.search("blue", kind="photo", limit=3)
    tuned = s.search("blue", kind="photo", limit=3, prompts=("{}",), feedback=2)
    assert Path(plain[0].path).name == Path(tuned[0].path).name == "blue_sea.jpg"


def test_blending_a_reembedded_library(tmp_path, library_dir, encoder):
    from yaad.reembed import reembed

    lib = build(tmp_path, [library_dir], encoder)
    reembed(lib, tmp_path / "db" / "copy.db", encoder, progress=lambda _m: None)
    main = Searcher(lib, encoder)
    main.add_partner(Searcher(Library(tmp_path / "db" / "copy.db"), encoder), 0.25)
    hits = main.search("blue", kind="photo", limit=1)
    assert Path(hits[0].path).name == "blue_sea.jpg"


def test_hd_ocr_loads_originals_at_bounded_size(tmp_path):
    from yaad.enrich import HD_EDGE, _load_for_ocr

    big = make_photo(tmp_path / "big.jpg", "red", size=(4000, 3000))
    arr = _load_for_ocr(str(big), hd=True)
    assert max(arr.shape[:2]) == HD_EDGE and arr.shape[2] == 3
    assert _load_for_ocr("preview.jpg", hd=False) == "preview.jpg"


def test_blending_refuses_a_library_with_different_frames(tmp_path, library_dir, encoder):
    import pytest

    lib = build(tmp_path, [library_dir], encoder)
    other_dir = tmp_path / "other"
    make_photo(other_dir / "x.jpg", "green")
    other = Library(tmp_path / "db2" / "other.db")
    index(other, [other_dir], encoder, progress=lambda _m: None, processes=False)
    with pytest.raises(ValueError):
        Searcher(lib, encoder).add_partner(Searcher(other, encoder), 0.25)


def test_frame_blend_keeps_video_on_its_matching_frame(tmp_path, library_dir, encoder):
    from yaad.reembed import reembed

    lib = build(tmp_path, [library_dir], encoder)
    reembed(lib, tmp_path / "db" / "copy.db", encoder, progress=lambda _m: None)
    copy = Searcher(Library(tmp_path / "db" / "copy.db"), encoder)
    for mode in ("frame", "item"):
        main = Searcher(lib, encoder)
        main.add_partner(copy, 0.25, mode=mode)
        blue = main.search("blue", kind="video", limit=1)[0]
        assert blue.t >= 1.5  # the blue half of the clip, from both models


def test_language_aware_blend_uses_primary_only_for_non_english(tmp_path, library_dir, encoder):
    from yaad.reembed import reembed
    from yaad.search import looks_english

    assert looks_english("street food at night")
    assert not looks_english("bãi biển") and not looks_english("झरना")
    assert looks_english("when someone said “let’s go” — ok")
    lib = build(tmp_path, [library_dir], encoder)
    reembed(lib, tmp_path / "db" / "copy.db", encoder, progress=lambda _m: None)
    main = Searcher(lib, encoder)
    main.add_partner(
        Searcher(Library(tmp_path / "db" / "copy.db"), encoder), 0.75, other_language_weight=0
    )
    assert main.search("blue é", kind="photo", limit=1)[0].path.endswith("blue_sea.jpg")
    assert main.search("blue", kind="photo", limit=1)[0].path.endswith("blue_sea.jpg")


class _Other:
    """A second fake model with a different id, standing in for CLIP next to SigLIP."""

    def __init__(self, base):
        self._base = base
        self.id = "fake-rgb-companion"
        self.dim = base.dim
        self.input_shape = base.input_shape

    def prepare(self, image):
        return self._base.prepare(image)

    def encode_images(self, pixels):
        return self._base.encode_images(pixels)

    def encode_text(self, text):
        return self._base.encode_text(text)


def test_companion_model_in_one_library(tmp_path, library_dir, encoder):
    from yaad.reembed import add_model

    other = _Other(encoder)
    lib = build(tmp_path, [library_dir], encoder)
    assert add_model(lib, other, 0.5) == lib.stats()["frames"]
    assert add_model(lib, other, 0.5) == 0  # nothing left to do
    s = Searcher(lib, encoder, companion_encoders={other.id: other})
    assert len(s.builtin) == 1
    blue = s.search("blue", kind="video", limit=1)[0]
    assert blue.t >= 1.5


def test_indexing_with_a_companion_stores_aligned_vectors(tmp_path, library_dir, encoder):
    other = _Other(encoder)
    lib = Library(tmp_path / "db" / "library.db")
    lib.set_companion(other.id, 0.5)
    index(
        lib, [library_dir], encoder, companions=[other], progress=lambda _m: None, processes=False
    )
    assert lib.missing_extra(other.id) == []
    s = Searcher(lib, encoder, companion_encoders={other.id: other})
    assert len(s.builtin) == 1
    # an incomplete companion is skipped rather than blended wrongly
    lib.db.execute(
        "DELETE FROM extra_vectors WHERE rowid IN (SELECT rowid FROM extra_vectors LIMIT 1)"
    )
    lib.db.commit()
    assert Searcher(lib, encoder, companion_encoders={other.id: other}).builtin == []


def test_new_libraries_use_16k_pages_and_old_ones_keep_theirs(tmp_path):
    import sqlite3

    lib = Library(tmp_path / "new.db")
    assert lib.db.execute("PRAGMA page_size").fetchone()[0] == 16384
    old = tmp_path / "old.db"
    con = sqlite3.connect(old)
    con.execute("PRAGMA page_size=4096")
    con.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
    con.close()
    assert Library(old).db.execute("PRAGMA page_size").fetchone()[0] == 4096
