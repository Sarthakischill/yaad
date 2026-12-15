"""Drive the real command line end to end (with the small fake encoder instead of a model)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import FakeEncoder, make_photo, make_video

from yaad import cli, model


@pytest.fixture(autouse=True)
def fake_model(monkeypatch):
    fake = FakeEncoder()
    monkeypatch.setattr(model, "get_encoder", lambda *_a, **_k: fake)


def run(capsys, *argv) -> str:
    assert cli.main([str(a) for a in argv]) == 0
    return capsys.readouterr().out


def test_cli_index_exclude_reindex_search_stats_prune(tmp_path, capsys):
    root = tmp_path / "Pictures"
    make_photo(root / "red.jpg", "red")
    make_photo(root / "blue.jpg", "blue")
    make_photo(root / "360" / "pano.jpg", "green")
    make_video(root / "clip.mp4", ["blue"], seconds_each=1)
    db = tmp_path / "lib" / "library.db"
    originals = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}

    out = run(capsys, "--db", db, "index", root, "--exclude", "360", "--workers", "2")
    assert "Indexed 3 new items" in out

    out = run(capsys, "--db", db, "index", root, "--exclude", "360")
    assert "Indexed 0 new items" in out and "3 unchanged" in out

    hits = json.loads(run(capsys, "--db", db, "search", "blue", "--json", "-n", "5"))
    assert {Path(h["path"]).name for h in hits} == {"red.jpg", "blue.jpg", "clip.mp4"}
    assert Path(hits[0]["path"]).name in ("blue.jpg", "clip.mp4")

    stats = json.loads(run(capsys, "--db", db, "stats"))
    assert stats["photos"] == 2 and stats["videos"] == 1 and stats["errors"] == 0

    (root / "red.jpg").unlink()
    assert "Forgot 1" in run(capsys, "--db", db, "prune", root)

    # indexing only ever reads the originals
    for path, data in originals.items():
        if path.exists():
            assert path.read_bytes() == data


def test_cli_search_without_library_fails_cleanly(tmp_path):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--db", str(tmp_path / "missing.db"), "search", "anything"])
    assert "yaad index" in str(exc.value)


def test_cli_index_missing_folder_fails_cleanly(tmp_path):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--db", str(tmp_path / "l.db"), "index", str(tmp_path / "nope")])
    assert "Not found" in str(exc.value)


def test_cli_corrupt_library_fails_cleanly(tmp_path):
    bad = tmp_path / "library.db"
    bad.write_bytes(b"this is not a database" * 100)
    with pytest.raises(SystemExit) as exc:
        cli.main(["--db", str(bad), "stats"])
    assert "Can't read the library" in str(exc.value)


def test_cli_offline_model_download_fails_cleanly(tmp_path, monkeypatch):
    import urllib.error

    def offline(*_a, **_k):
        raise urllib.error.URLError("no network")

    monkeypatch.setattr(model, "get_encoder", offline)
    make_photo(tmp_path / "p" / "a.jpg", "red")
    with pytest.raises(SystemExit) as exc:
        cli.main(["--db", str(tmp_path / "l.db"), "index", str(tmp_path / "p")])
    assert "Couldn't download the search model" in str(exc.value)


def test_cli_missing_folder_creates_no_library(tmp_path):
    db = tmp_path / "l.db"
    with pytest.raises(SystemExit):
        cli.main(["--db", str(db), "index", str(tmp_path / "nope")])
    assert not db.exists()


def test_cli_index_fails_when_nothing_can_be_read(tmp_path, capsys):
    root = tmp_path / "broken"
    root.mkdir()
    (root / "a.jpg").write_bytes(b"not really a jpeg")
    assert cli.main(["--db", str(tmp_path / "l.db"), "index", str(root), "--workers", "2"]) == 1
    assert "1 failed" in capsys.readouterr().out


def test_cli_also_with_the_main_model_writes_nothing(tmp_path):
    from yaad.store import Library

    make_photo(tmp_path / "p" / "a.jpg", "red")
    db = tmp_path / "lib" / "l.db"
    # the fake encoder answers to every name, so --also resolves to the main model
    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                "--db",
                str(db),
                "--model",
                "siglip2",
                "index",
                str(tmp_path / "p"),
                "--also",
                "siglip2",
            ]
        )
    assert "main model" in str(exc.value)
    lib = Library(db)
    assert lib.companions() == [] and lib.stats()["files"] == 0


@pytest.mark.parametrize(
    "args", [["--weight", "1.5"], ["--weight", "nan"], ["--other-language-weight", "-0.1"]]
)
def test_cli_add_model_rejects_bad_weights(tmp_path, args):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--db", str(tmp_path / "l.db"), "add-model", "clip", *args])
    assert "weight" in str(exc.value)
    assert not (tmp_path / "l.db").exists()


def test_offline_with_only_the_main_model_cached(tmp_path, monkeypatch):
    """README path offline: the default wants CLIP too; nothing is written, --solo works."""
    import urllib.error

    from yaad.model import spec_for
    from yaad.store import Library

    main = FakeEncoder()
    main.id = spec_for("siglip2").id

    def get(name, *_a, **_k):
        if spec_for(name).id == spec_for("clip").id:
            raise urllib.error.URLError("offline")
        return main

    monkeypatch.setattr(model, "get_encoder", get)
    make_photo(tmp_path / "p" / "a.jpg", "red")
    db = tmp_path / "lib" / "l.db"
    with pytest.raises(SystemExit) as exc:
        cli.main(["--db", str(db), "index", str(tmp_path / "p")])
    assert "Couldn't download" in str(exc.value)
    assert not db.exists()  # nothing half-written
    assert cli.main(["--db", str(db), "index", str(tmp_path / "p"), "--solo"]) == 0
    lib = Library(db)
    assert lib.companions() == [] and lib.stats()["files"] == 1


def test_solo_recovers_a_library_whose_first_run_never_indexed(tmp_path, monkeypatch):
    from yaad.store import Library

    monkeypatch.setattr(model, "get_encoder", lambda *_a, **_k: FakeEncoder())
    db = tmp_path / "l.db"
    stale = Library(db)
    stale.set_meta("companions", '[{"model": "clip-vit-b32-xenova-q8", "weight": 0.5}]')
    stale.db.close()
    make_photo(tmp_path / "p" / "a.jpg", "red")
    assert cli.main(["--db", str(db), "index", str(tmp_path / "p"), "--solo"]) == 0
    assert Library(db).companions() == []


def test_model_install_from_bad_folder_fails_cleanly(tmp_path, monkeypatch):
    monkeypatch.setenv("YAAD_MODELS", str(tmp_path / "cache"))
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(SystemExit) as exc:
        cli.main(["model", "clip", "--install-from", str(empty)])
    assert "Missing model file" in str(exc.value)
    for name in ("text_model_quantized.onnx", "vision_model_quantized.onnx", "tokenizer.json"):
        (empty / name).write_bytes(b"not the model")
    with pytest.raises(SystemExit) as exc:
        cli.main(["model", "clip", "--install-from", str(empty)])
    assert "does not match" in str(exc.value)
