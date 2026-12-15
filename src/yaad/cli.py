"""Command line: `yaad index`, `yaad search`, `yaad serve` and friends."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from yaad import __version__
from yaad.paths import default_db


def _library(args, readonly: bool = False):
    from yaad.store import Library

    path = Path(args.db).expanduser() if args.db else default_db()
    if readonly and not path.exists():
        raise SystemExit(f"No library at {path}. Run `yaad index <folder>` first.")
    return Library(path, readonly=readonly)


def _encoder(args, library=None):
    """The library's own model if it has one, otherwise --model (default: siglip2)."""
    from yaad.model import DEFAULT_MODEL, get_encoder, spec_for

    stored = library.get_meta("model") if library is not None else None
    if stored and args.model and spec_for(args.model).id != stored:
        raise SystemExit(
            f"This library was built with {spec_for(stored).key}; "
            "use a different --db for another model."
        )
    return get_encoder(stored or args.model or DEFAULT_MODEL)


def cmd_index(args) -> int:
    from yaad.indexer import index

    roots = [Path(p) for p in args.folders]
    for root in roots:  # check before creating or opening the library
        if not root.expanduser().exists():
            raise SystemExit(f"Not found: {root}")
    from yaad.model import DEFAULT_COMPANION, DEFAULT_MODEL, get_encoder, spec_for

    # Work out every model this run needs and load them all *before* creating or changing
    # the library, so a missing download (e.g. offline) leaves nothing half-written.
    db_path = Path(args.db).expanduser() if args.db else default_db()
    stored_model, stored_companions, has_files = _peek(db_path)
    if stored_model and args.model and spec_for(args.model).id != stored_model:
        raise SystemExit(
            f"This library was built with {stored_model}; use a different --db for another model."
        )
    fresh = not has_files  # a new library, or one whose first run never got going
    new_companions = _check_also(args)
    if fresh and args.solo:
        stored_companions = []
    encoder = get_encoder(stored_model or spec_for(args.model or DEFAULT_MODEL).id)
    if (
        fresh
        and not args.solo
        and not new_companions
        and not stored_companions
        and encoder.id == spec_for(DEFAULT_MODEL).id
    ):
        new_companions = [spec_for(DEFAULT_COMPANION).id]  # the measured best default
    companion_ids = list(dict.fromkeys([*stored_companions, *new_companions]))
    companions = [get_encoder(c) for c in companion_ids]

    library = _library(args)
    if fresh and args.solo:
        library.set_meta("companions", "[]")
    registered = {c["model"] for c in library.companions()}
    for model_id in new_companions:
        if model_id not in registered:
            library.set_companion(model_id, 0.5)
    report = index(
        library,
        roots,
        encoder,
        companions=companions,
        workers=args.workers,
        limit=args.limit,
        source=args.source,
        live_clips=args.live_clips,
        exclude=args.exclude,
    )
    if companions:
        from yaad.reembed import add_model

        entries = {c["model"]: c for c in library.companions()}
        for model_id, comp in zip(companion_ids, companions, strict=True):
            entry = entries[model_id]  # top up items indexed before the companion was added
            add_model(library, comp, entry["weight"], entry.get("other_language_weight"))
    if args.prune:
        removed = library.prune(roots)
        if removed:
            print(f"Forgot {removed} files that no longer exist.")
    rate = report.indexed / report.seconds if report.seconds else 0
    print(
        f"Indexed {report.indexed} new items in {report.seconds:.0f}s ({rate:.1f}/s). "
        f"{report.unchanged} unchanged, {report.duplicates} duplicate copies, "
        f"{report.failed} failed."
    )
    if not args.no_tags and report.indexed:
        from yaad.tags import tag_library

        tag_library(library, encoder)
    if report.failed:
        print("See failures with: yaad stats --errors")
    if report.failed and not (report.indexed or report.unchanged or report.duplicates):
        return 1  # nothing could be read at all
    return 0


def _peek(path: Path) -> tuple[str | None, list[str], bool]:
    """(model, companion model ids, has any files) of a library, read-only; empty if new."""
    import sqlite3

    from yaad.store import Library

    if not path.exists() or path.stat().st_size == 0:
        return None, [], False
    lib = Library(path, readonly=True)
    try:
        model = lib.get_meta("model")
        companions = [c["model"] for c in lib.companions()]
        has_files = lib.db.execute("SELECT 1 FROM files LIMIT 1").fetchone() is not None
    except sqlite3.OperationalError:  # created but never initialised
        return None, [], False
    finally:
        lib.db.close()
    return model, companions, has_files


def _check_also(args) -> list[str]:
    """Resolve --also names to model ids and refuse bad ones before anything is written."""
    from yaad.model import DEFAULT_MODEL, spec_for
    from yaad.store import Library

    if not getattr(args, "also", None):
        return []
    path = Path(args.db).expanduser() if args.db else default_db()
    stored = Library(path, readonly=True).get_meta("model") if path.exists() else None
    primary = stored or spec_for(args.model or DEFAULT_MODEL).id
    wanted: list[str] = []
    for name in getattr(args, "also", []) or []:
        model_id = spec_for(name).id
        if model_id == primary:
            raise SystemExit(f"--also {name}: that is already this library's main model.")
        if model_id not in wanted:
            wanted.append(model_id)
    return wanted


def _fmt_time(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 60}:{seconds % 60:02d}"


def _add_partner(searcher, args) -> None:
    """--blend OTHER.db[:weight] mixes in a library re-embedded with another model."""
    if not getattr(args, "blend", None):
        return
    from yaad.model import get_encoder
    from yaad.search import Searcher
    from yaad.store import Library

    path, _, weights = args.blend.partition(":")
    weight, _, other_weight = weights.partition(":")
    if not Path(path).expanduser().exists():
        raise SystemExit(f"No library at {path}")
    other = Library(Path(path).expanduser(), readonly=True)
    try:
        searcher.add_partner(
            Searcher(other, get_encoder(other.get_meta("model"))),
            float(weight or 0.25),
            other_language_weight=float(other_weight) if other_weight else None,
        )
    except ValueError as exc:
        raise SystemExit(f"Can't blend {path}: {exc}") from exc


def cmd_search(args) -> int:
    from yaad.search import Searcher

    library = _library(args, readonly=True)
    started = time.perf_counter()
    searcher = Searcher(library, _encoder(args, library))
    _add_partner(searcher, args)
    hits = searcher.search(
        " ".join(args.query) or None,
        like=args.like,
        kind=args.kind,
        tag=args.tag,
        source=args.source,
        after=args.after,
        before=args.before,
        limit=args.limit,
    )
    if args.json:
        print(json.dumps([h.to_dict() for h in hits], ensure_ascii=False, indent=2))
        return 0
    if not hits:
        print("No matches.")
        return 1
    for h in hits:
        where = f" @ {_fmt_time(h.t)}" if h.kind == "video" else ""
        extra = f"  “{h.text[:60]}”" if h.text else ""
        print(f"{h.score:.3f}  {h.path}{where}{extra}")
    print(f"\n{len(hits)} results in {time.perf_counter() - started:.2f}s", file=sys.stderr)
    return 0


def cmd_tag(args) -> int:
    from yaad.tags import tag_library

    library = _library(args)
    counts = tag_library(library, _encoder(args, library))
    for label, n in counts:
        print(f"{n:6d}  {label}")
    return 0


def cmd_enrich(args) -> int:
    from yaad.enrich import run

    library = _library(args)
    for which in args.passes:
        n = run(library, which, whisper_size=args.whisper, hd=not args.fast)
        print(f"{which}: read {n} items")
    return 0


def cmd_serve(args) -> int:
    from yaad.search import Searcher
    from yaad.server import serve

    library = _library(args, readonly=True)
    searcher = Searcher(library, _encoder(args, library))
    _add_partner(searcher, args)
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print("Warning: anyone on your network can browse this library.", file=sys.stderr)
    serve(searcher, args.host, args.port)
    return 0


def cmd_prune(args) -> int:
    library = _library(args)
    removed = library.prune([Path(p) for p in args.folders])
    print(f"Forgot {removed} files under those folders that no longer exist.")
    return 0


def cmd_add_model(args) -> int:
    from yaad.model import get_encoder
    from yaad.reembed import add_model, check_weights

    try:
        check_weights(args.weight, args.other_language_weight)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    library = _library(args)
    encoder = get_encoder(args.name)
    n = add_model(library, encoder, args.weight, args.other_language_weight)
    print(f"Added {encoder.id}: {n} frames encoded; search now blends it in at {args.weight}.")
    return 0


def cmd_reembed(args) -> int:
    from yaad.model import get_encoder
    from yaad.reembed import reembed
    from yaad.store import Library
    from yaad.tags import tag_library

    source = _library(args, readonly=True)
    encoder = get_encoder(args.to)
    out = Path(args.out).expanduser()
    n = reembed(source, out, encoder)
    tag_library(Library(out), encoder)
    print(f"Re-encoded {n} frames into {out}")
    return 0


def cmd_stats(args) -> int:
    library = _library(args, readonly=True)
    print(json.dumps(library.stats(), indent=2))
    if args.errors:
        for row in library.db.execute("SELECT path, reason FROM errors ORDER BY path"):
            print(f"{row[0]}\n    {row[1]}")
    return 0


def cmd_model(args) -> int:
    from yaad.model import MODELS, ensure_model, install_from, spec_for

    if args.list:
        for spec in MODELS.values():
            size = sum(f.size for f in spec.files) / 1e6
            print(f"{spec.key:15s} {spec.title}  ·  {size:.0f} MB  ·  {spec.license}")
        return 0
    spec = spec_for(args.name)
    try:
        root = (
            install_from(spec, Path(args.install_from).expanduser())
            if args.install_from
            else ensure_model(spec)
        )
    except FileNotFoundError as exc:
        names = ", ".join(f.name for f in spec.files)
        raise SystemExit(f"Missing model file {exc}. The folder must contain: {names}") from exc
    except RuntimeError as exc:  # checksum mismatch
        raise SystemExit(str(exc)) from exc
    print(f"{spec.title} ready in {root}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="yaad",
        description="Search your photos and videos by what's in them. Runs on your machine.",
    )
    p.add_argument("--version", action="version", version=f"yaad {__version__}")
    p.add_argument("--db", help="library file (default: ~/.yaad/library.db)")
    p.add_argument(
        "--model",
        help="for a new library: siglip2 (default), siglip2-large, siglip2-so400m or clip. "
        "See `yaad model --list`",
    )
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("index", help="add folders of photos and videos to the library")
    s.add_argument("folders", nargs="+")
    s.add_argument("--workers", type=int, help="parallel decoders (default: half your cores)")
    s.add_argument("--limit", type=int, help="index at most this many new items (for a quick try)")
    s.add_argument("--prune", action="store_true", help="forget files that were deleted")
    s.add_argument("--no-tags", action="store_true", help="skip automatic categories")
    s.add_argument(
        "--from",
        dest="source",
        metavar="NAME",
        help="label these files with who they came from, e.g. a friend's name",
    )
    s.add_argument(
        "--solo",
        action="store_true",
        help="new libraries only: don't add the CLIP companion (smaller and faster, less accurate)",
    )
    s.add_argument(
        "--also",
        action="append",
        default=[],
        metavar="MODEL",
        help="also encode with this companion model and blend it into search, e.g. clip",
    )
    s.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="PATTERN",
        help="skip matching paths, e.g. --exclude 360 --exclude '*.insv' (repeatable)",
    )
    s.add_argument(
        "--live-clips", action="store_true", help="also index the short motion clips of Live Photos"
    )
    s.set_defaults(func=cmd_index)

    s = sub.add_parser("search", help="search from the terminal")
    s.add_argument(
        "--blend",
        metavar="DB[:WEIGHT]",
        help="experimental: mix in a library made with `yaad reembed`. WEIGHT (default 0.25) "
        "may be W or W:W2, where W2 applies to queries that aren't plain English",
    )
    s.add_argument("query", nargs="*")
    s.add_argument("--like", metavar="ID", help="find items similar to this item id")
    s.add_argument("--kind", choices=["photo", "video"])
    s.add_argument("--tag", help="only items with this category")
    s.add_argument("--from", dest="source", metavar="NAME", help="only items from this source")
    s.add_argument("--after", help="taken on or after (YYYY-MM-DD)")
    s.add_argument("--before", help="taken before (YYYY-MM-DD)")
    s.add_argument("-n", "--limit", type=int, default=20)
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_search)

    s = sub.add_parser("serve", help="open the search page in your browser")
    s.add_argument(
        "--blend",
        metavar="DB[:WEIGHT]",
        help="experimental: mix in a library made with `yaad reembed`. WEIGHT (default 0.25) "
        "may be W or W:W2, where W2 applies to queries that aren't plain English",
    )
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=7860)
    s.set_defaults(func=cmd_serve)

    s = sub.add_parser("tag", help="(re)compute automatic categories")
    s.set_defaults(func=cmd_tag)

    s = sub.add_parser("enrich", help="make text in images and speech in videos searchable")
    s.add_argument("passes", nargs="+", choices=["ocr", "speech"])
    s.add_argument("--whisper", default="base", help="whisper model size (tiny, base, small)")
    s.add_argument(
        "--fast",
        action="store_true",
        help="OCR: read the 640px previews instead of photo originals at 1600px "
        "(much faster, misses small text)",
    )
    s.add_argument("--hd", action="store_true", help=argparse.SUPPRESS)  # now the default
    s.set_defaults(func=cmd_enrich)

    s = sub.add_parser("prune", help="forget files under these folders that were moved or deleted")
    s.add_argument("folders", nargs="+")
    s.set_defaults(func=cmd_prune)

    s = sub.add_parser(
        "add-model", help="add a second model to this library and blend it into search"
    )
    s.add_argument("name", help="e.g. clip")
    s.add_argument("--weight", type=float, default=0.5, help="share of the score (default 0.5)")
    s.add_argument(
        "--other-language-weight",
        type=float,
        help="weight for queries that aren't plain English (e.g. 0 for an English-only model)",
    )
    s.set_defaults(func=cmd_add_model)

    s = sub.add_parser(
        "reembed", help="copy this library to another model, re-encoding the stored previews"
    )
    s.add_argument("--to", required=True, metavar="MODEL", help="e.g. siglip2-so400m")
    s.add_argument("--out", required=True, metavar="DB", help="new library file to create")
    s.set_defaults(func=cmd_reembed)

    s = sub.add_parser("stats", help="library summary")
    s.add_argument("--errors", action="store_true", help="list files that failed")
    s.set_defaults(func=cmd_stats)

    s = sub.add_parser("model", help="download a model now, or list the available ones")
    s.add_argument("name", nargs="?", default="siglip2")
    s.add_argument("--list", action="store_true")
    s.add_argument("--install-from", metavar="FOLDER")
    s.set_defaults(func=cmd_model)
    return p


def main(argv: list[str] | None = None) -> int:
    import sqlite3
    import urllib.error

    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("\nStopped. Progress so far is saved.", file=sys.stderr)
        return 130
    except sqlite3.DatabaseError as exc:
        raise SystemExit(
            f"Can't read the library ({exc}). Is --db pointing at a yaad library file?"
        ) from exc
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        raise SystemExit(
            f"Couldn't download the search model ({exc}). Check your internet connection, "
            "or copy the model files over and run `yaad model <name> --install-from FOLDER`."
        ) from exc


if __name__ == "__main__":
    raise SystemExit(main())
