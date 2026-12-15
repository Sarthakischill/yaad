"""A small local web app for searching the library. Listens on 127.0.0.1 only by default.

Endpoints:
  GET /                      the search page
  GET /api/search?q=...      results as JSON (also: like, kind, tag, after, before, limit)
  GET /api/tags              categories and counts
  GET /api/stats             library summary
  GET /api/item/<id>         one item's details
  GET /thumb/<id>/<pos>      a stored preview image
  GET /media/<id>            the original file (supports Range, so videos can seek)
"""

from __future__ import annotations

import json
import mimetypes
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from yaad.paths import thumbs_dir
from yaad.search import Searcher

_ID = re.compile(r"^[0-9a-f]{8,64}$")
_RANGE = re.compile(r"bytes=(\d*)-(\d*)")


def make_handler(searcher: Searcher):
    library = searcher.library
    thumbs = thumbs_dir(library.path)
    page = resources.files("yaad.web").joinpath("index.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        server_version = "yaad"

        def log_message(self, fmt, *args):  # keep the terminal quiet
            pass

        def _send(self, status: int, body: bytes, ctype: str, extra: dict | None = None):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, value, status: int = 200):
            self._send(status, json.dumps(value, ensure_ascii=False).encode(), "application/json")

        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            url = urlparse(self.path)
            parts = [p for p in url.path.split("/") if p]
            q = {k: v[-1] for k, v in parse_qs(url.query).items()}
            try:
                if not parts:
                    return self._send(
                        200, page, "text/html; charset=utf-8", {"Cache-Control": "no-cache"}
                    )
                if parts == ["api", "search"]:
                    hits = searcher.search(
                        q.get("q") or None,
                        like=q.get("like") or None,
                        kind=q.get("kind") or None,
                        tag=q.get("tag") or None,
                        source=q.get("from") or None,
                        after=q.get("after") or None,
                        before=q.get("before") or None,
                        limit=min(int(q.get("limit", 60)), 500),
                    )
                    return self._json([h.to_dict() for h in hits])
                if parts == ["api", "tags"]:
                    return self._json([{"label": t, "count": n} for t, n in library.tag_counts()])
                if parts == ["api", "sources"]:
                    return self._json(
                        [{"source": s, "count": n} for s, n in library.source_counts()]
                    )
                if parts == ["api", "stats"]:
                    return self._json(library.stats())
                if len(parts) == 3 and parts[:2] == ["api", "item"] and _ID.match(parts[2]):
                    item = library.media(parts[2])
                    return self._json(item) if item else self._json({"error": "not found"}, 404)
                if (
                    len(parts) == 3
                    and parts[0] == "thumb"
                    and _ID.match(parts[1])
                    and parts[2].isdigit()
                ):
                    return self._file(thumbs / f"{parts[1]}_{int(parts[2])}.jpg", cache=True)
                if len(parts) == 2 and parts[0] == "media" and _ID.match(parts[1]):
                    path = library.first_path(parts[1])
                    return self._file(Path(path)) if path else self._json({"error": "missing"}, 404)
                return self._json({"error": "not found"}, 404)
            except ValueError as exc:
                return self._json({"error": str(exc)}, 400)
            except (BrokenPipeError, ConnectionResetError):
                return None

        def _file(self, path: Path, cache: bool = False):
            if not path.is_file():
                return self._json({"error": "not found"}, 404)
            size = path.stat().st_size
            ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            if path.suffix.lower() == ".mov":
                ctype = "video/mp4"  # most browsers play H.264/HEVC .mov when labelled mp4
            headers = {"Accept-Ranges": "bytes"}
            if cache:
                headers["Cache-Control"] = "max-age=86400"
            start, end = 0, size - 1
            match = _RANGE.match(self.headers.get("Range", ""))
            status = HTTPStatus.OK
            if match and (match[1] or match[2]):
                if match[1]:
                    start = int(match[1])
                    end = int(match[2]) if match[2] else size - 1
                else:
                    start = max(0, size - int(match[2]))
                end = min(end, size - 1)
                if start > end:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return None
                status = HTTPStatus.PARTIAL_CONTENT
                headers["Content-Range"] = f"bytes {start}-{end}/{size}"
            length = end - start + 1
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(length))
            for k, v in headers.items():
                self.send_header(k, v)
            self.end_headers()
            if self.command == "HEAD":
                return None
            with path.open("rb") as fh:
                fh.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = fh.read(min(1 << 20, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
            return None

    return Handler


def serve(searcher: Searcher, host: str = "127.0.0.1", port: int = 7860) -> None:
    httpd = ThreadingHTTPServer((host, port), make_handler(searcher))
    httpd.daemon_threads = True
    print(f"yaad is running at http://{host}:{port}  (Ctrl+C to stop)", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
