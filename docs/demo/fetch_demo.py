"""Download a small public-domain (CC0) photo library for trying yaad or taking screenshots.

    python docs/demo/fetch_demo.py ~/yaad-demo
    yaad --db ~/yaad-demo/library.db index ~/yaad-demo/photos
    yaad --db ~/yaad-demo/library.db serve

Images come from Openverse (https://openverse.org), filtered to the CC0 public-domain
dedication. credits.csv lists the title, creator, source and license of every file.
Openverse search results change over time, so each run may fetch a slightly different set.
"""

from __future__ import annotations

import csv
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

TOPICS = {
    "beach": "tropical beach",
    "boat": "boat sunset",
    "waterfall": "waterfall",
    "mountains": "mountain valley",
    "market": "street market",
    "street-food": "street food",
    "noodles": "noodle soup",
    "night-city": "city street night",
    "scooters": "motorbike traffic",
    "temple": "buddhist temple",
    "lanterns": "lanterns",
    "rice-fields": "rice terraces",
    "cafe": "coffee cafe",
    "friends": "friends group photo",
    "rain": "rainy street",
    "signs": "shop sign",
}
PER_TOPIC = 9
API = "https://api.openverse.org/v1/images/"
HEADERS = {"User-Agent": "yaad-demo-fetch/0.1 (+https://github.com/Sarthakischill/yaad)"}


def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read()


def main(out: Path) -> None:
    photos = out / "photos"
    photos.mkdir(parents=True, exist_ok=True)
    rows = []
    for folder, query in TOPICS.items():
        params = urllib.parse.urlencode(
            {"q": query, "license": "cc0", "page_size": PER_TOPIC * 2, "mature": "false"}
        )
        results = json.loads(get(f"{API}?{params}"))["results"]
        saved = 0
        for r in results:
            if saved >= PER_TOPIC:
                break
            dest = photos / folder / f"{folder}-{saved + 1:02d}.jpg"
            dest.parent.mkdir(exist_ok=True)
            try:
                dest.write_bytes(get(f"{API}{r['id']}/thumb/"))
            except Exception as exc:  # skip anything unavailable
                print(f"  skipped {r['id']}: {exc}", file=sys.stderr)
                continue
            saved += 1
            rows.append(
                {
                    "file": str(dest.relative_to(out)),
                    "title": r.get("title") or "",
                    "creator": r.get("creator") or "",
                    "license": f"{r['license']} {r.get('license_version') or ''}".strip(),
                    "source": r.get("foreign_landing_url") or r.get("url"),
                }
            )
            time.sleep(0.2)  # be polite to the API
        print(f"{folder}: {saved}")
    if not rows:
        raise SystemExit("No photos could be downloaded. Check your connection and try again.")
    with (out / "credits.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} CC0 photos in {photos}; credits in {out / 'credits.csv'}")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "yaad-demo").expanduser())
