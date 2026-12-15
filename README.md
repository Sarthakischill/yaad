<h1 align="center">yaad</h1>

<p align="center">
  <b>Search your photos and videos by what's in them.</b><br>
  “sunset from a boat” · “street food at night” · “when someone said let's go” · “झरना”<br>
  Runs on your computer. Your photos and videos are never uploaded.
</p>

<p align="center">
  <a href="https://github.com/Sarthakischill/yaad/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Sarthakischill/yaad/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%E2%80%933.13-blue">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-green">
  <img alt="Offline" src="https://img.shields.io/badge/works-offline-orange">
</p>

---

*Yaad* (याद) is Hindi for *memory*. You remember the moment, not the filename.
Point yaad at a folder, and a few minutes later you can search it by describing what you remember,
in plain words and in many languages, and open the photo or the video near the matching moment.

```console
$ pipx install "yaad-search[all] @ git+https://github.com/Sarthakischill/yaad"
$ yaad index ~/Pictures/trip
Found 5,745 files: 5,745 to index, 0 unchanged, 0 duplicate copies.
Indexed 5745 new items in 810s (7.1/s). 0 unchanged, 0 duplicate copies, 0 failed.
$ yaad serve
yaad is running at http://127.0.0.1:7860
```

<p align="center">
  <img src="docs/screenshot.jpg" alt="yaad's search page showing results for “street food at night”" width="900"><br>
  <sub>The search page, using public-domain (CC0) photos from Openverse. Try it with
  <a href="docs/demo/fetch_demo.py"><code>docs/demo/fetch_demo.py</code></a>; Openverse results
  change over time, so your demo set and results will differ a little.</sub>
</p>

## What it does

- **Describe it, find it.** Searches by meaning, not tags or filenames: *“the chaotic scooter traffic”*,
  *“kids jumping into a pool”*, *“a plate of noodles”*.
- **Finds moments inside videos.** Each video is sampled into keyframes (about one per shot),
  each one is searchable, and results open the video at that keyframe's time.
- **Understands many languages.** The default model is multilingual, so *“bãi biển”* (Vietnamese),
  *“झरना”* (Hindi) and *“beach”* all work. English queries are the most accurate.
- **Reads signs and hears speech** (optional). Text in photos (menus, signs, tickets) and words
  spoken in videos become searchable: *“the sign that says Pho 24”*, *“when someone said get lost”*.
  Spoken matches jump to the second it was said.
- **Sorts itself.** Every item gets automatic categories (beach, food, night, group photo,
  documents & screenshots…) you can filter by.
- **Knows whose it is.** Label folders by person (`--from Sam`) and filter a shared trip by
  who shot it.
- **Respects your library.** Originals are only ever read. Identical copies are recognised and
  indexed once. Live Photo motion clips are skipped by default. Re-running only looks at new or
  changed files.

## Install

You need **Python 3.10 or newer** and **Git** (to install straight from GitHub). macOS, Linux and
Windows work. You don't need FFmpeg: video decoding ships inside the PyAV package.

```bash
# everything: search, OCR and speech (recommended)
pipx install "yaad-search[all] @ git+https://github.com/Sarthakischill/yaad"

# or with pip, search only
pip install "yaad-search @ git+https://github.com/Sarthakischill/yaad"
```

The first `yaad index` downloads two search models once, about **566 MB** in total: SigLIP 2
(about 410 MB) and CLIP (about 156 MB), each checked against a SHA-256 hash. `yaad index --solo`
uses SigLIP 2 alone (smaller and faster, a little less accurate in English). The speech extra
downloads its own whisper model (about 140 MB) the first time you run `yaad enrich speech`.
After that, yaad works without an internet connection.

**Offline machines:** on a connected computer run `yaad model siglip2` and `yaad model clip`,
copy the two folders they print (under `~/.cache/yaad/models/`) to the offline one, then run
`yaad model siglip2 --install-from <folder>` and `yaad model clip --install-from <folder>` there.
Every file is verified before use. If a model is missing, `yaad index` stops before creating or
changing the library.

## Use

```bash
yaad index ~/Pictures ~/Movies              # add folders (run again any time; it's incremental)
yaad index ~/Downloads/friends-trip --from Sam
yaad enrich ocr speech                      # optional: make signs and speech searchable
yaad serve                                  # open http://127.0.0.1:7860
```

Or search from the terminal:

```bash
yaad search sunset from a boat -n 5
yaad search "when someone said let's go" --kind video --json
yaad search street food --after 2026-12-01 --from Sam
```

| Command | What it does |
| --- | --- |
| `yaad index <folders…>` | Add photos and videos. New libraries store SigLIP 2 and CLIP and blend them (`--solo` for SigLIP only). `--from NAME` labels them, `--exclude PATTERN` skips paths, `--prune` forgets deleted files, `--live-clips` keeps Live Photo motion clips. |
| `yaad search <words…>` | Search from the terminal. Filters: `--kind photo\|video`, `--tag`, `--from`, `--after/--before YYYY-MM-DD`, `--like ID`, `--json`. |
| `yaad serve` | The search page, on `127.0.0.1:7860` by default. |
| `yaad enrich ocr speech` | Read text in images (`[ocr]` extra) and transcribe videos (`[speech]` extra). Photos are read at 1600px from the originals to catch small text; `--fast` uses previews. Safe to interrupt. |
| `yaad tag` | Recompute automatic categories after editing [`tags.py`](src/yaad/tags.py). |
| `yaad stats [--errors]` | What's in the library and what failed. |
| `yaad model --list` | Available models: `siglip2` (default), `siglip2-large`, `clip`. |
| `yaad prune <folders…>` | Forget files under these folders that were moved or deleted. |

**Experimental** (being evaluated, may change or become defaults):

| Command | What it does |
| --- | --- |
| `yaad add-model clip` | Add the CLIP companion to a library made before it was the default (or with `--solo`). |
| `yaad reembed --to MODEL --out NEW.db` | Copy a library onto another model by re-encoding its previews, without re-reading originals. |
| `yaad search --blend OTHER.db[:W[:W2]]` | Blend in a separate library built with `reembed`; `W2` applies to queries that aren't plain English. |

Use `--db path/to/library.db` to keep separate libraries, for example one per trip. Each library
keeps its previews in a `<name>-thumbs` folder next to the `.db` file. It's tidiest to keep library
files outside the folders you index. If you don't, yaad recognizes its own previews and skips them,
even when several libraries share a folder.

## How it works

```
 folders ──► discover ──► fingerprint ──► decode (worker processes) ──► embed (ONNX) ──► SQLite
             skip hidden,   size + head/tail   photos: EXIF, GPS, 640px preview        vectors, text,
             Live clips     hash: copies       videos: keyframes, near-duplicate      tags, files
                            count once         shots dropped, timestamps kept
                                                        │
                       optional: OCR (RapidOCR) ◄───────┤
                       optional: speech (whisper.cpp) ◄─┘

 query ──► parse ("someone said…", "a sign that says…") ──► text encoder ──► cosine over every frame
                                                                              best frame per item
                                                         exact speech/OCR hits first, then by meaning
```

- **Model.** [SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-224) base/16 by Google
  maps images and text into the same space, in many languages. It runs quantized on the CPU through
  ONNX Runtime ([weights](https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX),
  Apache-2.0). An English-only [CLIP ViT-B/32](https://huggingface.co/Xenova/clip-vit-base-patch32)
  is available with `--model clip` (smaller and faster).
- **Videos.** Keyframes are decoded and scaled inside the decoder, consecutive near-identical shots
  are dropped, and each kept frame is stored with its timestamp. Search scores the best frame of
  each video, with a small penalty for very long videos (which otherwise win by having more chances).
- **Scores.** Similarities are turned into z-scores across the library, so text matches and
  penalties mean the same thing for every model.
- **Storage.** One SQLite file plus a folder of small previews, next to it. Back it up, delete it,
  or move it.

## Limitations

Honest notes from testing on a real 5,700-item trip library:

- **It's good, not magic.** We measured it on one private trip library (about 5,700 photos and
  videos) with 36 realistic queries reused from earlier evaluations. **A person (the library's
  owner) judged the results**: for each query, the top 10 from the old and new setups were pooled,
  de-duplicated, shuffled and shown without saying which setup found what, and the judge marked
  the relevant ones. Empty slots count as misses. Over the 36 queries:

  | | Before (SigLIP 2 + preview OCR) | Default (SigLIP 2 + CLIP, HD OCR) |
  | --- | --- | --- |
  | A relevant result in the top 10 | 31 of 36 (86%) | **34 of 36 (94%)** |
  | A relevant result in the top 5 | 29 of 36 | **32 of 36** |
  | Correct first result | 26 of 36 | **28 of 36** |
  | Relevant slots among all top-10s | 213 of 360 (59%) | **254 of 360 (71%)** |

  Treat this as a rough guide, not a benchmark: it is one library judged by one person who knows
  it, the queries had been seen in earlier tuning rounds, and the 8 Hindi and Vietnamese queries
  were judged from English translations. When both setups returned the same video at different
  moments, only the default's frame was shown (12 cases); even counting all 12 of the old setup's
  frames as relevant, it would reach at most 32 of 36 and 216 of 360. The four queries about what
  someone *said* were left out (a still image can't show speech); those were checked against
  transcripts and timestamps instead. An AI reviewer judging the same images (plus enlarged
  crops of signs) agreed with the person on 80% of them, and was stricter about general scenes such
  as forests and night streets.

  Clear scenes such as waterfalls, night streets, groups of people and sunsets work well. Rare
  things, vague moods and the difference between similar activities are weaker. Searches in other
  languages work, but the English-trained CLIP half helps them less: multilingual queries did
  slightly worse with the blend (57 vs 61 relevant slots). Use `--solo` for a SigLIP-only library.
- **Videos are searched through still keyframes.** Scenes and objects work. Actions that only show
  up as movement are harder, and a hit opens the video at the keyframe, not at an exact second.
- **Text reading (OCR) works best on Latin script.** Vietnamese accents can be dropped, and
  Devanagari or other scripts aren't read.
- **Speech transcription** uses whisper `base` by default (`--whisper small` is more accurate and
  slower), and transcripts are only as good as the audio.
- **Exact-words queries** (“a sign that says …”, “when someone said …”) return only items that
  contain those words. If none do, yaad falls back to normal search and marks the results as
  visual matches.

## Privacy

yaad has no accounts, no telemetry and no network calls after the one-time model downloads.
Nothing is uploaded automatically. The one exception you control: the search page's **Map**
button opens OpenStreetMap in your browser, which sends that photo's coordinates to
openstreetmap.org when you click it.

By default the web page listens on `127.0.0.1`, so only your own computer can open it. It serves
your original files to your browser so videos can play. If you pass `--host 0.0.0.0` (or another
address), **anyone who can reach your computer on that network can browse and download your
library**, with no password. Only do that on a network you trust.

## Performance

Measured on a real trip library: 4,841 photos (mostly HEIC) and 904 videos (mostly 4K HEVC),
on a MacBook Pro with an Apple M5 Pro and 24 GB of memory, CPU only.

| | |
| --- | --- |
| Indexing with SigLIP 2 alone | 5,745 items in 13.5 minutes (7.1 items/s), 0 failures |
| Adding CLIP (the default blend) | its 9,809 frames took about a minute to encode on their own; on a small photo-only set, default indexing took 9.5 s vs 7.7 s with `--solo` (+22%) |
| Searchable frames | 9,809 (one per photo, about 5.5 per video) |
| Search | 61 ms at the 95th percentile for a new query, with both models loaded |
| Memory while searching | about 1.15 GB peak |
| `enrich ocr` (HD, photo originals at 1600 px) | about 12 minutes for 5,745 items while other jobs shared the CPU; `--fast` reads the previews instead and is several times quicker |
| Library size | about 60 MB for the database with both models (new libraries) + 483 MB of previews |

Video is the slow part of indexing; photo-only folders go much faster. The optional larger models
are slower, and in our tests `siglip2-large` didn't search more accurately enough to justify its
cost. A quantized `so400m` checkpoint we tried ranked far worse than the base model, so it isn't
offered.

## Roadmap

- [ ] Faces: “photos of me”, opt-in, on-device
- [ ] Map and timeline views
- [ ] Watch folders and index new files automatically
- [ ] Apple Silicon and CUDA acceleration through ONNX Runtime execution providers
- [ ] Larger and on-device (MobileCLIP / Core ML) model options

## Credits

Built on the shoulders of [SigLIP 2](https://arxiv.org/abs/2502.14786) (Google),
[CLIP](https://github.com/openai/CLIP) (OpenAI), ONNX conversions by
[Xenova and onnx-community](https://huggingface.co/onnx-community),
[ONNX Runtime](https://onnxruntime.ai), [PyAV](https://github.com/PyAV-Org/PyAV),
[Pillow](https://python-pillow.org) and [pillow-heif](https://github.com/bigcat88/pillow_heif),
[RapidOCR](https://github.com/RapidAI/RapidOCR) and
[whisper.cpp](https://github.com/ggerganov/whisper.cpp). Model weights keep their own licenses.

## License

[MIT](LICENSE) © Sarthak Shitole
