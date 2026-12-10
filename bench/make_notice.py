"""Write ``NOTICE`` (repository root) from the real-mesh manifest (decision 0029, item 6).

    python bench/make_notice.py

Reads ``MANIFEST.csv`` of the real-mesh folder (``CADFLASH_REAL_STL`` or
``../cadflash-data/real_stl``) and lists every file of ``real_v0`` with the manifest's attribution
text, source URL and licence, plus the two files copied into ``tests/data/real/`` and, when
``docs/gallery/gallery.json`` exists, the real files the replay gallery embeds (section 4).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

COPIED = {"thingi_65002": "tests/data/real/thingi_65002.stl", "thingi_65004": "tests/data/real/thingi_65004.stl"}

HEAD = """cadflash
Copyright the cadflash contributors. Licensed under the Apache License, Version 2.0 (see LICENSE).

This NOTICE covers third-party material the repository uses or derives results from.

1. Real-mesh benchmark real_v0 (decision 0029)

The benchmark bench/bench_real.py reads forty mechanical meshes from Thingi10K
(Q. Zhou and A. Jacobson, 2016) in place, outside this
repository. Result tables and images published in this repository are derived from them. Each
file keeps its own licence (CC BY-SA, CC BY, CC0 or public domain) as recorded by Thingi10K; the
attribution of every file follows, as given in the benchmark's manifest. Files licensed CC BY-SA
are shared under that licence wherever an image or a mesh of them is published, and are marked so.
The meshes themselves are not part of this repository, except the two files listed in section 2.

"""

TAIL = """
2. Files copied into this repository (decision 0029, item 7)

tests/data/real/thingi_65002.stl and tests/data/real/thingi_65004.stl are the Thingi10K files
65002 and 65004 ("Arduino Cases" by variador, https://www.thingiverse.com/thing:20739, CC0),
re-encoded from ASCII STL to binary STL with the same triangles in the same order (coordinates
stored as 32-bit floats, as the binary format requires; no vertex moved by more than 2e-6 mm).
They are used by tests that must run without the benchmark folder.

3. Baselines (decision 0030)

bench/baselines/run_mesh2cad.py runs the separately installed mesh2cad command line (MIT) and
bench/baselines/run_potrace.py runs the separately installed potracer package (GPL) as separate
processes. Neither tool is a dependency of cadflash, neither is imported by anything under src/,
and no code of either is copied into this repository.
"""


GALLERY_JSON = ROOT / "docs" / "gallery" / "gallery.json"


def gallery_section(gallery: dict | None) -> str:
    """Section 4: the real files embedded in docs/gallery/index.html (decision 0051 item 3), from
    the builder's gallery.json; empty when there is no gallery."""
    rows = [r for r in (gallery or {}).get("reels", []) if r.get("kind") == "real"]
    if not rows:
        return ""
    out = ["", "4. Replay gallery docs/gallery/index.html (decision 0051)", "",
           "The gallery page embeds the meshes of the following Thingi10K files, each in a re-encoded,",
           "re-oriented form (an aligned, subdivided display mesh and the solids rebuilt from it), with its",
           "credit shown on screen whenever the part is. No CC BY-SA file is embedded.", ""]
    for i, r in enumerate(rows, start=1):
        out.append(f"{i:2d}. {r['file']}  [{r['license']}]  {r['url']}")
        out.append(f'    "{r["source_name"]}" by {r["author"]}, licensed {r["license"]}; via Thingi10K; '
                   "embedded re-encoded and re-oriented")
    return "\n".join(out) + "\n"


def build_notice(manifest: dict, gallery: dict | None = None) -> str:
    lines = [HEAD]
    for i, name in enumerate(sorted(manifest, key=lambda n: int(n.split("_")[1])), start=1):
        r = manifest[name]
        lines.append(f"{i:2d}. {r['file']}  [{r['license']}]  {r['source_url']}")
        lines.append(f"    {r['attribution_text']}")
        if name in COPIED:
            lines.append(f"    Copied into this repository as {COPIED[name]} (binary STL, see section 2).")
    lines.append(TAIL)
    return "\n".join(lines) + gallery_section(gallery)


def main() -> int:
    from bench_real import load_manifest, real_dir

    manifest = load_manifest(real_dir())
    if len(manifest) != 40:
        print(f"error: expected 40 manifest rows, found {len(manifest)}", file=sys.stderr)
        return 1
    import json

    gallery = json.loads(GALLERY_JSON.read_text(encoding="utf-8")) if GALLERY_JSON.is_file() else None
    (ROOT / "NOTICE").write_text(build_notice(manifest, gallery), encoding="utf-8", newline="\n")
    print(f"wrote NOTICE ({len(manifest)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
