#!/usr/bin/env python
"""Download the large external datasets (Zenodo / figshare) into data_external/.

    python scripts/download_external_data.py --which retina            # 400MB
    python scripts/download_external_data.py --which brain             # 974MB
    python scripts/download_external_data.py --which spheroid_masks    # 520KB
    python scripts/download_external_data.py --which scratch           # 11GB (warning)
    python scripts/download_external_data.py --which all

Sources (all CC-BY-4.0 or equivalent; cite the original papers):
  retina   Zenodo 18198347  Extended_Data_2.csv  (Afting et al., PLoS Biol 2026)
  brain    Zenodo 10301912  data.zip             (longitudinal brain organoids)
  spheroid figshare c.7357135 Features files     (Diósdi et al., Sci Data 2025)
  scratch  figshare 32347062 32347062.zip         (2D wound-healing prototype)
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

DEST = Path(__file__).resolve().parent.parent / "data_external"

ZENODO = {
    "retina": (18198347, "Extended_Data_2.csv", "061e65efaca175b27dabd20f83f0f4f5"),
    "brain": (10301912, "data.zip", None),
}


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path, expected_md5: str | None = None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (expected_md5 is None or _md5(dest) == expected_md5):
        print(f"  already present: {dest}")
        return dest
    print(f"  downloading {url}")

    def hook(n, bs, total):
        if total > 0 and n % 200 == 0:
            print(f"    {min(n * bs / 1e6, total / 1e6):.0f} / {total / 1e6:.0f} MB", end="\r")

    urllib.request.urlretrieve(url, dest, reporthook=hook)
    print()
    if expected_md5:
        got = _md5(dest)
        if got != expected_md5:
            raise RuntimeError(f"md5 mismatch for {dest}: {got} != {expected_md5}")
        print(f"  md5 verified: {got}")
    return dest


def _zenodo_file(record: int, wanted: str) -> str:
    """Resolve a file URL through the Zenodo API (records with many files)."""
    import json
    with urllib.request.urlopen(f"https://zenodo.org/api/records/{record}") as r:
        meta = json.load(r)
    for f in meta["files"]:
        if f["key"] == wanted:
            return f["links"]["self"]
    raise FileNotFoundError(f"{wanted} not in Zenodo record {record}")


def download(which: str, dest_dir: Path = DEST):
    if which in ("retina", "brain"):
        rec, fname, md5 = ZENODO[which]
        url = _zenodo_file(rec, fname)
        _download(url, dest_dir / fname, md5)
    elif which == "spheroid_masks":
        # MIP masks ship with the figshare collection; resolved via the API:
        import json
        req = urllib.request.Request(
            "https://api.figshare.com/v2/collection/7357135/articles",
            headers={"Accept": "application/json"})
        with urllib.request.urlopen(req) as r:
            arts = json.load(r)
        target = None
        for art in arts:
            with urllib.request.urlopen(
                    f"https://api.figshare.com/v2/article/{art['id']}") as r:
                meta = json.load(r)
            for f in meta.get("files", []):
                if "mip" in f["name"].lower() or "mask" in f["name"].lower():
                    target = f
                    break
            if target:
                break
        if not target:
            raise FileNotFoundError("MIP mask file not found via figshare API")
        _download(target["download_url"], dest_dir / target["name"])
    elif which == "scratch":
        print("  WARNING: the scratch-assay archive is 11GB.")
        import json
        with urllib.request.urlopen("https://api.figshare.com/v2/article/32347062") as r:
            meta = json.load(r)
        f = max(meta["files"], key=lambda x: x["size"])
        _download(f["download_url"], dest_dir / f["name"])
    else:
        raise ValueError(f"unknown --which '{which}'")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--which", default="retina",
                    choices=["retina", "brain", "spheroid_masks", "scratch", "all"])
    ap.add_argument("--dest", default=str(DEST))
    a = ap.parse_args(argv)
    dest = Path(a.dest)
    targets = (["retina", "brain", "spheroid_masks", "scratch"] if a.which == "all"
               else [a.which])
    for t in targets:
        print(f"[{t}]")
        download(t, dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
