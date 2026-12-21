"""Shared utilities for the scratch-assay wound-closure dynamics prototype.

Dataset: data/3tumorZstacked3D/32347062.zip
Actually the HUVEC + Hypoxia-secretome subset of a Linear Wound Healing Scratch
Assay (Bari group). Despite the folder name it is 2D RGB timelapse, NOT 3D.

Layout (confirmed by inspecting the archive listing):
  filename  i00_w<ROW><COL>_t<NN>.tif
  rows  B..G  -> secretome dose (mg/ml)
  cols  08/09/10 -> biological replicate
  t     00..24  -> timepoint (25 frames)
"""
from __future__ import annotations
import io
import os
import re
import zipfile
from pathlib import Path

import numpy as np
import tifffile

# Repository root = two levels above scripts/analysis/. Override the data and
# results locations with ORGANOTWIN_DATA / ORGANOTWIN_RESULTS if the archives
# live elsewhere (expected layout: see scripts/analysis/README.md).
ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("ORGANOTWIN_DATA", ROOT / "data_external"))
RESULTS = Path(os.environ.get("ORGANOTWIN_RESULTS", ROOT / "results"))
RESULTS.mkdir(parents=True, exist_ok=True)
DATA_ZIP = DATA / "3tumorZstacked3D" / "32347062.zip"

# row letter -> Hypoxia secretome dose in mg/ml (from data README)
ROW_DOSE = {"B": 0.0, "C": 0.25, "D": 0.75, "E": 1.5, "F": 3.0, "G": 6.0}

CELL_LINE = "HUVEC"
TREATMENT = "Hypoxia-secretome"

# 3D spheroid dataset (figshare c.7357135) model-code -> tumour cell line.
# Verified from per-cell-line article filenames: T-47D files are named "A_*",
# A375 files "B_*"/"B+_*", MG-63 files "C_*".
MODEL_CELLLINE = {
    "A": "T-47D (breast)",
    "B": "A375 (melanoma)",
    "C": "MG-63 (osteosarcoma)",
}

_FN = re.compile(r"i(\d+)_w([A-G])(\d+)_t(\d+)\.tif$", re.IGNORECASE)


def parse_name(name: str):
    """Return dict of metadata for a tif filename, or None if it doesn't match."""
    m = _FN.search(name)
    if not m:
        return None
    img, row, col, t = m.groups()
    return {
        "file": name,
        "image": int(img),
        "well": f"{row}{int(col):02d}",
        "row": row,
        "col": int(col),
        "dose_mg_ml": ROW_DOSE.get(row, np.nan),
        "replicate": int(col),
        "timepoint": int(t),
        "cell_line": CELL_LINE,
        "treatment": TREATMENT,
    }


def list_inventory():
    """Parse the zip listing into a list of metadata dicts (no extraction)."""
    rows = []
    with zipfile.ZipFile(DATA_ZIP) as z:
        for n in z.namelist():
            meta = parse_name(n)
            if meta:
                rows.append(meta)
    rows.sort(key=lambda r: (r["row"], r["col"], r["timepoint"]))
    return rows


def read_gray(zf: zipfile.ZipFile, name: str, downsample: int = 4) -> np.ndarray:
    """Stream a tif out of the open zip and return a downsampled float gray image."""
    raw = zf.read(name)
    arr = tifffile.imread(io.BytesIO(raw))
    if arr.ndim == 3 and arr.shape[-1] in (3, 4):
        arr = arr[..., :3].mean(axis=-1)
    arr = arr.astype(np.float32)
    if downsample > 1:
        arr = arr[::downsample, ::downsample]
    return arr
