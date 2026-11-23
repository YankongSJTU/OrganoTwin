"""Measure wound / cell-free fraction for every well and timepoint.

Streams each tif from the zip (no bulk extraction), segments the open wound
inside the well ROI, and writes a tidy long-format CSV:
    well, row, dose_mg_ml, replicate, timepoint, wound_frac, coverage
"""
from __future__ import annotations
import time
import zipfile
import pandas as pd

from common import DATA_ZIP, RESULTS, list_inventory, read_gray
from segment import wound_mask

DOWNSAMPLE = 2


def main():
    inv = list_inventory()
    rows = []
    t0 = time.time()
    with zipfile.ZipFile(DATA_ZIP) as zf:
        for k, meta in enumerate(inv, 1):
            img = read_gray(zf, meta["file"], downsample=DOWNSAMPLE)
            _, frac, _ = wound_mask(img)
            rows.append({
                "well": meta["well"], "row": meta["row"],
                "dose_mg_ml": meta["dose_mg_ml"], "replicate": meta["replicate"],
                "timepoint": meta["timepoint"],
                "wound_frac": frac, "coverage": 1.0 - frac,
            })
            if k % 25 == 0:
                print(f"  {k}/{len(inv)}  ({time.time()-t0:.0f}s)  last={meta['well']} t{meta['timepoint']}")
    df = pd.DataFrame(rows).sort_values(["dose_mg_ml", "replicate", "timepoint"])
    out = RESULTS / "wound_timeseries.csv"
    df.to_csv(out, index=False)
    print("saved", out, df.shape)


if __name__ == "__main__":
    main()
