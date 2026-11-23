"""Visual QC: segment a few timepoints for the lowest and highest dose wells
and save an overlay panel so we can eyeball segmentation quality before scaling.
"""
from __future__ import annotations
import zipfile
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import DATA_ZIP, RESULTS, read_gray, parse_name
from segment import wound_mask

WELLS = ["B08", "G08"]          # dose 0 vs dose 6
TPS = [0, 8, 16, 24]            # spread across the timelapse


def find(zf, well, t):
    for n in zf.namelist():
        m = parse_name(n)
        if m and m["well"] == well and m["timepoint"] == t:
            return n
    return None


def main():
    fig, axes = plt.subplots(len(WELLS), len(TPS), figsize=(4 * len(TPS), 4 * len(WELLS)))
    with zipfile.ZipFile(DATA_ZIP) as zf:
        for i, well in enumerate(WELLS):
            for j, t in enumerate(TPS):
                name = find(zf, well, t)
                img = read_gray(zf, name, downsample=2)
                mask, frac, _ = wound_mask(img)
                ax = axes[i, j]
                lo, hi = np.percentile(img, 1), np.percentile(img, 99.5)
                ax.imshow(np.clip((img - lo) / (hi - lo + 1e-6), 0, 1), cmap="gray")
                ax.contour(mask, levels=[0.5], colors="r", linewidths=0.8)
                ax.set_title(f"{well} t{t:02d}  wound={frac*100:.1f}%", fontsize=9)
                ax.axis("off")
    fig.suptitle("Wound segmentation QC (red = detected open wound)", fontsize=12)
    fig.tight_layout()
    out = RESULTS / "qc_segmentation.png"
    fig.savefig(out, dpi=110)
    print("saved", out)


if __name__ == "__main__":
    main()
