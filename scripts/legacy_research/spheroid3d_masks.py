"""Ground the morphology features in the actual segmentation masks.

1. Validation: recompute projected area from each binary MIP mask and compare to
   the published 'Area' feature (pixel coefficient 0.17486631 um/px).
2. Visual: montage of control-vs-dox spheroid masks at 96h per cell line, to
   eyeball the "size shrinks, shape preserved" result.
"""
from __future__ import annotations
import io
import re
import zipfile
import numpy as np
import pandas as pd
import tifffile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS, MODEL_CELLLINE
from spheroid3d_morpho import load

MASK_ZIP = r"E:/3Dorganoid/data/spheroid3D_features/MIP_masks.zip"
UM_PER_PX = 0.17486631


def read_mask(zf, name):
    return tifffile.imread(io.BytesIO(zf.read(name))) > 0


def main():
    feats = load()
    feats["key"] = feats["MaskName"].str.replace(".tiff", "", regex=False)

    rows = []
    masks = {}
    with zipfile.ZipFile(MASK_ZIP) as zf:
        for n in zf.namelist():
            if not n.lower().endswith((".tif", ".tiff")):
                continue
            key = re.sub(r".*/", "", n).replace(".tiff", "")
            m = read_mask(zf, n)
            masks[key] = m
            rows.append({"key": key, "mask_area_um2": m.sum() * UM_PER_PX ** 2})
    md = pd.DataFrame(rows)
    merged = feats.merge(md, on="key")

    # ---- validation scatter ----
    r = np.corrcoef(merged["Area"], merged["mask_area_um2"])[0, 1]
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(merged["Area"], merged["mask_area_um2"], s=25, alpha=.7)
    lim = [0, max(merged["Area"].max(), merged["mask_area_um2"].max()) * 1.05]
    ax.plot(lim, lim, "k--", lw=1, label="y=x")
    ax.set_xlabel("published Area (um^2)"); ax.set_ylabel("recomputed from mask (um^2)")
    ax.set_title(f"Pipeline validation: mask area vs feature\nPearson r = {r:.4f}")
    ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(RESULTS / "spheroid3d_mask_validation.png", dpi=600)

    # ---- montage: 96h, 3 control + 3 dox per cell line ----
    models = sorted(feats.model.unique())
    fig, axes = plt.subplots(len(models), 6, figsize=(13, 7))
    for i, mdl in enumerate(models):
        for treat, base in [("control", 0), ("dox", 3)]:
            sel = feats[(feats.model == mdl) & (feats.treatment == treat)
                        & (feats.time_h == 96)].sort_values("MaskName")
            for j in range(3):
                ax = axes[i, base + j]
                key = sel.iloc[j]["key"]
                ax.imshow(masks[key], cmap="gray")
                a = sel.iloc[j]["Area"]
                ax.set_title(f"{treat[:4]} {a/1000:.0f}k", fontsize=8,
                             color="tab:blue" if treat == "control" else "tab:red")
                ax.axis("off")
        axes[i, 0].text(-0.3, 0.5, MODEL_CELLLINE[mdl].split()[0], rotation=90,
                        transform=axes[i, 0].transAxes, va="center", fontsize=11, weight="bold")
    fig.suptitle("Spheroid masks at 96h  |  left 3 = control, right 3 = doxorubicin "
                 "(title = projected area, x1000 um^2)")
    fig.tight_layout(); fig.savefig(RESULTS / "spheroid3d_mask_montage.png", dpi=600)

    print(f"mask-vs-feature area Pearson r = {r:.4f}  (n={len(merged)})")
    print("saved spheroid3d_mask_validation.png, spheroid3d_mask_montage.png")


if __name__ == "__main__":
    main()
