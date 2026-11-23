"""Texture-based wound (scratch gap) segmentation, restricted to the well ROI.

These are dark brightfield images: confluent (high-texture) cells inside a
circular well, with a smooth low-texture vertical scratch wound down the middle.
Everything outside the well is ~0 (also low texture), so we must first find the
circular well ROI and only segment the wound inside it.
"""
from __future__ import annotations
import numpy as np
from scipy.ndimage import uniform_filter, binary_fill_holes
from skimage.filters import threshold_otsu
from skimage.morphology import (
    remove_small_objects, remove_small_holes, binary_opening, binary_erosion, disk
)
from skimage.measure import label


def local_std(img: np.ndarray, win: int = 15) -> np.ndarray:
    mean = uniform_filter(img, win)
    sq = uniform_filter(img * img, win)
    var = np.clip(sq - mean * mean, 0, None)
    return np.sqrt(var)


def well_roi(img: np.ndarray, erode_px: int = 12) -> np.ndarray:
    """Largest filled bright disk = the well interior (drops black exterior)."""
    sm = uniform_filter(img, 25)
    fg = sm > max(2.0, 0.25 * np.median(sm[sm > 0]))
    fg = binary_fill_holes(fg)
    lab = label(fg)
    if lab.max() == 0:
        return np.ones_like(img, bool)
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    roi = lab == sizes.argmax()
    roi = binary_fill_holes(roi)
    if erode_px:
        roi = binary_erosion(roi, disk(erode_px))  # drop the bright ring edge
    return roi


def illum_normalize(img: np.ndarray, bg_win: int = 61) -> np.ndarray:
    """Flatten uneven illumination by dividing out a large-window local mean."""
    bg = uniform_filter(img, bg_win)
    return img / (bg + 1e-3)


def wound_mask(img: np.ndarray, win: int = 15, min_frac: float = 0.003):
    """Return (mask, wound_fraction_of_well, texture). mask=True where wound."""
    roi = well_roi(img)
    norm = illum_normalize(img) * roi
    # texture density: local std, then averaged over a larger neighborhood so a
    # cell-free wound region reads as consistently low (vs dark gaps between cells)
    tex = uniform_filter(local_std(norm, win), 41)
    inside = tex[roi]
    if inside.size == 0:
        return np.zeros_like(img, bool), 0.0, tex
    thr = threshold_otsu(inside)
    wound = (tex < thr) & roi  # low texture inside well = open wound
    n = img.size
    min_size = max(64, int(min_frac * n))
    wound = remove_small_objects(wound, min_size=min_size)
    wound = remove_small_holes(wound, area_threshold=min_size)
    wound = binary_opening(wound, disk(2)) & roi
    frac = wound.sum() / max(roi.sum(), 1)
    return wound, float(frac), tex
