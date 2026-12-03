"""Morphology and label-image helpers shared by the pipeline stages."""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi

EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)


def disk(radius: int) -> np.ndarray:
    """Elliptical structuring element of the given radius."""
    size = 2 * int(radius) + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def binary_open(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, disk(radius)) > 0


def fill_small_holes(mask: np.ndarray, max_area: int) -> np.ndarray:
    """Fill background holes enclosed by the mask that are smaller than max_area."""
    if max_area <= 0:
        return mask
    holes = ndi.binary_fill_holes(mask) & ~mask
    labels, count = ndi.label(holes)
    if count == 0:
        return mask
    sizes = ndi.sum_labels(holes, labels, np.arange(1, count + 1))
    small = np.flatnonzero(sizes < max_area) + 1
    return mask | np.isin(labels, small)


def _reconstruct_window(marker: np.ndarray, mask: np.ndarray) -> np.ndarray:
    kernel = np.ones((3, 3), np.uint8)
    current = np.minimum(marker, mask)
    while True:
        grown = np.minimum(cv2.dilate(current, kernel), mask)
        if np.array_equal(grown, current):
            return current
        current = grown


def reconstruct_by_dilation(marker: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Grayscale morphological reconstruction of ``marker`` under ``mask``.

    Plain iterated geodesic dilation needs as many full-image passes as the
    longest propagation path. Values can only spread inside the support of
    ``mask`` (> 0), so each 8-connected part of the support is reconstructed
    in its own small window, which is identical but much faster.
    """
    marker = np.minimum(marker, mask)
    result = np.zeros_like(mask)
    parts, count = ndi.label(mask > 0, EIGHT_CONNECTED)
    for index, window in enumerate(ndi.find_objects(parts), start=1):
        if window is None:
            continue
        inside = parts[window] == index
        local_mask = np.where(inside, mask[window], 0)
        local_marker = np.where(inside, marker[window], 0)
        local = _reconstruct_window(local_marker, local_mask)
        result[window][inside] = local[inside]
    return result


def h_maxima(image: np.ndarray, h: float) -> np.ndarray:
    """Boolean map of the regional maxima whose dynamic is at least h.

    Peaks are first flattened by h (reconstruction of ``image - h`` under
    ``image``); the regional maxima of that result are connected plateaus,
    one per significant peak, even when the original peak is a ridge.
    """
    image = image.astype(np.float32)
    domes = reconstruct_by_dilation(np.maximum(image - h, 0), image)
    eps = 1e-3
    lowered = reconstruct_by_dilation(np.maximum(domes - eps, 0), domes)
    return ((domes - lowered) > eps / 2) & (domes > 0)


def region_adjacency(labels: np.ndarray, feature: np.ndarray):
    """Adjacent label pairs, border length and mean border intensity."""
    first, second, values = [], [], []
    for a, b, fa, fb in ((labels[:, :-1], labels[:, 1:], feature[:, :-1], feature[:, 1:]),
                         (labels[:-1, :], labels[1:, :], feature[:-1, :], feature[1:, :])):
        border = (a != b) & (a > 0) & (b > 0)
        la, lb = a[border], b[border]
        first.append(np.minimum(la, lb))
        second.append(np.maximum(la, lb))
        values.append(np.minimum(fa[border], fb[border]).astype(np.float64))
    first, second, values = map(np.concatenate, (first, second, values))
    if first.size == 0:
        return np.zeros((0, 2), np.int64), np.zeros(0), np.zeros(0)
    base = np.int64(labels.max()) + 1
    code = first.astype(np.int64) * base + second
    unique, inverse, counts = np.unique(code, return_inverse=True, return_counts=True)
    mean_value = np.bincount(inverse, values) / counts
    return np.stack([unique // base, unique % base], axis=1), counts, mean_value


def compact_labels(labels: np.ndarray) -> np.ndarray:
    """Renumber labels to 1..N (0 stays background)."""
    unique, inverse = np.unique(labels, return_inverse=True)
    compact = inverse.reshape(labels.shape).astype(np.int32)
    return compact if unique[0] == 0 else compact + 1
