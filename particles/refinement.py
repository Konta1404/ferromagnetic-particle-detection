"""Shape-based refinement of a particle label image.

Manually annotated particles are compact: their area fills ~70 % of their
minimum-area rectangle. Watershed regions that fill their rectangle much
worse usually are two particles stuck together, and two neighbouring regions
whose union fills its rectangle better than each part are usually one
particle cut in two. The steps here use that "rectangularity" (fill ratio)
to decide on splits and merges; a change is kept only when it makes the
area-weighted fill ratio clearly better.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi

from .config import DEFAULT_PARAMS, Params
from .morphology import EIGHT_CONNECTED, compact_labels, h_maxima, region_adjacency


# ---------------------------------------------------------------------------
# rectangularity
# ---------------------------------------------------------------------------

def _rect_area(points: np.ndarray) -> float:
    (_, _), (width, height), _ = cv2.minAreaRect(points.astype(np.float32))
    return max((width + 1.0) * (height + 1.0), 1.0)


def fill_ratio(region: np.ndarray) -> float:
    """Pixel count of a boolean region divided by its min-area rectangle."""
    contours, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    return float(region.sum()) / _rect_area(np.concatenate(contours).reshape(-1, 2))


def weighted_fill_ratio(labels: np.ndarray, count: int) -> float:
    """Area-weighted mean fill ratio of labels 1..count."""
    total = weighted = 0.0
    for label in range(1, count + 1):
        region = labels == label
        area = float(region.sum())
        if area:
            weighted += area * fill_ratio(region)
            total += area
    return weighted / max(total, 1.0)


def _relabel(labels: np.ndarray) -> tuple[np.ndarray, int]:
    """Renumber to 1..N keeping 0 as background; returns (labels, N)."""
    relabelled = compact_labels(labels)
    return relabelled, int(relabelled.max())


def _apply_split(labels: np.ndarray, window, pieces: np.ndarray, count: int,
                 next_label: int) -> int:
    """Pieces 2..count of a split region get fresh labels; piece 1 keeps its own."""
    view = labels[window]
    for piece in range(2, count + 1):
        view[pieces == piece] = next_label
        next_label += 1
    return next_label


# ---------------------------------------------------------------------------
# 1. cutting between two deep concavities
# ---------------------------------------------------------------------------

def _best_concavity_cut(region: np.ndarray, params: Params):
    """Straight cut joining two deep convexity defects, or None.

    A cut is scored by (depth_1 + depth_2) / length: deep notches close to
    each other are the classic signature of two touching blobs.
    """
    contours, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 10:
        return None
    hull = cv2.convexHull(contour, returnPoints=False)
    try:
        defects = cv2.convexityDefects(contour, hull)
    except cv2.error:  # self-intersecting contours are rejected by OpenCV
        return None
    if defects is None:
        return None
    defects = defects.reshape(-1, 4)
    min_depth = max(params.concavity_min_depth,
                    params.concavity_relative_depth * np.sqrt(region.sum()))
    defects = defects[defects[:, 3] / 256.0 > min_depth]
    if len(defects) < 2:
        return None

    points = contour[defects[:, 2], 0, :].astype(np.float32)
    depths = defects[:, 3] / 256.0
    best = None
    for i in range(len(defects)):
        for j in range(i + 1, len(defects)):
            p, q = points[i], points[j]
            length = float(np.hypot(*(p - q)))
            if length < 2:
                continue
            score = (depths[i] + depths[j]) / length
            if score < params.concavity_min_score:
                continue
            samples = int(length) + 2
            xs = np.clip(np.linspace(p[0], q[0], samples).round().astype(int), 0, region.shape[1] - 1)
            ys = np.clip(np.linspace(p[1], q[1], samples).round().astype(int), 0, region.shape[0] - 1)
            if region[ys, xs].mean() < params.concavity_min_inside:
                continue  # the cut must run through the particle, not around it
            if best is None or score > best[0]:
                best = (score, p, q)
    return best


def _cut_region(region: np.ndarray, params: Params):
    cut = _best_concavity_cut(region, params)
    if cut is None:
        return None
    _, p, q = cut
    canvas = region.astype(np.uint8)
    cv2.line(canvas, tuple(int(v) for v in p.round()), tuple(int(v) for v in q.round()), 0, 2)
    pieces, count = ndi.label(canvas > 0)
    if count < 2:
        return None
    sizes = np.bincount(pieces.ravel())[1:]
    keep = np.flatnonzero(sizes >= params.concavity_min_part * region.sum()) + 1
    if len(keep) < 2:
        return None
    seeds = np.where(np.isin(pieces, keep), pieces, 0)
    # pixels of the cut line and dropped crumbs go to the nearest kept piece
    _, (rows, cols) = ndi.distance_transform_edt(seeds == 0, return_indices=True)
    return _relabel(np.where(region, seeds[rows, cols], 0))


def split_at_concavities(labels: np.ndarray, params: Params = DEFAULT_PARAMS) -> np.ndarray:
    labels = labels.copy()
    next_label = int(labels.max()) + 1
    for _ in range(params.concavity_rounds):
        changed = False
        for label, window in enumerate(ndi.find_objects(labels), start=1):
            if window is None:
                continue
            region = labels[window] == label
            if region.sum() < params.concavity_min_area:
                continue
            before = fill_ratio(region)
            if before >= params.concavity_max_fill:
                continue
            result = _cut_region(np.pad(region, 1), params)
            if result is None:
                continue
            pieces, count = result
            pieces = pieces[1:-1, 1:-1]
            if weighted_fill_ratio(pieces, count) - before < params.concavity_min_gain:
                continue
            next_label = _apply_split(labels, window, pieces, count, next_label)
            changed = True
        if not changed:
            break
    return labels


# ---------------------------------------------------------------------------
# 2. merging neighbours whose union is more rectangular
# ---------------------------------------------------------------------------

def _region_hulls(labels: np.ndarray):
    count = int(labels.max())
    hulls: list = [None] * (count + 1)
    areas = np.zeros(count + 1)
    for label, window in enumerate(ndi.find_objects(labels), start=1):
        if window is None:
            continue
        region = (labels[window] == label).astype(np.uint8)
        areas[label] = region.sum()
        contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        points = np.concatenate(contours).reshape(-1, 2) + [window[1].start, window[0].start]
        hulls[label] = cv2.convexHull(points.astype(np.float32)).reshape(-1, 2)
    return hulls, areas


def merge_rectangular_pairs(labels: np.ndarray, feature: np.ndarray,
                            params: Params = DEFAULT_PARAMS) -> np.ndarray:
    feature = feature.astype(np.float32)
    for _ in range(params.rect_merge_rounds):
        count = int(labels.max())
        pairs, contact, border_value = region_adjacency(labels, feature)
        if len(pairs) == 0:
            break
        hulls, areas = _region_hulls(labels)
        mean_value = np.zeros(count + 1)
        mean_value[1:] = ndi.mean(feature, labels, np.arange(1, count + 1))
        fill = np.zeros(count + 1)
        for label in range(1, count + 1):
            if hulls[label] is not None:
                fill[label] = areas[label] / _rect_area(hulls[label])

        candidates = []
        for k, (a, b) in enumerate(pairs):
            if contact[k] < params.rect_merge_min_contact:
                continue
            if min(areas[a], areas[b]) < params.rect_merge_min_area:
                continue
            if min(mean_value[a], mean_value[b]) - border_value[k] > params.rect_merge_max_contrast:
                continue  # a dark crack separates them
            union_fill = (areas[a] + areas[b]) / _rect_area(np.concatenate([hulls[a], hulls[b]]))
            parts_fill = (areas[a] * fill[a] + areas[b] * fill[b]) / (areas[a] + areas[b])
            if union_fill > parts_fill and union_fill > params.rect_merge_min_fill:
                candidates.append((union_fill - parts_fill, a, b))
        if not candidates:
            break
        candidates.sort(reverse=True)
        parent = np.arange(count + 1)
        used = np.zeros(count + 1, dtype=bool)
        for _, a, b in candidates:
            if used[a] or used[b]:
                continue
            used[a] = used[b] = True
            parent[b] = a
        labels = compact_labels(parent[labels])
    return labels


# ---------------------------------------------------------------------------
# 3. splitting poorly rectangular regions at distance-transform maxima
# ---------------------------------------------------------------------------

def _split_at_maxima(region: np.ndarray, feature: np.ndarray, params: Params):
    distance = cv2.distanceTransform(np.pad(region, 1).astype(np.uint8),
                                     cv2.DIST_L2, 5)[1:-1, 1:-1]
    before = fill_ratio(region)
    min_part = params.rect_split_min_part * region.sum()
    relief = -distance - params.relief_intensity_weight * feature / 255.0
    relief -= relief.min()
    cost = np.clip(relief * 50.0, 0, 65000).astype(np.uint16)
    cost[~region] = np.iinfo(np.uint16).max
    best = None
    for h in params.rect_split_h_values:
        seeds, count = ndi.label(h_maxima(distance, h) & region, EIGHT_CONNECTED)
        if count < 2:
            continue
        pieces = ndi.watershed_ift(cost, seeds.astype(np.int32))
        pieces[~region] = 0
        pieces, count = _relabel(pieces)
        if count < 2 or np.bincount(pieces.ravel())[1:].min() < min_part:
            continue
        after = weighted_fill_ratio(pieces, count)
        if after - before > params.rect_split_min_gain and (best is None or after > best[0]):
            best = (after, pieces, count)
    return None if best is None else best[1:]


def split_non_rectangular(labels: np.ndarray, feature: np.ndarray,
                          params: Params = DEFAULT_PARAMS) -> np.ndarray:
    labels = labels.copy()
    next_label = int(labels.max()) + 1
    for _ in range(params.rect_split_rounds):
        changed = False
        for label, window in enumerate(ndi.find_objects(labels), start=1):
            if window is None:
                continue
            region = labels[window] == label
            if region.sum() < params.rect_split_min_area:
                continue
            if fill_ratio(region) >= params.rect_split_max_fill:
                continue
            result = _split_at_maxima(region, feature[window].astype(np.float32), params)
            if result is None:
                continue
            pieces, count = result
            next_label = _apply_split(labels, window, pieces, count, next_label)
            changed = True
        if not changed:
            break
    return labels
