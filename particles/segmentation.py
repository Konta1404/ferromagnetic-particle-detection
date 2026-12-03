"""Instance segmentation of copper particles in a cross-section micrograph.

Pipeline
--------
1. *Feature image* - Lab lightness plus weighted redness, blurred and
   normalised to 0..255, so copper is bright and insulation dark.
2. *Foreground mask* - per-image Otsu threshold (plus offset), small specks
   removed and small dark pits filled.
3. *Seeds* - thin dark cracks are removed with a black-hat filter, then the
   remaining "core" is opened so that narrow necks between touching
   particles break. Seeds are the large core fragments plus h-maxima of the
   core's distance transform.
4. *Growing* - seeds are grown over the mask with an image foresting
   transform whose step cost is the change of ``-distance - w*brightness``,
   so neighbouring regions meet on dark cracks / brightness edges.
5. *Merging* - adjacent regions separated by a long, bright border (i.e. no
   real crack) are merged back, which undoes over-splitting of large grains.
6. *Shape refinement* (:mod:`particles.refinement`) - compound regions are
   cut between deep concavities or at distance maxima, and fragments are
   merged, whenever that makes the regions fill their minimum-area
   rectangles better.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi

from .config import DEFAULT_PARAMS, Params
from .refinement import (merge_rectangular_pairs, split_at_concavities,
                         split_non_rectangular)
from .morphology import (EIGHT_CONNECTED, binary_open, compact_labels, disk,
                         fill_small_holes, h_maxima, reconstruct_by_dilation,
                         region_adjacency)

# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------

def particle_feature(image_bgr: np.ndarray, params: Params = DEFAULT_PARAMS) -> np.ndarray:
    """8-bit image in which copper is bright and insulation is dark."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    feature = lab[..., 0] + params.redness_weight * (lab[..., 1] - 128.0)
    if params.blur_sigma > 0:
        feature = cv2.GaussianBlur(feature, (0, 0), params.blur_sigma)
    low, high = np.percentile(feature, [0.5, 99.5])
    if high - low < params.min_feature_range:
        # nothing but insulation (or a blank frame): do not stretch noise
        return np.zeros(feature.shape, np.uint8)
    scaled = (feature - low) / max(high - low, 1e-6) * 255.0
    return np.clip(scaled, 0, 255).astype(np.uint8)


def foreground_mask(feature: np.ndarray, params: Params = DEFAULT_PARAMS) -> np.ndarray:
    otsu, _ = cv2.threshold(feature, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = feature > otsu + params.threshold_offset
    mask = binary_open(mask, params.mask_open_radius)
    return fill_small_holes(mask, params.max_hole_area)


def crack_map(feature: np.ndarray, params: Params = DEFAULT_PARAMS) -> np.ndarray:
    """Thin structures noticeably darker than their surroundings."""
    if params.crack_strength <= 0:
        return np.zeros(feature.shape, dtype=bool)
    black_hat = cv2.morphologyEx(feature, cv2.MORPH_BLACKHAT, disk(params.crack_radius))
    return black_hat > params.crack_strength


def watershed_seeds(mask: np.ndarray, core: np.ndarray, params: Params = DEFAULT_PARAMS) -> np.ndarray:
    """Integer seed image; every connected component of ``mask`` gets >= 1 seed."""
    core_dist = cv2.distanceTransform(core.astype(np.uint8), cv2.DIST_L2, 5)
    seeds, count = ndi.label(h_maxima(core_dist, params.seed_h) & core, EIGHT_CONNECTED)

    def add_seeds_for_unseeded(components: np.ndarray, n_components: int,
                               distance: np.ndarray, min_area: int) -> None:
        nonlocal count
        seeded = np.zeros(n_components + 1, dtype=bool)
        seeded[np.unique(components[seeds > 0])] = True
        missing = np.flatnonzero(~seeded[1:]) + 1
        if min_area > 0 and missing.size:
            sizes = ndi.sum_labels(np.ones_like(components), components, missing)
            missing = missing[sizes >= min_area]
        if missing.size == 0:
            return
        for y, x in ndi.maximum_position(distance, components, missing):
            count += 1
            seeds[y, x] = count

    # large core fragments that have no distance maximum of their own
    core_cc, n_core = ndi.label(core, EIGHT_CONNECTED)
    add_seeds_for_unseeded(core_cc, n_core, core_dist, params.min_core_area)
    # every remaining foreground blob must be represented as well
    mask_cc, n_mask = ndi.label(mask, EIGHT_CONNECTED)
    mask_dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    add_seeds_for_unseeded(mask_cc, n_mask, mask_dist, 0)
    return seeds.astype(np.int32)


def flood(seeds: np.ndarray, mask: np.ndarray, distance: np.ndarray,
          feature: np.ndarray, params: Params = DEFAULT_PARAMS) -> np.ndarray:
    """Grow the seeds over the mask (image foresting transform).

    ``scipy.ndimage.watershed_ift`` charges each step between neighbouring
    pixels by the *difference* of their relief values and gives every pixel
    to the seed it can reach with the smallest worst step. The relief is
    ``-distance - w * brightness``: the distance term has a unit slope
    everywhere, so the decisive steps are abrupt brightness changes - seeds
    meet on dark cracks and edges between particles rather than inside one.
    """
    relief = -distance.astype(np.float32)
    relief -= params.relief_intensity_weight * feature.astype(np.float32) / 255.0
    relief -= relief.min()
    cost = np.clip(relief * 50.0, 0, 65000).astype(np.uint16)
    cost[~mask] = np.iinfo(np.uint16).max  # crossing background is never cheaper
    labels = ndi.watershed_ift(cost, seeds)
    labels[~mask] = 0
    return labels.astype(np.int32)


def merge_regions(labels: np.ndarray, feature: np.ndarray, params: Params = DEFAULT_PARAMS) -> np.ndarray:
    """Merge neighbours that touch along a wide border without a dark crack."""
    feature = feature.astype(np.float32)
    for _ in range(params.merge_rounds):
        n = int(labels.max())
        if n < 2:
            break
        pairs, contact, border_value = region_adjacency(labels, feature)
        if len(pairs) == 0:
            break
        index = np.arange(1, n + 1)
        mean_value = np.zeros(n + 1)
        mean_value[1:] = ndi.mean(feature, labels, index)

        # inscribed radius of each region, measured to its own outline
        outline = np.zeros(labels.shape, dtype=bool)
        horizontal = labels[:, :-1] != labels[:, 1:]
        vertical = labels[:-1, :] != labels[1:, :]
        outline[:, :-1] |= horizontal
        outline[:, 1:] |= horizontal
        outline[:-1, :] |= vertical
        outline[1:, :] |= vertical
        inner = cv2.distanceTransform((~outline & (labels > 0)).astype(np.uint8), cv2.DIST_L2, 3)
        radius = np.zeros(n + 1)
        radius[1:] = ndi.maximum(inner, labels, index)

        a, b = pairs[:, 0], pairs[:, 1]
        smaller_diameter = 2 * np.maximum(np.minimum(radius[a], radius[b]), 1)
        neck = contact / smaller_diameter
        contrast = np.minimum(mean_value[a], mean_value[b]) - border_value
        candidates = np.flatnonzero((neck > params.merge_neck_ratio)
                                    & (contrast < params.merge_max_contrast))
        if candidates.size == 0:
            break

        parent = np.arange(n + 1)
        used = np.zeros(n + 1, dtype=bool)
        for k in candidates[np.argsort(-neck[candidates], kind="stable")]:
            x, y = a[k], b[k]
            if used[x] or used[y]:
                continue  # one merge per region per round keeps decisions local
            used[x] = used[y] = True
            parent[y] = x
        labels = compact_labels(parent[labels])
    return labels


def segment_particles(image_bgr: np.ndarray, params: Params = DEFAULT_PARAMS) -> np.ndarray:
    """Label image (0 = background, 1..N = particles) for a BGR micrograph."""
    if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("expected a 3-channel BGR image")
    feature = particle_feature(image_bgr, params)
    mask = foreground_mask(feature, params)
    core = binary_open(mask & ~crack_map(feature, params), params.core_open_radius)
    seeds = watershed_seeds(mask, core, params)
    core_dist = cv2.distanceTransform(core.astype(np.uint8), cv2.DIST_L2, 5)
    labels = flood(seeds, mask, core_dist, feature, params)
    if params.merge_rounds > 0:
        labels = merge_regions(labels, feature, params)
    labels = split_at_concavities(labels, params)
    labels = merge_rectangular_pairs(labels, feature, params)
    labels = split_non_rectangular(labels, feature, params)
    return labels
