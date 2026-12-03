"""Turning a label image into oriented bounding boxes (one CSV row each)."""

from __future__ import annotations

from dataclasses import astuple, dataclass

import cv2
import numpy as np
from scipy import ndimage as ndi

from .config import DEFAULT_PARAMS, Params


@dataclass(frozen=True)
class Particle:
    centroid_x: float
    centroid_y: float
    area_px: int
    major_axis_px: float
    minor_axis_px: float
    orientation_deg: float

    def as_row(self) -> tuple:
        return astuple(self)


def oriented_box(points_xy: np.ndarray) -> tuple[float, float, float, float, float]:
    """Minimum-area rectangle of a point set in the CSV convention.

    Returns ``(cx, cy, major, minor, angle)`` where ``angle`` is the direction
    of the major side, measured from +x toward +y (image rows grow downward),
    normalised to [0, 180).
    """
    (cx, cy), (width, height), angle = cv2.minAreaRect(points_xy.astype(np.float32))
    if width < height:
        width, height = height, width
        angle += 90.0
    angle %= 180.0
    if angle >= 180.0 - 1e-9:  # guard against -0.0 / rounding to 180
        angle = 0.0
    return float(cx), float(cy), float(width), float(height), float(angle)


def _outline_pixels(region: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Pixel coordinates the box is fitted to (optionally smoothed region)."""
    if sigma > 0:
        pad = int(3 * sigma) + 1
        blurred = cv2.GaussianBlur(np.pad(region, pad).astype(np.float32), (0, 0), sigma)
        ys, xs = np.nonzero(blurred > 0.5)
        if xs.size >= 3:
            return ys - pad, xs - pad
    return np.nonzero(region)


def particles_from_labels(labels: np.ndarray, params: Params = DEFAULT_PARAMS) -> list[Particle]:
    """One :class:`Particle` per connected piece of every label."""
    particles: list[Particle] = []
    for label, window in enumerate(ndi.find_objects(labels), start=1):
        if window is None:
            continue
        pieces, count = ndi.label(labels[window] == label)
        for piece in range(1, count + 1):
            region = pieces == piece
            area = int(region.sum())
            if area < params.min_area:
                continue
            ys, xs = _outline_pixels(region, params.box_smoothing_sigma)
            points = np.column_stack([xs + window[1].start, ys + window[0].start])
            cx, cy, major, minor, angle = oriented_box(points)
            particles.append(Particle(
                centroid_x=cx, centroid_y=cy, area_px=int(area),
                major_axis_px=major + params.box_padding,
                minor_axis_px=minor + params.box_padding,
                orientation_deg=angle,
            ))
    return particles
