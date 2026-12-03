"""Unit and integration tests: python -m pytest -q"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import grade  # noqa: E402
from particles import DEFAULT_PARAMS, detect_particles, particles_from_labels  # noqa: E402
from particles.geometry import Particle, oriented_box  # noqa: E402
from particles.io import CSV_COLUMNS, write_particles_csv  # noqa: E402
from particles.morphology import (  # noqa: E402
    _reconstruct_window, fill_small_holes, h_maxima, reconstruct_by_dilation)
from scipy import ndimage as ndi  # noqa: E402

COPPER = (120, 150, 225)      # BGR, bright reddish
INSULATION = (40, 55, 45)     # BGR, dark grey-green


def synthetic_scene(shape=(400, 600)) -> np.ndarray:
    """Dark background with copper-coloured shapes and mild noise."""
    rng = np.random.default_rng(0)
    image = np.empty((*shape, 3), np.uint8)
    image[:] = INSULATION
    return image, rng


def add_noise(image, rng, sigma=4.0):
    noisy = image.astype(np.float32) + rng.normal(0, sigma, image.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("angle", [0, 15, 30, 45, 60, 89, 90, 120, 179])
def test_oriented_box_recovers_rotated_rectangle(angle):
    mask = np.zeros((300, 300), np.uint8)
    corners = cv2.boxPoints(((150, 150), (120, 40), angle))
    cv2.fillPoly(mask, [np.round(corners).astype(np.int32)], 1)
    ys, xs = np.nonzero(mask)
    cx, cy, major, minor, got = oriented_box(np.column_stack([xs, ys]))
    assert major >= minor
    assert 0.0 <= got < 180.0
    assert abs(cx - 150) < 1.5 and abs(cy - 150) < 1.5
    assert abs(major - 120) < 3 and abs(minor - 40) < 3
    diff = (got - angle + 90) % 180 - 90
    assert abs(diff) < 2.0


def test_orientation_follows_image_axes():
    """A bar going right-and-down has an angle in (0, 90): +x toward +y."""
    mask = np.zeros((200, 200), np.uint8)
    cv2.line(mask, (20, 20), (180, 180), 1, thickness=9)
    ys, xs = np.nonzero(mask)
    *_, angle = oriented_box(np.column_stack([xs, ys]))
    assert 40 < angle < 50


def test_particles_from_labels_splits_disconnected_label_and_filters_small():
    labels = np.zeros((100, 200), np.int32)
    labels[10:40, 10:60] = 1        # piece 1 of label 1
    labels[60:90, 120:190] = 1      # piece 2 of the same label
    labels[5:8, 150:153] = 2        # 9 px, below min_area
    params = DEFAULT_PARAMS.with_overrides(min_area=20, box_padding=0)
    particles = particles_from_labels(labels, params)
    assert sorted(p.area_px for p in particles) == [30 * 50, 30 * 70]
    for p in particles:
        assert p.major_axis_px >= p.minor_axis_px


# ---------------------------------------------------------------------------
# morphology helpers
# ---------------------------------------------------------------------------

def test_fill_small_holes_keeps_large_holes():
    mask = np.zeros((100, 100), bool)
    mask[10:90, 10:90] = True
    mask[20:23, 20:23] = False       # small pit -> filled
    mask[40:70, 40:70] = False       # large hole -> kept
    filled = fill_small_holes(mask, 100)
    assert filled[21, 21]
    assert not filled[55, 55]


def test_windowed_reconstruction_matches_full_image_reconstruction():
    rng = np.random.default_rng(1)
    blobs = np.zeros((120, 160), np.uint8)
    for _ in range(12):
        cv2.circle(blobs, tuple(int(v) for v in rng.integers(10, 150, 2)),
                   int(rng.integers(5, 25)), 1, -1)
    distance = cv2.distanceTransform(blobs, cv2.DIST_L2, 5)
    marker = np.maximum(distance - 3, 0)
    assert np.array_equal(reconstruct_by_dilation(marker, distance),
                          _reconstruct_window(marker, distance))


def test_h_maxima_gives_one_connected_seed_per_ridge():
    """A long rotated bar has a ridge-shaped distance maximum: one seed, not many."""
    mask = np.zeros((200, 300), np.uint8)
    corners = cv2.boxPoints(((150, 100), (220, 60), 30))
    cv2.fillPoly(mask, [np.round(corners).astype(np.int32)], 1)
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    _, count = ndi.label(h_maxima(distance, 5.0), np.ones((3, 3)))
    assert count == 1


def test_h_maxima_ignores_shallow_peaks():
    signal = np.zeros((1, 50), np.float32)
    signal[0, 10] = 10.0               # deep peak
    signal[0, 30] = 2.0                # shallow peak
    peaks = h_maxima(signal, 5.0)
    assert peaks[0, 10] and not peaks[0, 30]


# ---------------------------------------------------------------------------
# CSV format
# ---------------------------------------------------------------------------

def test_csv_format_is_readable_by_grader(tmp_path):
    particles = [Particle(10.0, 20.0, 300, 30.0, 12.0, 179.999),
                 Particle(50.5, 60.25, 1200, 60.0, 25.0, 45.0)]
    path = tmp_path / "X.csv"
    write_particles_csv(path, particles)
    with open(path, encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    assert tuple(rows[0]) == CSV_COLUMNS
    angles = [float(r[5]) for r in rows[1:]]
    assert all(0.0 <= a < 180.0 for a in angles)
    table = grade.read_particles(path)
    assert table["centroid_x"].size == 2


# ---------------------------------------------------------------------------
# end-to-end on synthetic images
# ---------------------------------------------------------------------------

def test_isolated_particles_are_found_with_accurate_boxes():
    image, rng = synthetic_scene()
    truth = [((150, 120), (140, 70), 30.0), ((420, 250), (110, 90), 100.0),
             ((140, 320), (90, 45), 0.0)]
    for box in truth:
        cv2.fillPoly(image, [np.round(cv2.boxPoints(box)).astype(np.int32)], COPPER)
    particles = detect_particles(add_noise(image, rng))
    assert len(particles) == len(truth)

    predicted = {name: np.array([getattr(p, name) for p in particles], float)
                 for name in CSV_COLUMNS}
    gt = {"centroid_x": np.array([b[0][0] for b in truth], float),
          "centroid_y": np.array([b[0][1] for b in truth], float),
          "major_axis_px": np.array([max(b[1]) for b in truth], float),
          "minor_axis_px": np.array([min(b[1]) for b in truth], float),
          "orientation_deg": np.array([b[2] if b[1][0] >= b[1][1] else (b[2] + 90) % 180
                                       for b in truth], float)}
    gt["area_px"] = gt["major_axis_px"] * gt["minor_axis_px"]
    ious = grade.iou_matrix(predicted, gt)
    assert (ious.max(axis=0) > 0.9).all()


def test_particles_touching_across_dark_crack_are_separated():
    image, rng = synthetic_scene()
    cv2.rectangle(image, (100, 100), (300, 300), COPPER, -1)
    cv2.rectangle(image, (302, 100), (500, 300), COPPER, -1)   # touches the first one
    cv2.line(image, (301, 100), (301, 300), INSULATION, 2)      # thin crack between them
    particles = detect_particles(add_noise(image, rng))
    big = [p for p in particles if p.area_px > 10000]
    assert len(big) == 2
    assert sorted(round(p.centroid_x) for p in big) == pytest.approx([200, 401], abs=4)


def test_single_particle_with_scratch_is_not_split():
    image, rng = synthetic_scene()
    cv2.circle(image, (300, 200), 120, COPPER, -1)
    cv2.line(image, (230, 150), (370, 260), (100, 120, 190), 1)  # faint polishing scratch
    particles = detect_particles(add_noise(image, rng))
    big = [p for p in particles if p.area_px > 10000]
    assert len(big) == 1
    assert math.isclose(big[0].centroid_x, 300, abs_tol=3)


def test_empty_image_gives_no_particles():
    image, rng = synthetic_scene()
    assert detect_particles(add_noise(image, rng)) == []


def test_rejects_grayscale_input():
    with pytest.raises(ValueError):
        detect_particles(np.zeros((10, 10), np.uint8))


# ---------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------

def test_cli_writes_one_csv_per_image(tmp_path):
    import detect

    images = tmp_path / "in"
    images.mkdir()
    image, rng = synthetic_scene()
    cv2.circle(image, (200, 200), 60, COPPER, -1)
    cv2.imwrite(str(images / "A.jpg"), add_noise(image, rng))
    cv2.imwrite(str(images / "B.png"), add_noise(image, rng))
    (images / "notes.txt").write_text("not an image")

    out = tmp_path / "out"
    assert detect.main([str(images), str(out), "--workers", "1", "--viz", str(tmp_path / "viz")]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["A.csv", "B.csv"]
    assert (tmp_path / "viz" / "A.jpg").exists()
    table = grade.read_particles(out / "A.csv")
    assert table["centroid_x"].size == 1


def test_cli_rejects_unknown_parameter(tmp_path):
    import detect

    image, rng = synthetic_scene()
    path = tmp_path / "A.jpg"
    cv2.imwrite(str(path), image)
    assert detect.main([str(path), str(tmp_path / "out"), "--params", '{"nope": 1}']) == 2


# ---------------------------------------------------------------------------
# shape-based refinement
# ---------------------------------------------------------------------------

def _big_and_small_disc(shape=(260, 320)):
    """A large and a small disc joined by a neck: one compound blob."""
    mask = np.zeros(shape, np.uint8)
    cv2.circle(mask, (100, 130), 80, 1, -1)
    cv2.circle(mask, (215, 130), 40, 1, -1)
    return mask.astype(bool)


def test_fill_ratio_separates_compact_and_compound_shapes():
    from particles.refinement import fill_ratio

    rectangle = np.zeros((100, 100), bool)
    rectangle[20:60, 10:90] = True
    assert fill_ratio(rectangle) > 0.95
    assert fill_ratio(_big_and_small_disc()) < 0.7


def test_concavity_cut_separates_big_and_small_disc():
    from particles.refinement import split_at_concavities

    labels = _big_and_small_disc().astype(np.int32)
    result = split_at_concavities(labels, DEFAULT_PARAMS)
    sizes = sorted(np.bincount(result.ravel())[1:])
    assert len(sizes) == 2
    assert sizes[0] == pytest.approx(np.pi * 40 ** 2, rel=0.15)
    assert (result > 0).sum() == labels.sum()  # no pixel lost


def test_rectangle_cut_along_diagonal_is_merged_but_l_shape_is_not():
    from particles.refinement import merge_rectangular_pairs

    labels = np.zeros((200, 300), np.int32)
    rows, cols = np.mgrid[0:200, 0:300]
    inside = (rows >= 50) & (rows < 150) & (cols >= 40) & (cols < 240)
    labels[inside] = np.where((cols - 40)[inside] * 100 > (rows - 50)[inside] * 200, 1, 2)
    feature = np.full(labels.shape, 200, np.uint8)
    merged = merge_rectangular_pairs(labels, feature, DEFAULT_PARAMS)
    assert len(np.unique(merged[merged > 0])) == 1

    l_shape = np.zeros((260, 300), np.int32)
    l_shape[40:220, 40:100] = 1      # vertical bar
    l_shape[160:220, 100:260] = 2    # horizontal bar touching its foot
    kept = merge_rectangular_pairs(l_shape, np.full(l_shape.shape, 200, np.uint8), DEFAULT_PARAMS)
    assert len(np.unique(kept[kept > 0])) == 2


def test_non_rectangular_region_is_split_where_a_crack_runs():
    from particles.refinement import split_non_rectangular

    region = _big_and_small_disc()
    feature = np.full(region.shape, 200, np.uint8)
    feature[:, 176:180] = 120  # faint darker line across the neck
    result = split_non_rectangular(region.astype(np.int32), feature, DEFAULT_PARAMS)
    sizes = sorted(np.bincount(result.ravel())[1:])
    assert len(sizes) == 2
    assert sizes[0] == pytest.approx(np.pi * 40 ** 2, rel=0.2)
