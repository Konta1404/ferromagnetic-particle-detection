"""Reading images and writing detections in the required CSV format."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from .geometry import Particle

CSV_COLUMNS = ("centroid_x", "centroid_y", "area_px",
               "major_axis_px", "minor_axis_px", "orientation_deg")

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")


def read_image(path: Path) -> np.ndarray:
    """Read a colour image; works with non-ASCII paths on Windows too."""
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise IOError(f"cannot read image: {path}")
    return image


def list_images(directory: Path) -> list[Path]:
    return sorted(p for p in directory.iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def write_particles_csv(path: Path, particles: Iterable[Particle]) -> None:
    """UTF-8, comma separated, dot decimal, mandatory header."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_COLUMNS)
        for p in particles:
            # round before wrapping so that e.g. 179.997 is written as 0.00, not 180.00
            angle = round(p.orientation_deg, 2) % 180.0
            writer.writerow([f"{p.centroid_x:.2f}", f"{p.centroid_y:.2f}", str(p.area_px),
                             f"{p.major_axis_px:.2f}", f"{p.minor_axis_px:.2f}",
                             f"{angle:.2f}"])
