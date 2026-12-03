"""Detect particles in every image of a folder and write one CSV per image.

    python detect.py images/ predictions/
    python detect.py images/ predictions/ --viz viz/      # also save overlays
    python detect.py images/V1.jpg predictions/           # a single image
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from particles import DEFAULT_PARAMS, Params, detect_particles
from particles.io import list_images, read_image, write_particles_csv


def draw_overlay(image: np.ndarray, particles) -> np.ndarray:
    overlay = image.copy()
    for p in particles:
        corners = cv2.boxPoints(((p.centroid_x, p.centroid_y),
                                 (p.major_axis_px, p.minor_axis_px), p.orientation_deg))
        cv2.polylines(overlay, [np.round(corners).astype(np.int32)], True, (0, 255, 0), 2)
    return overlay


def process_image(image_path: Path, out_dir: Path, viz_dir: Path | None,
                  params: Params) -> tuple[str, int, float]:
    start = time.perf_counter()
    image = read_image(image_path)
    particles = detect_particles(image, params)
    write_particles_csv(out_dir / f"{image_path.stem}.csv", particles)
    if viz_dir is not None:
        viz_dir.mkdir(parents=True, exist_ok=True)
        ok, encoded = cv2.imencode(".jpg", draw_overlay(image, particles))
        if ok:
            encoded.tofile(str(viz_dir / f"{image_path.stem}.jpg"))
    return image_path.name, len(particles), time.perf_counter() - start


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument("input", type=Path, help="Image file or folder with images.")
    parser.add_argument("output", type=Path, help="Folder for the CSV files.")
    parser.add_argument("--viz", type=Path, default=None, metavar="DIR",
                        help="Also save images with the detected boxes drawn.")
    parser.add_argument("--workers", type=int, default=0,
                        help="Parallel processes (default: one per image, up to CPU count).")
    parser.add_argument("--params", type=str, default=None, metavar="JSON",
                        help='Override parameters, e.g. \'{"threshold_offset": 20}\'.')
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.input.is_dir():
        images = list_images(args.input)
    elif args.input.is_file():
        images = [args.input]
    else:
        print(f"Input not found: {args.input}", file=sys.stderr)
        return 2
    if not images:
        print(f"No images in {args.input}", file=sys.stderr)
        return 2

    params = DEFAULT_PARAMS
    if args.params:
        try:
            params = params.with_overrides(**json.loads(args.params))
        except (json.JSONDecodeError, TypeError, ValueError) as error:
            print(f"Invalid --params: {error}", file=sys.stderr)
            return 2

    jobs = [(path, args.output, args.viz, params) for path in images]
    workers = args.workers or min(len(jobs), os.cpu_count() or 1)
    failures = 0
    # "spawn" on every OS (the Windows/macOS default): forking a process whose
    # OpenCV/BLAS thread pools are already running can deadlock on Linux.
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        futures = [pool.submit(process_image, *job) for job in jobs]
        for path, future in zip(images, futures):
            try:
                name, count, seconds = future.result()
            except Exception as error:  # report and keep processing the rest
                failures += 1
                print(f"{path.name:<20} FAILED: {error}", file=sys.stderr)
                continue
            print(f"{name:<20} {count:>6} particles  {seconds:6.1f} s")
    print(f"CSV files written to {args.output}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
