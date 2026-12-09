# Ferromagnetic Particle Detection

Classical computer vision pipeline for detecting and segmenting individual ferromagnetic particles in cross-sectional microscopy images. The detector separates touching grains and exports oriented bounding boxes and geometric measurements to CSV.

**Python · OpenCV · NumPy · SciPy · pytest**

Originally developed as a university computer vision assignment. No trained machine-learning models or ground-truth annotations are required during inference.

## Results at a glance

| Mean F1 | Images evaluated | Reported batch runtime |
| --- | --- | --- |
| **0.7043** | 6 | ~21 s on a 12-core machine |

![Oriented bounding boxes from the first sample's stored predictions](docs/prediction-map.svg)

*Box-only visualization of actual stored predictions for V1, fitted to the predicted extents. This is not a pixel-level segmentation mask.*

[View the original V1 micrograph](images/V1.jpg) · [View the corresponding CSV](predictions/V1.csv)

## Features

- Instance segmentation using adaptive thresholding, morphological filtering and seeded watershed.
- Shape-aware splitting and merging of touching or fragmented particles.
- Oriented bounding boxes with centroid, area, major/minor axis lengths and orientation.
- Parallel batch processing, configurable algorithm parameters and optional image overlays.
- Unit and integration tests covering geometry, morphology, segmentation, CSV output and the CLI.

## Quick start

Python 3.11+ is required. Install the versions specified in [requirements.txt](requirements.txt).

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1` instead. If script execution is blocked, use `Set-ExecutionPolicy -Scope Process Bypass` for the current session. On Debian/Ubuntu, install `python3-venv` if virtual environment creation fails.

### Run detection

```bash
python detect.py images/ predictions/
python detect.py images/V1.jpg out/ --viz viz/ --workers 1
```

The second command generates a CSV in `out/` and a JPEG with detected bounding boxes in `viz/`. Each process uses approximately 550 MB of RAM according to the original benchmark; use `--workers 2` to limit memory usage when processing multiple images.

Override parameters (Bash):

```bash
python detect.py images/ out/ --params '{"threshold_offset": 20}'
python detect.py --help
```

PowerShell may require escaping the JSON quotes depending on its native argument-passing mode.

### Evaluate and test

```bash
python grade.py gt/ predictions/
python -m pytest -q
```

The supplied grader compares oriented bounding boxes against reference annotations and reports an area-weighted F1 averaged across IoU thresholds and images.

## Algorithm

```mermaid
flowchart TD
    A[Microscopy image] --> B[Lab color feature + Gaussian smoothing]
    B --> C[Otsu threshold + morphological cleanup]
    C --> D[Crack detection + core extraction]
    D --> E[Distance transform + h-maxima seeds]
    E --> F[IFT watershed]
    F --> G[Region merging + shape refinement]
    G --> H[Oriented bounding boxes]
    H --> I[CSV + optional overlays]
```

1. **Feature extraction:** Convert the BGR image to Lab and combine lightness with weighted redness. Apply Gaussian smoothing and percentile normalization; reject low-contrast frames.
2. **Foreground mask:** Apply an image-specific Otsu threshold with an adjustable offset. Remove small bright artifacts and fill small dark holes.
3. **Crack detection:** A morphological black-hat filter highlights dark boundaries between touching grains. Removing these boundaries and opening the remaining mask separates narrow connections.
4. **Seed generation:** Extract h-maxima from the distance transform. Ensure each foreground connected component has at least one seed. Windowed morphological reconstruction avoids unnecessary full-image processing.
5. **Region growth:** Use SciPy's image foresting transform watershed with a distance- and intensity-based relief. Restrict labels to the foreground mask.
6. **Region merging:** Merge adjacent regions sharing sufficiently wide, low-contrast boundaries to reduce over-segmentation.
7. **Shape refinement:** Split compound regions at deep concavities or distance maxima and merge compatible fragments when the area-weighted rectangular fill ratio improves.
8. **Geometry:** Extract minimum-area rotated rectangles from smoothed regions. Filter small components and normalize the major-axis orientation to the interval [0, 180) degrees, clockwise in image coordinates.

All tunable parameters are centralized in [particles/config.py](particles/config.py).

## Repository structure

```text
detect.py                 CLI, parallel processing and visualization
grade.py                  Assignment-provided evaluation script
particles/
  config.py               Algorithm parameters
  segmentation.py         Main segmentation pipeline
  morphology.py           Reconstruction, h-maxima and region adjacency
  refinement.py           Shape-based splitting and merging
  geometry.py             Oriented bounding box extraction
  io.py                   Image loading and CSV serialization
tests/test_pipeline.py    Unit and integration tests
images/                   Supplied microscopy images
gt/                       Supplied reference annotations
predictions/              Stored prediction CSVs
docs/                     Portfolio visualizations
```

## Evaluation

The following results were recorded in the original project documentation for the stored predictions using default parameters.

| Image | Predictions | Reference particles | Mean F1 |
| --- | ---: | ---: | ---: |
| V1 | 800 | 737 | 0.7954 |
| V2 | 947 | 913 | 0.7830 |
| V3 | 524 | 463 | 0.5841 |
| V4 | 833 | 858 | 0.7418 |
| V5 | 429 | 399 | 0.5653 |
| V6 | 566 | 558 | 0.7560 |
| **Average** | | | **0.7043** |

**Limitations:** Parameters were tuned on these same six images. The reported score is therefore an in-sample result, not an independent test-set benchmark. Performance on unseen images may be lower. V3 and V5 contain weak grain boundaries that are difficult to separate with intensity-based methods. The original documentation reports 7–20 seconds per image and approximately 21 seconds for the parallel batch; runtime depends on hardware and dependency versions.

The original project reports testing on Windows 11 (Python 3.11) and Ubuntu 24.04 (Python 3.12). See the dependency file for current version constraints; reproduce the evaluation locally before relying on exact scores across environments.

## Further work

- Evaluate on a separate, unseen microscopy dataset.
- Measure sensitivity to illumination and parameter changes.
- Compare the classical pipeline with learning-based instance segmentation.
- Profile memory and processing time on larger batches.

## Attribution and data

The microscopy images, reference annotations and grading script were supplied with the original university assignment. Their redistribution and reuse are subject to the original material's permissions; no third-party rights are claimed here.
