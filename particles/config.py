"""Tunable parameters of the detection pipeline.

All intensities refer to the normalised 8-bit "particle-ness" image produced
by :func:`particles.segmentation.particle_feature` (0 = darkest insulation,
255 = brightest copper). All lengths are in pixels.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace


@dataclass(frozen=True)
class Params:
    # --- feature image -----------------------------------------------------
    #: weight of the Lab a* (red-green) channel added to lightness L*;
    #: copper is both brighter and redder than the grey-green insulation.
    redness_weight: float = 1.0
    #: Gaussian sigma applied to the feature image to suppress sensor noise.
    blur_sigma: float = 1.5
    #: images whose feature spread (0.5..99.5 percentile) is smaller than
    #: this contain no copper; they are not contrast-stretched.
    min_feature_range: float = 40.0

    # --- foreground mask ---------------------------------------------------
    #: offset added to the per-image Otsu threshold (positive = stricter).
    threshold_offset: float = 6.0
    #: radius of the opening that removes specks from the mask.
    mask_open_radius: int = 1
    #: holes smaller than this (dark pits inside a particle) are filled.
    max_hole_area: int = 50

    # --- separation of touching particles ----------------------------------
    #: black-hat radius / strength that marks thin dark cracks.
    crack_radius: int = 4
    crack_strength: float = 16.0
    #: opening radius applied to the crack-free "core"; cuts narrow necks.
    core_open_radius: int = 2
    #: core fragments at least this large get their own seed.
    min_core_area: int = 450
    #: dynamic (h) of distance-transform maxima used as additional seeds.
    seed_h: float = 10.0
    #: watershed relief = -distance - w * brightness (0..1); borders then
    #: prefer darker paths through a neck.
    relief_intensity_weight: float = 7.0

    # --- merging of over-split regions -------------------------------------
    merge_rounds: int = 4
    #: merge two regions when their shared border is longer than this many
    #: inscribed diameters of the smaller one ...
    merge_neck_ratio: float = 2.5
    #: ... and the border is not darker than the regions by more than this.
    merge_max_contrast: float = 50.0

    # --- shape-based refinement (see particles/refinement.py) --------------
    #: cut regions between two deep convexity defects ...
    concavity_rounds: int = 3
    concavity_min_area: int = 3000
    #: ... only if the region fills less than this of its min-area rectangle,
    concavity_max_fill: float = 0.75
    #: defects must be deeper than max(min_depth, relative_depth * sqrt(area)),
    concavity_min_depth: float = 4.0
    concavity_relative_depth: float = 0.13
    #: (depth1 + depth2) / cut length must reach this,
    concavity_min_score: float = 2.0
    #: the cut must lie inside the region for at least this fraction,
    concavity_min_inside: float = 0.85
    #: every piece must hold this fraction of the region,
    concavity_min_part: float = 0.05
    #: and the area-weighted fill ratio must improve by this much.
    concavity_min_gain: float = 0.03

    #: merge two touching regions when their union fills its rectangle better
    #: than the parts (and better than min_fill) and no dark crack separates them.
    rect_merge_rounds: int = 2
    rect_merge_min_contact: int = 10
    rect_merge_min_area: int = 200
    rect_merge_max_contrast: float = 20.0
    rect_merge_min_fill: float = 0.65

    #: split regions that fill their rectangle poorly at distance maxima of
    #: dynamic h (several h are tried, the most rectangular result wins).
    rect_split_rounds: int = 2
    rect_split_min_area: int = 1500
    rect_split_max_fill: float = 0.7
    rect_split_h_values: tuple = (3.0, 5.0, 8.0)
    rect_split_min_part: float = 0.02
    rect_split_min_gain: float = 0.05

    # --- output ------------------------------------------------------------
    #: regions smaller than this are not reported.
    min_area: int = 100
    #: added to both box sides; manual annotations hug the particle a bit
    #: more loosely than a pixel-exact mask.
    box_padding: float = 0.0
    #: the box is fitted to the region blurred with this sigma and
    #: re-thresholded at 0.5, which ignores single-pixel spurs on the outline.
    box_smoothing_sigma: float = 1.5

    def with_overrides(self, **overrides) -> "Params":
        unknown = set(overrides) - {f.name for f in fields(self)}
        if unknown:
            raise ValueError(f"unknown parameter(s): {', '.join(sorted(unknown))}")
        return replace(self, **overrides)

    def to_dict(self) -> dict:
        return asdict(self)


DEFAULT_PARAMS = Params()
