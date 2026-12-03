"""Detection of ferromagnetic particles in micrographs of ring cross-sections."""

from .config import DEFAULT_PARAMS, Params
from .geometry import Particle, particles_from_labels
from .segmentation import segment_particles

__all__ = ["DEFAULT_PARAMS", "Params", "Particle", "detect_particles",
           "particles_from_labels", "segment_particles"]


def detect_particles(image_bgr, params: Params = DEFAULT_PARAMS) -> list[Particle]:
    """Full pipeline: BGR image -> list of particles with oriented boxes."""
    return particles_from_labels(segment_particles(image_bgr, params), params)
