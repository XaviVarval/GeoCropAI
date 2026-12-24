"""Versioned spectral features for the EuroCrops industrial-hemp proxy.

This is an exploratory Sentinel-2 feature contract. It does not represent a
validated detector of Cannabis sativa or illegal plantations in Chile.
"""

from __future__ import annotations

import numpy as np

EUROCROPS_HEMP_S2_7B = "eurocrops_hemp_sentinel2_7b_v1"
EUROCROPS_HEMP_S2_MATROS_8B = "eurocrops_hemp_sentinel2_matros_8b_v1"
EUROCROPS_HEMP_CONTRACTS = frozenset({EUROCROPS_HEMP_S2_7B, EUROCROPS_HEMP_S2_MATROS_8B})
S2_BANDS = ("B2", "B3", "B4", "B5", "B8", "B11", "B12")
MATROS_ANGLE_FEATURE = "matros_angle_deg"

# Median of the 240 plant-level Matros leaf spectra simulated with the
# repository's versioned Sentinel-2A SRF. Order is exactly S2_BANDS above.
# The source is exploratory leaf data, not a canopy or local scene reference.
MATROS_S2A_REFERENCE = np.asarray(
    [
        0.08049591181366746,
        0.18118037305926005,
        0.07460136956647012,
        0.23888726569156893,
        0.5548648108807761,
        0.40995805609729347,
        0.2447696486508806,
    ],
    dtype=np.float64,
)


def spectral_angle_degrees(values: np.ndarray) -> np.ndarray:
    """Return the spectral angle to the fixed Matros S2A leaf reference.

    The last axis must follow ``S2_BANDS`` and contain surface-reflectance
    values on the same scale as the reference. Zero vectors yield NaN; values
    are clipped before arccos to avoid floating-point excursions.
    """

    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 0 or array.shape[-1] != len(S2_BANDS):
        raise ValueError(f"Se requieren {len(S2_BANDS)} bandas en el orden {S2_BANDS}.")
    reference_norm = float(np.linalg.norm(MATROS_S2A_REFERENCE))
    sample_norm = np.linalg.norm(array, axis=-1)
    denominator = sample_norm * reference_norm
    dot = np.sum(array * MATROS_S2A_REFERENCE, axis=-1)
    cosine = np.divide(dot, denominator, out=np.full_like(dot, np.nan, dtype=np.float64), where=denominator > 0)
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
