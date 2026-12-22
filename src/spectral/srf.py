"""Validated spectral response integration for calibrated source reflectance."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BandResult:
    reflectance: float
    response_coverage: float


def integrate_band(
    wavelength_nm: np.ndarray,
    reflectance: np.ndarray,
    response_wavelength_nm: np.ndarray,
    response: np.ndarray,
    *,
    min_coverage: float = 0.99,
) -> BandResult:
    """Convolve one calibrated spectrum with an SRF; reject truncated support.

    The caller must verify source calibration and SRF provenance. No wavelength
    extrapolation, negative clipping or cross-instrument normalization occurs.
    """
    x, y, s, r = (np.asarray(a, dtype=float) for a in
                  (wavelength_nm, reflectance, response_wavelength_nm, response))
    if any(a.ndim != 1 or len(a) < 2 or not np.isfinite(a).all() for a in (x, y, s, r)):
        raise ValueError("Inputs must be finite one-dimensional arrays of length >= 2")
    if len(x) != len(y) or len(s) != len(r):
        raise ValueError("Wavelength and value arrays must align")
    if np.any(np.diff(x) <= 0) or np.any(np.diff(s) <= 0):
        raise ValueError("Wavelengths must be strictly increasing")
    if np.any(r < 0) or not 0 < min_coverage <= 1:
        raise ValueError("Response must be nonnegative and coverage threshold in (0, 1]")
    total = float(np.trapezoid(r, s))
    if total <= 0:
        raise ValueError("Response integral must be positive")

    # Insert exact source boundaries before integrating a clipped response.
    lo, hi = max(x[0], s[0]), min(x[-1], s[-1])
    if lo >= hi:
        raise ValueError("No spectral overlap")
    inside = s[(s > lo) & (s < hi)]
    clipped_axis = np.concatenate(([lo], inside, [hi]))
    clipped_response = np.interp(clipped_axis, s, r)
    covered = float(np.trapezoid(clipped_response, clipped_axis)) / total
    if covered + 1e-12 < min_coverage:
        raise ValueError(f"SRF coverage {covered:.6f} below {min_coverage:.6f}")
    values = np.interp(clipped_axis, x, y)
    numerator = float(np.trapezoid(values * clipped_response, clipped_axis))
    denominator = float(np.trapezoid(clipped_response, clipped_axis))
    return BandResult(reflectance=numerator / denominator, response_coverage=covered)
