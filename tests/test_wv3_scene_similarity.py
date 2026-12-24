from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from experiments.spectral.wv3_scene_similarity import (
    dn_to_toa_reflectance,
    earth_sun_distance_au,
    parse_wv3_imd,
)


def test_wv3_toa_reflectance_formula_uses_gain_offset_and_solar_elevation() -> None:
    result = dn_to_toa_reflectance(
        1000.0,
        abs_cal_factor=0.02,
        effective_bandwidth=0.05,
        gain=0.95,
        offset=-5.0,
        esun=1800.0,
        earth_sun_distance=0.99,
        sun_elevation_degrees=60.0,
    )
    radiance = 0.95 * 1000.0 * (0.02 / 0.05) - 5.0
    expected = radiance * 0.99**2 * np.pi / (1800.0 * np.sin(np.deg2rad(60.0)))
    assert float(result) == pytest.approx(expected)


def test_earth_sun_distance_is_plausible_and_date_dependent() -> None:
    perihelion = earth_sun_distance_au(date(2020, 1, 4))
    aphelion = earth_sun_distance_au(date(2020, 7, 4))

    assert 0.97 < perihelion < 1.0
    assert 1.0 < aphelion < 1.03
    assert perihelion < aphelion


def test_parse_wv3_imd_extracts_all_band_calibration_values(tmp_path) -> None:
    groups = []
    for suffix in ("C", "B", "G", "Y", "R", "RE", "N", "N2"):
        groups.append(
            f"BEGIN_GROUP = BAND_{suffix}\n absCalFactor = 1.0e-02;\n"
            f" effectiveBandwidth = 5.0e-02;\nEND_GROUP = BAND_{suffix}\n"
        )
    metadata = tmp_path / "scene.IMD"
    metadata.write_text(
        'satId = "WV03";\nbandId = "Multi";\nradiometricLevel = "Corrected";\n'
        "firstLineTime = 2020-01-27T15:19:18.0Z;\nmeanSunEl = 64.1;\n" + "".join(groups),
        encoding="utf-8",
    )

    result = parse_wv3_imd(metadata)

    assert result["acquisition_date"] == "2020-01-27"
    assert result["mean_sun_elevation_degrees"] == pytest.approx(64.1)
    assert set(result["band_parameters"]) == {"Coastal", "Blue", "Green", "Yellow", "Red", "RedEdge", "NIR1", "NIR2"}
