from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from experiments.cherry_tessera.export_tessera_raster import sentinel_bounds_wgs84


def test_sentinel_bounds_are_transformed_to_wgs84(tmp_path: Path):
    raster_path = tmp_path / "sentinel.tif"
    with rasterio.open(
        raster_path,
        "w",
        driver="GTiff",
        width=10,
        height=10,
        count=1,
        dtype="float32",
        crs="EPSG:32719",
        transform=from_origin(300_000, 6_300_000, 10, 10),
    ) as destination:
        destination.write(np.zeros((10, 10), dtype="float32"), 1)

    west, south, east, north = sentinel_bounds_wgs84(raster_path)

    assert -180 <= west < east <= 180
    assert -90 <= south < north <= 90
    assert -34 < south < -33
    assert -34 < north < -33


def test_sentinel_bounds_reject_raster_without_crs(tmp_path: Path):
    raster_path = tmp_path / "missing-crs.tif"
    with rasterio.open(
        raster_path,
        "w",
        driver="GTiff",
        width=2,
        height=2,
        count=1,
        dtype="float32",
        transform=from_origin(0, 2, 1, 1),
    ) as destination:
        destination.write(np.zeros((2, 2), dtype="float32"), 1)

    with pytest.raises(ValueError, match="CRS"):
        sentinel_bounds_wgs84(raster_path)
