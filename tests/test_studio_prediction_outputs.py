"""Regression tests for complete raster-prediction outputs."""

from __future__ import annotations

import json

import numpy as np
import rasterio
from rasterio.transform import from_origin

from src.api.routes.studio import _prediction_area_m2, _write_prediction_geojson


def test_prediction_vectorization_keeps_features_after_previous_limit(tmp_path) -> None:
    width = height = 144
    binary = np.zeros((height, width), dtype="uint8")
    binary[::2, ::2] = 1
    binary_path = tmp_path / "binary.tif"
    vector_path = tmp_path / "polygons.geojson"

    with rasterio.open(
        binary_path,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=1,
        dtype="uint8",
        crs="EPSG:32619",
        transform=from_origin(300_000, 6_200_000, 10, 10),
        nodata=255,
        tiled=True,
        blockxsize=16,
        blockysize=16,
    ) as dataset:
        dataset.write(binary, 1)

    feature_count, bounds = _write_prediction_geojson(binary_path, vector_path, 0.5)

    assert feature_count == int(np.count_nonzero(binary == 1))
    assert feature_count > 5_000
    assert bounds is not None
    with vector_path.open(encoding="utf-8") as source:
        payload = json.load(source)
    assert len(payload["features"]) == feature_count
    assert all(feature["properties"]["threshold"] == 0.5 for feature in payload["features"])


def test_prediction_area_uses_projected_pixel_area_in_square_metres() -> None:
    area_m2, approximate = _prediction_area_m2(
        "EPSG:32619",
        from_origin(300_000, 6_200_000, 10, 10),
        np.array([2, 3], dtype="int64"),
        width=5,
    )

    assert area_m2 == 500.0
    assert approximate is False


def test_prediction_area_uses_geodesic_area_for_geographic_pixels() -> None:
    area_m2, approximate = _prediction_area_m2(
        "EPSG:4326",
        from_origin(-71.0, -33.0, 0.01, 0.01),
        np.array([1, 1], dtype="int64"),
        width=1,
    )

    assert area_m2 is not None and area_m2 > 0
    assert approximate is False
