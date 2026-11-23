"""Tests for the isolated Sprint 4 GeometryMetricsEngine."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Iterable

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import MultiPolygon, Point, Polygon

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.geometry_metrics_engine import (  # noqa: E402
    M2_TO_ACRES,
    METRIC_COLUMNS,
    GeometryMetricsEngine,
    GeometryMetricsResult,
)
from src.prediction_vectorizer import PredictionVectorizer  # noqa: E402


PROJECTED_CRS = "EPSG:32719"
QUALITY_COLUMNS = {
    "quality_score",
    "quality_class",
    "quality_rank",
    "quality_percentile",
}


def make_polygons() -> gpd.GeoDataFrame:
    """Create deterministic polygons near the official Chilean UTM zone."""

    rectangle = Polygon(
        [
            (-70.0000, -33.0000),
            (-69.9990, -33.0000),
            (-69.9990, -33.0005),
            (-70.0000, -33.0005),
            (-70.0000, -33.0000),
        ]
    )
    tall_rectangle = Polygon(
        [
            (-69.9980, -33.0000),
            (-69.9977, -33.0000),
            (-69.9977, -33.0012),
            (-69.9980, -33.0012),
            (-69.9980, -33.0000),
        ]
    )

    return gpd.GeoDataFrame(
        {
            "plot_id": ["A", "B"],
            "source": ["fixture", "fixture"],
            "geometry": [rectangle, tall_rectangle],
        },
        geometry="geometry",
        crs="EPSG:4326",
    )


def make_multipolygon_frame() -> gpd.GeoDataFrame:
    """Create a GeoDataFrame containing Polygon and MultiPolygon geometries."""

    part_1 = Polygon(
        [
            (-70.0000, -33.0000),
            (-69.9997, -33.0000),
            (-69.9997, -33.0003),
            (-70.0000, -33.0003),
            (-70.0000, -33.0000),
        ]
    )
    part_2 = Polygon(
        [
            (-69.9990, -33.0000),
            (-69.9987, -33.0000),
            (-69.9987, -33.0003),
            (-69.9990, -33.0003),
            (-69.9990, -33.0000),
        ]
    )

    return gpd.GeoDataFrame(
        {
            "plot_id": ["single", "multi"],
            "geometry": [part_1, MultiPolygon([part_1, part_2])],
        },
        geometry="geometry",
        crs="EPSG:4326",
    )


def metric_column_positions(columns: Iterable[str]) -> list[int]:
    """Return positions of metric columns in a column sequence."""

    column_list = list(columns)
    return [column_list.index(column) for column in METRIC_COLUMNS]


def assert_metric_values_close(
    left: gpd.GeoDataFrame,
    right: gpd.GeoDataFrame,
) -> None:
    """Compare metric columns with tolerances suited for GIS reprojection."""

    for column in METRIC_COLUMNS:
        if column == "bbox":
            assert left[column].tolist() == right[column].tolist()
            continue

        assert np.allclose(
            left[column].to_numpy(),
            right[column].to_numpy(),
            rtol=1e-9,
            atol=1e-9,
            equal_nan=True,
        ), column


def test_geometry_metrics_engine_basic_construction_and_no_input_mutation() -> None:
    """The engine returns an explicit result and leaves input unchanged."""

    engine = GeometryMetricsEngine()
    polygons = make_polygons()
    original = polygons.copy(deep=True)

    result = engine.calculate(polygons, PROJECTED_CRS)

    assert isinstance(result, GeometryMetricsResult)
    assert isinstance(result.polygons, gpd.GeoDataFrame)
    assert isinstance(result.statistics, dict)
    assert list(polygons.columns) == list(original.columns)
    assert polygons.equals(original)
    assert result.polygons is not polygons


def test_geometry_metrics_engine_crs_contract() -> None:
    """Metrics are calculated through UTM while output stays in source CRS."""

    polygons = make_polygons()
    result = GeometryMetricsEngine().calculate(polygons, PROJECTED_CRS)

    assert str(polygons.crs) == "EPSG:4326"
    assert str(result.polygons.crs) == "EPSG:4326"
    assert result.polygons.geometry.equals(polygons.geometry)
    assert (result.polygons["area_m2"] > 0).all()


def test_geometry_metrics_engine_columns_order_and_exclusions() -> None:
    """Metric columns are appended in the observed vectorizer order."""

    polygons = make_polygons()
    result = GeometryMetricsEngine().calculate(polygons, PROJECTED_CRS)

    assert list(result.polygons.columns[:3]) == ["plot_id", "source", "geometry"]
    assert metric_column_positions(result.polygons.columns) == list(
        range(3, 3 + len(METRIC_COLUMNS))
    )
    assert set(METRIC_COLUMNS).issubset(result.polygons.columns)
    assert QUALITY_COLUMNS.isdisjoint(result.polygons.columns)


def test_geometry_metrics_engine_formula_relationships() -> None:
    """The engine keeps the current metric formulas intact."""

    result = GeometryMetricsEngine().calculate(make_polygons(), PROJECTED_CRS)
    polygons = result.polygons

    assert np.allclose(polygons["area_ha"], polygons["area_m2"] / 10_000)
    assert np.allclose(polygons["area_km2"], polygons["area_m2"] / 1_000_000)
    assert np.allclose(polygons["area_acres"], polygons["area_m2"] * M2_TO_ACRES)
    assert np.allclose(
        polygons["compactness"],
        (polygons["perimeter_m"] ** 2) / polygons["area_m2"],
    )
    assert np.allclose(
        polygons["circularity"],
        (4 * math.pi * polygons["area_m2"]) / (polygons["perimeter_m"] ** 2),
    )
    assert (polygons["rectangularity"].between(0, 1)).all()
    assert (polygons["aspect_ratio"] >= 1).all()
    assert polygons["aspect_ratio"].max() > 1.1


def test_geometry_metrics_engine_supports_polygon_and_multipolygon() -> None:
    """Polygon and MultiPolygon inputs receive metrics without filtering."""

    polygons = make_multipolygon_frame()
    result = GeometryMetricsEngine().calculate(polygons, PROJECTED_CRS)

    assert len(result.polygons) == 2
    assert set(result.polygons.geometry.geom_type) == {"Polygon", "MultiPolygon"}
    assert (result.polygons["area_m2"] > 0).all()
    assert (result.polygons["perimeter_m"] > 0).all()


def test_geometry_metrics_engine_empty_geodataframe_contract() -> None:
    """The isolated engine handles empty GeoDataFrames without changing runtime."""

    empty = gpd.GeoDataFrame(
        {"plot_id": pd.Series(dtype="object")},
        geometry=gpd.GeoSeries([], crs="EPSG:4326"),
        crs="EPSG:4326",
    )

    result = GeometryMetricsEngine().calculate(empty, PROJECTED_CRS)

    assert result.polygons.empty
    assert str(result.polygons.crs) == "EPSG:4326"
    assert list(result.polygons.columns) == ["plot_id", "geometry", *METRIC_COLUMNS]
    assert all(value == 0.0 for value in result.statistics.values())


def test_geometry_metrics_engine_invalid_inputs() -> None:
    """Invalid explicit inputs fail with clear exceptions."""

    engine = GeometryMetricsEngine()

    with pytest.raises(TypeError, match="GeoDataFrame"):
        engine.calculate(object(), PROJECTED_CRS)  # type: ignore[arg-type]

    no_crs = gpd.GeoDataFrame(
        {"geometry": [Polygon([(0, 0), (1, 0), (1, 1), (0, 0)])]},
        geometry="geometry",
    )
    with pytest.raises(ValueError, match="CRS"):
        engine.calculate(no_crs, PROJECTED_CRS)

    with pytest.raises(ValueError, match="non-empty"):
        engine.calculate(make_polygons(), "")

    points = gpd.GeoDataFrame(
        {"geometry": [Point(-70.0, -33.0)]},
        geometry="geometry",
        crs="EPSG:4326",
    )
    with pytest.raises(ValueError, match="Polygon and MultiPolygon"):
        engine.calculate(points, PROJECTED_CRS)


def test_geometry_metrics_engine_ab_matches_prediction_vectorizer() -> None:
    """Compare the isolated engine against current PredictionVectorizer metrics."""

    polygons = make_multipolygon_frame()

    vectorizer = PredictionVectorizer()
    vectorizer.gdf = polygons.copy(deep=True)
    vectorizer.projected_crs = PROJECTED_CRS
    vectorizer.calculate_final_attributes()

    engine_result = GeometryMetricsEngine().calculate(polygons, PROJECTED_CRS)

    assert list(engine_result.polygons.columns) == list(vectorizer.gdf.columns)
    assert len(engine_result.polygons) == len(vectorizer.gdf)
    assert str(engine_result.polygons.crs) == str(vectorizer.gdf.crs)
    assert engine_result.polygons.geometry.equals(vectorizer.gdf.geometry)
    assert_metric_values_close(engine_result.polygons, vectorizer.gdf)

    assert engine_result.statistics == vectorizer.vector_statistics


def test_geometry_metrics_engine_has_no_file_or_config_side_effects(
    tmp_path: Path,
) -> None:
    """The isolated engine does not write files, change routes, or mutate input."""

    polygons = make_polygons()
    original_columns = list(polygons.columns)
    original_geometry = polygons.geometry.copy()
    before_files = set(tmp_path.iterdir())

    result = GeometryMetricsEngine().calculate(polygons, PROJECTED_CRS)

    assert set(tmp_path.iterdir()) == before_files
    assert list(polygons.columns) == original_columns
    assert polygons.geometry.equals(original_geometry)
    assert QUALITY_COLUMNS.isdisjoint(result.polygons.columns)

