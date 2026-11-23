"""Tests for the isolated Sprint 4 PolygonQualityEngine."""

from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Polygon

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (  # noqa: E402
    ENABLE_SHAPE_FILTER,
    SHAPE_QUALITY_THRESHOLD,
    SHAPE_SCORE_WEIGHTS,
)
from src.geometry_metrics_engine import GeometryMetricsEngine  # noqa: E402
from src.polygon_quality_engine import (  # noqa: E402
    QUALITY_COLUMNS,
    REQUIRED_METRIC_COLUMNS,
    PolygonQualityEngine,
    PolygonQualityResult,
)
from src.prediction_vectorizer import PredictionVectorizer  # noqa: E402


PROJECTED_CRS = "EPSG:32719"
STAGE_STATISTIC_KEYS = [
    "status",
    "enabled",
    "mean_quality_score",
    "median_quality_score",
    "min_quality_score",
    "max_quality_score",
]


def make_geometry(index: int) -> Polygon:
    """Create a simple deterministic polygon for quality-only fixtures."""

    x = float(index)
    return Polygon([(x, 0.0), (x + 1.0, 0.0), (x + 1.0, 1.0), (x, 0.0)])


def make_metric_polygons() -> gpd.GeoDataFrame:
    """Create precomputed metric rows without requiring CRS projection."""

    return gpd.GeoDataFrame(
        {
            "plot_id": ["A", "B", "C"],
            "area_m2": [100.0, 1000.0, 2000.0],
            "compactness": [12.0, 20.0, 40.0],
            "circularity": [0.25, 0.55, 0.95],
            "rectangularity": [0.55, 0.70, 0.90],
            "aspect_ratio": [2.5, 5.0, 10.0],
            "geometry": [make_geometry(0), make_geometry(2), make_geometry(4)],
        },
        geometry="geometry",
        crs="EPSG:4326",
    )


def make_tied_metric_polygons() -> gpd.GeoDataFrame:
    """Create identical metric rows to exercise rank ties."""

    return gpd.GeoDataFrame(
        {
            "plot_id": ["A", "B", "C"],
            "area_m2": [1000.0, 1000.0, 1000.0],
            "compactness": [10.0, 10.0, 10.0],
            "circularity": [0.5, 0.5, 0.5],
            "rectangularity": [0.85, 0.85, 0.85],
            "aspect_ratio": [2.5, 2.5, 2.5],
            "geometry": [make_geometry(0), make_geometry(2), make_geometry(4)],
        },
        geometry="geometry",
        crs="EPSG:4326",
    )


def make_raw_polygons() -> gpd.GeoDataFrame:
    """Create polygons suited for composition with GeometryMetricsEngine."""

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
            "plot_id": ["raw-A", "raw-B"],
            "geometry": [rectangle, tall_rectangle],
        },
        geometry="geometry",
        crs="EPSG:4326",
    )


def assert_quality_columns_close(
    left: gpd.GeoDataFrame,
    right: gpd.GeoDataFrame,
) -> None:
    """Compare all quality attributes against the current vectorizer."""

    assert np.allclose(left["quality_score"], right["quality_score"])
    assert left["quality_class"].tolist() == right["quality_class"].tolist()
    assert left["quality_rank"].tolist() == right["quality_rank"].tolist()
    assert left["quality_percentile"].tolist() == right["quality_percentile"].tolist()


def test_polygon_quality_engine_basic_construction_and_no_input_mutation() -> None:
    """The engine returns an explicit result and leaves input unchanged."""

    engine = PolygonQualityEngine()
    polygons = make_metric_polygons()
    original = polygons.copy(deep=True)

    result = engine.score(polygons)

    assert isinstance(result, PolygonQualityResult)
    assert isinstance(result.polygons, gpd.GeoDataFrame)
    assert isinstance(result.statistics, dict)
    assert list(polygons.columns) == list(original.columns)
    assert polygons.equals(original)
    assert result.polygons is not polygons


def test_polygon_quality_engine_appends_expected_columns_without_reordering() -> None:
    """Quality columns are appended without filtering or row reordering."""

    polygons = make_metric_polygons()
    result = PolygonQualityEngine().score(polygons)

    assert list(result.polygons.columns) == [
        *list(polygons.columns),
        *QUALITY_COLUMNS,
    ]
    assert result.polygons["plot_id"].tolist() == polygons["plot_id"].tolist()
    assert result.polygons.index.tolist() == polygons.index.tolist()
    assert result.polygons.geometry.equals(polygons.geometry)
    assert len(result.polygons) == len(polygons)


def test_polygon_quality_engine_subscore_formulas_and_threshold_classes() -> None:
    """Subscores and class thresholds keep the current vectorizer behavior."""

    engine = PolygonQualityEngine()
    percentile_context = {
        "compactness_p05": 10.0,
        "compactness_p95": 30.0,
        "circularity_p05": 0.20,
        "circularity_p95": 0.80,
    }

    assert engine.calculate_area_score(150.0) == 0.0
    assert engine.calculate_area_score(1000.0) == 1.0
    assert engine.calculate_area_score(2000.0) == 0.60
    assert engine.calculate_compactness_score(10.0, percentile_context) == 1.0
    assert engine.calculate_compactness_score(30.0, percentile_context) == 0.0
    assert engine.calculate_circularity_score(0.20, percentile_context) == 0.0
    assert engine.calculate_circularity_score(0.80, percentile_context) == 1.0
    assert engine.calculate_rectangularity_score(0.55) == 0.0
    assert engine.calculate_rectangularity_score(0.85) == 1.0
    assert engine.calculate_aspect_score(2.5) == 1.0
    assert engine.calculate_aspect_score(10.0) == 0.20

    assert engine.get_quality_class(90.0) == "Excellent"
    assert engine.get_quality_class(75.0) == "Very Good"
    assert engine.get_quality_class(60.0) == "Good"
    assert engine.get_quality_class(45.0) == "Fair"
    assert engine.get_quality_class(30.0) == "Poor"
    assert engine.get_quality_class(29.9) == "Very Poor"


def test_polygon_quality_engine_rank_percentile_and_ties() -> None:
    """Ranking uses min rank descending and current percentile formula."""

    result = PolygonQualityEngine().score(make_metric_polygons())
    scores = result.polygons["quality_score"]

    assert result.polygons["quality_rank"].tolist() == (
        scores.rank(method="min", ascending=False).astype(int).tolist()
    )
    polygon_count = len(result.polygons)
    expected_percentiles = (
        ((polygon_count - result.polygons["quality_rank"]) / (polygon_count - 1))
        * 100
    ).round(1)
    assert result.polygons["quality_percentile"].tolist() == (
        expected_percentiles.tolist()
    )

    tied = PolygonQualityEngine().score(make_tied_metric_polygons()).polygons

    assert tied["quality_score"].tolist() == [80.0, 80.0, 80.0]
    assert tied["quality_rank"].tolist() == [1, 1, 1]
    assert tied["quality_percentile"].tolist() == [100.0, 100.0, 100.0]


def test_polygon_quality_engine_single_polygon_percentile_contract() -> None:
    """One polygon receives percentile 100.0 without division by zero."""

    result = PolygonQualityEngine().score(make_tied_metric_polygons().iloc[[0]])

    assert result.polygons["quality_score"].tolist() == [80.0]
    assert result.polygons["quality_rank"].tolist() == [1]
    assert result.polygons["quality_percentile"].tolist() == [100.0]


def test_polygon_quality_engine_empty_geodataframe_contract() -> None:
    """An empty metric GeoDataFrame is accepted without inventing rows."""

    empty = gpd.GeoDataFrame(
        {
            "plot_id": pd.Series(dtype="object"),
            "area_m2": pd.Series(dtype="float64"),
            "compactness": pd.Series(dtype="float64"),
            "circularity": pd.Series(dtype="float64"),
            "rectangularity": pd.Series(dtype="float64"),
            "aspect_ratio": pd.Series(dtype="float64"),
        },
        geometry=gpd.GeoSeries([], crs="EPSG:4326"),
        crs="EPSG:4326",
    )

    result = PolygonQualityEngine().score(empty)

    assert result.polygons.empty
    assert list(result.polygons.columns) == [
        "plot_id",
        *REQUIRED_METRIC_COLUMNS,
        "geometry",
        *QUALITY_COLUMNS,
    ]
    assert result.statistics == {
        "status": "completed",
        "enabled": True,
        "mean_quality_score": None,
        "median_quality_score": None,
        "min_quality_score": None,
        "max_quality_score": None,
        "quality_distribution": {
            "excellent": 0,
            "very_good": 0,
            "good": 0,
            "fair": 0,
            "poor": 0,
            "very_poor": 0,
        },
    }


def test_polygon_quality_engine_invalid_inputs() -> None:
    """Invalid explicit inputs fail before scoring."""

    engine = PolygonQualityEngine()

    with pytest.raises(TypeError, match="GeoDataFrame"):
        engine.score(object())  # type: ignore[arg-type]

    missing_geometry = gpd.GeoDataFrame(
        {column: [1.0] for column in REQUIRED_METRIC_COLUMNS}
    )
    with pytest.raises(ValueError, match="geometry"):
        engine.score(missing_geometry)

    missing_metric = make_metric_polygons().drop(columns=["compactness"])
    with pytest.raises(ValueError, match="compactness"):
        engine.score(missing_metric)

    non_numeric = make_metric_polygons()
    non_numeric["area_m2"] = ["large", "medium", "small"]
    with pytest.raises(TypeError, match="numeric"):
        engine.score(non_numeric)


def test_polygon_quality_engine_ab_matches_prediction_vectorizer() -> None:
    """Compare isolated quality scoring against current PredictionVectorizer."""

    polygons = make_metric_polygons()

    vectorizer = PredictionVectorizer()
    vectorizer.gdf = polygons.copy(deep=True)
    vectorizer.calculate_geometry_score()

    engine_result = PolygonQualityEngine().score(polygons)

    assert list(engine_result.polygons.columns) == list(vectorizer.gdf.columns)
    assert engine_result.polygons["plot_id"].tolist() == vectorizer.gdf[
        "plot_id"
    ].tolist()
    assert engine_result.polygons.geometry.equals(vectorizer.gdf.geometry)
    assert_quality_columns_close(engine_result.polygons, vectorizer.gdf)

    expected_stage_statistics = vectorizer.processing_log["calculate_shape_score"]
    assert {
        key: engine_result.statistics[key]
        for key in STAGE_STATISTIC_KEYS
    } == expected_stage_statistics


def test_polygon_quality_engine_composes_after_geometry_metrics_engine() -> None:
    """The quality engine can consume metric output without direct integration."""

    metric_result = GeometryMetricsEngine().calculate(
        make_raw_polygons(),
        PROJECTED_CRS,
    )
    quality_result = PolygonQualityEngine().score(metric_result.polygons)

    assert set(QUALITY_COLUMNS).issubset(quality_result.polygons.columns)
    assert quality_result.polygons["plot_id"].tolist() == ["raw-A", "raw-B"]
    assert quality_result.polygons.geometry.equals(metric_result.polygons.geometry)
    assert metric_result.polygons.geometry.equals(make_raw_polygons().geometry)


def test_polygon_quality_engine_has_no_file_filter_or_config_side_effects(
    tmp_path: Path,
) -> None:
    """The isolated engine does not write files, filter rows, or alter config."""

    polygons = make_metric_polygons()
    original = polygons.copy(deep=True)
    before_files = set(tmp_path.iterdir())
    shape_score_weights = SHAPE_SCORE_WEIGHTS.copy()

    result = PolygonQualityEngine().score(polygons)

    assert set(tmp_path.iterdir()) == before_files
    assert polygons.equals(original)
    assert len(result.polygons) == len(polygons)
    assert result.polygons["plot_id"].tolist() == polygons["plot_id"].tolist()
    assert ENABLE_SHAPE_FILTER is True
    assert SHAPE_QUALITY_THRESHOLD == 45.0
    assert SHAPE_SCORE_WEIGHTS == shape_score_weights
