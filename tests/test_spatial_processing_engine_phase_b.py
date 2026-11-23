"""Tests for isolated Sprint 4 SpatialProcessingEngine Phase B."""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from rasterio.coords import BoundingBox
from rasterio.transform import from_origin
from shapely.geometry import MultiPolygon, Point, Polygon, box

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.geometry_metrics_engine import GeometryMetricsEngine  # noqa: E402
from src.prediction_vectorizer import PredictionVectorizer  # noqa: E402
from src.spatial_processing_engine import (  # noqa: E402
    SpatialProcessingEngine,
    SpatialProcessingPhaseBResult,
)


TRANSFORM = from_origin(-70.0, -33.0, 0.0001, 0.0001)
CRS = "EPSG:4326"
PROJECTED_CRS = "EPSG:32719"
BOUNDS_SOUTH = BoundingBox(left=-70.0, bottom=-33.003, right=-69.997, top=-33.0)
PHASE_B_LOG_KEYS = [
    "dissolve",
    "remove_small_holes",
    "geometry_validation",
    "remove_small_islands",
    "geometry_simplification",
]
PHASE_B_TIMING_KEYS = [
    "project_to_metric_crs",
    "dissolve_nearby_polygons",
    "remove_small_holes",
    "validate_geometries",
    "remove_small_islands",
    "geometry_simplification",
    "restore_geographic_crs",
]
FORBIDDEN_PHASE_B_COLUMNS = {
    "area_m2",
    "compactness",
    "quality_score",
    "quality_class",
    "processing_date",
}


def make_phase_a_mask() -> np.ndarray:
    """Build a deterministic binary mask reusable for Phase A -> Phase B."""

    mask = np.zeros((30, 30), dtype=np.uint8)
    mask[3:11, 3:11] = 1
    mask[18:27, 18:27] = 1
    mask[0, 0] = 1
    return mask


def make_binary_statistics(binary: np.ndarray) -> dict[str, object]:
    """Create current operational binary statistics for a mask."""

    return {
        "total_pixels": int(binary.size),
        "valid_pixels": int(binary.size),
        "nodata_pixels": 0,
        "detected_pixels": int(binary.sum()),
        "coverage_percent": float(binary.sum() / binary.size) * 100.0,
    }


def prepare_phase_a_vectorizer(binary: np.ndarray) -> PredictionVectorizer:
    """Prepare vectorizer state like the operational pipeline does."""

    vectorizer = PredictionVectorizer()
    vectorizer.binary = binary.copy()
    vectorizer.transform = TRANSFORM
    vectorizer.crs = CRS
    vectorizer.bounds = BOUNDS_SOUTH
    vectorizer.binary_statistics = make_binary_statistics(binary)
    return vectorizer


def build_phase_b_vectorizer(
    polygons: gpd.GeoDataFrame,
    *,
    projected_crs: str = PROJECTED_CRS,
    binary_statistics: dict[str, object] | None = None,
    vector_statistics: dict[str, object] | None = None,
) -> PredictionVectorizer:
    """Prepare vectorizer state for isolated Phase B A/B checks."""

    vectorizer = PredictionVectorizer()
    vectorizer.gdf = polygons.copy(deep=True)
    vectorizer.projected_crs = projected_crs
    vectorizer.binary_statistics = copy.deepcopy(binary_statistics or {})
    vectorizer.vector_statistics = copy.deepcopy(vector_statistics or {})
    return vectorizer


def make_geographic_polygons() -> gpd.GeoDataFrame:
    """Create deterministic polygons in the source geographic CRS."""

    first = Polygon(
        [
            (-70.0000, -33.0000),
            (-69.9992, -33.0000),
            (-69.9992, -33.0005),
            (-70.0000, -33.0005),
            (-70.0000, -33.0000),
        ]
    )
    second = Polygon(
        [
            (-69.9988, -33.0002),
            (-69.9981, -33.0002),
            (-69.9981, -33.0008),
            (-69.9988, -33.0008),
            (-69.9988, -33.0002),
        ]
    )

    return gpd.GeoDataFrame(
        {
            "polygon_uuid": ["POLY_000001", "POLY_000002"],
            "pixel_count": [32, 41],
            "polygon_id": [1, 2],
            "geometry": [first, second],
        },
        geometry="geometry",
        crs=CRS,
    )


def make_metric_dissolve_polygons() -> gpd.GeoDataFrame:
    """Create projected polygons that exercise dissolve merge/no-merge paths."""

    close_a = box(0, 0, 10, 10)
    close_b = box(18, 0, 28, 10)
    far_polygon = box(70, 0, 82, 12)
    multipolygon = MultiPolygon(
        [
            box(120, 0, 132, 12),
            box(155, 0, 167, 12),
        ]
    )

    return gpd.GeoDataFrame(
        {
            "polygon_uuid": [
                "POLY_000001",
                "POLY_000002",
                "POLY_000003",
                "POLY_000004",
            ],
            "pixel_count": [20, 21, 22, 23],
            "polygon_id": [1, 2, 3, 4],
            "geometry": [close_a, close_b, far_polygon, multipolygon],
        },
        geometry="geometry",
        crs=PROJECTED_CRS,
    )


def make_metric_hole_polygons() -> gpd.GeoDataFrame:
    """Create polygons and multipolygons with holes around the current threshold."""

    small_hole = Polygon(
        [(0, 0), (40, 0), (40, 40), (0, 40), (0, 0)],
        holes=[[(5, 5), (10, 5), (10, 10), (5, 10), (5, 5)]],
    )
    large_hole = Polygon(
        [(60, 0), (100, 0), (100, 40), (60, 40), (60, 0)],
        holes=[[(65, 5), (90, 5), (90, 30), (65, 30), (65, 5)]],
    )
    mixed_holes = Polygon(
        [(120, 0), (170, 0), (170, 50), (120, 50), (120, 0)],
        holes=[
            [(125, 5), (130, 5), (130, 10), (125, 10), (125, 5)],
            [(135, 5), (160, 5), (160, 30), (135, 30), (135, 5)],
        ],
    )
    multipolygon_with_hole = MultiPolygon(
        [
            Polygon(
                [(190, 0), (230, 0), (230, 40), (190, 40), (190, 0)],
                holes=[[(195, 5), (200, 5), (200, 10), (195, 10), (195, 5)]],
            ),
            box(235, 0, 245, 10),
        ]
    )

    return gpd.GeoDataFrame(
        {
            "polygon_uuid": [
                "POLY_000001",
                "POLY_000002",
                "POLY_000003",
                "POLY_000004",
            ],
            "pixel_count": [11, 12, 13, 14],
            "polygon_id": [1, 2, 3, 4],
            "geometry": [
                small_hole,
                large_hole,
                mixed_holes,
                multipolygon_with_hole,
            ],
        },
        geometry="geometry",
        crs=PROJECTED_CRS,
    )


def make_invalid_metric_polygons() -> gpd.GeoDataFrame:
    """Create a GeoDataFrame with a reproducible invalid polygon."""

    invalid = Polygon([(0, 0), (20, 20), (0, 20), (20, 0), (0, 0)])
    valid = box(40, 0, 60, 20)

    return gpd.GeoDataFrame(
        {
            "polygon_uuid": ["POLY_000001", "POLY_000002"],
            "pixel_count": [15, 16],
            "polygon_id": [1, 2],
            "geometry": [invalid, valid],
        },
        geometry="geometry",
        crs=PROJECTED_CRS,
    )


def make_metric_island_polygons() -> gpd.GeoDataFrame:
    """Create multipolygons covering current island cleanup branches."""

    single_large_plus_small = MultiPolygon(
        [
            box(0, 0, 25, 25),
            box(30, 0, 40, 10),
        ]
    )
    two_large_parts = MultiPolygon(
        [
            box(60, 0, 80, 20),
            box(90, 0, 110, 20),
        ]
    )
    all_small_parts = MultiPolygon(
        [
            box(120, 0, 130, 10),
            box(135, 0, 145, 10),
        ]
    )

    return gpd.GeoDataFrame(
        {
            "polygon_uuid": [
                "POLY_000001",
                "POLY_000002",
                "POLY_000003",
            ],
            "pixel_count": [17, 18, 19],
            "polygon_id": [1, 2, 3],
            "geometry": [
                single_large_plus_small,
                two_large_parts,
                all_small_parts,
            ],
        },
        geometry="geometry",
        crs=PROJECTED_CRS,
    )


def make_simplification_polygons() -> gpd.GeoDataFrame:
    """Create projected polygons with many vertices for simplification tests."""

    zigzag_coords = [
        (0, 0),
        (5, 0),
        (10, 2),
        (15, 0),
        (20, 2),
        (25, 0),
        (30, 2),
        (35, 0),
        (40, 0),
        (40, 25),
        (35, 25),
        (30, 23),
        (25, 25),
        (20, 23),
        (15, 25),
        (10, 23),
        (5, 25),
        (0, 25),
        (0, 0),
    ]
    simple = box(60, 0, 85, 20)

    return gpd.GeoDataFrame(
        {
            "polygon_uuid": ["POLY_000001", "POLY_000002"],
            "pixel_count": [24, 25],
            "polygon_id": [1, 2],
            "geometry": [Polygon(zigzag_coords), simple],
        },
        geometry="geometry",
        crs=PROJECTED_CRS,
    )


def make_empty_phase_b_polygons() -> gpd.GeoDataFrame:
    """Create an empty explicit input for the isolated Phase B API."""

    return gpd.GeoDataFrame(
        {
            "polygon_uuid": pd.Series(dtype="object"),
            "pixel_count": pd.Series(dtype="int64"),
            "polygon_id": pd.Series(dtype="int64"),
        },
        geometry=gpd.GeoSeries([], crs=CRS),
        crs=CRS,
    )


def copy_dict(value: dict[str, object]) -> dict[str, object]:
    """Copy a shallow test dictionary."""

    return dict(value)


def area_in_crs(polygons: gpd.GeoDataFrame, crs: str) -> float:
    """Return total area after reprojection to a metric CRS."""

    if polygons.empty:
        return 0.0
    return float(polygons.to_crs(crs).geometry.area.sum())


def assert_geodataframes_phase_b_equal(
    left: gpd.GeoDataFrame,
    right: gpd.GeoDataFrame,
    *,
    tolerance: float = 1e-6,
) -> None:
    """Compare Phase B GeoDataFrames with GIS-suited tolerances."""

    assert list(left.columns) == list(right.columns)
    assert len(left) == len(right)
    assert str(left.crs) == str(right.crs)
    assert np.allclose(left.total_bounds, right.total_bounds, atol=tolerance, rtol=0.0)

    for column in left.columns:
        if column == "geometry":
            continue

        if pd.api.types.is_numeric_dtype(left[column]) and pd.api.types.is_numeric_dtype(
            right[column]
        ):
            assert np.allclose(
                left[column].to_numpy(),
                right[column].to_numpy(),
                rtol=1e-9,
                atol=tolerance,
                equal_nan=True,
            ), column
        else:
            assert left[column].tolist() == right[column].tolist(), column

    for left_geometry, right_geometry in zip(left.geometry, right.geometry, strict=True):
        assert left_geometry.equals_exact(right_geometry, tolerance=tolerance)


def test_spatial_processing_engine_phase_b_basic_construction_and_no_input_mutation() -> None:
    """The engine exposes an explicit Phase B result and leaves input untouched."""

    engine = SpatialProcessingEngine()
    polygons = make_geographic_polygons()
    original = polygons.copy(deep=True)

    result = engine.process_phase_b(polygons, PROJECTED_CRS)

    assert isinstance(result, SpatialProcessingPhaseBResult)
    assert isinstance(result.polygons, gpd.GeoDataFrame)
    assert result.projected_crs == PROJECTED_CRS
    assert str(result.original_crs) == CRS
    assert list(result.stage_timings) == PHASE_B_TIMING_KEYS
    assert polygons.equals(original)
    assert result.polygons is not polygons


def test_spatial_processing_engine_phase_b_projection_and_restoration_match_vectorizer() -> None:
    """Metric projection and CRS restoration mirror the current vectorizer."""

    engine = SpatialProcessingEngine()
    polygons = make_geographic_polygons()
    vectorizer = build_phase_b_vectorizer(polygons, projected_crs=PROJECTED_CRS)

    engine_projected, engine_original_crs = engine.project_to_metric_crs(
        polygons,
        PROJECTED_CRS,
    )
    vectorizer.project_to_metric_crs()

    assert str(engine_original_crs) == str(polygons.crs)
    assert_geodataframes_phase_b_equal(engine_projected, vectorizer.gdf)

    restored = engine.restore_geographic_crs(engine_projected, engine_original_crs)
    vectorizer.restore_geographic_crs()

    assert_geodataframes_phase_b_equal(restored, vectorizer.gdf)
    assert np.allclose(restored.total_bounds, polygons.total_bounds, atol=1e-9)


def test_spatial_processing_engine_phase_b_dissolve_ab_matches_vectorizer() -> None:
    """Dissolve preserves the current geometric and attribute-loss contract."""

    engine = SpatialProcessingEngine()
    polygons = make_metric_dissolve_polygons()
    binary_statistics = {
        "pixels_after_cleaning": 100,
        "removed_pixels": 7,
    }
    vectorizer = build_phase_b_vectorizer(
        polygons,
        projected_crs=PROJECTED_CRS,
        binary_statistics=binary_statistics,
    )

    engine_polygons, engine_log = engine.dissolve_nearby_polygons(
        polygons,
        binary_statistics,
    )
    vectorizer.dissolve_nearby_polygons()

    assert engine_log == vectorizer.processing_log["dissolve"]
    assert list(engine_polygons.columns) == ["geometry"]
    assert list(vectorizer.gdf.columns) == ["geometry"]
    assert_geodataframes_phase_b_equal(engine_polygons, vectorizer.gdf)
    assert area_in_crs(engine_polygons, PROJECTED_CRS) == pytest.approx(
        area_in_crs(vectorizer.gdf, PROJECTED_CRS),
        rel=1e-9,
        abs=1e-9,
    )


def test_spatial_processing_engine_phase_b_dissolve_disabled_documents_runtime_difference() -> None:
    """The isolated API completes even though run_spatial_pipeline still has the bug."""

    binary = make_phase_a_mask()
    phase_a_vectorizer = prepare_phase_a_vectorizer(binary)
    phase_a_vectorizer.detect_utm_crs()
    phase_a_vectorizer.clean_binary_mask()
    phase_a_vectorizer.polygonize()
    phase_a_vectorizer.remove_small_polygons()

    polygons = phase_a_vectorizer.gdf.copy(deep=True)
    vector_statistics = copy.deepcopy(phase_a_vectorizer.vector_statistics)
    binary_statistics = copy.deepcopy(phase_a_vectorizer.binary_statistics)

    engine = SpatialProcessingEngine()
    engine.spatial_dissolve_config["enabled"] = False

    vectorizer = build_phase_b_vectorizer(
        polygons,
        projected_crs=phase_a_vectorizer.projected_crs,
        binary_statistics=binary_statistics,
        vector_statistics=vector_statistics,
    )
    vectorizer.config["spatial_dissolve"]["enabled"] = False

    with pytest.raises(KeyError, match="dissolve"):
        vectorizer.run_spatial_pipeline()

    result = engine.process_phase_b(
        polygons,
        phase_a_vectorizer.projected_crs,
        vector_statistics,
        binary_statistics,
    )

    assert "dissolve" not in result.processing_log
    assert_geodataframes_phase_b_equal(result.polygons, vectorizer.gdf)


def test_spatial_processing_engine_phase_b_remove_small_holes_ab_matches_vectorizer() -> None:
    """Hole cleanup keeps or removes interiors exactly like the vectorizer."""

    engine = SpatialProcessingEngine()
    polygons = make_metric_hole_polygons()
    vectorizer = build_phase_b_vectorizer(polygons)

    engine_polygons, engine_log = engine.remove_small_holes(polygons)
    vectorizer.remove_small_holes()

    assert engine_log == vectorizer.processing_log["remove_small_holes"]
    assert_geodataframes_phase_b_equal(engine_polygons, vectorizer.gdf)
    assert len(engine_polygons.geometry.iloc[0].interiors) == 0
    assert len(engine_polygons.geometry.iloc[1].interiors) == 1
    assert len(engine_polygons.geometry.iloc[2].interiors) == 1
    assert engine_polygons.geometry.iloc[3].equals_exact(
        polygons.geometry.iloc[3],
        tolerance=0.0,
    )


def test_spatial_processing_engine_phase_b_geometry_validation_ab_matches_vectorizer() -> None:
    """Invalid-geometry repair mirrors buffer(0) behavior and logging."""

    engine = SpatialProcessingEngine()
    polygons = make_invalid_metric_polygons()
    vectorizer = build_phase_b_vectorizer(polygons)

    assert not bool(polygons.geometry.iloc[0].is_valid)

    engine_polygons, engine_log = engine.validate_geometries(polygons)
    vectorizer.validate_geometries()

    assert engine_log == vectorizer.processing_log["geometry_validation"]
    assert_geodataframes_phase_b_equal(engine_polygons, vectorizer.gdf)
    assert bool(engine_polygons.geometry.is_valid.all())


def test_spatial_processing_engine_phase_b_remove_small_islands_ab_matches_vectorizer() -> None:
    """Island cleanup preserves current MultiPolygon to Polygon conversions."""

    engine = SpatialProcessingEngine()
    polygons = make_metric_island_polygons()
    vectorizer = build_phase_b_vectorizer(polygons)

    engine_polygons, engine_log = engine.remove_small_islands(polygons)
    vectorizer.remove_small_islands()

    assert engine_log == vectorizer.processing_log["remove_small_islands"]
    assert_geodataframes_phase_b_equal(engine_polygons, vectorizer.gdf)
    assert engine_polygons.geometry.iloc[0].geom_type == "Polygon"
    assert engine_polygons.geometry.iloc[1].geom_type == "MultiPolygon"
    assert engine_polygons.geometry.iloc[2].geom_type == "MultiPolygon"


def test_spatial_processing_engine_phase_b_geometry_simplification_ab_matches_vectorizer() -> None:
    """Simplification preserves topology and current vertex accounting."""

    engine = SpatialProcessingEngine()
    polygons = make_simplification_polygons()
    vectorizer = build_phase_b_vectorizer(polygons)
    before_vertices = [
        engine.count_vertices(geometry) for geometry in polygons.geometry
    ]

    engine_polygons, engine_log = engine.geometry_simplification(polygons)
    vectorizer.geometry_simplification()

    assert engine_log == vectorizer.processing_log["geometry_simplification"]
    assert_geodataframes_phase_b_equal(engine_polygons, vectorizer.gdf)
    assert engine_log["vertices_after"] < engine_log["vertices_before"]

    for before, after_geometry in zip(before_vertices, engine_polygons.geometry, strict=True):
        assert engine.count_vertices(after_geometry) <= before


def test_spatial_processing_engine_phase_b_remove_small_holes_disabled_matches_vectorizer() -> None:
    """Disabled hole cleanup remains a no-op and emits no log entry."""

    engine = SpatialProcessingEngine()
    engine.polygon_cleanup_config["remove_small_holes_enabled"] = False
    polygons = make_metric_hole_polygons()
    vectorizer = build_phase_b_vectorizer(polygons)
    vectorizer.config["polygon_cleanup"]["remove_small_holes_enabled"] = False

    engine_polygons, engine_log = engine.remove_small_holes(polygons)
    vectorizer.remove_small_holes()

    assert engine_log is None
    assert vectorizer.processing_log == {}
    assert_geodataframes_phase_b_equal(engine_polygons, polygons)
    assert_geodataframes_phase_b_equal(vectorizer.gdf, polygons)


def test_spatial_processing_engine_phase_b_geometry_validation_disabled_matches_vectorizer() -> None:
    """Disabled validation remains a no-op and does not repair geometries."""

    engine = SpatialProcessingEngine()
    engine.polygon_cleanup_config["geometry_validation_enabled"] = False
    polygons = make_invalid_metric_polygons()
    vectorizer = build_phase_b_vectorizer(polygons)
    vectorizer.config["polygon_cleanup"]["geometry_validation_enabled"] = False

    engine_polygons, engine_log = engine.validate_geometries(polygons)
    vectorizer.validate_geometries()

    assert engine_log is None
    assert vectorizer.processing_log == {}
    assert_geodataframes_phase_b_equal(engine_polygons, polygons)
    assert_geodataframes_phase_b_equal(vectorizer.gdf, polygons)


def test_spatial_processing_engine_phase_b_remove_small_islands_disabled_matches_vectorizer() -> None:
    """Disabled island cleanup remains a no-op and emits no log entry."""

    engine = SpatialProcessingEngine()
    engine.polygon_cleanup_config["remove_small_islands_enabled"] = False
    polygons = make_metric_island_polygons()
    vectorizer = build_phase_b_vectorizer(polygons)
    vectorizer.config["polygon_cleanup"]["remove_small_islands_enabled"] = False

    engine_polygons, engine_log = engine.remove_small_islands(polygons)
    vectorizer.remove_small_islands()

    assert engine_log is None
    assert vectorizer.processing_log == {}
    assert_geodataframes_phase_b_equal(engine_polygons, polygons)
    assert_geodataframes_phase_b_equal(vectorizer.gdf, polygons)


def test_spatial_processing_engine_phase_b_simplification_disabled_matches_vectorizer() -> None:
    """Disabled simplification remains a no-op and emits no log entry."""

    engine = SpatialProcessingEngine()
    engine.polygon_cleanup_config["simplify_enabled"] = False
    polygons = make_simplification_polygons()
    vectorizer = build_phase_b_vectorizer(polygons)
    vectorizer.config["polygon_cleanup"]["simplify_enabled"] = False

    engine_polygons, engine_log = engine.geometry_simplification(polygons)
    vectorizer.geometry_simplification()

    assert engine_log is None
    assert vectorizer.processing_log == {}
    assert_geodataframes_phase_b_equal(engine_polygons, polygons)
    assert_geodataframes_phase_b_equal(vectorizer.gdf, polygons)


def test_spatial_processing_engine_phase_b_full_ab_matches_run_spatial_pipeline() -> None:
    """Full isolated Phase B matches the current vectorizer spatial pipeline."""

    binary = make_phase_a_mask()
    vectorizer = prepare_phase_a_vectorizer(binary)
    vectorizer.detect_utm_crs()
    vectorizer.clean_binary_mask()
    vectorizer.polygonize()
    vectorizer.remove_small_polygons()

    phase_b_input = vectorizer.gdf.copy(deep=True)
    input_vector_statistics = copy.deepcopy(vectorizer.vector_statistics)
    input_binary_statistics = copy.deepcopy(vectorizer.binary_statistics)

    result = SpatialProcessingEngine().process_phase_b(
        phase_b_input,
        vectorizer.projected_crs,
        input_vector_statistics,
        input_binary_statistics,
    )
    vectorizer.run_spatial_pipeline()

    assert result.vector_statistics == vectorizer.vector_statistics
    assert result.processing_log == {
        key: vectorizer.processing_log[key] for key in PHASE_B_LOG_KEYS
    }
    assert list(result.stage_timings) == PHASE_B_TIMING_KEYS
    assert all(isinstance(value, float) for value in result.stage_timings.values())
    assert_geodataframes_phase_b_equal(result.polygons, vectorizer.gdf, tolerance=1e-9)
    assert area_in_crs(result.polygons, PROJECTED_CRS) == pytest.approx(
        area_in_crs(vectorizer.gdf, PROJECTED_CRS),
        rel=1e-9,
        abs=1e-9,
    )
    assert sorted(set(result.polygons.geometry.geom_type)) == sorted(
        set(vectorizer.gdf.geometry.geom_type)
    )


def test_spatial_processing_engine_phase_b_composes_with_phase_a_and_geometry_metrics() -> None:
    """Phase A -> Phase B output can be consumed by GeometryMetricsEngine."""

    spatial_engine = SpatialProcessingEngine()
    binary = make_phase_a_mask()
    phase_a = spatial_engine.process_phase_a(
        binary,
        TRANSFORM,
        CRS,
        BOUNDS_SOUTH,
        make_binary_statistics(binary),
    )
    phase_b = spatial_engine.process_phase_b(
        phase_a.polygons,
        phase_a.projected_crs,
        phase_a.vector_statistics,
        phase_a.binary_statistics,
    )

    metrics_result = GeometryMetricsEngine().calculate(
        phase_b.polygons,
        phase_b.projected_crs,
    )

    assert str(phase_b.polygons.crs) == CRS
    assert not metrics_result.polygons.empty
    assert {"area_m2", "compactness", "rectangularity"}.issubset(
        metrics_result.polygons.columns
    )
    assert (metrics_result.polygons["area_m2"] > 0).all()


def test_spatial_processing_engine_phase_b_is_deterministic() -> None:
    """Repeated Phase B executions produce identical geometric outputs."""

    polygons = make_geographic_polygons()
    vector_statistics = {"polygonized_polygons": len(polygons)}
    binary_statistics = {"pixels_after_cleaning": 50, "removed_pixels": 3}
    engine = SpatialProcessingEngine()

    first = engine.process_phase_b(
        polygons,
        PROJECTED_CRS,
        vector_statistics,
        binary_statistics,
    )
    second = engine.process_phase_b(
        polygons,
        PROJECTED_CRS,
        vector_statistics,
        binary_statistics,
    )

    assert first.projected_crs == second.projected_crs
    assert str(first.original_crs) == str(second.original_crs)
    assert first.vector_statistics == second.vector_statistics
    assert first.processing_log == second.processing_log
    assert list(first.stage_timings) == list(second.stage_timings)
    assert all(isinstance(value, float) for value in first.stage_timings.values())
    assert all(isinstance(value, float) for value in second.stage_timings.values())
    assert_geodataframes_phase_b_equal(first.polygons, second.polygons)


def test_spatial_processing_engine_phase_b_invalid_inputs_and_empty_contract() -> None:
    """Explicit invalid inputs fail clearly; empty input is characterized locally."""

    engine = SpatialProcessingEngine()

    with pytest.raises(TypeError, match="GeoDataFrame"):
        engine.process_phase_b(object(), PROJECTED_CRS)  # type: ignore[arg-type]

    no_crs = gpd.GeoDataFrame(
        {"geometry": [Polygon([(0, 0), (1, 0), (1, 1), (0, 0)])]},
        geometry="geometry",
    )
    with pytest.raises(ValueError, match="CRS"):
        engine.process_phase_b(no_crs, PROJECTED_CRS)

    without_geometry = gpd.GeoDataFrame({"polygon_uuid": ["POLY_000001"]})
    with pytest.raises(ValueError, match="active geometry"):
        engine.process_phase_b(without_geometry, PROJECTED_CRS)

    with pytest.raises(ValueError, match="non-empty CRS string"):
        engine.process_phase_b(make_geographic_polygons(), "")

    points = gpd.GeoDataFrame(
        {"geometry": [Point(-70.0, -33.0)]},
        geometry="geometry",
        crs=CRS,
    )
    with pytest.raises(ValueError, match="Polygon and MultiPolygon"):
        engine.process_phase_b(points, PROJECTED_CRS)

    empty = make_empty_phase_b_polygons()
    result = engine.process_phase_b(empty, PROJECTED_CRS)

    assert result.polygons.empty
    assert str(result.polygons.crs) == CRS
    assert list(result.polygons.columns) == ["geometry"]
    assert result.processing_log["dissolve"]["before"] == 0
    assert result.processing_log["geometry_simplification"]["vertices_before"] == 0


def test_spatial_processing_engine_phase_b_has_no_side_effects(
    tmp_path: Path,
) -> None:
    """Phase B does not write files, mutate input, or touch later-stage outputs."""

    engine = SpatialProcessingEngine()
    polygons = make_geographic_polygons()
    polygons_before = polygons.copy(deep=True)
    vector_statistics = {"polygonized_polygons": len(polygons)}
    vector_statistics_before = copy_dict(vector_statistics)
    dissolve_config_before = copy.deepcopy(engine.spatial_dissolve_config)
    cleanup_config_before = copy.deepcopy(engine.polygon_cleanup_config)
    morphology_config_before = copy.deepcopy(engine.morphology_config)
    before_files = set(tmp_path.iterdir())

    result = engine.process_phase_b(
        polygons,
        PROJECTED_CRS,
        vector_statistics,
        {"pixels_after_cleaning": 50, "removed_pixels": 1},
    )

    assert set(tmp_path.iterdir()) == before_files
    assert polygons.equals(polygons_before)
    assert vector_statistics == vector_statistics_before
    assert engine.spatial_dissolve_config == dissolve_config_before
    assert engine.polygon_cleanup_config == cleanup_config_before
    assert engine.morphology_config == morphology_config_before
    assert FORBIDDEN_PHASE_B_COLUMNS.isdisjoint(result.polygons.columns)
    assert "quality_score" not in result.vector_statistics
    assert "quality_class" not in result.vector_statistics
