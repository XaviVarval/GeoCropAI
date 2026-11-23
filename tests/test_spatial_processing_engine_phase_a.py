"""Tests for isolated Sprint 4 SpatialProcessingEngine Phase A."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pytest
from rasterio.coords import BoundingBox
from rasterio.transform import from_origin

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import prediction_vectorizer as vectorizer_module  # noqa: E402
from src import spatial_processing_engine as spatial_module  # noqa: E402
from src.prediction_vectorizer import PredictionVectorizer  # noqa: E402
from src.spatial_processing_engine import (  # noqa: E402
    MaskCleaningResult,
    PolygonizationResult,
    RemoveSmallPolygonsResult,
    SpatialProcessingEngine,
    SpatialProcessingPhaseAResult,
    UTMDetectionResult,
)


TRANSFORM = from_origin(-70.0, -33.0, 0.0001, 0.0001)
CRS = "EPSG:4326"
BOUNDS_SOUTH = BoundingBox(left=-70.0, bottom=-33.003, right=-69.997, top=-33.0)
BOUNDS_NORTH = BoundingBox(left=-70.0, bottom=32.997, right=-69.997, top=33.0)


def make_detection_mask() -> np.ndarray:
    """Build a deterministic binary mask with two stable regions."""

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


def prepare_vectorizer(binary: np.ndarray) -> PredictionVectorizer:
    """Prepare PredictionVectorizer state for Phase A A/B checks."""

    vectorizer = PredictionVectorizer()
    vectorizer.binary = binary.copy()
    vectorizer.transform = TRANSFORM
    vectorizer.crs = CRS
    vectorizer.bounds = BOUNDS_SOUTH
    vectorizer.binary_statistics = make_binary_statistics(binary)
    return vectorizer


def assert_geodataframes_phase_a_equal(
    left: gpd.GeoDataFrame,
    right: gpd.GeoDataFrame,
) -> None:
    """Compare Phase A GeoDataFrames with current vectorizer tolerance."""

    assert list(left.columns) == list(right.columns)
    assert len(left) == len(right)
    assert str(left.crs) == str(right.crs)
    assert left["polygon_uuid"].tolist() == right["polygon_uuid"].tolist()
    assert left["pixel_count"].tolist() == right["pixel_count"].tolist()
    if "polygon_id" in left:
        assert left["polygon_id"].tolist() == right["polygon_id"].tolist()

    for left_geometry, right_geometry in zip(left.geometry, right.geometry, strict=True):
        assert left_geometry.equals_exact(right_geometry, tolerance=1e-12)


def test_spatial_processing_engine_phase_a_basic_construction() -> None:
    """The engine exposes explicit Phase A result objects."""

    engine = SpatialProcessingEngine()
    binary = make_detection_mask()

    result = engine.process_phase_a(
        binary,
        TRANSFORM,
        CRS,
        BOUNDS_SOUTH,
        make_binary_statistics(binary),
    )

    assert isinstance(result, SpatialProcessingPhaseAResult)
    assert isinstance(result.polygons, gpd.GeoDataFrame)
    assert result.projected_crs == "EPSG:32719"
    assert result.utm_zone == 19
    assert "morphological_cleaning" in result.processing_log
    assert "remove_small_polygons" in result.processing_log


def test_spatial_processing_engine_detects_utm_like_vectorizer() -> None:
    """UTM detection mirrors PredictionVectorizer.detect_utm_crs()."""

    engine = SpatialProcessingEngine()

    south = engine.detect_utm_crs(BOUNDS_SOUTH)
    north = engine.detect_utm_crs(BOUNDS_NORTH)

    assert isinstance(south, UTMDetectionResult)
    assert south.utm_zone == 19
    assert south.projected_crs == "EPSG:32719"
    assert north.utm_zone == 19
    assert north.projected_crs == "EPSG:32619"

    vectorizer = prepare_vectorizer(make_detection_mask())
    vectorizer.detect_utm_crs()
    assert south.utm_zone == vectorizer.utm_zone
    assert south.projected_crs == vectorizer.projected_crs


def test_spatial_processing_engine_clean_binary_mask_matches_vectorizer() -> None:
    """Mask cleaning, statistics, and log entries match the current vectorizer."""

    binary = make_detection_mask()
    engine = SpatialProcessingEngine()
    vectorizer = prepare_vectorizer(binary)

    engine_result = engine.clean_binary_mask(binary, make_binary_statistics(binary))
    vectorizer.clean_binary_mask()

    assert isinstance(engine_result, MaskCleaningResult)
    assert np.array_equal(engine_result.binary, vectorizer.binary)
    assert engine_result.binary_statistics == vectorizer.binary_statistics
    assert engine_result.processing_log == {
        "morphological_cleaning": vectorizer.processing_log[
            "morphological_cleaning"
        ]
    }


def test_spatial_processing_engine_morphology_helpers_match_vectorizer() -> None:
    """Standalone morphology helpers keep vectorizer fallback formulas."""

    engine = SpatialProcessingEngine()
    vectorizer = PredictionVectorizer()
    mask = np.array(
        [
            [False, False, False, False],
            [False, True, True, False],
            [False, True, True, False],
            [False, False, False, False],
        ],
        dtype=bool,
    )

    assert np.array_equal(engine.binary_erode(mask, 3), vectorizer.binary_erode(mask, 3))
    assert np.array_equal(
        engine.binary_dilate(mask, 3),
        vectorizer.binary_dilate(mask, 3),
    )


def test_spatial_processing_engine_clean_binary_mask_morphology_disabled_ab() -> None:
    """Disabled morphology matches the current vectorizer no-op behavior."""

    binary = make_detection_mask()
    binary_before = binary.copy()
    statistics = make_binary_statistics(binary)
    statistics_before = copy_dict(statistics)

    engine = SpatialProcessingEngine()
    engine.morphology_config["enabled"] = False

    vectorizer = prepare_vectorizer(binary)
    vectorizer.config["morphology"]["enabled"] = False
    vectorizer_binary_before = vectorizer.binary.copy()
    vectorizer_statistics_before = copy_dict(vectorizer.binary_statistics)

    engine_result = engine.clean_binary_mask(binary, statistics)
    vectorizer.clean_binary_mask()

    assert np.array_equal(engine_result.binary, binary)
    assert engine_result.binary.dtype == binary.dtype
    assert engine_result.binary.shape == binary.shape
    assert engine_result.binary_statistics == statistics_before
    assert engine_result.processing_log == {}

    assert np.array_equal(vectorizer.binary, binary)
    assert vectorizer.binary.dtype == binary.dtype
    assert vectorizer.binary.shape == binary.shape
    assert vectorizer.binary_statistics == vectorizer_statistics_before
    assert vectorizer.processing_log == {}

    assert np.array_equal(binary, binary_before)
    assert statistics == statistics_before
    assert np.array_equal(vectorizer.binary, vectorizer_binary_before)


def test_spatial_processing_engine_full_morphology_fallback_without_scipy_ab(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The complete no-SciPy fallback matches PredictionVectorizer exactly."""

    mask = np.array(
        [
            [0, 0, 0, 0, 0, 0],
            [0, 1, 1, 0, 0, 0],
            [0, 1, 0, 0, 1, 0],
            [0, 0, 0, 1, 1, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
        ],
        dtype=np.uint8,
    )
    engine = SpatialProcessingEngine()
    vectorizer = PredictionVectorizer()

    monkeypatch.setattr(spatial_module, "ndimage", None)
    monkeypatch.setattr(vectorizer_module, "ndimage", None)

    engine_result = engine.apply_gentle_morphology(mask, 3, 1, 1)
    vectorizer_result = vectorizer.apply_gentle_morphology(mask, 3, 1, 1)

    assert np.array_equal(engine_result, vectorizer_result)
    assert engine_result.dtype == np.uint8
    assert vectorizer_result.dtype == np.uint8
    assert engine_result.shape == mask.shape
    assert vectorizer_result.shape == mask.shape
    assert int(engine_result.sum()) == int(vectorizer_result.sum())


def test_spatial_processing_engine_polygonize_matches_vectorizer() -> None:
    """Polygonization preserves pixel_count, CRS, geometry, and initial UUIDs."""

    binary = make_detection_mask()
    engine = SpatialProcessingEngine()
    vectorizer = prepare_vectorizer(binary)
    vectorizer.clean_binary_mask()

    engine_result = engine.polygonize(vectorizer.binary, TRANSFORM, CRS)
    vectorizer.polygonize()

    assert isinstance(engine_result, PolygonizationResult)
    assert engine_result.vector_statistics == vectorizer.vector_statistics
    assert_geodataframes_phase_a_equal(engine_result.polygons, vectorizer.gdf)
    assert "polygon_id" not in engine_result.polygons.columns


def test_spatial_processing_engine_remove_small_polygons_preserves_entities() -> None:
    """remove_small_polygons assigns IDs but does not remove detections."""

    binary = make_detection_mask()
    engine = SpatialProcessingEngine()
    polygons = engine.polygonize(
        engine.clean_binary_mask(binary).binary,
        TRANSFORM,
        CRS,
    ).polygons
    original = polygons.copy(deep=True)

    result = engine.remove_small_polygons(
        polygons,
        {"polygonized_polygons": len(polygons)},
    )

    assert isinstance(result, RemoveSmallPolygonsResult)
    assert len(result.polygons) == len(original)
    assert result.polygons.index.tolist() == list(range(len(original)))
    assert result.polygons["polygon_id"].tolist() == [1, 2]
    assert result.polygons["polygon_uuid"].tolist() == ["POLY_000001", "POLY_000002"]
    assert result.vector_statistics == {
        "polygonized_polygons": 2,
        "polygons_before": 2,
        "polygons_removed": 0,
        "polygons_after": 2,
    }
    assert result.processing_log["remove_small_polygons"] == {
        "status": "completed",
        "before": 2,
        "after": 2,
        "removed": 0,
        "minimum_pixels": 5,
        "preserve_all_detections": True,
    }
    assert polygons.equals(original)


def test_spatial_processing_engine_phase_a_ab_matches_vectorizer() -> None:
    """Full Phase A output matches the current vectorizer stage sequence."""

    binary = make_detection_mask()
    engine = SpatialProcessingEngine()
    vectorizer = prepare_vectorizer(binary)

    engine_result = engine.process_phase_a(
        binary,
        TRANSFORM,
        CRS,
        BOUNDS_SOUTH,
        make_binary_statistics(binary),
    )

    vectorizer.detect_utm_crs()
    vectorizer.clean_binary_mask()
    vectorizer.polygonize()
    vectorizer.remove_small_polygons()

    assert engine_result.utm_zone == vectorizer.utm_zone
    assert engine_result.projected_crs == vectorizer.projected_crs
    assert np.array_equal(engine_result.binary, vectorizer.binary)
    assert engine_result.binary_statistics == vectorizer.binary_statistics
    assert engine_result.vector_statistics == vectorizer.vector_statistics
    assert engine_result.processing_log == {
        "morphological_cleaning": vectorizer.processing_log[
            "morphological_cleaning"
        ],
        "remove_small_polygons": vectorizer.processing_log["remove_small_polygons"],
    }
    assert_geodataframes_phase_a_equal(engine_result.polygons, vectorizer.gdf)


def test_spatial_processing_engine_phase_a_is_fully_deterministic() -> None:
    """Running Phase A twice with the same inputs yields identical results."""

    binary = make_detection_mask()
    statistics = make_binary_statistics(binary)
    engine = SpatialProcessingEngine()

    first = engine.process_phase_a(
        binary,
        TRANSFORM,
        CRS,
        BOUNDS_SOUTH,
        statistics,
    )
    second = engine.process_phase_a(
        binary,
        TRANSFORM,
        CRS,
        BOUNDS_SOUTH,
        statistics,
    )

    assert np.array_equal(first.binary, second.binary)
    assert first.utm_zone == second.utm_zone
    assert first.projected_crs == second.projected_crs
    assert first.binary_statistics == second.binary_statistics
    assert first.vector_statistics == second.vector_statistics
    assert first.processing_log == second.processing_log
    assert_geodataframes_phase_a_equal(first.polygons, second.polygons)


def test_spatial_processing_engine_phase_a_does_not_mutate_inputs() -> None:
    """Binary array, statistics, and input polygons are not mutated."""

    engine = SpatialProcessingEngine()
    binary = make_detection_mask()
    binary_before = binary.copy()
    statistics = make_binary_statistics(binary)
    statistics_before = copy_dict(statistics)

    cleaning = engine.clean_binary_mask(binary, statistics)
    polygons = engine.polygonize(cleaning.binary, TRANSFORM, CRS).polygons
    polygons_before = polygons.copy(deep=True)
    engine.remove_small_polygons(polygons, {})

    assert np.array_equal(binary, binary_before)
    assert statistics == statistics_before
    assert polygons.equals(polygons_before)


def copy_dict(value: dict[str, object]) -> dict[str, object]:
    """Small local copy helper for nested-free fixtures."""

    return dict(value)


def test_spatial_processing_engine_invalid_inputs() -> None:
    """Invalid Phase A inputs fail with explicit exceptions."""

    engine = SpatialProcessingEngine()

    with pytest.raises(TypeError, match="numpy"):
        engine.clean_binary_mask(object())  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="2D"):
        engine.clean_binary_mask(np.zeros((2, 2, 2), dtype=np.uint8))

    with pytest.raises(ValueError, match="bounds"):
        engine.detect_utm_crs(object())

    with pytest.raises(ValueError, match="transform"):
        engine.polygonize(make_detection_mask(), None, CRS)

    with pytest.raises(ValueError, match="crs"):
        engine.polygonize(make_detection_mask(), TRANSFORM, None)

    with pytest.raises(TypeError, match="GeoDataFrame"):
        engine.remove_small_polygons(object())  # type: ignore[arg-type]


def test_spatial_processing_engine_no_detection_behavior_matches_current() -> None:
    """No detections currently fail during GeoDataFrame construction."""

    engine = SpatialProcessingEngine()
    vectorizer = prepare_vectorizer(np.zeros((10, 10), dtype=np.uint8))
    cleaned = engine.clean_binary_mask(vectorizer.binary).binary

    with pytest.raises(ValueError, match="Unknown column geometry"):
        engine.polygonize(cleaned, TRANSFORM, CRS)

    with pytest.raises(ValueError, match="Unknown column geometry"):
        vectorizer.polygonize()


def test_spatial_processing_engine_phase_a_has_no_later_stage_outputs() -> None:
    """Phase A does not add metrics, quality columns, exports, or reports."""

    result = SpatialProcessingEngine().process_phase_a(
        make_detection_mask(),
        TRANSFORM,
        CRS,
        BOUNDS_SOUTH,
    )

    forbidden_columns = {
        "area_m2",
        "compactness",
        "quality_score",
        "quality_class",
        "processing_date",
    }
    assert forbidden_columns.isdisjoint(result.polygons.columns)
    assert set(result.processing_log) == {
        "morphological_cleaning",
        "remove_small_polygons",
    }
