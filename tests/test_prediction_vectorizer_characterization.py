"""Characterization tests for the current PredictionVectorizer behavior.

These tests intentionally exercise the existing implementation. They do not
define or validate a future engine architecture.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.coords import BoundingBox
from rasterio.transform import array_bounds, from_origin

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import prediction_vectorizer as vectorizer_module
from src.prediction_vectorizer import PredictionVectorizer


EXPECTED_DISSOLVE_COLUMNS = [
    "geometry",
    "area_m2",
    "area_ha",
    "area_km2",
    "area_acres",
    "perimeter_m",
    "compactness",
    "bbox",
    "centroid_x",
    "centroid_y",
    "bbox_width",
    "bbox_height",
    "bbox_area",
    "circularity",
    "rectangularity",
    "aspect_ratio",
    "quality_score",
    "quality_class",
    "quality_rank",
    "quality_percentile",
    "polygon_id",
    "polygon_uuid",
    "polygon_name",
    "processing_date",
    "framework_version",
    "vectorizer_version",
    "prediction_threshold",
    "utm_zone",
    "crs_projected",
    "crs_original",
    "pipeline_time_seconds",
]

QUALITY_CLASSES = {
    "Excellent",
    "Very Good",
    "Good",
    "Fair",
    "Poor",
    "Very Poor",
}


@pytest.fixture()
def vector_output_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Path]:
    """Redirect vectorizer outputs away from certified runtime artifacts."""

    output_dir = tmp_path / "vector_outputs"
    output_dir.mkdir()

    paths = {
        "gpkg": output_dir / "prediction_polygons.gpkg",
        "shp": output_dir / "prediction_polygons.shp",
        "geojson": output_dir / "prediction_polygons.geojson",
        "summary_txt": output_dir / "vectorization_summary.txt",
        "summary_json": output_dir / "vectorization_summary.json",
    }

    monkeypatch.setattr(vectorizer_module, "VECTOR_GPKG", paths["gpkg"])
    monkeypatch.setattr(vectorizer_module, "VECTOR_SHP", paths["shp"])
    monkeypatch.setattr(vectorizer_module, "VECTOR_GEOJSON", paths["geojson"])
    monkeypatch.setattr(
        vectorizer_module,
        "VECTORIZATION_SUMMARY_TXT",
        paths["summary_txt"],
    )
    monkeypatch.setattr(
        vectorizer_module,
        "VECTORIZATION_SUMMARY_JSON",
        paths["summary_json"],
    )

    return paths


def make_detection_mask() -> np.ndarray:
    """Build a small binary raster with two stable detected regions."""

    mask = np.zeros((30, 30), dtype=np.uint8)
    mask[3:9, 3:9] = 1
    mask[16:24, 16:24] = 1
    return mask


def build_vectorizer_from_binary(binary: np.ndarray, tmp_path: Path) -> PredictionVectorizer:
    """Preload PredictionVectorizer state like OperationalPipeline does."""

    transform = from_origin(-70.0, -33.0, 0.0001, 0.0001)
    west, south, east, north = array_bounds(binary.shape[0], binary.shape[1], transform)

    vectorizer = PredictionVectorizer()
    vectorizer.prediction_file = tmp_path / "binary_fixture.tif"
    vectorizer.threshold = 0.37
    vectorizer.profile = {
        "driver": "GTiff",
        "height": binary.shape[0],
        "width": binary.shape[1],
        "count": 1,
        "dtype": "uint8",
        "crs": "EPSG:4326",
        "transform": transform,
    }
    vectorizer.transform = transform
    vectorizer.crs = "EPSG:4326"
    vectorizer.bounds = BoundingBox(left=west, bottom=south, right=east, top=north)
    vectorizer.prediction = binary.astype(np.float32)
    vectorizer.binary = binary.astype(np.uint8)
    vectorizer.binary_statistics = {
        "total_pixels": int(binary.size),
        "valid_pixels": int(binary.size),
        "nodata_pixels": 0,
        "detected_pixels": int(binary.sum()),
        "coverage_percent": float(binary.sum() / binary.size) * 100.0,
    }
    return vectorizer


def write_binary_raster(path: Path, binary: np.ndarray, nodata: int = 255) -> None:
    """Create a minimal binary raster fixture for future A/B helpers."""

    transform = from_origin(-70.0, -33.0, 0.0001, 0.0001)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=binary.shape[0],
        width=binary.shape[1],
        count=1,
        dtype="uint8",
        crs="EPSG:4326",
        transform=transform,
        nodata=nodata,
    ) as dataset:
        dataset.write(binary.astype(np.uint8), 1)


def run_current_vectorizer_pipeline(vectorizer: PredictionVectorizer) -> PredictionVectorizer:
    """Run the current operational vectorizer stages without calling new engines."""

    vectorizer.detect_utm_crs()
    vectorizer.clean_binary_mask()
    vectorizer.polygonize()
    initial_polygon_count = len(vectorizer.gdf)
    vectorizer.run_spatial_pipeline()
    vectorizer.calculate_final_attributes()
    before_score_count = len(vectorizer.gdf)
    vectorizer.calculate_geometry_score()
    after_score_count = len(vectorizer.gdf)
    vectorizer.rebuild_attributes()
    vectorizer.run_data_quality_checks()
    vectorizer.export_vectors()
    vectorizer.create_summary()
    vectorizer.save_summary_txt()
    vectorizer.save_summary_json()

    vectorizer.characterization_counts = {
        "initial_polygon_count": initial_polygon_count,
        "before_score_count": before_score_count,
        "after_score_count": after_score_count,
    }
    return vectorizer


def vectorizer_characterization_snapshot(vectorizer: PredictionVectorizer) -> dict[str, Any]:
    """Return a compact snapshot reusable for future V1 vs V2 comparisons."""

    gdf = vectorizer.gdf
    return {
        "polygon_count": int(len(gdf)),
        "columns": list(gdf.columns),
        "crs": str(gdf.crs),
        "geometry_types": sorted(set(gdf.geometry.geom_type)),
        "total_area_m2": float(gdf["area_m2"].sum()) if "area_m2" in gdf else None,
        "bounds": tuple(float(value) for value in gdf.total_bounds),
        "generated_files": dict(vectorizer.generated_files),
        "summary_keys": sorted(vectorizer.summary.keys()) if vectorizer.summary else [],
    }


def assert_characterization_snapshots_compatible(
    left: dict[str, Any],
    right: dict[str, Any],
    *,
    numeric_tolerance: float = 1e-6,
) -> None:
    """Utility prepared for future PredictionVectorizer vs V2 comparisons."""

    assert left["polygon_count"] == right["polygon_count"]
    assert left["columns"] == right["columns"]
    assert left["crs"] == right["crs"]
    assert left["geometry_types"] == right["geometry_types"]
    assert left["summary_keys"] == right["summary_keys"]

    if left["total_area_m2"] is not None and right["total_area_m2"] is not None:
        assert math.isclose(
            left["total_area_m2"],
            right["total_area_m2"],
            rel_tol=numeric_tolerance,
            abs_tol=numeric_tolerance,
        )


@pytest.fixture()
def characterized_vectorizer(
    tmp_path: Path,
    vector_output_paths: dict[str, Path],
) -> PredictionVectorizer:
    """Run the normal characterization path once for assertions."""

    vectorizer = build_vectorizer_from_binary(make_detection_mask(), tmp_path)
    return run_current_vectorizer_pipeline(vectorizer)


def test_prediction_vectorizer_normal_flow_exports_all_products(
    characterized_vectorizer: PredictionVectorizer,
    vector_output_paths: dict[str, Path],
) -> None:
    """The current flow produces every vector and summary artifact."""

    assert vector_output_paths["gpkg"].exists()
    assert vector_output_paths["shp"].exists()
    assert vector_output_paths["geojson"].exists()
    assert vector_output_paths["summary_txt"].exists()
    assert vector_output_paths["summary_json"].exists()

    assert characterized_vectorizer.generated_files == {
        "gpkg": str(vector_output_paths["gpkg"]),
        "shp": str(vector_output_paths["shp"]),
        "geojson": str(vector_output_paths["geojson"]),
    }

    summary = json.loads(vector_output_paths["summary_json"].read_text(encoding="utf-8"))
    assert summary["generated_files"] == characterized_vectorizer.generated_files
    assert summary["threshold"] == pytest.approx(0.37)
    assert "BINARY MASK" in vector_output_paths["summary_txt"].read_text(encoding="utf-8")

    gpkg = gpd.read_file(vector_output_paths["gpkg"])
    geojson = gpd.read_file(vector_output_paths["geojson"])
    assert len(gpkg) == len(characterized_vectorizer.gdf)
    assert len(geojson) == len(characterized_vectorizer.gdf)


def test_prediction_vectorizer_gis_schema_columns_types_crs_and_geometries(
    characterized_vectorizer: PredictionVectorizer,
) -> None:
    """Freeze the observed GIS schema after dissolve-enabled processing."""

    gdf = characterized_vectorizer.gdf

    assert list(gdf.columns) == EXPECTED_DISSOLVE_COLUMNS
    assert str(gdf.crs) == "EPSG:4326"
    assert not gdf.empty
    assert set(gdf.geometry.geom_type).issubset({"Polygon", "MultiPolygon"})
    assert bool(gdf.geometry.is_valid.all())
    assert not bool(gdf.geometry.is_empty.any())

    assert np.issubdtype(gdf["polygon_id"].dtype, np.integer)
    assert np.issubdtype(gdf["quality_rank"].dtype, np.integer)
    for column in [
        "area_m2",
        "area_ha",
        "perimeter_m",
        "compactness",
        "circularity",
        "rectangularity",
        "aspect_ratio",
        "quality_score",
        "quality_percentile",
        "prediction_threshold",
        "pipeline_time_seconds",
    ]:
        assert np.issubdtype(gdf[column].dtype, np.number)


def test_prediction_vectorizer_geometry_metrics_are_present_and_consistent(
    characterized_vectorizer: PredictionVectorizer,
) -> None:
    """Characterize metric relationships without overfitting GIS internals."""

    gdf = characterized_vectorizer.gdf

    assert (gdf["area_m2"] > 0).all()
    assert (gdf["area_ha"] > 0).all()
    assert (gdf["perimeter_m"] > 0).all()
    assert (gdf["compactness"] > 0).all()
    assert (gdf["circularity"].between(0, 1)).all()
    assert (gdf["rectangularity"].between(0, 1)).all()
    assert (gdf["aspect_ratio"] >= 1).all()

    assert np.allclose(gdf["area_ha"], gdf["area_m2"] / 10_000, rtol=1e-9)
    assert np.allclose(
        gdf["compactness"],
        (gdf["perimeter_m"] ** 2) / gdf["area_m2"],
        rtol=1e-9,
    )


def test_prediction_vectorizer_quality_score_contract(
    characterized_vectorizer: PredictionVectorizer,
) -> None:
    """Quality score adds attributes and does not remove polygons."""

    gdf = characterized_vectorizer.gdf
    counts = characterized_vectorizer.characterization_counts

    assert counts["before_score_count"] == counts["after_score_count"]
    assert (gdf["quality_score"].between(0, 100)).all()
    assert set(gdf["quality_class"]).issubset(QUALITY_CLASSES)
    assert sorted(gdf["quality_rank"].tolist()) == list(range(1, len(gdf) + 1))
    assert (gdf["quality_percentile"].between(0, 100)).all()
    assert "calculate_shape_score" in characterized_vectorizer.processing_log


def test_prediction_vectorizer_operational_contract_objects(
    characterized_vectorizer: PredictionVectorizer,
) -> None:
    """OperationalPipeline depends on these object-level contracts."""

    assert isinstance(characterized_vectorizer.generated_files, dict)
    assert isinstance(characterized_vectorizer.summary, dict)
    assert isinstance(characterized_vectorizer.gdf, gpd.GeoDataFrame)

    assert set(characterized_vectorizer.generated_files) == {"gpkg", "shp", "geojson"}
    assert {
        "framework_version",
        "vectorizer_version",
        "threshold",
        "binary_statistics",
        "vector_statistics",
        "processing_log",
        "generated_files",
        "prediction_raster",
        "crs",
        "coordinate_systems",
        "quality_summary",
        "polygon_summary",
        "quality_distribution",
        "processing_statistics",
    }.issubset(characterized_vectorizer.summary)


def test_prediction_vectorizer_spatial_pipeline_characterization(
    characterized_vectorizer: PredictionVectorizer,
) -> None:
    """Characterize current spatial-pipeline outcomes without future assumptions."""

    gdf = characterized_vectorizer.gdf
    counts = characterized_vectorizer.characterization_counts

    assert counts["initial_polygon_count"] >= len(gdf)
    assert len(gdf) > 0
    assert str(gdf.crs) == "EPSG:4326"
    assert bool(gdf.geometry.is_valid.all())
    assert not bool(gdf.geometry.is_empty.any())

    for step_name in [
        "remove_small_polygons",
        "dissolve",
        "remove_small_holes",
        "geometry_validation",
        "remove_small_islands",
        "geometry_simplification",
    ]:
        assert step_name in characterized_vectorizer.processing_log


def test_prediction_vectorizer_future_comparison_snapshot_utility(
    characterized_vectorizer: PredictionVectorizer,
) -> None:
    """Prepare reusable comparison helpers for a later V1 vs V2 A/B suite."""

    snapshot = vectorizer_characterization_snapshot(characterized_vectorizer)
    assert_characterization_snapshots_compatible(snapshot, snapshot)
    assert snapshot["polygon_count"] == len(characterized_vectorizer.gdf)
    assert snapshot["columns"] == EXPECTED_DISSOLVE_COLUMNS


@pytest.mark.xfail(
    raises=Exception,
    strict=True,
    reason=(
        "Current PredictionVectorizer is not robust to an empty polygon set; "
        "Sprint 4 must preserve or explicitly migrate this observed behavior."
    ),
)
def test_prediction_vectorizer_raster_without_detections_current_behavior(
    tmp_path: Path,
    vector_output_paths: dict[str, Path],
) -> None:
    """Document the current behavior for rasters with no detections."""

    vectorizer = build_vectorizer_from_binary(np.zeros((20, 20), dtype=np.uint8), tmp_path)
    run_current_vectorizer_pipeline(vectorizer)


@pytest.mark.xfail(
    raises=KeyError,
    strict=True,
    reason=(
        "When spatial dissolve is disabled, run_spatial_pipeline still reads "
        "processing_log['dissolve'] for its summary."
    ),
)
def test_prediction_vectorizer_dissolve_disabled_current_behavior(
    tmp_path: Path,
    vector_output_paths: dict[str, Path],
) -> None:
    """Document the current ENABLE_DISSOLVE=False behavior."""

    vectorizer = build_vectorizer_from_binary(make_detection_mask(), tmp_path)
    vectorizer.config["spatial_dissolve"]["enabled"] = False
    run_current_vectorizer_pipeline(vectorizer)


@pytest.mark.xfail(
    raises=KeyError,
    strict=True,
    reason=(
        "When shape scoring is disabled, later data-quality checks still expect "
        "the quality_score column."
    ),
)
def test_prediction_vectorizer_shape_score_disabled_current_behavior(
    tmp_path: Path,
    vector_output_paths: dict[str, Path],
) -> None:
    """Document the current ENABLE_SHAPE_SCORE=False behavior."""

    vectorizer = build_vectorizer_from_binary(make_detection_mask(), tmp_path)
    vectorizer.config["quality_score"]["enabled"] = False
    run_current_vectorizer_pipeline(vectorizer)


def test_minimal_binary_raster_fixture_writer_for_future_ab(
    tmp_path: Path,
) -> None:
    """Keep a tiny controlled raster writer available for future A/B tests."""

    path = tmp_path / "binary_fixture.tif"
    binary = make_detection_mask()
    write_binary_raster(path, binary)

    with rasterio.open(path) as dataset:
        assert dataset.crs.to_string() == "EPSG:4326"
        assert dataset.nodata == 255
        assert np.array_equal(dataset.read(1), binary)

