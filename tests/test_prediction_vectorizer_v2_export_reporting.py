"""Tests for PredictionVectorizerV2 Phase 5 export and reporting integration."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import pytest
import rasterio
from pandas.api.types import is_numeric_dtype
from rasterio.transform import from_origin

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import prediction_vectorizer as vectorizer_module  # noqa: E402
from src.operational_pipeline import OperationalPipeline  # noqa: E402
from src.prediction_vectorizer import PredictionVectorizer  # noqa: E402
from src.prediction_vectorizer_v2 import (  # noqa: E402
    OperationalVectorizationInput,
    PredictionVectorizerContext,
    PredictionVectorizerV2,
    StandaloneVectorizationInput,
    VectorizationOutputPaths,
)


TRANSFORM = from_origin(-70.0, -33.0, 0.0001, 0.0001)
CRS = "EPSG:4326"
GENERATED_FILE_KEYS = ("gpkg", "shp", "geojson")
REPORT_FILE_KEYS = ("txt", "json")
PROCESSING_STATISTIC_KEYS = (
    "pipeline_time",
    "polygonization_time",
    "spatial_time",
    "export_time",
    "quality_time",
)
VISIBLE_TIMING_KEYS = [
    "polygonize",
    "run_spatial_pipeline",
    "calculate_final_attributes",
    "calculate_geometry_score",
    "rebuild_attributes",
    "run_data_quality_checks",
    "export_vectors",
    "create_summary",
    "save_summary_txt",
    "save_summary_json",
]
SUMMARY_KEYS = [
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
]


def make_output_paths(base_dir: Path) -> VectorizationOutputPaths:
    """Create all Phase 5 output paths under a test directory."""

    return VectorizationOutputPaths(
        gpkg=base_dir / "prediction_polygons.gpkg",
        shp=base_dir / "prediction_polygons.shp",
        geojson=base_dir / "prediction_polygons.geojson",
        summary_txt=base_dir / "vectorization_summary.txt",
        summary_json=base_dir / "vectorization_summary.json",
    )


def write_probability_raster(path: Path, data: np.ndarray) -> None:
    """Write a deterministic probability raster fixture."""

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype=str(data.dtype),
        crs=CRS,
        transform=TRANSFORM,
    ) as dataset:
        dataset.write(data, 1)


def write_binary_raster(
    path: Path,
    data: np.ndarray,
    *,
    nodata: int | None = 255,
) -> None:
    """Write a deterministic binary raster fixture."""

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype=str(data.dtype),
        crs=CRS,
        transform=TRANSFORM,
        nodata=nodata,
    ) as dataset:
        dataset.write(data, 1)


def write_threshold_file(path: Path, value: object) -> None:
    """Persist a threshold fixture with the same serializer as V1."""

    joblib.dump(value, path)


def make_spatial_binary_mask() -> np.ndarray:
    """Create a deterministic mask that yields valid final polygons."""

    binary = np.zeros((30, 30), dtype=np.uint8)
    binary[3:11, 3:11] = 1
    binary[18:27, 18:27] = 1
    binary[0, 0] = 1
    return binary


def make_probability_raster_data() -> np.ndarray:
    """Create standalone probabilities matching the deterministic mask."""

    binary = make_spatial_binary_mask()
    probability = np.full(binary.shape, 0.10, dtype=np.float32)
    probability[binary == 1] = 0.90
    return probability


def shapefile_sidecars(output_paths: VectorizationOutputPaths) -> set[Path]:
    """Return sidecars created for the Shapefile output stem."""

    return set(output_paths.shp.parent.glob(f"{output_paths.shp.stem}.*"))


def patch_vectorizer_output_paths(
    monkeypatch: pytest.MonkeyPatch,
    output_paths: VectorizationOutputPaths,
) -> None:
    """Redirect V1 vector and report globals to test paths."""

    monkeypatch.setattr(vectorizer_module, "VECTOR_GPKG", output_paths.gpkg)
    monkeypatch.setattr(vectorizer_module, "VECTOR_SHP", output_paths.shp)
    monkeypatch.setattr(vectorizer_module, "VECTOR_GEOJSON", output_paths.geojson)
    monkeypatch.setattr(
        vectorizer_module,
        "VECTORIZATION_SUMMARY_TXT",
        output_paths.summary_txt,
    )
    monkeypatch.setattr(
        vectorizer_module,
        "VECTORIZATION_SUMMARY_JSON",
        output_paths.summary_json,
    )


def run_v1_standalone_full(
    probability_raster: Path,
    threshold_file: Path,
    output_paths: VectorizationOutputPaths,
    monkeypatch: pytest.MonkeyPatch,
) -> PredictionVectorizer:
    """Run current standalone V1 through exports and reports."""

    patch_vectorizer_output_paths(monkeypatch, output_paths)
    vectorizer = PredictionVectorizer()
    vectorizer.prediction_file = probability_raster
    vectorizer.threshold_file = threshold_file
    vectorizer.validate_inputs()
    vectorizer.load_prediction()
    vectorizer.detect_utm_crs()
    vectorizer.create_binary_mask()
    vectorizer.clean_binary_mask()
    vectorizer.polygonize()
    vectorizer.run_spatial_pipeline()
    vectorizer.run_timed_stage(
        "calculate_final_attributes",
        vectorizer.calculate_final_attributes,
    )
    vectorizer.run_timed_stage(
        "calculate_geometry_score",
        vectorizer.calculate_geometry_score,
    )
    vectorizer.run_timed_stage("rebuild_attributes", vectorizer.rebuild_attributes)
    vectorizer.run_timed_stage(
        "run_data_quality_checks",
        vectorizer.run_data_quality_checks,
    )
    vectorizer.run_timed_stage("export_vectors", vectorizer.export_vectors)
    vectorizer.run_timed_stage("create_summary", vectorizer.create_summary)
    vectorizer.run_timed_stage("save_summary_txt", vectorizer.save_summary_txt)
    vectorizer.run_timed_stage("save_summary_json", vectorizer.save_summary_json)
    return vectorizer


def run_v1_operational_full(
    binary_raster: Path,
    threshold: float,
    output_paths: VectorizationOutputPaths,
    monkeypatch: pytest.MonkeyPatch,
) -> PredictionVectorizer:
    """Run current operational V1 through exports and reports."""

    patch_vectorizer_output_paths(monkeypatch, output_paths)
    pipeline = OperationalPipeline(run_inference_stage=False)
    pipeline.binary_raster_path = binary_raster
    pipeline.inference_summary = {"threshold": threshold}
    vectorizer = PredictionVectorizer()
    pipeline._load_binary_raster_into_vectorizer(vectorizer)
    vectorizer.detect_utm_crs()
    vectorizer.clean_binary_mask()
    vectorizer.polygonize()
    vectorizer.run_spatial_pipeline()
    vectorizer.run_timed_stage(
        "calculate_final_attributes",
        vectorizer.calculate_final_attributes,
    )
    vectorizer.run_timed_stage(
        "calculate_geometry_score",
        vectorizer.calculate_geometry_score,
    )
    vectorizer.run_timed_stage("rebuild_attributes", vectorizer.rebuild_attributes)
    vectorizer.run_timed_stage(
        "run_data_quality_checks",
        vectorizer.run_data_quality_checks,
    )
    vectorizer.run_timed_stage("export_vectors", vectorizer.export_vectors)
    vectorizer.run_timed_stage("create_summary", vectorizer.create_summary)
    vectorizer.run_timed_stage("save_summary_txt", vectorizer.save_summary_txt)
    vectorizer.run_timed_stage("save_summary_json", vectorizer.save_summary_json)
    return vectorizer


def assert_geodataframes_equal(
    left: gpd.GeoDataFrame,
    right: gpd.GeoDataFrame,
    *,
    tolerance: float = 1e-9,
) -> None:
    """Compare GeoDataFrames with GIS-suited tolerances."""

    assert list(left.columns) == list(right.columns)
    assert len(left) == len(right)
    assert str(left.crs) == str(right.crs)
    assert np.allclose(left.total_bounds, right.total_bounds, atol=tolerance, rtol=0.0)

    for column in left.columns:
        if column == "geometry":
            continue
        if is_numeric_dtype(left[column]) and is_numeric_dtype(right[column]):
            assert np.allclose(
                left[column].to_numpy(),
                right[column].to_numpy(),
                atol=tolerance,
                rtol=1e-9,
                equal_nan=True,
            ), column
        else:
            assert left[column].tolist() == right[column].tolist(), column

    for left_geometry, right_geometry in zip(left.geometry, right.geometry, strict=True):
        assert left_geometry.equals_exact(right_geometry, tolerance=tolerance)


def normalize_summary(summary: dict[str, object]) -> dict[str, object]:
    """Normalize volatile report fields for A/B structural comparison."""

    normalized = copy.deepcopy(summary)
    normalized["generated_files"] = {
        key: Path(value).name
        for key, value in normalized["generated_files"].items()
    }
    normalized["prediction_raster"] = Path(normalized["prediction_raster"]).name
    return normalized


def normalize_summary_without_processing_statistics(
    summary: dict[str, object],
) -> dict[str, object]:
    """Normalize stable summary fields while comparing timings separately."""

    normalized = normalize_summary(summary)
    normalized.pop("processing_statistics")
    return normalized


def assert_processing_statistics_compatible(
    left: dict[str, object],
    right: dict[str, object],
) -> None:
    """Validate V1/V2 processing statistics without requiring exact seconds."""

    assert tuple(left) == PROCESSING_STATISTIC_KEYS
    assert tuple(right) == PROCESSING_STATISTIC_KEYS

    for key in PROCESSING_STATISTIC_KEYS:
        assert isinstance(left[key], float), key
        assert isinstance(right[key], float), key
        assert left[key] >= 0.0, key
        assert right[key] >= 0.0, key

    assert left["spatial_time"] == pytest.approx(right["spatial_time"], abs=0.05)
    assert left["export_time"] >= 0.0
    assert right["export_time"] >= 0.0
    assert left["quality_time"] == pytest.approx(right["quality_time"], abs=0.05)


def assert_summary_semantically_equal(
    left: dict[str, object],
    right: dict[str, object],
) -> None:
    """Compare summaries and validate processing statistics explicitly."""

    assert normalize_summary_without_processing_statistics(
        left
    ) == normalize_summary_without_processing_statistics(right)
    assert_processing_statistics_compatible(
        left["processing_statistics"],
        right["processing_statistics"],
    )


def sum_spatial_stage_timings(context: PredictionVectorizerContext) -> float:
    """Return the real visible spatial aggregate from internal V2 timings."""

    spatial_timing_keys = [
        "project_to_metric_crs",
        "dissolve_nearby_polygons",
        "remove_small_holes",
        "validate_geometries",
        "remove_small_islands",
        "geometry_simplification",
        "restore_geographic_crs",
    ]
    return round(
        sum(float(context.stage_timings.get(key, 0.0)) for key in spatial_timing_keys),
        2,
    )


def assert_context_complete(context: PredictionVectorizerContext) -> None:
    """Assert that the Phase 5 context is fully populated."""

    assert context.gdf is not None
    assert tuple(context.generated_files) == GENERATED_FILE_KEYS
    assert tuple(context.report_files) == REPORT_FILE_KEYS
    assert context.summary is not None
    assert list(context.summary.keys()) == SUMMARY_KEYS
    assert all(Path(path).exists() for path in context.generated_files.values())
    assert all(Path(path).exists() for path in context.report_files.values())


def assert_visible_timings(context: PredictionVectorizerContext) -> None:
    """Assert that the reporting timing adapter exposes visible V1 keys."""

    timings = PredictionVectorizerV2()._build_reporting_stage_timings(context)
    assert list(timings) == VISIBLE_TIMING_KEYS
    assert all(isinstance(value, float) for value in timings.values())
    assert all(value >= 0.0 for value in timings.values())
    assert timings["run_spatial_pipeline"] == sum_spatial_stage_timings(context)
    assert timings["polygonize"] == context.stage_timings.get("polygonize", 0.0)
    assert timings["export_vectors"] >= 0.0


def test_prediction_vectorizer_v2_export_reporting_standalone_complete(
    tmp_path: Path,
) -> None:
    """Standalone Phase 5 produces vector products, reports, and full context."""

    probability_raster = tmp_path / "probability_full.tif"
    threshold_file = tmp_path / "threshold_full.pkl"
    output_paths = make_output_paths(tmp_path / "outputs")
    output_paths.gpkg.parent.mkdir()
    write_probability_raster(probability_raster, make_probability_raster_data())
    write_threshold_file(threshold_file, 0.50)

    context = PredictionVectorizerV2(output_paths).run_export_reporting_standalone(
        StandaloneVectorizationInput(probability_raster, threshold_file)
    )

    assert_context_complete(context)
    assert context.summary["generated_files"] == context.generated_files
    assert "VECTORIZATION SUMMARY" in output_paths.summary_txt.read_text(encoding="utf-8")
    assert json.loads(output_paths.summary_json.read_text(encoding="utf-8")) == context.summary


def test_prediction_vectorizer_v2_export_reporting_operational_complete(
    tmp_path: Path,
) -> None:
    """Operational Phase 5 produces vector products, reports, and full context."""

    binary_raster = tmp_path / "binary_full.tif"
    output_paths = make_output_paths(tmp_path / "outputs")
    output_paths.gpkg.parent.mkdir()
    write_binary_raster(binary_raster, make_spatial_binary_mask())

    context = PredictionVectorizerV2(output_paths).run_export_reporting_operational(
        OperationalVectorizationInput(binary_raster, 0.37)
    )

    assert_context_complete(context)
    assert context.summary["threshold"] == 0.37
    assert context.summary["generated_files"] == context.generated_files


def test_prediction_vectorizer_v2_export_reporting_standalone_ab_matches_v1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Standalone Phase 5 matches V1 end-to-end structure and products."""

    probability_raster = tmp_path / "probability_ab.tif"
    threshold_file = tmp_path / "threshold_ab.pkl"
    v1_paths = make_output_paths(tmp_path / "v1")
    v2_paths = make_output_paths(tmp_path / "v2")
    v1_paths.gpkg.parent.mkdir()
    v2_paths.gpkg.parent.mkdir()
    write_probability_raster(probability_raster, make_probability_raster_data())
    write_threshold_file(threshold_file, 0.50)

    v1 = run_v1_standalone_full(probability_raster, threshold_file, v1_paths, monkeypatch)
    context = PredictionVectorizerV2(v2_paths).run_export_reporting_standalone(
        StandaloneVectorizationInput(probability_raster, threshold_file)
    )

    assert context.gdf is not None
    v1_gdf = v1.gdf.copy(deep=True)
    v2_gdf = context.gdf.copy(deep=True)
    v1_gdf["pipeline_time_seconds"] = 0.0
    v2_gdf["pipeline_time_seconds"] = 0.0
    v1_gdf["processing_date"] = "normalized"
    v2_gdf["processing_date"] = "normalized"
    assert_geodataframes_equal(v2_gdf, v1_gdf)
    assert_summary_semantically_equal(context.summary, v1.summary)
    assert set(json.loads(v2_paths.summary_json.read_text(encoding="utf-8"))) == set(v1.summary)


def test_prediction_vectorizer_v2_export_reporting_operational_ab_matches_v1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Operational Phase 5 matches V1 end-to-end structure and products."""

    binary_raster = tmp_path / "binary_ab.tif"
    v1_paths = make_output_paths(tmp_path / "v1")
    v2_paths = make_output_paths(tmp_path / "v2")
    v1_paths.gpkg.parent.mkdir()
    v2_paths.gpkg.parent.mkdir()
    write_binary_raster(binary_raster, make_spatial_binary_mask())

    v1 = run_v1_operational_full(binary_raster, 0.37, v1_paths, monkeypatch)
    context = PredictionVectorizerV2(v2_paths).run_export_reporting_operational(
        OperationalVectorizationInput(binary_raster, 0.37)
    )

    assert context.gdf is not None
    v1_gdf = v1.gdf.copy(deep=True)
    v2_gdf = context.gdf.copy(deep=True)
    v1_gdf["pipeline_time_seconds"] = 0.0
    v2_gdf["pipeline_time_seconds"] = 0.0
    v1_gdf["processing_date"] = "normalized"
    v2_gdf["processing_date"] = "normalized"
    assert_geodataframes_equal(v2_gdf, v1_gdf)
    assert_summary_semantically_equal(context.summary, v1.summary)


def test_prediction_vectorizer_v2_export_reporting_generated_files_and_report_files(
    tmp_path: Path,
) -> None:
    """Phase 5 exposes exact generated_files and report_files contracts."""

    binary_raster = tmp_path / "binary_files.tif"
    output_paths = make_output_paths(tmp_path / "outputs")
    output_paths.gpkg.parent.mkdir()
    write_binary_raster(binary_raster, make_spatial_binary_mask())

    context = PredictionVectorizerV2(output_paths).run_export_reporting_operational(
        OperationalVectorizationInput(binary_raster, 0.37)
    )

    assert context.generated_files == {
        "gpkg": str(output_paths.gpkg),
        "shp": str(output_paths.shp),
        "geojson": str(output_paths.geojson),
    }
    assert context.report_files == {
        "txt": str(output_paths.summary_txt),
        "json": str(output_paths.summary_json),
    }


def test_prediction_vectorizer_v2_export_reporting_summary_values_and_reports(
    tmp_path: Path,
) -> None:
    """Summary and report files come from ReportingEngine with expected structure."""

    probability_raster = tmp_path / "probability_summary.tif"
    threshold_file = tmp_path / "threshold_summary.pkl"
    output_paths = make_output_paths(tmp_path / "outputs")
    output_paths.gpkg.parent.mkdir()
    write_probability_raster(probability_raster, make_probability_raster_data())
    write_threshold_file(threshold_file, 0.50)

    context = PredictionVectorizerV2(output_paths).run_export_reporting_standalone(
        StandaloneVectorizationInput(probability_raster, threshold_file)
    )

    assert context.summary is not None
    assert list(context.summary) == SUMMARY_KEYS
    assert context.summary["generated_files"] == context.generated_files
    assert context.summary["quality_summary"]["mean_quality_score"] is not None
    assert context.summary["polygon_summary"]["polygon_count"] == len(context.gdf)
    assert "GENERATED FILES" in output_paths.summary_txt.read_text(encoding="utf-8")
    assert json.loads(output_paths.summary_json.read_text(encoding="utf-8")) == context.summary


def test_prediction_vectorizer_v2_export_reporting_visible_timing_mapping(
    tmp_path: Path,
) -> None:
    """Reporting timing adapter exposes measured visible spatial/export timings."""

    binary_raster = tmp_path / "binary_timings.tif"
    output_paths = make_output_paths(tmp_path / "outputs")
    output_paths.gpkg.parent.mkdir()
    write_binary_raster(binary_raster, make_spatial_binary_mask())

    vectorizer = PredictionVectorizerV2(output_paths)
    context = vectorizer.run_export_reporting_operational(
        OperationalVectorizationInput(binary_raster, 0.37)
    )
    context.stage_timings.update(
        {
            "project_to_metric_crs": 0.02,
            "dissolve_nearby_polygons": 0.03,
            "remove_small_holes": 0.04,
            "validate_geometries": 0.05,
            "remove_small_islands": 0.06,
            "geometry_simplification": 0.07,
            "restore_geographic_crs": 0.08,
        }
    )
    timings = vectorizer._build_reporting_stage_timings(context)

    assert list(timings) == VISIBLE_TIMING_KEYS
    assert all(isinstance(value, float) for value in timings.values())
    assert timings["run_spatial_pipeline"] == sum_spatial_stage_timings(context)
    assert timings["run_spatial_pipeline"] == 0.35
    assert timings["run_spatial_pipeline"] != 0.01
    assert timings["polygonize"] == 0.0
    assert timings["polygonize"] != 0.01
    assert "export_vectors" in context.stage_timings
    assert "create_summary" in context.stage_timings
    assert "save_summary_txt" in context.stage_timings
    assert "save_summary_json" in context.stage_timings
    assert "export_vectors" in timings
    assert "create_summary" in timings
    assert "save_summary_txt" in timings
    assert "save_summary_json" in timings


def test_prediction_vectorizer_v2_export_reporting_preserves_phase_4_pipeline_time(
    tmp_path: Path,
) -> None:
    """Export/reporting does not recalculate the GIS pipeline_time_seconds column."""

    probability_raster = tmp_path / "probability_time.tif"
    threshold_file = tmp_path / "threshold_time.pkl"
    output_paths = make_output_paths(tmp_path / "outputs")
    output_paths.gpkg.parent.mkdir()
    write_probability_raster(probability_raster, make_probability_raster_data())
    write_threshold_file(threshold_file, 0.50)
    vectorizer = PredictionVectorizerV2(output_paths)
    phase_4 = vectorizer.run_metadata_standalone(
        StandaloneVectorizationInput(probability_raster, threshold_file)
    )
    phase_4_time = phase_4.pipeline_time_seconds
    phase_4_column = phase_4.gdf["pipeline_time_seconds"].copy()

    context = vectorizer._run_export_reporting_context(phase_4)

    assert context.pipeline_time_seconds == phase_4_time
    assert context.gdf["pipeline_time_seconds"].equals(phase_4_column)
    assert context.stage_timings["export_vectors"] >= 0.0


def test_prediction_vectorizer_v2_export_reporting_does_not_mutate_gdf(
    tmp_path: Path,
) -> None:
    """ExportEngine and ReportingEngine integration leaves the GDF unchanged."""

    binary_raster = tmp_path / "binary_gdf.tif"
    output_paths = make_output_paths(tmp_path / "outputs")
    output_paths.gpkg.parent.mkdir()
    write_binary_raster(binary_raster, make_spatial_binary_mask())
    vectorizer = PredictionVectorizerV2(output_paths)
    phase_4 = vectorizer.run_metadata_operational(
        OperationalVectorizationInput(binary_raster, 0.37)
    )
    before = phase_4.gdf.copy(deep=True)

    context = vectorizer._run_export_reporting_context(phase_4)

    assert_geodataframes_equal(context.gdf, before)


def test_prediction_vectorizer_v2_export_reporting_missing_directory_preserves_behavior(
    tmp_path: Path,
) -> None:
    """Missing output directories are not created automatically."""

    binary_raster = tmp_path / "binary_missing_dir.tif"
    output_paths = make_output_paths(tmp_path / "missing")
    write_binary_raster(binary_raster, make_spatial_binary_mask())

    with pytest.raises(Exception):
        PredictionVectorizerV2(output_paths).run_export_reporting_operational(
            OperationalVectorizationInput(binary_raster, 0.37)
        )

    assert not output_paths.gpkg.parent.exists()


@pytest.mark.parametrize(
    ("mode", "threshold"),
    [
        ("standalone", 0.50),
        ("operational", 0.37),
    ],
)
def test_prediction_vectorizer_v2_export_reporting_no_detections_matches_current_behavior(
    tmp_path: Path,
    mode: str,
    threshold: float,
) -> None:
    """No-detection inputs preserve the inherited pre-export failure."""

    output_paths = make_output_paths(tmp_path / "outputs")
    output_paths.gpkg.parent.mkdir()
    if mode == "standalone":
        probability_raster = tmp_path / "probability_empty.tif"
        threshold_file = tmp_path / "threshold_empty.pkl"
        write_probability_raster(probability_raster, np.zeros((20, 20), dtype=np.float32))
        write_threshold_file(threshold_file, threshold)
        callable_v2 = lambda: PredictionVectorizerV2(
            output_paths
        ).run_export_reporting_standalone(
            StandaloneVectorizationInput(probability_raster, threshold_file)
        )
    else:
        binary_raster = tmp_path / "binary_empty.tif"
        write_binary_raster(binary_raster, np.zeros((20, 20), dtype=np.uint8))
        callable_v2 = lambda: PredictionVectorizerV2(
            output_paths
        ).run_export_reporting_operational(
            OperationalVectorizationInput(binary_raster, threshold)
        )

    with pytest.raises(Exception):
        callable_v2()


def test_prediction_vectorizer_v2_export_reporting_does_not_mutate_previous_adapter(
    tmp_path: Path,
) -> None:
    """Phase 5 does not mutate adapter results created earlier."""

    probability_raster = tmp_path / "probability_adapter.tif"
    threshold_file = tmp_path / "threshold_adapter.pkl"
    output_paths = make_output_paths(tmp_path / "outputs")
    output_paths.gpkg.parent.mkdir()
    write_probability_raster(probability_raster, make_probability_raster_data())
    write_threshold_file(threshold_file, 0.50)
    vectorizer = PredictionVectorizerV2(output_paths)
    adapter = vectorizer.load_standalone_input(
        StandaloneVectorizationInput(probability_raster, threshold_file)
    )
    prediction_before = adapter.prediction.copy()
    binary_before = adapter.binary.copy()
    statistics_before = copy.deepcopy(adapter.binary_statistics)

    context = vectorizer.run_export_reporting_standalone(
        StandaloneVectorizationInput(probability_raster, threshold_file)
    )

    assert np.array_equal(adapter.prediction, prediction_before)
    assert np.array_equal(adapter.binary, binary_before)
    assert adapter.binary_statistics == statistics_before
    assert_context_complete(context)


def test_prediction_vectorizer_v2_export_reporting_structural_determinism(
    tmp_path: Path,
) -> None:
    """Repeated Phase 5 executions keep deterministic structures and products."""

    binary_raster = tmp_path / "binary_determinism.tif"
    first_paths = make_output_paths(tmp_path / "first")
    second_paths = make_output_paths(tmp_path / "second")
    first_paths.gpkg.parent.mkdir()
    second_paths.gpkg.parent.mkdir()
    write_binary_raster(binary_raster, make_spatial_binary_mask())

    first = PredictionVectorizerV2(first_paths).run_export_reporting_operational(
        OperationalVectorizationInput(binary_raster, 0.37)
    )
    second = PredictionVectorizerV2(second_paths).run_export_reporting_operational(
        OperationalVectorizationInput(binary_raster, 0.37)
    )

    first_gdf = first.gdf.copy(deep=True)
    second_gdf = second.gdf.copy(deep=True)
    first_gdf["pipeline_time_seconds"] = 0.0
    second_gdf["pipeline_time_seconds"] = 0.0
    # Timestamps describe each run; they are not part of structural determinism.
    first_gdf["processing_date"] = "normalized"
    second_gdf["processing_date"] = "normalized"
    assert_geodataframes_equal(first_gdf, second_gdf)
    assert first.processing_log == second.processing_log
    assert tuple(first.generated_files) == tuple(second.generated_files)
    assert tuple(first.report_files) == tuple(second.report_files)
    first_summary = dict(first.summary)
    second_summary = dict(second.summary)
    first_summary["processing_statistics"] = {
        key: 0.0 for key in PROCESSING_STATISTIC_KEYS
    }
    second_summary["processing_statistics"] = {
        key: 0.0 for key in PROCESSING_STATISTIC_KEYS
    }
    assert_summary_semantically_equal(first_summary, second_summary)


def test_prediction_vectorizer_v2_export_reporting_allowed_side_effects_only(
    tmp_path: Path,
) -> None:
    """Phase 5 writes only vector products, Shapefile sidecars, TXT, and JSON."""

    binary_raster = tmp_path / "binary_side_effects.tif"
    output_paths = make_output_paths(tmp_path / "outputs")
    output_paths.gpkg.parent.mkdir()
    write_binary_raster(binary_raster, make_spatial_binary_mask())

    PredictionVectorizerV2(output_paths).run_export_reporting_operational(
        OperationalVectorizationInput(binary_raster, 0.37)
    )

    written_names = {path.name for path in output_paths.gpkg.parent.iterdir()}
    allowed_names = {
        output_paths.gpkg.name,
        output_paths.geojson.name,
        output_paths.summary_txt.name,
        output_paths.summary_json.name,
        *{path.name for path in shapefile_sidecars(output_paths)},
    }
    assert written_names == allowed_names


def test_prediction_vectorizer_v2_export_reporting_runtime_not_integrated(
    tmp_path: Path,
) -> None:
    """Phase 5 remains available only through the isolated V2 API."""

    binary_raster = tmp_path / "binary_runtime.tif"
    output_paths = make_output_paths(tmp_path / "outputs")
    output_paths.gpkg.parent.mkdir()
    write_binary_raster(binary_raster, make_spatial_binary_mask())

    context = PredictionVectorizerV2(output_paths).run_export_reporting_operational(
        OperationalVectorizationInput(binary_raster, 0.37)
    )

    assert_context_complete(context)
    assert not hasattr(PredictionVectorizer, "run_export_reporting_operational")
