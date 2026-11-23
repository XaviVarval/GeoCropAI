"""Tests for PredictionVectorizerV2 Phase 4 metadata and data-quality integration."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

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

from src import prediction_vectorizer_v2 as prediction_vectorizer_v2_module  # noqa: E402
from src.operational_pipeline import OperationalPipeline  # noqa: E402
from src.prediction_vectorizer import PredictionVectorizer  # noqa: E402
from src.prediction_vectorizer_v2 import (  # noqa: E402
    OperationalVectorizationInput,
    PredictionVectorizerContext,
    PredictionVectorizerV2,
    StandaloneVectorizationInput,
    VectorizationMode,
)


TRANSFORM = from_origin(-70.0, -33.0, 0.0001, 0.0001)
CRS = "EPSG:4326"
METADATA_TIMING_KEYS = [
    "project_to_metric_crs",
    "dissolve_nearby_polygons",
    "remove_small_holes",
    "validate_geometries",
    "remove_small_islands",
    "geometry_simplification",
    "restore_geographic_crs",
    "calculate_final_attributes",
    "calculate_geometry_score",
    "rebuild_attributes",
    "run_data_quality_checks",
]
METADATA_LOG_KEYS = [
    "morphological_cleaning",
    "remove_small_polygons",
    "dissolve",
    "remove_small_holes",
    "geometry_validation",
    "remove_small_islands",
    "geometry_simplification",
    "calculate_final_attributes",
    "calculate_shape_score",
    "rebuild_polygon_attributes",
    "data_quality_checks",
]
METADATA_COLUMNS = [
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


def write_probability_raster(
    path: Path,
    data: np.ndarray,
    *,
    crs: str | None = CRS,
) -> None:
    """Write a deterministic probability raster fixture."""

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype=str(data.dtype),
        crs=crs,
        transform=TRANSFORM,
    ) as dataset:
        dataset.write(data, 1)


def write_binary_raster(
    path: Path,
    data: np.ndarray,
    *,
    crs: str | None = CRS,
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
        crs=crs,
        transform=TRANSFORM,
        nodata=nodata,
    ) as dataset:
        dataset.write(data, 1)


def write_threshold_file(path: Path, value: object) -> None:
    """Persist a threshold fixture with the same serializer as V1."""

    joblib.dump(value, path)


def make_spatial_binary_mask() -> np.ndarray:
    """Create a deterministic mask with two preserved polygons."""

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


def run_v1_standalone_metadata(
    probability_raster: Path,
    threshold_file: Path,
    *,
    processing_date: str,
) -> PredictionVectorizer:
    """Run the current standalone flow through data-quality checks only."""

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
    vectorizer.processing_date = processing_date
    vectorizer.run_timed_stage("rebuild_attributes", vectorizer.rebuild_attributes)
    vectorizer.run_timed_stage(
        "run_data_quality_checks",
        vectorizer.run_data_quality_checks,
    )
    vectorizer.pipeline_time_seconds = round(sum(vectorizer.stage_timings.values()), 2)
    vectorizer.gdf["pipeline_time_seconds"] = vectorizer.pipeline_time_seconds
    return vectorizer


def run_v1_operational_metadata(
    binary_raster: Path,
    threshold: float,
    *,
    processing_date: str,
) -> PredictionVectorizer:
    """Run the current operational flow through data-quality checks only."""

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
    vectorizer.processing_date = processing_date
    vectorizer.run_timed_stage("rebuild_attributes", vectorizer.rebuild_attributes)
    vectorizer.run_timed_stage(
        "run_data_quality_checks",
        vectorizer.run_data_quality_checks,
    )
    vectorizer.pipeline_time_seconds = round(sum(vectorizer.stage_timings.values()), 2)
    vectorizer.gdf["pipeline_time_seconds"] = vectorizer.pipeline_time_seconds
    return vectorizer


def assert_geodataframes_equal(
    left: object,
    right: object,
    *,
    tolerance: float = 1e-9,
) -> None:
    """Compare GeoDataFrames with GIS-suited tolerances."""

    left_gdf = left
    right_gdf = right

    assert list(left_gdf.columns) == list(right_gdf.columns)
    assert len(left_gdf) == len(right_gdf)
    assert str(left_gdf.crs) == str(right_gdf.crs)
    assert np.allclose(
        left_gdf.total_bounds,
        right_gdf.total_bounds,
        atol=tolerance,
        rtol=0.0,
    )

    for column in left_gdf.columns:
        if column == "geometry":
            continue

        if is_numeric_dtype(left_gdf[column]) and is_numeric_dtype(right_gdf[column]):
            assert np.allclose(
                left_gdf[column].to_numpy(),
                right_gdf[column].to_numpy(),
                atol=tolerance,
                rtol=1e-9,
                equal_nan=True,
            ), column
        else:
            assert left_gdf[column].tolist() == right_gdf[column].tolist(), column

    for left_geometry, right_geometry in zip(
        left_gdf.geometry,
        right_gdf.geometry,
        strict=True,
    ):
        assert left_geometry.equals_exact(right_geometry, tolerance=tolerance)


def assert_context_matches_v1(
    context: PredictionVectorizerContext,
    vectorizer: PredictionVectorizer,
) -> None:
    """Compare the Phase 4 context against the current V1 cut."""

    assert context.gdf is not None
    assert np.array_equal(context.binary, vectorizer.binary)
    assert context.utm_zone == vectorizer.utm_zone
    assert context.projected_crs == vectorizer.projected_crs
    assert str(context.original_crs) == str(vectorizer.original_crs)
    assert context.binary_statistics == vectorizer.binary_statistics
    assert context.vector_statistics == vectorizer.vector_statistics
    assert context.processing_log == vectorizer.processing_log
    assert context.pipeline_time_seconds == round(sum(context.stage_timings.values()), 2)
    assert vectorizer.pipeline_time_seconds == round(
        sum(vectorizer.stage_timings.values()),
        2,
    )
    assert "rebuild_attributes" in context.stage_timings
    assert "run_data_quality_checks" in context.stage_timings
    assert "rebuild_attributes" in vectorizer.stage_timings
    assert "run_data_quality_checks" in vectorizer.stage_timings
    assert abs(context.pipeline_time_seconds - vectorizer.pipeline_time_seconds) <= 1.0

    context_gdf = context.gdf.copy(deep=True)
    vectorizer_gdf = vectorizer.gdf.copy(deep=True)
    context_gdf["pipeline_time_seconds"] = 0.0
    vectorizer_gdf["pipeline_time_seconds"] = 0.0
    assert_geodataframes_equal(context_gdf, vectorizer_gdf)


def build_minimal_invalid_context() -> PredictionVectorizerContext:
    """Create a context with no GeoDataFrame for invalid-context assertions."""

    return PredictionVectorizerContext(
        mode=VectorizationMode.STANDALONE,
        prediction_file=Path("missing.tif"),
        threshold=0.5,
        output_paths=prediction_vectorizer_v2_module.VectorizationOutputPaths(
            gpkg=Path("prediction_polygons.gpkg"),
            shp=Path("prediction_polygons.shp"),
            geojson=Path("prediction_polygons.geojson"),
            summary_txt=Path("vectorization_summary.txt"),
            summary_json=Path("vectorization_summary.json"),
        ),
        profile={},
        transform=None,
        crs=None,
        bounds=None,
        prediction=np.zeros((1, 1), dtype=np.float32),
        binary=np.zeros((1, 1), dtype=np.uint8),
        gdf=None,
        original_crs=None,
        projected_crs=None,
        utm_zone=None,
        binary_statistics={},
        vector_statistics={},
        processing_log={},
        generated_files={},
        report_files={},
        stage_timings={},
        summary=None,
        total_runtime_seconds=0.0,
        pipeline_time_seconds=0.0,
    )


def test_prediction_vectorizer_v2_run_metadata_standalone_integrates_phase_4(
    tmp_path: Path,
) -> None:
    """Standalone Phase 4 extends the pipeline through metadata and data quality."""

    probability_raster = tmp_path / "probability_metadata.tif"
    threshold_file = tmp_path / "threshold_metadata.pkl"
    write_probability_raster(probability_raster, make_probability_raster_data())
    write_threshold_file(threshold_file, 0.50)

    context = PredictionVectorizerV2().run_metadata_standalone(
        StandaloneVectorizationInput(probability_raster, threshold_file)
    )

    assert isinstance(context, PredictionVectorizerContext)
    assert context.mode == VectorizationMode.STANDALONE
    assert context.gdf is not None
    assert list(context.stage_timings) == METADATA_TIMING_KEYS
    assert list(context.processing_log) == METADATA_LOG_KEYS
    assert context.generated_files == {}
    assert context.report_files == {}
    assert context.summary is None
    assert all(column in context.gdf.columns for column in METADATA_COLUMNS)


def test_prediction_vectorizer_v2_run_metadata_operational_integrates_phase_4(
    tmp_path: Path,
) -> None:
    """Operational Phase 4 extends the pipeline through metadata and data quality."""

    binary_raster = tmp_path / "binary_metadata.tif"
    write_binary_raster(binary_raster, make_spatial_binary_mask())

    context = PredictionVectorizerV2().run_metadata_operational(
        OperationalVectorizationInput(binary_raster, 0.37)
    )

    assert isinstance(context, PredictionVectorizerContext)
    assert context.mode == VectorizationMode.OPERATIONAL
    assert context.gdf is not None
    assert list(context.stage_timings) == METADATA_TIMING_KEYS
    assert list(context.processing_log) == METADATA_LOG_KEYS
    assert context.generated_files == {}
    assert context.report_files == {}
    assert context.summary is None


def test_prediction_vectorizer_v2_metadata_standalone_ab_matches_v1(
    tmp_path: Path,
) -> None:
    """Standalone Phase 4 matches V1 through run_data_quality_checks()."""

    probability_raster = tmp_path / "probability_ab.tif"
    threshold_file = tmp_path / "threshold_ab.pkl"
    write_probability_raster(probability_raster, make_probability_raster_data())
    write_threshold_file(threshold_file, 0.50)

    context = PredictionVectorizerV2().run_metadata_standalone(
        StandaloneVectorizationInput(probability_raster, threshold_file)
    )
    vectorizer = run_v1_standalone_metadata(
        probability_raster,
        threshold_file,
        processing_date=context.processing_date,
    )

    assert_context_matches_v1(context, vectorizer)


def test_prediction_vectorizer_v2_metadata_operational_ab_matches_v1(
    tmp_path: Path,
) -> None:
    """Operational Phase 4 matches V1 through run_data_quality_checks()."""

    binary_raster = tmp_path / "binary_ab.tif"
    write_binary_raster(binary_raster, make_spatial_binary_mask())

    context = PredictionVectorizerV2().run_metadata_operational(
        OperationalVectorizationInput(binary_raster, 0.37)
    )
    vectorizer = run_v1_operational_metadata(
        binary_raster,
        0.37,
        processing_date=context.processing_date,
    )

    assert_context_matches_v1(context, vectorizer)


def test_prediction_vectorizer_v2_metadata_preserves_column_order_and_types(
    tmp_path: Path,
) -> None:
    """Phase 4 appends only the inherited metadata columns in V1 order."""

    probability_raster = tmp_path / "probability_columns.tif"
    threshold_file = tmp_path / "threshold_columns.pkl"
    write_probability_raster(probability_raster, make_probability_raster_data())
    write_threshold_file(threshold_file, 0.50)

    context = PredictionVectorizerV2().run_metadata_standalone(
        StandaloneVectorizationInput(probability_raster, threshold_file)
    )

    assert context.gdf is not None
    assert list(context.gdf.columns[-len(METADATA_COLUMNS) :]) == METADATA_COLUMNS
    assert pd.api.types.is_integer_dtype(context.gdf["polygon_id"])
    assert pd.api.types.is_float_dtype(context.gdf["prediction_threshold"])
    assert pd.api.types.is_float_dtype(context.gdf["pipeline_time_seconds"])


def test_prediction_vectorizer_v2_metadata_populates_inherited_metadata_fields(
    tmp_path: Path,
) -> None:
    """Phase 4 uses the inherited metadata field names and values only."""

    binary_raster = tmp_path / "binary_fields.tif"
    write_binary_raster(binary_raster, make_spatial_binary_mask())

    context = PredictionVectorizerV2().run_metadata_operational(
        OperationalVectorizationInput(binary_raster, 0.37)
    )

    assert context.gdf is not None
    first_row = context.gdf.iloc[0]
    assert first_row["polygon_id"] == 1
    assert first_row["polygon_uuid"] == "POLY_000001"
    assert first_row["polygon_name"] == "Cherry_000001"
    assert first_row["processing_date"] == context.processing_date
    assert first_row["framework_version"] == context.framework_version
    assert first_row["vectorizer_version"] == context.vectorizer_version
    assert first_row["prediction_threshold"] == 0.37
    assert first_row["utm_zone"] == context.utm_zone
    assert first_row["crs_projected"] == context.projected_crs
    assert first_row["crs_original"] == str(context.original_crs or context.crs)
    assert first_row["pipeline_time_seconds"] == context.pipeline_time_seconds


def test_prediction_vectorizer_v2_metadata_pipeline_time_seconds_is_prepared_before_export(
    tmp_path: Path,
) -> None:
    """Phase 4 prepares pipeline_time_seconds in-context without exporting files."""

    probability_raster = tmp_path / "probability_time.tif"
    threshold_file = tmp_path / "threshold_time.pkl"
    write_probability_raster(probability_raster, make_probability_raster_data())
    write_threshold_file(threshold_file, 0.50)

    context = PredictionVectorizerV2().run_metadata_standalone(
        StandaloneVectorizationInput(probability_raster, threshold_file)
    )

    assert context.gdf is not None
    assert context.pipeline_time_seconds == round(sum(context.stage_timings.values()), 2)
    assert "rebuild_attributes" in context.stage_timings
    assert "run_data_quality_checks" in context.stage_timings
    phase_4_timings = (
        context.stage_timings["rebuild_attributes"]
        + context.stage_timings["run_data_quality_checks"]
    )
    earlier_timings = sum(context.stage_timings.values()) - phase_4_timings
    assert context.pipeline_time_seconds == round(
        earlier_timings + phase_4_timings,
        2,
    )
    assert context.gdf["pipeline_time_seconds"].nunique() == 1
    assert context.gdf["pipeline_time_seconds"].iloc[0] == context.pipeline_time_seconds


def test_prediction_vectorizer_v2_metadata_data_quality_is_non_blocking_and_keeps_polygons(
    tmp_path: Path,
) -> None:
    """Phase 4 logs data quality without filtering or deleting polygons."""

    probability_raster = tmp_path / "probability_quality.tif"
    threshold_file = tmp_path / "threshold_quality.pkl"
    write_probability_raster(probability_raster, make_probability_raster_data())
    write_threshold_file(threshold_file, 0.50)
    vectorizer_v2 = PredictionVectorizerV2()

    pre_metadata_context = vectorizer_v2.run_metrics_quality_standalone(
        StandaloneVectorizationInput(probability_raster, threshold_file)
    )
    polygon_count_before = len(pre_metadata_context.gdf)
    geometry_before = pre_metadata_context.gdf.geometry.copy()

    context = vectorizer_v2.run_metadata_standalone(
        StandaloneVectorizationInput(probability_raster, threshold_file)
    )

    assert context.gdf is not None
    assert len(context.gdf) == polygon_count_before
    assert context.processing_log["data_quality_checks"]["warnings"] == []
    assert context.gdf.geometry.tolist() == geometry_before.tolist()


def test_prediction_vectorizer_v2_metadata_does_not_write_files_or_instantiate_later_engines(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Phase 4 stays isolated from ExportEngine, ReportingEngine, and filesystem writes."""

    probability_raster = tmp_path / "probability_side_effects.tif"
    threshold_file = tmp_path / "threshold_side_effects.pkl"
    write_probability_raster(probability_raster, make_probability_raster_data())
    write_threshold_file(threshold_file, 0.50)
    before_files = set(tmp_path.iterdir())

    class ForbiddenEngine:
        def __init__(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("A forbidden later-stage engine was instantiated.")

    monkeypatch.setattr(
        prediction_vectorizer_v2_module,
        "ExportEngine",
        ForbiddenEngine,
        raising=False,
    )
    monkeypatch.setattr(
        prediction_vectorizer_v2_module,
        "ReportingEngine",
        ForbiddenEngine,
        raising=False,
    )

    context = PredictionVectorizerV2().run_metadata_standalone(
        StandaloneVectorizationInput(probability_raster, threshold_file)
    )

    assert context.gdf is not None
    assert set(tmp_path.iterdir()) == before_files


def test_prediction_vectorizer_v2_metadata_is_deterministic_except_timings(
    tmp_path: Path,
) -> None:
    """Repeated Phase 4 executions preserve data, logs, and metadata columns."""

    probability_raster = tmp_path / "probability_deterministic.tif"
    threshold_file = tmp_path / "threshold_deterministic.pkl"
    write_probability_raster(probability_raster, make_probability_raster_data())
    write_threshold_file(threshold_file, 0.50)
    vectorizer_v2 = PredictionVectorizerV2()

    first = vectorizer_v2.run_metadata_standalone(
        StandaloneVectorizationInput(probability_raster, threshold_file)
    )
    second = vectorizer_v2.run_metadata_standalone(
        StandaloneVectorizationInput(probability_raster, threshold_file)
    )

    assert first.gdf is not None
    assert second.gdf is not None
    assert np.array_equal(first.binary, second.binary)
    assert first.binary_statistics == second.binary_statistics
    assert first.vector_statistics == second.vector_statistics
    assert first.processing_log == second.processing_log
    assert list(first.stage_timings) == list(second.stage_timings)
    assert all(isinstance(value, float) for value in first.stage_timings.values())
    assert all(isinstance(value, float) for value in second.stage_timings.values())
    assert first.pipeline_time_seconds == round(sum(first.stage_timings.values()), 2)
    assert second.pipeline_time_seconds == round(sum(second.stage_timings.values()), 2)
    assert first.pipeline_time_seconds >= 0.0
    assert second.pipeline_time_seconds >= 0.0

    first_gdf = first.gdf.copy(deep=True)
    second_gdf = second.gdf.copy(deep=True)
    first_gdf["pipeline_time_seconds"] = 0.0
    second_gdf["pipeline_time_seconds"] = 0.0
    first_gdf["processing_date"] = "normalized"
    second_gdf["processing_date"] = "normalized"

    assert_geodataframes_equal(first_gdf, second_gdf)


def test_prediction_vectorizer_v2_metadata_invalid_context_is_rejected() -> None:
    """Phase 4 rejects contexts that have not reached the metrics-quality cut."""

    with pytest.raises(ValueError, match="context.gdf"):
        PredictionVectorizerV2()._run_metadata_context(build_minimal_invalid_context())


@pytest.mark.parametrize(
    ("mode", "threshold"),
    [
        ("standalone", 0.50),
        ("operational", 0.37),
    ],
)
def test_prediction_vectorizer_v2_metadata_no_detections_matches_current_behavior(
    tmp_path: Path,
    mode: str,
    threshold: float,
) -> None:
    """No-detection inputs preserve the inherited failure before metadata stages."""

    if mode == "standalone":
        probability_raster = tmp_path / "probability_empty.tif"
        threshold_file = tmp_path / "threshold_empty.pkl"
        write_probability_raster(
            probability_raster,
            np.zeros((20, 20), dtype=np.float32),
        )
        write_threshold_file(threshold_file, threshold)
        input_data = StandaloneVectorizationInput(probability_raster, threshold_file)
        v2_callable = lambda: PredictionVectorizerV2().run_metadata_standalone(input_data)
        v1_callable = lambda: run_v1_standalone_metadata(
            probability_raster,
            threshold_file,
            processing_date="2026-07-13T00:00:00",
        )
    else:
        binary_raster = tmp_path / "binary_empty.tif"
        write_binary_raster(binary_raster, np.zeros((20, 20), dtype=np.uint8))
        input_data = OperationalVectorizationInput(binary_raster, threshold)
        v2_callable = lambda: PredictionVectorizerV2().run_metadata_operational(input_data)
        v1_callable = lambda: run_v1_operational_metadata(
            binary_raster,
            threshold,
            processing_date="2026-07-13T00:00:00",
        )

    with pytest.raises(Exception) as v2_error:
        v2_callable()

    with pytest.raises(type(v2_error.value)) as v1_error:
        v1_callable()

    assert str(v1_error.value) == str(v2_error.value)


def test_prediction_vectorizer_v2_metadata_does_not_mutate_previous_adapter_results(
    tmp_path: Path,
) -> None:
    """Phase 4 does not mutate adapter results created earlier."""

    probability_raster = tmp_path / "probability_adapter.tif"
    threshold_file = tmp_path / "threshold_adapter.pkl"
    write_probability_raster(probability_raster, make_probability_raster_data())
    write_threshold_file(threshold_file, 0.50)

    vectorizer_v2 = PredictionVectorizerV2()
    adapter_result = vectorizer_v2.load_standalone_input(
        StandaloneVectorizationInput(probability_raster, threshold_file)
    )
    adapter_prediction_before = adapter_result.prediction.copy()
    adapter_binary_before = adapter_result.binary.copy()
    adapter_statistics_before = copy.deepcopy(adapter_result.binary_statistics)

    context = vectorizer_v2.run_metadata_standalone(
        StandaloneVectorizationInput(probability_raster, threshold_file)
    )

    assert np.array_equal(adapter_result.prediction, adapter_prediction_before)
    assert np.array_equal(adapter_result.binary, adapter_binary_before)
    assert adapter_result.binary_statistics == adapter_statistics_before
    assert context.gdf is not None
