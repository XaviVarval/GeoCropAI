"""Tests for PredictionVectorizerV2 Phase 2 spatial-only integration."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import rasterio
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
SPATIAL_LOG_KEYS = [
    "morphological_cleaning",
    "remove_small_polygons",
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


def write_probability_raster(
    path: Path,
    data: np.ndarray,
    *,
    crs: str | None = CRS,
    nodata: float | None = None,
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
        nodata=nodata,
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
    """Create a mask that exercises both spatial phases deterministically."""

    binary = np.zeros((30, 30), dtype=np.uint8)
    binary[3:11, 3:11] = 1
    binary[18:27, 18:27] = 1
    binary[0, 0] = 1
    return binary


def make_probability_raster_data() -> np.ndarray:
    """Create a standalone probability raster that maps to the spatial mask."""

    binary = make_spatial_binary_mask()
    probability = np.full(binary.shape, 0.10, dtype=np.float32)
    probability[binary == 1] = 0.90
    return probability


def run_v1_standalone_spatial(
    probability_raster: Path,
    threshold_file: Path,
) -> PredictionVectorizer:
    """Run the current standalone spatial sequence only."""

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
    return vectorizer


def run_v1_operational_spatial(
    binary_raster: Path,
    threshold: float,
) -> PredictionVectorizer:
    """Run the current operational spatial sequence only."""

    pipeline = OperationalPipeline(run_inference_stage=False)
    pipeline.binary_raster_path = binary_raster
    pipeline.inference_summary = {"threshold": threshold}
    vectorizer = PredictionVectorizer()
    pipeline._load_binary_raster_into_vectorizer(vectorizer)
    vectorizer.detect_utm_crs()
    vectorizer.clean_binary_mask()
    vectorizer.polygonize()
    vectorizer.run_spatial_pipeline()
    return vectorizer


def assert_geodataframes_equal(
    left: object,
    right: object,
    *,
    tolerance: float = 1e-9,
) -> None:
    """Compare GeoDataFrames with GIS-suited tolerances."""

    assert hasattr(left, "columns")
    assert hasattr(right, "columns")
    left_gdf = left
    right_gdf = right

    assert list(left_gdf.columns) == list(right_gdf.columns)
    assert len(left_gdf) == len(right_gdf)
    assert str(left_gdf.crs) == str(right_gdf.crs)
    assert np.allclose(left_gdf.total_bounds, right_gdf.total_bounds, atol=tolerance, rtol=0.0)

    for column in left_gdf.columns:
        if column == "geometry":
            continue

        if pd.api.types.is_numeric_dtype(left_gdf[column]) and pd.api.types.is_numeric_dtype(
            right_gdf[column]
        ):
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
    """Compare the Phase 2 context against the current V1 spatial output."""

    assert context.gdf is not None
    assert np.array_equal(context.binary, vectorizer.binary)
    assert context.utm_zone == vectorizer.utm_zone
    assert context.projected_crs == vectorizer.projected_crs
    assert str(context.original_crs) == str(vectorizer.original_crs)
    assert context.binary_statistics == vectorizer.binary_statistics
    assert context.vector_statistics == vectorizer.vector_statistics
    assert context.processing_log == vectorizer.processing_log
    assert_geodataframes_equal(context.gdf, vectorizer.gdf)


def test_prediction_vectorizer_v2_run_spatial_standalone_integrates_only_spatial_engine(
    tmp_path: Path,
) -> None:
    """Standalone Phase 2 runs only the spatial engine and returns updated context."""

    probability_raster = tmp_path / "probability_spatial.tif"
    threshold_file = tmp_path / "threshold_spatial.pkl"
    write_probability_raster(probability_raster, make_probability_raster_data())
    write_threshold_file(threshold_file, 0.50)

    context = PredictionVectorizerV2().run_spatial_standalone(
        StandaloneVectorizationInput(probability_raster, threshold_file)
    )

    assert isinstance(context, PredictionVectorizerContext)
    assert context.mode == VectorizationMode.STANDALONE
    assert context.gdf is not None
    assert not context.gdf.empty
    assert context.original_crs is not None
    assert isinstance(context.utm_zone, int)
    assert isinstance(context.projected_crs, str)
    assert list(context.stage_timings) == PHASE_B_TIMING_KEYS
    assert list(context.processing_log) == SPATIAL_LOG_KEYS
    assert context.generated_files == {}
    assert context.report_files == {}
    assert context.summary is None
    assert context.total_runtime_seconds == 0.0
    assert context.pipeline_time_seconds == 0.0


def test_prediction_vectorizer_v2_run_spatial_operational_integrates_only_spatial_engine(
    tmp_path: Path,
) -> None:
    """Operational Phase 2 runs only the spatial engine and returns updated context."""

    binary_raster = tmp_path / "binary_spatial.tif"
    write_binary_raster(binary_raster, make_spatial_binary_mask())

    context = PredictionVectorizerV2().run_spatial_operational(
        OperationalVectorizationInput(binary_raster, 0.37)
    )

    assert isinstance(context, PredictionVectorizerContext)
    assert context.mode == VectorizationMode.OPERATIONAL
    assert context.gdf is not None
    assert not context.gdf.empty
    assert context.original_crs is not None
    assert isinstance(context.utm_zone, int)
    assert isinstance(context.projected_crs, str)
    assert list(context.stage_timings) == PHASE_B_TIMING_KEYS
    assert list(context.processing_log) == SPATIAL_LOG_KEYS
    assert context.generated_files == {}
    assert context.report_files == {}
    assert context.summary is None


def test_prediction_vectorizer_v2_spatial_standalone_ab_matches_v1(
    tmp_path: Path,
) -> None:
    """Standalone Phase 2 matches the current V1 spatial output exactly."""

    probability_raster = tmp_path / "probability_ab.tif"
    threshold_file = tmp_path / "threshold_ab.pkl"
    write_probability_raster(probability_raster, make_probability_raster_data())
    write_threshold_file(threshold_file, 0.50)

    context = PredictionVectorizerV2().run_spatial_standalone(
        StandaloneVectorizationInput(probability_raster, threshold_file)
    )
    vectorizer = run_v1_standalone_spatial(probability_raster, threshold_file)

    assert_context_matches_v1(context, vectorizer)


def test_prediction_vectorizer_v2_spatial_operational_ab_matches_v1(
    tmp_path: Path,
) -> None:
    """Operational Phase 2 matches the current V1 spatial output exactly."""

    binary_raster = tmp_path / "binary_ab.tif"
    write_binary_raster(binary_raster, make_spatial_binary_mask())

    context = PredictionVectorizerV2().run_spatial_operational(
        OperationalVectorizationInput(binary_raster, 0.37)
    )
    vectorizer = run_v1_operational_spatial(binary_raster, 0.37)

    assert_context_matches_v1(context, vectorizer)


def test_prediction_vectorizer_v2_spatial_context_updates_only_spatial_fields(
    tmp_path: Path,
) -> None:
    """Phase 2 populates only the approved spatial context fields."""

    probability_raster = tmp_path / "probability_context.tif"
    threshold_file = tmp_path / "threshold_context.pkl"
    write_probability_raster(probability_raster, make_probability_raster_data())
    write_threshold_file(threshold_file, 0.50)

    context = PredictionVectorizerV2().run_spatial_standalone(
        StandaloneVectorizationInput(probability_raster, threshold_file)
    )

    assert context.gdf is not None
    assert context.original_crs is not None
    assert context.projected_crs is not None
    assert context.utm_zone is not None
    assert context.binary_statistics
    assert context.vector_statistics
    assert context.processing_log
    assert context.stage_timings
    assert context.generated_files == {}
    assert context.report_files == {}
    assert context.summary is None
    assert context.total_runtime_seconds == 0.0
    assert context.pipeline_time_seconds == 0.0


def test_prediction_vectorizer_v2_spatial_does_not_mutate_previous_adapter_results(
    tmp_path: Path,
) -> None:
    """Running Phase 2 does not mutate standalone adapter results created earlier."""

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
    adapter_stats_before = copy.deepcopy(adapter_result.binary_statistics)
    adapter_profile_before = copy.deepcopy(adapter_result.profile)

    context = vectorizer_v2.run_spatial_standalone(
        StandaloneVectorizationInput(probability_raster, threshold_file)
    )

    assert np.array_equal(adapter_result.prediction, adapter_prediction_before)
    assert np.array_equal(adapter_result.binary, adapter_binary_before)
    assert adapter_result.binary_statistics == adapter_stats_before
    assert adapter_result.profile == adapter_profile_before
    assert context.gdf is not None


def test_prediction_vectorizer_v2_spatial_does_not_instantiate_other_engines(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Phase 2 does not instantiate geometry, quality, export, or reporting engines."""

    class ForbiddenEngine:
        def __init__(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("A non-spatial engine was instantiated.")

    probability_raster = tmp_path / "probability_only_spatial.tif"
    threshold_file = tmp_path / "threshold_only_spatial.pkl"
    write_probability_raster(probability_raster, make_probability_raster_data())
    write_threshold_file(threshold_file, 0.50)

    monkeypatch.setattr(
        prediction_vectorizer_v2_module,
        "GeometryMetricsEngine",
        ForbiddenEngine,
        raising=False,
    )
    monkeypatch.setattr(
        prediction_vectorizer_v2_module,
        "PolygonQualityEngine",
        ForbiddenEngine,
        raising=False,
    )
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

    context = PredictionVectorizerV2().run_spatial_standalone(
        StandaloneVectorizationInput(probability_raster, threshold_file)
    )

    assert context.gdf is not None


def test_prediction_vectorizer_v2_spatial_is_deterministic(
    tmp_path: Path,
) -> None:
    """Repeated standalone Phase 2 runs produce identical spatial outputs."""

    probability_raster = tmp_path / "probability_deterministic.tif"
    threshold_file = tmp_path / "threshold_deterministic.pkl"
    write_probability_raster(probability_raster, make_probability_raster_data())
    write_threshold_file(threshold_file, 0.50)
    vectorizer_v2 = PredictionVectorizerV2()

    first = vectorizer_v2.run_spatial_standalone(
        StandaloneVectorizationInput(probability_raster, threshold_file)
    )
    second = vectorizer_v2.run_spatial_standalone(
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
    assert_geodataframes_equal(first.gdf, second.gdf)


@pytest.mark.parametrize(
    ("mode", "threshold"),
    [
        ("standalone", 0.50),
        ("operational", 0.37),
    ],
)
def test_prediction_vectorizer_v2_spatial_no_detections_matches_current_behavior(
    tmp_path: Path,
    mode: str,
    threshold: float,
) -> None:
    """No-detection rasters preserve the current inherited failure behavior."""

    if mode == "standalone":
        probability_raster = tmp_path / "probability_empty.tif"
        threshold_file = tmp_path / "threshold_empty.pkl"
        write_probability_raster(
            probability_raster,
            np.zeros((20, 20), dtype=np.float32),
        )
        write_threshold_file(threshold_file, threshold)
        input_data = StandaloneVectorizationInput(probability_raster, threshold_file)
        v2_callable = lambda: PredictionVectorizerV2().run_spatial_standalone(input_data)
        v1_callable = lambda: run_v1_standalone_spatial(probability_raster, threshold_file)
    else:
        binary_raster = tmp_path / "binary_empty.tif"
        write_binary_raster(binary_raster, np.zeros((20, 20), dtype=np.uint8))
        input_data = OperationalVectorizationInput(binary_raster, threshold)
        v2_callable = lambda: PredictionVectorizerV2().run_spatial_operational(input_data)
        v1_callable = lambda: run_v1_operational_spatial(binary_raster, threshold)

    with pytest.raises(Exception) as v2_error:
        v2_callable()

    with pytest.raises(type(v2_error.value)) as v1_error:
        v1_callable()

    assert str(v1_error.value) == str(v2_error.value)


def test_prediction_vectorizer_v2_spatial_invalid_inputs_preserve_inherited_behavior(
    tmp_path: Path,
) -> None:
    """Phase 2 preserves inherited validation failures from the explicit loaders."""

    threshold_file = tmp_path / "threshold_invalid.pkl"
    binary_raster = tmp_path / "binary_invalid.tif"
    write_threshold_file(threshold_file, 0.50)
    write_binary_raster(binary_raster, make_spatial_binary_mask())
    vectorizer_v2 = PredictionVectorizerV2()

    with pytest.raises(FileNotFoundError, match="raster de prediccion"):
        vectorizer_v2.run_spatial_standalone(
            StandaloneVectorizationInput(tmp_path / "missing_probability.tif", threshold_file)
        )

    with pytest.raises(TypeError, match="numeric"):
        vectorizer_v2.run_spatial_operational(
            OperationalVectorizationInput(binary_raster, "0.37")  # type: ignore[arg-type]
        )

