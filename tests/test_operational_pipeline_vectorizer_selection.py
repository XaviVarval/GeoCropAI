"""Tests for controlled vectorizer runtime selection in OperationalPipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import rasterio
from rasterio.transform import from_origin

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import operational_pipeline as operational_module  # noqa: E402
from src.operational_pipeline import (  # noqa: E402
    OperationalPipeline,
    OperationalPredictionVectorizerV2Adapter,
)


TRANSFORM = from_origin(-70.0, -33.0, 0.0001, 0.0001)
CRS = "EPSG:4326"


def make_binary_raster(path: Path) -> None:
    """Write a deterministic operational binary raster."""

    data = np.zeros((30, 30), dtype=np.uint8)
    data[3:11, 3:11] = 1
    data[18:27, 18:27] = 1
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
        nodata=255,
    ) as dataset:
        dataset.write(data, 1)


def patch_output_paths(
    monkeypatch,
    tmp_path: Path,
) -> dict[str, Path]:
    """Redirect operational vector outputs to tmp_path."""

    outputs = {
        "gpkg": tmp_path / "prediction_polygons.gpkg",
        "shp": tmp_path / "prediction_polygons.shp",
        "geojson": tmp_path / "prediction_polygons.geojson",
        "summary_txt": tmp_path / "vectorization_summary.txt",
        "summary_json": tmp_path / "vectorization_summary.json",
    }
    monkeypatch.setattr(operational_module, "VECTOR_GPKG", outputs["gpkg"])
    monkeypatch.setattr(operational_module, "VECTOR_SHP", outputs["shp"])
    monkeypatch.setattr(operational_module, "VECTOR_GEOJSON", outputs["geojson"])
    monkeypatch.setattr(
        operational_module,
        "VECTORIZATION_SUMMARY_TXT",
        outputs["summary_txt"],
    )
    monkeypatch.setattr(
        operational_module,
        "VECTORIZATION_SUMMARY_JSON",
        outputs["summary_json"],
    )
    return outputs


def assert_outputs_missing(outputs: dict[str, Path]) -> None:
    """Assert that no operational vector/report outputs exist yet."""

    assert not outputs["gpkg"].exists()
    assert not outputs["shp"].exists()
    assert not outputs["geojson"].exists()
    assert not outputs["summary_txt"].exists()
    assert not outputs["summary_json"].exists()


def configure_skipped_inference(
    monkeypatch,
    pipeline: OperationalPipeline,
    binary_raster: Path,
    threshold_file: Path,
    threshold: float,
) -> None:
    """Prepare OperationalPipeline to reuse a deterministic binary raster."""

    joblib.dump(threshold, threshold_file)
    pipeline.binary_raster_path = binary_raster
    pipeline.threshold_file = threshold_file
    monkeypatch.setattr(operational_module, "PREDICTION_BINARY", binary_raster)
    monkeypatch.setattr(operational_module, "ACTIVE_THRESHOLD_FILE", threshold_file)


def test_operational_pipeline_rejects_v1_by_configuration(monkeypatch) -> None:
    """Runtime v1 is archived and no longer creates an operational fallback."""

    monkeypatch.setattr(operational_module, "VECTORIZER_RUNTIME", "v1")
    pipeline = OperationalPipeline(run_inference_stage=False)

    try:
        pipeline._create_vectorizer()
    except ValueError as error:
        assert "PredictionVectorizer V1 fue archivado a legacy" in str(error)
        assert "VECTORIZER_RUNTIME debe ser 'v2'" in str(error)
    else:
        raise AssertionError("Expected archived V1 runtime to fail.")


def test_operational_pipeline_selects_v2_by_configuration(monkeypatch) -> None:
    """Runtime v2 creates the V2 operational adapter path."""

    monkeypatch.setattr(operational_module, "VECTORIZER_RUNTIME", "v2")
    pipeline = OperationalPipeline(run_inference_stage=False)

    vectorizer = pipeline._create_vectorizer()

    assert isinstance(vectorizer, OperationalPredictionVectorizerV2Adapter)


def test_operational_pipeline_rejects_invalid_vectorizer_runtime(monkeypatch) -> None:
    """Invalid runtime values fail before executing vectorization."""

    monkeypatch.setattr(operational_module, "VECTORIZER_RUNTIME", "v3")
    pipeline = OperationalPipeline(run_inference_stage=False)

    try:
        pipeline._create_vectorizer()
    except ValueError as error:
        assert "VECTORIZER_RUNTIME debe ser 'v2'" in str(error)
    else:
        raise AssertionError("Expected invalid VECTORIZER_RUNTIME to fail.")


def test_operational_pipeline_no_longer_fallbacks_to_v1_by_flag(monkeypatch) -> None:
    """Changing the runtime flag to v1 fails instead of silently falling back."""

    pipeline = OperationalPipeline(run_inference_stage=False)

    monkeypatch.setattr(operational_module, "VECTORIZER_RUNTIME", "v2")
    assert isinstance(
        pipeline._create_vectorizer(),
        OperationalPredictionVectorizerV2Adapter,
    )

    monkeypatch.setattr(operational_module, "VECTORIZER_RUNTIME", "v1")
    try:
        pipeline._create_vectorizer()
    except ValueError as error:
        assert "PredictionVectorizer V1 fue archivado a legacy" in str(error)
    else:
        raise AssertionError("Expected archived V1 runtime to fail.")


def test_operational_pipeline_default_runtime_is_v2() -> None:
    """The controlled cutover uses V2 as the default runtime."""

    pipeline = OperationalPipeline(run_inference_stage=False)

    assert operational_module.VECTORIZER_RUNTIME == "v2"
    assert isinstance(
        pipeline._create_vectorizer(),
        OperationalPredictionVectorizerV2Adapter,
    )


def test_operational_pipeline_v2_preserves_output_routes(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """V2 adapter consumes the same operational output path constants."""

    outputs = patch_output_paths(monkeypatch, tmp_path)
    monkeypatch.setattr(operational_module, "VECTORIZER_RUNTIME", "v2")
    pipeline = OperationalPipeline(run_inference_stage=False)

    vectorizer = pipeline._create_vectorizer()

    assert vectorizer._vectorizer.output_paths.gpkg == outputs["gpkg"]
    assert vectorizer._vectorizer.output_paths.shp == outputs["shp"]
    assert vectorizer._vectorizer.output_paths.geojson == outputs["geojson"]
    assert vectorizer._vectorizer.output_paths.summary_txt == outputs["summary_txt"]
    assert vectorizer._vectorizer.output_paths.summary_json == outputs["summary_json"]


def test_operational_pipeline_v2_smoke_preserves_external_contract(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """A small operational V2 run keeps the OperationalPipeline result shape."""

    outputs = patch_output_paths(monkeypatch, tmp_path)
    binary_raster = tmp_path / "binary_operational.tif"
    threshold_file = tmp_path / "threshold.pkl"
    make_binary_raster(binary_raster)

    monkeypatch.setattr(operational_module, "VECTORIZER_RUNTIME", "v2")
    pipeline = OperationalPipeline(run_inference_stage=False)
    configure_skipped_inference(
        monkeypatch,
        pipeline,
        binary_raster,
        threshold_file,
        0.37,
    )

    result = pipeline.run()

    assert result["binary_raster"] == str(binary_raster)
    assert result["final_products"] == {
        "gpkg": str(outputs["gpkg"]),
        "geojson": str(outputs["geojson"]),
        "shp": str(outputs["shp"]),
        "summary_txt": str(outputs["summary_txt"]),
        "summary_json": str(outputs["summary_json"]),
    }
    assert set(result["stage_durations"]) == {
        "inference",
        "vectorization",
        "spatial_processing",
        "geometry_metrics",
        "quality_scoring",
        "export",
        "reporting",
    }
    assert outputs["gpkg"].exists()
    assert outputs["shp"].exists()
    assert outputs["geojson"].exists()
    assert outputs["summary_txt"].exists()
    assert outputs["summary_json"].exists()
    assert pipeline.vectorizer.summary is not None
    assert tuple(pipeline.vectorizer.generated_files) == ("gpkg", "shp", "geojson")


def test_operational_pipeline_v2_progresses_outputs_by_stage(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """V2 adapter defers GIS products to export and reports to reporting."""

    outputs = patch_output_paths(monkeypatch, tmp_path)
    binary_raster = tmp_path / "binary_progression.tif"
    threshold_file = tmp_path / "threshold.pkl"
    make_binary_raster(binary_raster)

    monkeypatch.setattr(operational_module, "VECTORIZER_RUNTIME", "v2")
    pipeline = OperationalPipeline(run_inference_stage=False)
    configure_skipped_inference(
        monkeypatch,
        pipeline,
        binary_raster,
        threshold_file,
        0.37,
    )

    pipeline.run_inference()
    assert_outputs_missing(outputs)

    pipeline.run_vectorization()
    assert pipeline.initial_polygon_count > 0
    assert pipeline.vectorizer.gdf is not None
    assert_outputs_missing(outputs)

    pipeline.run_spatial_processing()
    assert pipeline.final_polygon_count > 0
    assert_outputs_missing(outputs)

    pipeline.run_geometry_metrics()
    pipeline.run_quality_scoring()
    assert_outputs_missing(outputs)

    generated_files = pipeline.run_export()
    assert generated_files == {
        "gpkg": str(outputs["gpkg"]),
        "shp": str(outputs["shp"]),
        "geojson": str(outputs["geojson"]),
    }
    assert outputs["gpkg"].exists()
    assert outputs["shp"].exists()
    assert outputs["geojson"].exists()
    assert not outputs["summary_txt"].exists()
    assert not outputs["summary_json"].exists()

    summary = pipeline.run_reporting()
    assert tuple(summary) == (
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
    )
    assert outputs["summary_txt"].exists()
    assert outputs["summary_json"].exists()


def test_operational_pipeline_v2_adapter_methods_are_idempotent(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """Repeated V2 adapter calls do not repeat or corrupt side effects."""

    outputs = patch_output_paths(monkeypatch, tmp_path)
    binary_raster = tmp_path / "binary_idempotent.tif"
    threshold_file = tmp_path / "threshold.pkl"
    make_binary_raster(binary_raster)

    monkeypatch.setattr(operational_module, "VECTORIZER_RUNTIME", "v2")
    pipeline = OperationalPipeline(run_inference_stage=False)
    configure_skipped_inference(
        monkeypatch,
        pipeline,
        binary_raster,
        threshold_file,
        0.37,
    )
    pipeline.run_inference()
    vectorizer = pipeline._create_vectorizer()
    pipeline._prepare_vectorizer_operational_input(vectorizer)

    vectorizer.polygonize()
    vectorizer.polygonize()
    assert_outputs_missing(outputs)

    vectorizer.run_spatial_pipeline()
    vectorizer.run_spatial_pipeline()
    vectorizer.calculate_final_attributes()
    vectorizer.calculate_final_attributes()
    vectorizer.calculate_geometry_score()
    vectorizer.calculate_geometry_score()
    assert_outputs_missing(outputs)

    vectorizer.rebuild_attributes()
    vectorizer.rebuild_attributes()
    vectorizer.export_vectors()
    generated_files = dict(vectorizer.generated_files)
    stage_timings_after_export = dict(vectorizer.stage_timings)
    vectorizer.export_vectors()
    assert vectorizer.generated_files == generated_files
    assert vectorizer.stage_timings == stage_timings_after_export

    vectorizer.run_data_quality_checks()
    vectorizer.run_data_quality_checks()
    vectorizer.create_summary()
    vectorizer.create_summary()
    vectorizer.save_summary_txt()
    report_files = dict(vectorizer.report_files)
    stage_timings_after_reports = dict(vectorizer.stage_timings)
    vectorizer.save_summary_txt()
    vectorizer.save_summary_json()
    assert vectorizer.report_files == report_files
    assert vectorizer.stage_timings == stage_timings_after_reports
    assert outputs["summary_txt"].exists()
    assert outputs["summary_json"].exists()
