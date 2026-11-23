"""Tests for the isolated Sprint 4 ReportingEngine."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import geopandas as gpd
import pytest
from shapely.geometry import Polygon

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import FRAMEWORK_VERSION, VECTORIZER_VERSION  # noqa: E402
from src import prediction_vectorizer as vectorizer_module  # noqa: E402
from src.export_engine import ExportEngine, ExportPaths  # noqa: E402
from src.geometry_metrics_engine import GeometryMetricsEngine  # noqa: E402
from src.polygon_quality_engine import PolygonQualityEngine  # noqa: E402
from src.prediction_vectorizer import PredictionVectorizer  # noqa: E402
from src.reporting_engine import (  # noqa: E402
    SUMMARY_KEYS,
    ReportingContext,
    ReportingEngine,
    ReportingPaths,
    ReportingResult,
)


PROJECTED_CRS = "EPSG:32719"


def make_report_paths(base_dir: Path) -> ReportingPaths:
    """Create explicit summary output paths in an existing directory."""

    return ReportingPaths(
        txt=base_dir / "vectorization_summary.txt",
        json=base_dir / "vectorization_summary.json",
    )


def make_export_paths(base_dir: Path) -> ExportPaths:
    """Create explicit vector output paths in an existing directory."""

    return ExportPaths(
        gpkg=base_dir / "prediction_polygons.gpkg",
        shp=base_dir / "prediction_polygons.shp",
        geojson=base_dir / "prediction_polygons.geojson",
    )


def make_report_polygons() -> gpd.GeoDataFrame:
    """Create deterministic final-like polygons with existing metrics."""

    return gpd.GeoDataFrame(
        {
            "polygon_uuid": ["POLY_000001", "POLY_000002", "POLY_000003"],
            "area_m2": [1000.0, 2000.0, 3000.0],
            "quality_score": [90.0, 60.0, 30.0],
            "quality_class": ["Excellent", "Good", "Poor"],
            "geometry": [
                Polygon([(0, 0), (1, 0), (1, 1), (0, 0)]),
                Polygon([(2, 0), (3, 0), (3, 1), (2, 0)]),
                Polygon([(4, 0), (5, 0), (5, 1), (4, 0)]),
            ],
        },
        geometry="geometry",
        crs="EPSG:4326",
    )


def make_raw_polygons() -> gpd.GeoDataFrame:
    """Create raw polygons for isolated engine composition."""

    return gpd.GeoDataFrame(
        {
            "plot_id": ["raw-A", "raw-B"],
            "geometry": [
                Polygon(
                    [
                        (-70.0000, -33.0000),
                        (-69.9990, -33.0000),
                        (-69.9990, -33.0005),
                        (-70.0000, -33.0005),
                        (-70.0000, -33.0000),
                    ]
                ),
                Polygon(
                    [
                        (-69.9980, -33.0000),
                        (-69.9977, -33.0000),
                        (-69.9977, -33.0012),
                        (-69.9980, -33.0012),
                        (-69.9980, -33.0000),
                    ]
                ),
            ],
        },
        geometry="geometry",
        crs="EPSG:4326",
    )


def make_reporting_context(
    *,
    polygons: gpd.GeoDataFrame | None = None,
    generated_files: dict[str, str] | None = None,
    total_runtime_seconds: float = 0.0,
) -> ReportingContext:
    """Create a deterministic reporting context."""

    return ReportingContext(
        framework_version=FRAMEWORK_VERSION,
        vectorizer_version=VECTORIZER_VERSION,
        threshold=0.37,
        prediction_raster=str(Path("resultados") / "mapas" / "prediccion_fixture.tif"),
        crs="EPSG:4326",
        projected_crs=PROJECTED_CRS,
        utm_zone=19,
        binary_statistics={
            "total_pixels": 900,
            "valid_pixels": 900,
            "detected_pixels": 120,
            "coverage_percent": 13.3333333333,
        },
        vector_statistics={
            "polygonized_polygons": 3,
            "total_area_m2": 6000.0,
            "mean_area_m2": 2000.0,
        },
        processing_log={
            "polygonize": {"status": "completed", "polygons": 3},
            "calculate_shape_score": {
                "status": "completed",
                "mean_quality_score": 60.0,
            },
        },
        generated_files=generated_files
        or {
            "gpkg": "outputs/prediction_polygons.gpkg",
            "shp": "outputs/prediction_polygons.shp",
            "geojson": "outputs/prediction_polygons.geojson",
        },
        stage_timings={
            "polygonize": 1.25,
            "run_spatial_pipeline": 2.5,
            "calculate_geometry_score": 0.75,
            "export_vectors": 0.5,
        },
        polygons=polygons if polygons is not None else make_report_polygons(),
        total_runtime_seconds=total_runtime_seconds,
    )


def clone_context_state(context: ReportingContext) -> dict[str, Any]:
    """Capture mutable context state for no-mutation assertions."""

    return {
        "binary_statistics": copy.deepcopy(context.binary_statistics),
        "vector_statistics": copy.deepcopy(context.vector_statistics),
        "processing_log": copy.deepcopy(context.processing_log),
        "generated_files": copy.deepcopy(context.generated_files),
        "stage_timings": copy.deepcopy(context.stage_timings),
        "polygons": context.polygons.copy(deep=True),
    }


def assert_context_unchanged(
    context: ReportingContext,
    before: dict[str, Any],
) -> None:
    """Assert that reporting did not mutate context inputs."""

    assert context.binary_statistics == before["binary_statistics"]
    assert context.vector_statistics == before["vector_statistics"]
    assert context.processing_log == before["processing_log"]
    assert context.generated_files == before["generated_files"]
    assert context.stage_timings == before["stage_timings"]
    assert context.polygons.equals(before["polygons"])


def patch_vectorizer_report_paths(
    monkeypatch: pytest.MonkeyPatch,
    paths: ReportingPaths,
) -> None:
    """Redirect PredictionVectorizer reporting globals to test paths."""

    monkeypatch.setattr(vectorizer_module, "VECTORIZATION_SUMMARY_TXT", paths.txt)
    monkeypatch.setattr(vectorizer_module, "VECTORIZATION_SUMMARY_JSON", paths.json)


def prepare_vectorizer_from_context(context: ReportingContext) -> PredictionVectorizer:
    """Prepare the minimal vectorizer state needed for reporting A/B."""

    vectorizer = PredictionVectorizer()
    vectorizer.gdf = context.polygons.copy(deep=True)
    vectorizer.threshold = context.threshold
    vectorizer.binary_statistics = copy.deepcopy(context.binary_statistics)
    vectorizer.vector_statistics = copy.deepcopy(context.vector_statistics)
    vectorizer.processing_log = copy.deepcopy(context.processing_log)
    vectorizer.generated_files = copy.deepcopy(context.generated_files)
    vectorizer.stage_timings = copy.deepcopy(context.stage_timings)
    vectorizer.prediction_file = Path(context.prediction_raster)
    vectorizer.crs = context.crs
    vectorizer.projected_crs = context.projected_crs
    vectorizer.utm_zone = context.utm_zone
    vectorizer.total_runtime_seconds = context.total_runtime_seconds
    return vectorizer


def test_reporting_engine_basic_construction_and_no_input_mutation(
    tmp_path: Path,
) -> None:
    """The engine builds and saves reports without mutating inputs."""

    engine = ReportingEngine()
    context = make_reporting_context()
    before = clone_context_state(context)

    summary = engine.build_summary(context)
    result = engine.save(summary, context, make_report_paths(tmp_path))

    assert isinstance(result, ReportingResult)
    assert result.summary == summary
    assert result.report_files == {
        "txt": str(tmp_path / "vectorization_summary.txt"),
        "json": str(tmp_path / "vectorization_summary.json"),
    }
    assert_context_unchanged(context, before)


def test_reporting_engine_summary_structure() -> None:
    """Summary keys, substructures, and core values match the current contract."""

    context = make_reporting_context(total_runtime_seconds=12.34)
    summary = ReportingEngine().build_summary(context)

    assert list(summary.keys()) == SUMMARY_KEYS
    assert summary["framework_version"] == FRAMEWORK_VERSION
    assert summary["vectorizer_version"] == VECTORIZER_VERSION
    assert summary["threshold"] == 0.37
    assert summary["binary_statistics"] == context.binary_statistics
    assert summary["vector_statistics"] == context.vector_statistics
    assert summary["processing_log"] == context.processing_log
    assert summary["generated_files"] == context.generated_files
    assert summary["prediction_raster"] == context.prediction_raster
    assert summary["crs"] == "EPSG:4326"
    assert summary["coordinate_systems"] == {
        "original_crs": "EPSG:4326",
        "projected_crs": PROJECTED_CRS,
        "utm_zone": 19,
    }
    assert summary["processing_statistics"]["pipeline_time"] == 12.34


def test_reporting_engine_quality_summary_and_distribution() -> None:
    """Quality summaries are derived from existing quality columns."""

    summary = ReportingEngine().build_summary(make_reporting_context())

    assert summary["quality_summary"] == {
        "mean_quality_score": 60.0,
        "median_quality_score": 60.0,
        "min_quality_score": 30.0,
        "max_quality_score": 90.0,
    }
    assert summary["quality_distribution"] == {
        "excellent": 1,
        "very_good": 0,
        "good": 1,
        "fair": 0,
        "poor": 1,
        "very_poor": 0,
    }


def test_reporting_engine_polygon_summary() -> None:
    """Polygon summary uses existing area_m2 values only."""

    summary = ReportingEngine().build_summary(make_reporting_context())

    assert summary["polygon_summary"] == {
        "polygon_count": 3,
        "total_area_m2": 6000.0,
        "mean_area_m2": 2000.0,
    }


def test_reporting_engine_processing_statistics_from_timings() -> None:
    """Processing statistics consume existing timings without new measurement."""

    summary = ReportingEngine().build_summary(make_reporting_context())

    assert summary["processing_statistics"] == {
        "pipeline_time": 5.0,
        "polygonization_time": 1.25,
        "spatial_time": 2.5,
        "export_time": 0.5,
        "quality_time": 0.75,
    }


def test_reporting_engine_json_output_and_overwrite(tmp_path: Path) -> None:
    """JSON is UTF-8, readable, equivalent to summary, and overwritten."""

    engine = ReportingEngine()
    context = make_reporting_context()
    paths = make_report_paths(tmp_path)
    summary = engine.build_summary(context)

    engine.save(summary, context, paths)
    loaded = json.loads(paths.json.read_text(encoding="utf-8"))
    assert loaded == summary

    updated_context = make_reporting_context(total_runtime_seconds=99.0)
    updated_summary = engine.build_summary(updated_context)
    engine.save(updated_summary, updated_context, paths)
    loaded_updated = json.loads(paths.json.read_text(encoding="utf-8"))

    assert loaded_updated == updated_summary
    assert loaded_updated["processing_statistics"]["pipeline_time"] == 99.0


def test_reporting_engine_txt_output_and_overwrite(tmp_path: Path) -> None:
    """TXT preserves current sections and overwrites previous content."""

    engine = ReportingEngine()
    paths = make_report_paths(tmp_path)
    context = make_reporting_context()
    summary = engine.build_summary(context)

    engine.save(summary, context, paths)
    text = paths.txt.read_text(encoding="utf-8")

    assert "VECTORIZATION SUMMARY" in text
    assert "Framework Version" in text
    assert "Vectorizer Version" in text
    assert "Threshold         : 0.37" in text
    assert "BINARY MASK" in text
    assert "detected_pixels" in text
    assert "VECTOR STATISTICS" in text
    assert "polygonized_polygons" in text
    assert "GENERATED FILES" in text
    assert "outputs/prediction_polygons.gpkg" in text

    updated_context = make_reporting_context(
        generated_files={
            "gpkg": "updated/prediction_polygons.gpkg",
            "shp": "updated/prediction_polygons.shp",
            "geojson": "updated/prediction_polygons.geojson",
        }
    )
    engine.save(engine.build_summary(updated_context), updated_context, paths)
    updated_text = paths.txt.read_text(encoding="utf-8")

    assert "updated/prediction_polygons.gpkg" in updated_text
    assert "outputs/prediction_polygons.gpkg" not in updated_text
    assert updated_text.count("VECTORIZATION SUMMARY") == 1


def test_reporting_engine_missing_directory_matches_vectorizer_behavior(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing report directories are not created automatically."""

    context = make_reporting_context()
    missing_paths = make_report_paths(tmp_path / "missing")
    summary = ReportingEngine().build_summary(context)

    with pytest.raises(Exception) as engine_error:
        ReportingEngine().save(summary, context, missing_paths)

    vectorizer = prepare_vectorizer_from_context(context)
    vectorizer.create_summary()
    patch_vectorizer_report_paths(monkeypatch, missing_paths)

    with pytest.raises(Exception) as vectorizer_error:
        vectorizer.save_summary_txt()

    assert type(engine_error.value) is type(vectorizer_error.value)
    assert not missing_paths.txt.parent.exists()


def test_reporting_engine_empty_geodataframe_contract(tmp_path: Path) -> None:
    """Empty contexts produce valid summaries and readable reports."""

    empty = gpd.GeoDataFrame(
        {
            "area_m2": [],
            "quality_score": [],
            "quality_class": [],
        },
        geometry=gpd.GeoSeries([], crs="EPSG:4326"),
        crs="EPSG:4326",
    )
    context = make_reporting_context(polygons=empty)
    engine = ReportingEngine()
    summary = engine.build_summary(context)

    assert summary["quality_summary"] == {
        "mean_quality_score": None,
        "median_quality_score": None,
        "min_quality_score": None,
        "max_quality_score": None,
    }
    assert summary["polygon_summary"] == {
        "polygon_count": 0,
        "total_area_m2": 0.0,
        "mean_area_m2": 0.0,
    }
    assert summary["quality_distribution"] == {
        "excellent": 0,
        "very_good": 0,
        "good": 0,
        "fair": 0,
        "poor": 0,
        "very_poor": 0,
    }

    result = engine.save(summary, context, make_report_paths(tmp_path))
    assert Path(result.report_files["txt"]).exists()
    assert json.loads(Path(result.report_files["json"]).read_text(encoding="utf-8"))[
        "polygon_summary"
    ]["polygon_count"] == 0


def test_reporting_engine_invalid_inputs(tmp_path: Path) -> None:
    """Invalid explicit inputs fail with clear exceptions."""

    engine = ReportingEngine()
    context = make_reporting_context()
    paths = make_report_paths(tmp_path)

    with pytest.raises(TypeError, match="ReportingContext"):
        engine.build_summary(object())  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="ReportingPaths"):
        engine.save({}, context, object())  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="threshold"):
        engine.build_summary(
            ReportingContext(
                **{
                    **context.__dict__,
                    "threshold": None,
                }
            )
        )

    with pytest.raises(ValueError, match="generated_files"):
        engine.build_summary(
            ReportingContext(
                **{
                    **context.__dict__,
                    "generated_files": {"gpkg": "only.gpkg"},
                }
            )
        )

    with pytest.raises(TypeError, match="GeoDataFrame"):
        engine.build_summary(
            ReportingContext(
                **{
                    **context.__dict__,
                    "polygons": object(),
                }
            )
        )

    with pytest.raises(ValueError, match=".txt"):
        engine.save(
            engine.build_summary(context),
            context,
            ReportingPaths(txt=tmp_path / "bad.json", json=paths.json),
        )

    with pytest.raises(ValueError, match=".json"):
        engine.save(
            engine.build_summary(context),
            context,
            ReportingPaths(txt=paths.txt, json=tmp_path / "bad.txt"),
        )

    no_area = make_report_polygons().drop(columns=["area_m2"])
    with pytest.raises(KeyError):
        engine.build_summary(make_reporting_context(polygons=no_area))

    unserializable_context = ReportingContext(
        **{
            **context.__dict__,
            "processing_log": {"bad": {"value": object()}},
        }
    )
    unserializable_summary = engine.build_summary(unserializable_context)
    with pytest.raises(TypeError):
        engine.save(unserializable_summary, unserializable_context, paths)


def test_reporting_engine_ab_matches_prediction_vectorizer_reporting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare ReportingEngine against current PredictionVectorizer reporting."""

    context = make_reporting_context()
    vectorizer_paths = make_report_paths(tmp_path / "vectorizer")
    engine_paths = make_report_paths(tmp_path / "engine")
    vectorizer_paths.txt.parent.mkdir()
    engine_paths.txt.parent.mkdir()

    vectorizer = prepare_vectorizer_from_context(context)
    vectorizer.create_summary()
    patch_vectorizer_report_paths(monkeypatch, vectorizer_paths)
    vectorizer.save_summary_txt()
    vectorizer.save_summary_json()

    engine = ReportingEngine()
    summary = engine.build_summary(context)
    result = engine.save(summary, context, engine_paths)

    assert summary == vectorizer.summary
    assert json.loads(engine_paths.json.read_text(encoding="utf-8")) == json.loads(
        vectorizer_paths.json.read_text(encoding="utf-8")
    )
    assert engine_paths.txt.read_text(encoding="utf-8") == (
        vectorizer_paths.txt.read_text(encoding="utf-8")
    )
    assert result.report_files == {
        "txt": str(engine_paths.txt),
        "json": str(engine_paths.json),
    }


def test_reporting_engine_composes_after_prior_isolated_engines(
    tmp_path: Path,
) -> None:
    """Manual isolated composition writes vector files and reports."""

    metric_result = GeometryMetricsEngine().calculate(
        make_raw_polygons(),
        PROJECTED_CRS,
    )
    quality_result = PolygonQualityEngine().score(metric_result.polygons)

    vector_paths = make_export_paths(tmp_path / "vectors")
    report_paths = make_report_paths(tmp_path / "reports")
    vector_paths.gpkg.parent.mkdir()
    report_paths.txt.parent.mkdir()

    export_result = ExportEngine().export(quality_result.polygons, vector_paths)
    context = make_reporting_context(
        polygons=quality_result.polygons,
        generated_files=export_result.generated_files,
    )

    engine = ReportingEngine()
    summary = engine.build_summary(context)
    result = engine.save(summary, context, report_paths)

    assert Path(export_result.generated_files["gpkg"]).exists()
    assert summary["polygon_summary"]["polygon_count"] == len(quality_result.polygons)
    assert summary["generated_files"] == export_result.generated_files
    assert "quality_summary" in summary
    assert vector_paths.gpkg.name in report_paths.txt.read_text(encoding="utf-8")
    assert Path(result.report_files["txt"]).exists()
    assert Path(result.report_files["json"]).exists()


def test_reporting_engine_allowed_side_effects_only(tmp_path: Path) -> None:
    """Reporting writes only TXT and JSON reports."""

    context = make_reporting_context()
    before = clone_context_state(context)
    paths = make_report_paths(tmp_path)

    engine = ReportingEngine()
    engine.save(engine.build_summary(context), context, paths)

    written_names = {path.name for path in tmp_path.iterdir()}
    assert written_names == {"vectorization_summary.txt", "vectorization_summary.json"}
    assert not (tmp_path / "prediction_polygons.gpkg").exists()
    assert not (tmp_path / "prediction_polygons.shp").exists()
    assert not (tmp_path / "prediction_polygons.geojson").exists()
    assert_context_unchanged(context, before)
