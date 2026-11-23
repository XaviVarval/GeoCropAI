"""Operational orchestration pipeline for GeoCropAI."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import rasterio

try:
    from config import (
        PREDICTION_BINARY,
        ACTIVE_THRESHOLD_FILE,
        VECTOR_GEOJSON,
        VECTOR_GPKG,
        VECTOR_SHP,
        VECTORIZER_RUNTIME,
        VECTORIZATION_SUMMARY_JSON,
        VECTORIZATION_SUMMARY_TXT,
    )
except ImportError:
    from ..config import (  # type: ignore
        PREDICTION_BINARY,
        ACTIVE_THRESHOLD_FILE,
        VECTOR_GEOJSON,
        VECTOR_GPKG,
        VECTOR_SHP,
        VECTORIZER_RUNTIME,
        VECTORIZATION_SUMMARY_JSON,
        VECTORIZATION_SUMMARY_TXT,
    )

try:
    from .utils import (
        Timer,
        load_pickle,
        print_header,
        print_info,
        print_success,
        validate_file_exists,
    )
except ImportError:
    from utils import (  # type: ignore
        Timer,
        load_pickle,
        print_header,
        print_info,
        print_success,
        validate_file_exists,
    )


def _import_optional(module_names: list[str], attribute_name: str) -> Any | None:
    """Try to import an attribute from a list of module names."""

    for module_name in module_names:
        try:
            module = import_module(module_name)
        except (ImportError, TypeError):
            continue

        if hasattr(module, attribute_name):
            return getattr(module, attribute_name)

    return None


class OperationalPredictionVectorizerV2Adapter:
    """Expose the V1 operational surface while delegating execution to V2."""

    def __init__(
        self,
        vectorizer_class: Any,
        operational_input_class: Any,
        output_paths_class: Any,
    ) -> None:
        """Create a V2 adapter using the operational output path contract."""

        output_paths = output_paths_class(
            gpkg=Path(VECTOR_GPKG),
            shp=Path(VECTOR_SHP),
            geojson=Path(VECTOR_GEOJSON),
            summary_txt=Path(VECTORIZATION_SUMMARY_TXT),
            summary_json=Path(VECTORIZATION_SUMMARY_JSON),
        )
        self._vectorizer = vectorizer_class(output_paths)
        self._operational_input_class = operational_input_class
        self._input_data: Any | None = None
        self._context: Any | None = None
        self._reporting_context: Any | None = None
        self._phase_completed = {
            "phase_a": False,
            "spatial": False,
            "metrics": False,
            "quality": False,
            "metadata": False,
            "data_quality": False,
            "export": False,
            "summary": False,
            "reports": False,
        }

        self.gdf: Any | None = None
        self.summary: dict[str, Any] | None = None
        self.generated_files: dict[str, str] = {}
        self.report_files: dict[str, str] = {}
        self.stage_timings: dict[str, float] = {}

    def load_operational_input_for_pipeline(
        self,
        binary_raster_path: Path,
        threshold: float,
    ) -> None:
        """Store the operational input that V2 will consume once."""

        self._input_data = self._operational_input_class(
            Path(binary_raster_path),
            float(threshold),
        )

    def detect_utm_crs(self) -> None:
        """Kept for V1 surface compatibility; V2 resolves CRS internally."""

    def clean_binary_mask(self) -> None:
        """Kept for V1 surface compatibility; V2 delegates this to its engines."""

    def polygonize(self) -> None:
        """Run V2 Phase A only, leaving export/reporting untouched."""

        self._ensure_phase_a()

    def run_spatial_pipeline(self) -> None:
        """Complete V2 spatial Phase B."""

        self._ensure_spatial()

    def calculate_final_attributes(self) -> None:
        """Calculate V2 geometry metrics once."""

        self._ensure_metrics()

    def calculate_geometry_score(self) -> None:
        """Calculate V2 polygon quality once."""

        self._ensure_quality()

    def rebuild_attributes(self) -> None:
        """Rebuild V2 exportable metadata once."""

        self._ensure_metadata()

    def export_vectors(self) -> None:
        """Export V2 GIS products once."""

        self._ensure_export()

    def run_data_quality_checks(self) -> None:
        """Run V2 data-quality checks once."""

        self._ensure_data_quality()

    def create_summary(self) -> None:
        """Build the V2 summary once."""

        self._ensure_summary()

    def save_summary_txt(self) -> None:
        """Persist V2 TXT and JSON reports once."""

        self._ensure_reports()

    def save_summary_json(self) -> None:
        """Keep V1-compatible method surface after reports are persisted."""

        self._ensure_reports()

    def _ensure_phase_a(self) -> None:
        """Create the initial polygonized V2 context without file side effects."""

        if self._phase_completed["phase_a"]:
            return
        if self._input_data is None:
            raise RuntimeError(
                "PredictionVectorizerV2 no ha recibido input operacional."
            )

        adapter_result = self._vectorizer.load_operational_input(self._input_data)
        context = self._vectorizer.create_context(adapter_result)
        spatial_engine = self._vectorizer._create_spatial_processing_engine()
        phase_a_result = spatial_engine.process_phase_a(
            context.binary,
            context.transform,
            context.crs,
            context.bounds,
            context.binary_statistics,
        )

        context.binary = phase_a_result.binary.copy()
        context.gdf = phase_a_result.polygons.copy(deep=True)
        context.original_crs = context.crs
        context.projected_crs = phase_a_result.projected_crs
        context.utm_zone = phase_a_result.utm_zone
        context.binary_statistics = dict(phase_a_result.binary_statistics)
        context.vector_statistics = dict(phase_a_result.vector_statistics)
        context.processing_log = dict(phase_a_result.processing_log)

        self._context = context
        self._phase_completed["phase_a"] = True
        self._sync_observable_state()

    def _ensure_spatial(self) -> None:
        """Run the real V2 spatial post-processing block once."""

        if self._phase_completed["spatial"]:
            return
        self._ensure_phase_a()
        context = self._require_context()
        if context.gdf is None or context.projected_crs is None:
            raise RuntimeError("V2 Phase A no dejo geometrias espaciales validas.")

        spatial_engine = self._vectorizer._create_spatial_processing_engine()
        phase_b_result = spatial_engine.process_phase_b(
            context.gdf,
            context.projected_crs,
            context.vector_statistics,
            context.binary_statistics,
        )

        context.gdf = phase_b_result.polygons.copy(deep=True)
        context.original_crs = phase_b_result.original_crs
        context.vector_statistics = dict(phase_b_result.vector_statistics)
        context.processing_log.update(dict(phase_b_result.processing_log))
        context.stage_timings.update(dict(phase_b_result.stage_timings))

        self._phase_completed["spatial"] = True
        self._sync_observable_state()

    def _ensure_metrics(self) -> None:
        """Run the real V2 geometry-metrics block once."""

        if self._phase_completed["metrics"]:
            return
        self._ensure_spatial()
        context = self._require_context()
        if context.gdf is None or context.projected_crs is None:
            raise RuntimeError("V2 spatial processing no dejo metricas calculables.")

        geometry_metrics_engine = self._vectorizer._create_geometry_metrics_engine()
        metrics_result = self._vectorizer._run_timed_context_stage(
            context,
            "calculate_final_attributes",
            lambda: geometry_metrics_engine.calculate(
                context.gdf,
                context.projected_crs,
            ),
        )

        context.gdf = metrics_result.polygons.copy(deep=True)
        context.vector_statistics.update(dict(metrics_result.statistics))
        context.processing_log["calculate_final_attributes"] = {
            "status": "completed",
            "attributes": [
                "area_m2",
                "area_ha",
                "perimeter_m",
                "centroid_x",
                "centroid_y",
                "bbox_width",
                "bbox_height",
                "bbox_area",
                "compactness",
                "circularity",
                "rectangularity",
                "aspect_ratio",
            ],
        }

        self._phase_completed["metrics"] = True
        self._sync_observable_state()

    def _ensure_quality(self) -> None:
        """Run the real V2 polygon-quality block once."""

        if self._phase_completed["quality"]:
            return
        self._ensure_metrics()
        context = self._require_context()
        if context.gdf is None:
            raise RuntimeError("V2 metrics no dejo poligonos calificables.")

        polygon_quality_engine = self._vectorizer._create_polygon_quality_engine()
        quality_result = self._vectorizer._run_timed_context_stage(
            context,
            "calculate_geometry_score",
            lambda: polygon_quality_engine.score(context.gdf),
        )

        context.gdf = quality_result.polygons.copy(deep=True)
        context.processing_log["calculate_shape_score"] = {
            "status": "completed",
            "enabled": True,
            "mean_quality_score": quality_result.statistics["mean_quality_score"],
            "median_quality_score": quality_result.statistics["median_quality_score"],
            "min_quality_score": quality_result.statistics["min_quality_score"],
            "max_quality_score": quality_result.statistics["max_quality_score"],
        }

        self._phase_completed["quality"] = True
        self._sync_observable_state()

    def _ensure_metadata(self) -> None:
        """Run V2 metadata reconstruction once."""

        if self._phase_completed["metadata"]:
            return
        self._ensure_quality()
        context = self._require_context()

        self._vectorizer._run_timed_context_stage(
            context,
            "rebuild_attributes",
            lambda: self._vectorizer._rebuild_attributes(context),
        )
        context.pipeline_time_seconds = round(sum(context.stage_timings.values()), 2)
        context.gdf["pipeline_time_seconds"] = context.pipeline_time_seconds

        self._phase_completed["metadata"] = True
        self._sync_observable_state()

    def _ensure_data_quality(self) -> None:
        """Run V2 data-quality checks once."""

        if self._phase_completed["data_quality"]:
            return
        self._ensure_metadata()
        context = self._require_context()

        self._vectorizer._run_timed_context_stage(
            context,
            "run_data_quality_checks",
            lambda: self._vectorizer._run_data_quality_checks(context),
        )
        context.pipeline_time_seconds = round(sum(context.stage_timings.values()), 2)
        context.gdf["pipeline_time_seconds"] = context.pipeline_time_seconds

        self._phase_completed["data_quality"] = True
        self._sync_observable_state()

    def _ensure_export(self) -> None:
        """Run V2 export once, and only during the export stage."""

        if self._phase_completed["export"]:
            return
        self._ensure_metadata()
        context = self._require_context()

        export_paths = self._vectorizer._build_export_paths(context)
        export_engine = self._vectorizer._create_export_engine()
        export_result = self._vectorizer._run_timed_context_stage(
            context,
            "export_vectors",
            lambda: export_engine.export(context.gdf, export_paths),
        )
        context.generated_files = dict(export_result.generated_files)

        self._phase_completed["export"] = True
        self._sync_observable_state()

    def _ensure_summary(self) -> None:
        """Build V2 summary once, after export and data quality."""

        if self._phase_completed["summary"]:
            return
        self._ensure_export()
        self._ensure_data_quality()
        context = self._require_context()

        reporting_stage_timings = self._vectorizer._build_reporting_stage_timings(
            context,
        )
        self._reporting_context = self._vectorizer._build_reporting_context(
            context,
            reporting_stage_timings,
        )
        reporting_engine = self._vectorizer._create_reporting_engine()
        summary = self._vectorizer._run_timed_context_stage(
            context,
            "create_summary",
            lambda: reporting_engine.build_summary(self._reporting_context),
        )
        context.summary = dict(summary)

        self._phase_completed["summary"] = True
        self._sync_observable_state()

    def _ensure_reports(self) -> None:
        """Persist V2 reports once, and only during the reporting stage."""

        if self._phase_completed["reports"]:
            return
        self._ensure_summary()
        context = self._require_context()
        if self._reporting_context is None:
            raise RuntimeError("ReportingContext V2 no fue construido.")

        reporting_paths = self._vectorizer._build_reporting_paths(context)
        reporting_engine = self._vectorizer._create_reporting_engine()
        save_result = self._vectorizer._run_timed_context_stage(
            context,
            "save_summary",
            lambda: reporting_engine.save(
                context.summary,
                self._reporting_context,
                reporting_paths,
            ),
        )
        save_summary_time = context.stage_timings.pop("save_summary")
        context.stage_timings["save_summary_txt"] = save_summary_time
        context.stage_timings["save_summary_json"] = save_summary_time
        context.report_files = dict(save_result.report_files)

        self._phase_completed["reports"] = True
        self._sync_observable_state()

    def _require_context(self) -> Any:
        """Return the staged V2 context after Phase A has started."""

        if self._context is None:
            raise RuntimeError("PredictionVectorizerV2 no ha iniciado Phase A.")
        return self._context

    def _sync_observable_state(self) -> None:
        """Mirror V2 context state through the V1-compatible adapter surface."""

        if self._context is None:
            return
        self.gdf = self._context.gdf
        self.summary = self._context.summary
        self.generated_files = dict(self._context.generated_files)
        self.report_files = dict(self._context.report_files)
        self.stage_timings = dict(self._context.stage_timings)


class OperationalPipeline:
    """Coordinate operational inference and the existing GIS workflow."""

    def __init__(self, run_inference_stage: bool = True) -> None:
        """Initialize runtime state and lazily discover available engines."""

        self.inference_engine_class = _import_optional(
            ["src.inference_engine", "inference_engine"],
            "InferenceEngine",
        )
        self.prediction_vectorizer_v2_class = _import_optional(
            ["src.prediction_vectorizer_v2", "prediction_vectorizer_v2"],
            "PredictionVectorizerV2",
        )
        self.operational_vectorization_input_class = _import_optional(
            ["src.prediction_vectorizer_v2", "prediction_vectorizer_v2"],
            "OperationalVectorizationInput",
        )
        self.vectorization_output_paths_class = _import_optional(
            ["src.prediction_vectorizer_v2", "prediction_vectorizer_v2"],
            "VectorizationOutputPaths",
        )
        self.spatial_processing_engine_class = _import_optional(
            ["src.spatial_processing_engine", "spatial_processing_engine"],
            "SpatialProcessingEngine",
        )
        self.geometry_metrics_engine_class = _import_optional(
            ["src.geometry_metrics_engine", "geometry_metrics_engine"],
            "GeometryMetricsEngine",
        )
        self.polygon_quality_engine_class = _import_optional(
            ["src.polygon_quality_engine", "polygon_quality_engine"],
            "PolygonQualityEngine",
        )
        self.export_engine_class = _import_optional(
            ["src.export_engine", "export_engine"],
            "ExportEngine",
        )
        self.reporting_engine_class = _import_optional(
            ["src.reporting_engine", "reporting_engine"],
            "ReportingEngine",
        )

        self.run_inference_stage = run_inference_stage
        self.inference_summary: dict[str, Any] = {}
        self.binary_raster_path = Path(PREDICTION_BINARY)
        self.threshold_file = Path(ACTIVE_THRESHOLD_FILE)
        self.vectorizer: Any | None = None
        self.stage_durations: dict[str, float] = {}
        self.initial_polygon_count: int = 0
        self.final_polygon_count: int = 0
        self.incompatibilities: list[str] = []
        self.detected_engines: dict[str, str] = {
            "InferenceEngine": (
                "src.inference_engine.InferenceEngine"
                if self.inference_engine_class is not None
                else "not found"
            ),
            "PredictionVectorizer": (
                "archived: legacy/vectorization/prediction_vectorizer_v1"
            ),
            "PredictionVectorizerV2": (
                "src.prediction_vectorizer_v2.PredictionVectorizerV2"
                if self.prediction_vectorizer_v2_class is not None
                else "not found"
            ),
            "VectorizerRuntime": VECTORIZER_RUNTIME,
            "SpatialProcessingEngine": (
                "src.spatial_processing_engine.SpatialProcessingEngine"
            ),
            "GeometryMetricsEngine": (
                "src.geometry_metrics_engine.GeometryMetricsEngine"
            ),
            "PolygonQualityEngine": (
                "src.polygon_quality_engine.PolygonQualityEngine"
            ),
            "ExportEngine": (
                "src.export_engine.ExportEngine"
            ),
            "ReportingEngine": (
                "src.reporting_engine.ReportingEngine"
            ),
        }

        self.engine_methods: dict[str, list[str]] = {
            "InferenceEngine": ["run"],
            "PredictionVectorizer": [
                "archived in legacy/vectorization/prediction_vectorizer_v1.py",
            ],
            "PredictionVectorizerV2": [
                "run_export_reporting_operational",
            ],
        }

        self._detect_known_incompatibilities()

    def run_inference(self) -> dict[str, Any]:
        """Run the operational inference stage."""

        if not self.run_inference_stage:
            print_info("Etapa: InferenceEngine omitida por configuracion.")
            validate_file_exists(self.binary_raster_path)

            threshold = self._load_threshold_for_reuse()
            self.inference_summary = {
                "binary_output": str(self.binary_raster_path),
                "threshold": threshold,
                "inference_skipped": True,
            }
            print_info(f"Raster binario reutilizado: {self.binary_raster_path}")
            return self.inference_summary

        inference_class = self._require_engine(
            self.inference_engine_class,
            "InferenceEngine",
        )
        print_info("Etapa: InferenceEngine")
        engine = inference_class()
        self.inference_summary = engine.run()
        self.binary_raster_path = Path(
            self.inference_summary.get("binary_output", PREDICTION_BINARY)
        )
        validate_file_exists(self.binary_raster_path)
        print_info(f"Raster binario generado: {self.binary_raster_path}")
        return self.inference_summary

    def run_vectorization(self) -> Any:
        """Prepare the vectorizer with the binary raster and polygonize it."""

        print_info("Etapa: Prediction Vectorizer")
        validate_file_exists(self.binary_raster_path)

        self.vectorizer = self._create_vectorizer()
        self._prepare_vectorizer_operational_input(self.vectorizer)
        self.vectorizer.detect_utm_crs()
        self.vectorizer.clean_binary_mask()
        self.vectorizer.polygonize()

        self.initial_polygon_count = len(self.vectorizer.gdf)
        print_info(f"Cantidad inicial de poligonos: {self.initial_polygon_count:,}")
        return self.vectorizer

    def _create_vectorizer(self) -> Any:
        """Create the active V2 vectorizer runtime."""

        runtime = str(VECTORIZER_RUNTIME).strip().lower()
        if runtime != "v2":
            raise ValueError(
                "PredictionVectorizer V1 fue archivado a legacy y ya no forma "
                "parte del runtime activo. VECTORIZER_RUNTIME debe ser 'v2'. "
                f"Valor recibido: {VECTORIZER_RUNTIME!r}."
            )

        vectorizer_class = self._require_engine(
            self.prediction_vectorizer_v2_class,
            "PredictionVectorizerV2",
        )
        operational_input_class = self._require_engine(
            self.operational_vectorization_input_class,
            "OperationalVectorizationInput",
        )
        output_paths_class = self._require_engine(
            self.vectorization_output_paths_class,
            "VectorizationOutputPaths",
        )
        return OperationalPredictionVectorizerV2Adapter(
            vectorizer_class,
            operational_input_class,
            output_paths_class,
        )

    def _prepare_vectorizer_operational_input(self, vectorizer: Any) -> None:
        """Prepare the active V2 adapter with the operational binary-raster contract."""

        threshold = self.inference_summary.get("threshold")
        if not isinstance(threshold, (int, float)):
            raise RuntimeError(
                "InferenceEngine no devolvio un threshold numerico para el pipeline."
            )

        vectorizer.load_operational_input_for_pipeline(
            self.binary_raster_path,
            float(threshold),
        )

    def run_spatial_processing(self) -> Any:
        """Run the existing spatial-processing stage."""

        vectorizer = self._require_vectorizer()
        print_info("Etapa: Spatial Processing")
        vectorizer.run_spatial_pipeline()
        self.final_polygon_count = len(vectorizer.gdf)
        print_info(f"Cantidad final de poligonos: {self.final_polygon_count:,}")
        return vectorizer.gdf

    def run_geometry_metrics(self) -> Any:
        """Run the existing geometry-metrics stage."""

        vectorizer = self._require_vectorizer()
        print_info("Etapa: Geometry Metrics")
        vectorizer.calculate_final_attributes()
        return vectorizer.gdf

    def run_quality_scoring(self) -> Any:
        """Run the existing polygon-quality stage."""

        vectorizer = self._require_vectorizer()
        print_info("Etapa: Polygon Quality")
        vectorizer.calculate_geometry_score()
        return vectorizer.gdf

    def run_export(self) -> dict[str, str]:
        """Run the existing export stage."""

        vectorizer = self._require_vectorizer()
        print_info("Etapa: Export")
        vectorizer.rebuild_attributes()
        vectorizer.export_vectors()

        validate_file_exists(VECTOR_GPKG)
        if Path(VECTOR_SHP).exists():
            validate_file_exists(VECTOR_SHP)
        if Path(VECTOR_GEOJSON).exists():
            validate_file_exists(VECTOR_GEOJSON)

        print_info(f"Producto principal: {VECTOR_GPKG}")
        print_info(f"GeoJSON final: {VECTOR_GEOJSON}")
        print_info(f"Shapefile final: {VECTOR_SHP}")
        return dict(vectorizer.generated_files)

    def run_reporting(self) -> dict[str, Any]:
        """Run the existing summary/reporting stage."""

        vectorizer = self._require_vectorizer()
        print_info("Etapa: Report")
        vectorizer.run_data_quality_checks()
        vectorizer.create_summary()
        vectorizer.save_summary_txt()
        vectorizer.save_summary_json()

        validate_file_exists(VECTORIZATION_SUMMARY_TXT)
        validate_file_exists(VECTORIZATION_SUMMARY_JSON)

        print_info(f"Resumen TXT: {VECTORIZATION_SUMMARY_TXT}")
        print_info(f"Resumen JSON: {VECTORIZATION_SUMMARY_JSON}")
        return dict(vectorizer.summary)

    def run(self) -> dict[str, Any]:
        """Execute the full operational pipeline."""

        print_header("OPERATIONAL PIPELINE")
        total_timer = Timer()

        self._run_stage("inference", self.run_inference)
        self._run_stage("vectorization", self.run_vectorization)
        self._run_stage("spatial_processing", self.run_spatial_processing)
        self._run_stage("geometry_metrics", self.run_geometry_metrics)
        self._run_stage("quality_scoring", self.run_quality_scoring)
        self._run_stage("export", self.run_export)
        self._run_stage("reporting", self.run_reporting)

        total_seconds = total_timer.stop()

        print_success("Pipeline operacional finalizado.")
        print_info(f"Raster binario: {self.binary_raster_path}")
        print_info(f"Poligonos iniciales: {self.initial_polygon_count:,}")
        print_info(f"Poligonos finales: {self.final_polygon_count:,}")
        print_info(f"GeoPackage final: {VECTOR_GPKG}")
        print_info(f"GeoJSON final: {VECTOR_GEOJSON}")
        print_info(f"Shapefile final: {VECTOR_SHP}")
        print_info(f"Resumen TXT final: {VECTORIZATION_SUMMARY_TXT}")
        print_info(f"Resumen JSON final: {VECTORIZATION_SUMMARY_JSON}")
        print_info(f"Duracion total: {total_seconds:.2f} s")

        return {
            "inference_summary": self.inference_summary,
            "binary_raster": str(self.binary_raster_path),
            "initial_polygon_count": self.initial_polygon_count,
            "final_polygon_count": self.final_polygon_count,
            "stage_durations": self.stage_durations,
            "final_products": {
                "gpkg": str(VECTOR_GPKG),
                "geojson": str(VECTOR_GEOJSON),
                "shp": str(VECTOR_SHP),
                "summary_txt": str(VECTORIZATION_SUMMARY_TXT),
                "summary_json": str(VECTORIZATION_SUMMARY_JSON),
            },
            "detected_engines": self.detected_engines,
            "engine_methods": self.engine_methods,
            "incompatibilities": self.incompatibilities,
        }

    def _require_engine(self, engine_class: Any | None, engine_name: str) -> Any:
        """Require an optional engine class only when the stage is executed."""

        if engine_class is None:
            raise RuntimeError(
                f"No fue posible importar {engine_name}. "
                "La etapa no puede ejecutarse con el codigo actual."
            )

        return engine_class

    def _load_binary_raster_into_vectorizer(self, vectorizer: Any) -> None:
        """Legacy test helper for archived V1 characterization.

        The active runtime no longer calls this method. It is retained so
        historical V1/V2 comparison tests can still reproduce the former
        operational V1 input-loading contract.
        """

        threshold = self.inference_summary.get("threshold")
        if not isinstance(threshold, (int, float)):
            raise RuntimeError(
                "InferenceEngine no devolvio un threshold numerico para el pipeline."
            )

        vectorizer.prediction_file = self.binary_raster_path
        vectorizer.threshold = float(threshold)

        with rasterio.open(self.binary_raster_path) as src:
            vectorizer.profile = src.profile.copy()
            vectorizer.transform = src.transform
            vectorizer.crs = src.crs
            vectorizer.bounds = src.bounds

            binary_masked = src.read(1, masked=True)
            valid_mask = ~np.ma.getmaskarray(binary_masked)
            binary_values = np.where(valid_mask, binary_masked.filled(0), 0)
            binary_values = (binary_values == 1).astype(np.uint8)

        valid_pixels = int(valid_mask.sum())
        nodata_pixels = int((~valid_mask).sum())
        detected_pixels = int(binary_values[valid_mask].sum()) if valid_pixels > 0 else 0

        vectorizer.prediction = binary_values.astype(np.float32)
        vectorizer.binary = binary_values
        vectorizer.binary_statistics = {
            "total_pixels": int(binary_values.size),
            "valid_pixels": valid_pixels,
            "nodata_pixels": nodata_pixels,
            "detected_pixels": detected_pixels,
            "coverage_percent": (
                float(detected_pixels / valid_pixels) * 100.0
                if valid_pixels > 0
                else 0.0
            ),
        }

    def _require_vectorizer(self) -> Any:
        """Require an initialized vectorizer instance."""

        if self.vectorizer is None:
            raise RuntimeError(
                "PredictionVectorizer no ha sido inicializado. "
                "Ejecuta run_vectorization() antes de esta etapa."
            )

        return self.vectorizer

    def _run_stage(self, stage_name: str, stage_callable: Any) -> Any:
        """Run a single stage and record its duration."""

        print_header(stage_name.replace("_", " ").upper())
        timer = Timer()
        result = stage_callable()
        duration = timer.stop()
        self.stage_durations[stage_name] = duration
        print_success(f"Etapa {stage_name} finalizada en {duration:.2f} s")
        return result

    def _detect_known_incompatibilities(self) -> None:
        """Register known integration incompatibilities without modifying engines."""

        self.incompatibilities.append(
            "PredictionVectorizer V1 fue archivado en "
            "legacy/vectorization/prediction_vectorizer_v1.py y ya no forma "
            "parte del runtime operacional activo."
        )

    def _load_threshold_for_reuse(self) -> float:
        """Load the persisted threshold needed when inference is skipped."""

        validate_file_exists(self.threshold_file)
        threshold = load_pickle(self.threshold_file)

        if not isinstance(threshold, (int, float, np.integer, np.floating)):
            raise RuntimeError(
                "ACTIVE_THRESHOLD_FILE no contiene un valor numerico reutilizable."
            )

        threshold_value = float(threshold)
        if not 0.0 <= threshold_value <= 1.0:
            raise RuntimeError("El threshold cargado debe estar entre 0 y 1.")

        return threshold_value
