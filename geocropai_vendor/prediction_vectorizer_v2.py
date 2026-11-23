"""PredictionVectorizerV2 staged orchestration for Sprint 4.

This module implements the approved PredictionVectorizerV2 stages for Sprint 4:

- explicit execution modes
- explicit standalone and operational inputs
- explicit output paths
- standalone input adaptation
- operational input adaptation
- internal context creation
- isolated integration with SpatialProcessingEngine only
- isolated integration with GeometryMetricsEngine
- isolated integration with PolygonQualityEngine
- inherited metadata reconstruction
- inherited final metadata attributes
- inherited non-blocking data-quality checks
- isolated integration with ExportEngine
- isolated integration with ReportingEngine

It does not integrate the official runtime yet.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

import geopandas as gpd
import joblib
import numpy as np
import rasterio

try:
    from src.export_engine import ExportEngine, ExportPaths
except ImportError:
    from export_engine import ExportEngine, ExportPaths  # type: ignore

try:
    from src.geometry_metrics_engine import GeometryMetricsEngine
except ImportError:
    from geometry_metrics_engine import GeometryMetricsEngine  # type: ignore

try:
    from src.polygon_quality_engine import PolygonQualityEngine
except ImportError:
    from polygon_quality_engine import PolygonQualityEngine  # type: ignore

try:
    from src.reporting_engine import ReportingContext, ReportingEngine, ReportingPaths
except ImportError:
    from reporting_engine import (  # type: ignore
        ReportingContext,
        ReportingEngine,
        ReportingPaths,
    )

try:
    from src.spatial_processing_engine import SpatialProcessingEngine
except ImportError:
    from spatial_processing_engine import SpatialProcessingEngine  # type: ignore

try:
    from config import (
        ACTIVE_THRESHOLD_FILE,
        FRAMEWORK_VERSION,
        PREDICTION_BINARY,
        PREDICTION_OUTPUT,
        VECTOR_GEOJSON,
        VECTOR_GPKG,
        VECTOR_SHP,
        VECTORIZATION_SUMMARY_JSON,
        VECTORIZATION_SUMMARY_TXT,
        VECTORIZER_VERSION,
    )
except ImportError:
    from ..config import (  # type: ignore
        ACTIVE_THRESHOLD_FILE,
        FRAMEWORK_VERSION,
        PREDICTION_BINARY,
        PREDICTION_OUTPUT,
        VECTOR_GEOJSON,
        VECTOR_GPKG,
        VECTOR_SHP,
        VECTORIZATION_SUMMARY_JSON,
        VECTORIZATION_SUMMARY_TXT,
        VECTORIZER_VERSION,
    )


class VectorizationMode(Enum):
    """Explicit execution modes for PredictionVectorizerV2."""

    STANDALONE = "standalone"
    OPERATIONAL = "operational"


@dataclass(frozen=True)
class StandaloneVectorizationInput:
    """Explicit standalone input contract for probability-raster vectorization."""

    probability_raster: Path
    threshold_file: Path

    def __post_init__(self) -> None:
        object.__setattr__(self, "probability_raster", Path(self.probability_raster))
        object.__setattr__(self, "threshold_file", Path(self.threshold_file))


@dataclass(frozen=True)
class OperationalVectorizationInput:
    """Explicit operational input contract for binary-raster vectorization."""

    binary_raster: Path
    threshold: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "binary_raster", Path(self.binary_raster))


@dataclass(frozen=True)
class VectorizationOutputPaths:
    """Explicit output paths for future vector and summary products."""

    gpkg: Path
    shp: Path
    geojson: Path
    summary_txt: Path
    summary_json: Path

    def __post_init__(self) -> None:
        object.__setattr__(self, "gpkg", Path(self.gpkg))
        object.__setattr__(self, "shp", Path(self.shp))
        object.__setattr__(self, "geojson", Path(self.geojson))
        object.__setattr__(self, "summary_txt", Path(self.summary_txt))
        object.__setattr__(self, "summary_json", Path(self.summary_json))

        if self.gpkg.suffix.lower() != ".gpkg":
            raise ValueError("gpkg must use the .gpkg extension.")
        if self.shp.suffix.lower() != ".shp":
            raise ValueError("shp must use the .shp extension.")
        if self.geojson.suffix.lower() != ".geojson":
            raise ValueError("geojson must use the .geojson extension.")
        if self.summary_txt.suffix.lower() != ".txt":
            raise ValueError("summary_txt must use the .txt extension.")
        if self.summary_json.suffix.lower() != ".json":
            raise ValueError("summary_json must use the .json extension.")

    @classmethod
    def from_config(cls) -> VectorizationOutputPaths:
        """Build the default output-path contract from current config values."""

        return cls(
            gpkg=Path(VECTOR_GPKG),
            shp=Path(VECTOR_SHP),
            geojson=Path(VECTOR_GEOJSON),
            summary_txt=Path(VECTORIZATION_SUMMARY_TXT),
            summary_json=Path(VECTORIZATION_SUMMARY_JSON),
        )


@dataclass(frozen=True)
class VectorizationInputAdapterResult:
    """Normalized adapter result shared by both execution modes."""

    mode: VectorizationMode
    prediction_file: Path
    threshold: float
    profile: dict[str, object]
    transform: object
    crs: object
    bounds: object
    prediction: np.ndarray
    binary: np.ndarray
    binary_statistics: dict[str, object]


@dataclass
class PredictionVectorizerContext:
    """Mutable internal context for future orchestration phases."""

    mode: VectorizationMode
    prediction_file: Path
    threshold: float
    output_paths: VectorizationOutputPaths
    profile: dict[str, object]
    transform: object
    crs: object
    bounds: object
    prediction: np.ndarray
    binary: np.ndarray
    gdf: gpd.GeoDataFrame | None
    original_crs: object | None
    projected_crs: str | None
    utm_zone: int | None
    binary_statistics: dict[str, object]
    vector_statistics: dict[str, object]
    processing_log: dict[str, object]
    generated_files: dict[str, str]
    report_files: dict[str, str]
    stage_timings: dict[str, float]
    summary: dict[str, object] | None
    total_runtime_seconds: float
    pipeline_time_seconds: float
    processing_date: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    framework_version: str = FRAMEWORK_VERSION
    vectorizer_version: str = VECTORIZER_VERSION


class PredictionVectorizerV2:
    """Scaffolded GIS orchestrator with isolated approved engine integrations."""

    def __init__(
        self,
        output_paths: VectorizationOutputPaths | None = None,
    ) -> None:
        """Store explicit output paths without reading rasters or running engines."""

        self.output_paths = (
            output_paths
            if output_paths is not None
            else VectorizationOutputPaths.from_config()
        )
        self.default_inputs = {
            "standalone_probability_raster": Path(PREDICTION_OUTPUT),
            "standalone_threshold_file": Path(ACTIVE_THRESHOLD_FILE),
            "operational_binary_raster": Path(PREDICTION_BINARY),
        }
        self.future_engine_dependencies = {
            "spatial_processing_engine": "SpatialProcessingEngine",
            "geometry_metrics_engine": "GeometryMetricsEngine",
            "polygon_quality_engine": "PolygonQualityEngine",
            "export_engine": "ExportEngine",
            "reporting_engine": "ReportingEngine",
        }

    def load_standalone_input(
        self,
        input_data: StandaloneVectorizationInput,
    ) -> VectorizationInputAdapterResult:
        """Adapt the standalone probability-raster contract into explicit context."""

        if not isinstance(input_data, StandaloneVectorizationInput):
            raise TypeError(
                "input_data must be a StandaloneVectorizationInput instance."
            )

        if not input_data.probability_raster.exists():
            raise FileNotFoundError(
                f"\nNo existe el raster de prediccion:\n{input_data.probability_raster}"
            )
        if not input_data.threshold_file.exists():
            raise FileNotFoundError(
                f"\nNo existe el threshold:\n{input_data.threshold_file}"
            )

        raw_threshold = joblib.load(input_data.threshold_file)
        threshold = self._coerce_threshold_to_float(
            raw_threshold,
            "threshold_file must contain a numeric value.",
        )

        with rasterio.open(input_data.probability_raster) as src:
            profile = src.profile.copy()
            transform = src.transform
            crs = src.crs
            bounds = src.bounds
            prediction = src.read(1)

        binary = (prediction >= threshold).astype(np.uint8)
        detected_pixels = int(binary.sum())
        binary_statistics = {
            "total_pixels": int(binary.size),
            "detected_pixels": detected_pixels,
            "coverage_percent": (float(binary.sum()) / float(binary.size)) * 100.0,
        }

        return VectorizationInputAdapterResult(
            mode=VectorizationMode.STANDALONE,
            prediction_file=input_data.probability_raster,
            threshold=threshold,
            profile=copy.deepcopy(profile),
            transform=transform,
            crs=crs,
            bounds=bounds,
            prediction=prediction.copy(),
            binary=binary.copy(),
            binary_statistics=copy.deepcopy(binary_statistics),
        )

    def load_operational_input(
        self,
        input_data: OperationalVectorizationInput,
    ) -> VectorizationInputAdapterResult:
        """Adapt the operational binary-raster contract into explicit context."""

        if not isinstance(input_data, OperationalVectorizationInput):
            raise TypeError(
                "input_data must be an OperationalVectorizationInput instance."
            )

        if not input_data.binary_raster.exists():
            raise FileNotFoundError(
                f"\nNo existe el raster binario:\n{input_data.binary_raster}"
            )
        if not isinstance(input_data.threshold, (int, float)):
            raise TypeError("threshold must be a numeric value.")

        threshold = float(input_data.threshold)

        with rasterio.open(input_data.binary_raster) as src:
            profile = src.profile.copy()
            transform = src.transform
            crs = src.crs
            bounds = src.bounds

            binary_masked = src.read(1, masked=True)
            valid_mask = ~np.ma.getmaskarray(binary_masked)
            binary_values = np.where(valid_mask, binary_masked.filled(0), 0)
            binary_values = (binary_values == 1).astype(np.uint8)

        valid_pixels = int(valid_mask.sum())
        nodata_pixels = int((~valid_mask).sum())
        detected_pixels = int(binary_values[valid_mask].sum()) if valid_pixels > 0 else 0
        prediction = binary_values.astype(np.float32)
        binary_statistics = {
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

        return VectorizationInputAdapterResult(
            mode=VectorizationMode.OPERATIONAL,
            prediction_file=input_data.binary_raster,
            threshold=threshold,
            profile=copy.deepcopy(profile),
            transform=transform,
            crs=crs,
            bounds=bounds,
            prediction=prediction.copy(),
            binary=binary_values.copy(),
            binary_statistics=copy.deepcopy(binary_statistics),
        )

    def create_context(
        self,
        adapter_result: VectorizationInputAdapterResult,
    ) -> PredictionVectorizerContext:
        """Create an isolated mutable context from an adapter result."""

        if not isinstance(adapter_result, VectorizationInputAdapterResult):
            raise TypeError(
                "adapter_result must be a VectorizationInputAdapterResult instance."
            )

        return PredictionVectorizerContext(
            mode=adapter_result.mode,
            prediction_file=Path(adapter_result.prediction_file),
            threshold=float(adapter_result.threshold),
            output_paths=VectorizationOutputPaths(
                gpkg=self.output_paths.gpkg,
                shp=self.output_paths.shp,
                geojson=self.output_paths.geojson,
                summary_txt=self.output_paths.summary_txt,
                summary_json=self.output_paths.summary_json,
            ),
            profile=copy.deepcopy(adapter_result.profile),
            transform=adapter_result.transform,
            crs=adapter_result.crs,
            bounds=adapter_result.bounds,
            prediction=adapter_result.prediction.copy(),
            binary=adapter_result.binary.copy(),
            gdf=None,
            original_crs=None,
            projected_crs=None,
            utm_zone=None,
            binary_statistics=copy.deepcopy(adapter_result.binary_statistics),
            vector_statistics={},
            processing_log={},
            generated_files={},
            report_files={},
            stage_timings={},
            summary=None,
            total_runtime_seconds=0.0,
            pipeline_time_seconds=0.0,
        )

    def run_spatial_standalone(
        self,
        input_data: StandaloneVectorizationInput,
    ) -> PredictionVectorizerContext:
        """Run standalone input adaptation plus SpatialProcessingEngine only."""

        adapter_result = self.load_standalone_input(input_data)
        context = self.create_context(adapter_result)
        return self._run_spatial_context(context)

    def run_spatial_operational(
        self,
        input_data: OperationalVectorizationInput,
    ) -> PredictionVectorizerContext:
        """Run operational input adaptation plus SpatialProcessingEngine only."""

        adapter_result = self.load_operational_input(input_data)
        context = self.create_context(adapter_result)
        return self._run_spatial_context(context)

    def _run_spatial_context(
        self,
        context: PredictionVectorizerContext,
    ) -> PredictionVectorizerContext:
        """Execute only the approved SpatialProcessingEngine phases."""

        if not isinstance(context, PredictionVectorizerContext):
            raise TypeError(
                "context must be a PredictionVectorizerContext instance."
            )

        spatial_engine = self._create_spatial_processing_engine()
        phase_a_result = spatial_engine.process_phase_a(
            context.binary,
            context.transform,
            context.crs,
            context.bounds,
            context.binary_statistics,
        )
        phase_b_result = spatial_engine.process_phase_b(
            phase_a_result.polygons,
            phase_a_result.projected_crs,
            phase_a_result.vector_statistics,
            phase_a_result.binary_statistics,
        )

        context.binary = phase_a_result.binary.copy()
        context.gdf = phase_b_result.polygons.copy(deep=True)
        context.original_crs = phase_b_result.original_crs
        context.projected_crs = phase_a_result.projected_crs
        context.utm_zone = phase_a_result.utm_zone
        context.binary_statistics = copy.deepcopy(phase_a_result.binary_statistics)
        context.vector_statistics = copy.deepcopy(phase_b_result.vector_statistics)
        context.processing_log = copy.deepcopy(
            {
                **phase_a_result.processing_log,
                **phase_b_result.processing_log,
            }
        )
        context.stage_timings = copy.deepcopy(phase_b_result.stage_timings)

        return context

    def _create_spatial_processing_engine(self) -> SpatialProcessingEngine:
        """Create the only engine integrated in PredictionVectorizerV2 Phase 2."""

        return SpatialProcessingEngine()

    def run_metrics_quality_standalone(
        self,
        input_data: StandaloneVectorizationInput,
    ) -> PredictionVectorizerContext:
        """Run standalone adaptation through spatial, metrics, and quality stages."""

        adapter_result = self.load_standalone_input(input_data)
        context = self.create_context(adapter_result)
        return self._run_metrics_quality_context(context)

    def run_metrics_quality_operational(
        self,
        input_data: OperationalVectorizationInput,
    ) -> PredictionVectorizerContext:
        """Run operational adaptation through spatial, metrics, and quality stages."""

        adapter_result = self.load_operational_input(input_data)
        context = self.create_context(adapter_result)
        return self._run_metrics_quality_context(context)

    def _run_metrics_quality_context(
        self,
        context: PredictionVectorizerContext,
    ) -> PredictionVectorizerContext:
        """Execute spatial, geometry metrics, and polygon quality only."""

        if not isinstance(context, PredictionVectorizerContext):
            raise TypeError(
                "context must be a PredictionVectorizerContext instance."
            )

        context = self._run_spatial_context(context)
        if context.gdf is None:
            raise ValueError(
                "context.gdf must be available after spatial processing."
            )
        if context.projected_crs is None:
            raise ValueError(
                "context.projected_crs must be available after spatial processing."
            )

        geometry_metrics_engine = self._create_geometry_metrics_engine()
        metrics_result = self._run_timed_context_stage(
            context,
            "calculate_final_attributes",
            lambda: geometry_metrics_engine.calculate(
                context.gdf,
                context.projected_crs,
            ),
        )

        context.gdf = metrics_result.polygons.copy(deep=True)
        context.vector_statistics.update(copy.deepcopy(metrics_result.statistics))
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

        polygon_quality_engine = self._create_polygon_quality_engine()
        quality_result = self._run_timed_context_stage(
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

        return context

    def run_metadata_standalone(
        self,
        input_data: StandaloneVectorizationInput,
    ) -> PredictionVectorizerContext:
        """Run standalone adaptation through metadata and data-quality stages."""

        context = self.run_metrics_quality_standalone(input_data)
        return self._run_metadata_context(context)

    def run_metadata_operational(
        self,
        input_data: OperationalVectorizationInput,
    ) -> PredictionVectorizerContext:
        """Run operational adaptation through metadata and data-quality stages."""

        context = self.run_metrics_quality_operational(input_data)
        return self._run_metadata_context(context)

    def _run_metadata_context(
        self,
        context: PredictionVectorizerContext,
    ) -> PredictionVectorizerContext:
        """Execute inherited attribute rebuild, metadata, and data-quality checks."""

        if not isinstance(context, PredictionVectorizerContext):
            raise TypeError(
                "context must be a PredictionVectorizerContext instance."
            )
        if context.gdf is None:
            raise ValueError(
                "context.gdf must be available before metadata reconstruction."
            )

        self._run_timed_context_stage(
            context,
            "rebuild_attributes",
            lambda: self._rebuild_attributes(context),
        )
        self._run_timed_context_stage(
            context,
            "run_data_quality_checks",
            lambda: self._run_data_quality_checks(context),
        )
        context.pipeline_time_seconds = round(sum(context.stage_timings.values()), 2)
        context.gdf["pipeline_time_seconds"] = context.pipeline_time_seconds
        return context

    def run_export_reporting_standalone(
        self,
        input_data: StandaloneVectorizationInput,
    ) -> PredictionVectorizerContext:
        """Run standalone vectorization through export and reporting stages."""

        context = self.run_metadata_standalone(input_data)
        return self._run_export_reporting_context(context)

    def run_export_reporting_operational(
        self,
        input_data: OperationalVectorizationInput,
    ) -> PredictionVectorizerContext:
        """Run operational vectorization through export and reporting stages."""

        context = self.run_metadata_operational(input_data)
        return self._run_export_reporting_context(context)

    def _run_export_reporting_context(
        self,
        context: PredictionVectorizerContext,
    ) -> PredictionVectorizerContext:
        """Execute ExportEngine and ReportingEngine over a Phase 4 context."""

        if not isinstance(context, PredictionVectorizerContext):
            raise TypeError(
                "context must be a PredictionVectorizerContext instance."
            )
        if context.gdf is None:
            raise ValueError(
                "context.gdf must be available before export and reporting."
            )

        phase_4_pipeline_time = context.pipeline_time_seconds
        phase_4_pipeline_column = context.gdf["pipeline_time_seconds"].copy()

        export_paths = self._build_export_paths(context)
        export_engine = self._create_export_engine()
        export_result = self._run_timed_context_stage(
            context,
            "export_vectors",
            lambda: export_engine.export(context.gdf, export_paths),
        )
        context.generated_files = copy.deepcopy(export_result.generated_files)

        reporting_paths = self._build_reporting_paths(context)
        reporting_stage_timings = self._build_reporting_stage_timings(context)
        reporting_context = self._build_reporting_context(
            context,
            reporting_stage_timings,
        )
        reporting_engine = self._create_reporting_engine()

        summary = self._run_timed_context_stage(
            context,
            "create_summary",
            lambda: reporting_engine.build_summary(reporting_context),
        )
        context.summary = copy.deepcopy(summary)

        save_result = self._run_timed_context_stage(
            context,
            "save_summary",
            lambda: reporting_engine.save(
                context.summary,
                reporting_context,
                reporting_paths,
            ),
        )
        save_summary_time = context.stage_timings.pop("save_summary")
        context.stage_timings["save_summary_txt"] = save_summary_time
        context.stage_timings["save_summary_json"] = save_summary_time
        context.report_files = copy.deepcopy(save_result.report_files)

        context.pipeline_time_seconds = phase_4_pipeline_time
        context.gdf["pipeline_time_seconds"] = phase_4_pipeline_column
        return context

    def _build_export_paths(
        self,
        context: PredictionVectorizerContext,
    ) -> ExportPaths:
        """Adapt V2 output paths to the ExportEngine contract."""

        return ExportPaths(
            gpkg=context.output_paths.gpkg,
            shp=context.output_paths.shp,
            geojson=context.output_paths.geojson,
        )

    def _build_reporting_paths(
        self,
        context: PredictionVectorizerContext,
    ) -> ReportingPaths:
        """Adapt V2 output paths to the ReportingEngine contract."""

        return ReportingPaths(
            txt=context.output_paths.summary_txt,
            json=context.output_paths.summary_json,
        )

    def _build_reporting_stage_timings(
        self,
        context: PredictionVectorizerContext,
    ) -> dict[str, float]:
        """Build visible V1-compatible timing keys for ReportingEngine."""

        spatial_timing_keys = [
            "project_to_metric_crs",
            "dissolve_nearby_polygons",
            "remove_small_holes",
            "validate_geometries",
            "remove_small_islands",
            "geometry_simplification",
            "restore_geographic_crs",
        ]
        spatial_time = round(
            sum(
                float(context.stage_timings.get(key, 0.0))
                for key in spatial_timing_keys
            ),
            2,
        )
        polygonize_time = float(context.stage_timings.get("polygonize", 0.0))

        return {
            "polygonize": polygonize_time,
            "run_spatial_pipeline": spatial_time,
            "calculate_final_attributes": float(
                context.stage_timings.get("calculate_final_attributes", 0.0)
            ),
            "calculate_geometry_score": float(
                context.stage_timings.get("calculate_geometry_score", 0.0)
            ),
            "rebuild_attributes": float(
                context.stage_timings.get("rebuild_attributes", 0.0)
            ),
            "run_data_quality_checks": float(
                context.stage_timings.get("run_data_quality_checks", 0.0)
            ),
            "export_vectors": float(context.stage_timings.get("export_vectors", 0.0)),
            "create_summary": float(context.stage_timings.get("create_summary", 0.0)),
            "save_summary_txt": float(
                context.stage_timings.get("save_summary_txt", 0.0)
            ),
            "save_summary_json": float(
                context.stage_timings.get("save_summary_json", 0.0)
            ),
        }

    def _build_reporting_context(
        self,
        context: PredictionVectorizerContext,
        stage_timings: dict[str, float] | None = None,
    ) -> ReportingContext:
        """Build the explicit ReportingEngine context from the V2 context."""

        if context.gdf is None:
            raise ValueError(
                "context.gdf must be available before building reporting context."
            )

        return ReportingContext(
            framework_version=context.framework_version,
            vectorizer_version=context.vectorizer_version,
            threshold=float(context.threshold),
            prediction_raster=str(context.prediction_file),
            crs=str(context.crs),
            projected_crs=context.projected_crs,
            utm_zone=context.utm_zone,
            binary_statistics=copy.deepcopy(context.binary_statistics),
            vector_statistics=copy.deepcopy(context.vector_statistics),
            processing_log=copy.deepcopy(context.processing_log),
            generated_files=copy.deepcopy(context.generated_files),
            stage_timings=copy.deepcopy(
                stage_timings
                if stage_timings is not None
                else self._build_reporting_stage_timings(context)
            ),
            polygons=context.gdf.copy(deep=True),
            total_runtime_seconds=context.total_runtime_seconds,
        )

    def _create_geometry_metrics_engine(self) -> GeometryMetricsEngine:
        """Create the approved geometry-metrics engine for Phase 3."""

        return GeometryMetricsEngine()

    def _create_export_engine(self) -> ExportEngine:
        """Create the approved export engine for Phase 5."""

        return ExportEngine()

    def _create_polygon_quality_engine(self) -> PolygonQualityEngine:
        """Create the approved polygon-quality engine for Phase 3."""

        return PolygonQualityEngine()

    def _create_reporting_engine(self) -> ReportingEngine:
        """Create the approved reporting engine for Phase 5."""

        return ReportingEngine()

    def _run_timed_context_stage(
        self,
        context: PredictionVectorizerContext,
        stage_name: str,
        stage_callable: Any,
    ) -> Any:
        """Execute a context stage and append its rounded timing."""

        start_time = datetime.now()
        result = stage_callable()
        elapsed = round((datetime.now() - start_time).total_seconds(), 2)
        context.stage_timings[stage_name] = elapsed
        return result

    def _coerce_threshold_to_float(
        self,
        raw_threshold: Any,
        error_message: str,
    ) -> float:
        """Coerce threshold-like values to float for explicit Phase 1 inputs."""

        try:
            return float(raw_threshold)
        except (TypeError, ValueError) as error:
            raise TypeError(error_message) from error

    def _rebuild_attributes(
        self,
        context: PredictionVectorizerContext,
    ) -> None:
        """Replicate V1 attribute reconstruction inside the V2 orchestrator."""

        if context.gdf is None:
            raise ValueError(
                "context.gdf must be available before rebuilding attributes."
            )

        polygon_count = len(context.gdf)
        context.gdf["polygon_id"] = np.arange(1, polygon_count + 1)
        context.gdf["polygon_uuid"] = [
            f"POLY_{index:06d}" for index in range(1, polygon_count + 1)
        ]
        context.gdf["polygon_name"] = [
            f"Cherry_{index:06d}" for index in range(1, polygon_count + 1)
        ]
        self._add_polygon_metadata_attributes(context)

        context.processing_log["rebuild_polygon_attributes"] = {
            "status": "completed",
            "polygons": polygon_count,
            "metadata_attributes_added": [
                "polygon_name",
                "processing_date",
                "framework_version",
                "vectorizer_version",
                "prediction_threshold",
                "utm_zone",
                "crs_projected",
                "crs_original",
                "pipeline_time_seconds",
            ],
        }

    def _add_polygon_metadata_attributes(
        self,
        context: PredictionVectorizerContext,
    ) -> None:
        """Replicate V1 exportable metadata columns inside the V2 context."""

        if context.gdf is None:
            raise ValueError(
                "context.gdf must be available before adding metadata attributes."
            )

        context.gdf["processing_date"] = context.processing_date
        context.gdf["framework_version"] = FRAMEWORK_VERSION
        context.gdf["vectorizer_version"] = VECTORIZER_VERSION
        context.gdf["prediction_threshold"] = float(context.threshold)
        context.gdf["utm_zone"] = context.utm_zone
        context.gdf["crs_projected"] = context.projected_crs
        context.gdf["crs_original"] = str(context.original_crs or context.crs)
        context.gdf["pipeline_time_seconds"] = context.pipeline_time_seconds

    def _run_data_quality_checks(
        self,
        context: PredictionVectorizerContext,
    ) -> None:
        """Replicate V1 non-blocking data-quality checks inside the V2 context."""

        if context.gdf is None:
            raise ValueError(
                "context.gdf must be available before running data-quality checks."
            )

        warnings_found: list[str] = []
        numeric_columns = [
            "area_m2",
            "perimeter_m",
            "quality_score",
            "centroid_x",
            "centroid_y",
            "bbox_width",
            "bbox_height",
            "bbox_area",
        ]

        nan_count = int(context.gdf[numeric_columns].isna().sum().sum())
        empty_geometries = int(context.gdf.geometry.is_empty.sum())
        negative_areas = int((context.gdf["area_m2"] < 0).sum())
        negative_perimeters = int((context.gdf["perimeter_m"] < 0).sum())
        quality_out_of_range = int(
            (
                (context.gdf["quality_score"] < 0)
                | (context.gdf["quality_score"] > 100)
            ).sum()
        )

        if nan_count > 0:
            warnings_found.append(f"NaN detectados: {nan_count}")
        if empty_geometries > 0:
            warnings_found.append(f"Geometrias vacias: {empty_geometries}")
        if negative_areas > 0:
            warnings_found.append(f"Areas negativas: {negative_areas}")
        if negative_perimeters > 0:
            warnings_found.append(f"Perimetros negativos: {negative_perimeters}")
        if quality_out_of_range > 0:
            warnings_found.append(
                f"Quality score fuera de rango: {quality_out_of_range}"
            )

        context.processing_log["data_quality_checks"] = {
            "status": "completed",
            "nan_values": nan_count,
            "empty_geometries": empty_geometries,
            "negative_areas": negative_areas,
            "negative_perimeters": negative_perimeters,
            "quality_score_out_of_range": quality_out_of_range,
            "warnings": warnings_found,
        }
