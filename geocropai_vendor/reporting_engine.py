"""Standalone reporting engine for GeoCropAI Sprint 4.

This module mirrors the persistent summary behavior currently implemented in
PredictionVectorizer.create_summary(), save_summary_txt(), and
save_summary_json(), without integrating into the official runtime pipeline.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd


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

QUALITY_DISTRIBUTION = {
    "excellent": "Excellent",
    "very_good": "Very Good",
    "good": "Good",
    "fair": "Fair",
    "poor": "Poor",
    "very_poor": "Very Poor",
}

GENERATED_FILE_KEYS = {"gpkg", "shp", "geojson"}


@dataclass(frozen=True)
class ReportingPaths:
    """Explicit report output paths."""

    txt: Path
    json: Path


@dataclass(frozen=True)
class ReportingContext:
    """Explicit reporting inputs from completed pipeline stages."""

    framework_version: str
    vectorizer_version: str
    threshold: float
    prediction_raster: str
    crs: str
    projected_crs: str | None
    utm_zone: int | None
    binary_statistics: dict[str, object]
    vector_statistics: dict[str, object]
    processing_log: dict[str, object]
    generated_files: dict[str, str]
    stage_timings: dict[str, float]
    polygons: gpd.GeoDataFrame
    total_runtime_seconds: float = 0.0


@dataclass(frozen=True)
class ReportingResult:
    """Result returned by ReportingEngine."""

    summary: dict[str, object]
    report_files: dict[str, str]


class ReportingEngine:
    """Build and persist vectorization summaries without runtime integration."""

    def build_summary(self, context: ReportingContext) -> dict[str, object]:
        """Build the current vectorization summary structure."""

        self._validate_context(context)

        summary: dict[str, object] = {
            "framework_version": context.framework_version,
            "vectorizer_version": context.vectorizer_version,
            "threshold": float(context.threshold),
            "binary_statistics": copy.deepcopy(context.binary_statistics),
            "vector_statistics": copy.deepcopy(context.vector_statistics),
            "processing_log": copy.deepcopy(context.processing_log),
            "generated_files": copy.deepcopy(context.generated_files),
            "prediction_raster": str(context.prediction_raster),
            "crs": str(context.crs),
            "coordinate_systems": {
                "original_crs": str(context.crs),
                "projected_crs": context.projected_crs,
                "utm_zone": context.utm_zone,
            },
            "quality_summary": self.get_summary_quality_metrics(context.polygons),
            "polygon_summary": self.get_summary_polygon_metrics(context.polygons),
            "quality_distribution": self.get_quality_distribution(context.polygons),
            "processing_statistics": self.get_processing_statistics(context),
        }

        return summary

    def save(
        self,
        summary: dict[str, object],
        context: ReportingContext,
        output_paths: ReportingPaths,
    ) -> ReportingResult:
        """Write TXT and JSON reports using explicit paths."""

        self._validate_context(context)
        paths = self._validate_paths(output_paths)

        with open(paths.txt, "w", encoding="utf-8") as file:
            file.write("=" * 60 + "\n")
            file.write("VECTORIZATION SUMMARY\n")
            file.write("=" * 60 + "\n\n")
            file.write(f"Framework Version : {context.framework_version}\n")
            file.write(f"Vectorizer Version: {context.vectorizer_version}\n")
            file.write(f"Threshold         : {context.threshold:.2f}\n\n")

            file.write("BINARY MASK\n")
            file.write("-" * 40 + "\n")
            for key, value in context.binary_statistics.items():
                file.write(f"{key:20}: {value}\n")

            file.write("\nVECTOR STATISTICS\n")
            file.write("-" * 40 + "\n")
            for key, value in context.vector_statistics.items():
                file.write(f"{key:20}: {value}\n")

            file.write("\nGENERATED FILES\n")
            file.write("-" * 40 + "\n")
            for file_path in context.generated_files.values():
                file.write(f"{file_path}\n")

        with open(paths.json, "w", encoding="utf-8") as file:
            json.dump(
                summary,
                file,
                indent=4,
                ensure_ascii=False,
            )

        return ReportingResult(
            summary=copy.deepcopy(summary),
            report_files={
                "txt": str(paths.txt),
                "json": str(paths.json),
            },
        )

    def get_summary_quality_metrics(
        self,
        polygons: gpd.GeoDataFrame,
    ) -> dict[str, float | None]:
        """Return current quality-score summary metrics from existing columns."""

        if polygons.empty or "quality_score" not in polygons:
            return {
                "mean_quality_score": None,
                "median_quality_score": None,
                "min_quality_score": None,
                "max_quality_score": None,
            }

        return {
            "mean_quality_score": round(float(polygons["quality_score"].mean()), 1),
            "median_quality_score": round(
                float(polygons["quality_score"].median()),
                1,
            ),
            "min_quality_score": round(float(polygons["quality_score"].min()), 1),
            "max_quality_score": round(float(polygons["quality_score"].max()), 1),
        }

    def get_summary_polygon_metrics(
        self,
        polygons: gpd.GeoDataFrame,
    ) -> dict[str, float | int]:
        """Return current final polygon counts and area summaries."""

        if polygons.empty:
            return {
                "polygon_count": 0,
                "total_area_m2": 0.0,
                "mean_area_m2": 0.0,
            }

        return {
            "polygon_count": int(len(polygons)),
            "total_area_m2": float(polygons["area_m2"].sum()),
            "mean_area_m2": float(polygons["area_m2"].mean()),
        }

    def get_quality_distribution(
        self,
        polygons: gpd.GeoDataFrame,
    ) -> dict[str, int]:
        """Return the current quality-class distribution."""

        if polygons.empty or "quality_class" not in polygons:
            return {key: 0 for key in QUALITY_DISTRIBUTION}

        return {
            key: int((polygons["quality_class"] == label).sum())
            for key, label in QUALITY_DISTRIBUTION.items()
        }

    def get_processing_statistics(
        self,
        context: ReportingContext,
    ) -> dict[str, float]:
        """Consolidate processing times from already-calculated timings."""

        pipeline_time = context.total_runtime_seconds or round(
            sum(context.stage_timings.values()),
            2,
        )
        return {
            "pipeline_time": pipeline_time,
            "polygonization_time": context.stage_timings.get("polygonize", 0.0),
            "spatial_time": context.stage_timings.get("run_spatial_pipeline", 0.0),
            "export_time": context.stage_timings.get("export_vectors", 0.0),
            "quality_time": context.stage_timings.get(
                "calculate_geometry_score",
                0.0,
            ),
        }

    def _validate_context(self, context: ReportingContext) -> None:
        """Validate explicit reporting inputs."""

        if not isinstance(context, ReportingContext):
            raise TypeError("context must be a ReportingContext instance.")

        if not isinstance(context.threshold, (int, float)):
            raise TypeError("threshold must be numeric.")

        if not isinstance(context.polygons, gpd.GeoDataFrame):
            raise TypeError("polygons must be a geopandas.GeoDataFrame.")

        if not isinstance(context.generated_files, dict):
            raise TypeError("generated_files must be a dictionary.")

        if set(context.generated_files) != GENERATED_FILE_KEYS:
            raise ValueError("generated_files must contain gpkg, shp, and geojson.")

        if not all(
            isinstance(value, str)
            for value in context.generated_files.values()
        ):
            raise TypeError("generated_files values must be strings.")

        for field_name, value in {
            "binary_statistics": context.binary_statistics,
            "vector_statistics": context.vector_statistics,
            "processing_log": context.processing_log,
            "stage_timings": context.stage_timings,
        }.items():
            if not isinstance(value, dict):
                raise TypeError(f"{field_name} must be a dictionary.")

    def _validate_paths(self, output_paths: ReportingPaths) -> ReportingPaths:
        """Validate and normalize output report paths."""

        if not isinstance(output_paths, ReportingPaths):
            raise TypeError("output_paths must be a ReportingPaths instance.")

        paths = ReportingPaths(
            txt=self._coerce_path(output_paths.txt, "txt"),
            json=self._coerce_path(output_paths.json, "json"),
        )

        if paths.txt.suffix.lower() != ".txt":
            raise ValueError("txt path must use the .txt extension.")

        if paths.json.suffix.lower() != ".json":
            raise ValueError("json path must use the .json extension.")

        return paths

    def _coerce_path(self, path_value: Any, label: str) -> Path:
        """Coerce a path-like value to Path without creating directories."""

        try:
            return Path(path_value)
        except TypeError as exc:
            raise TypeError(f"{label} path must be path-like.") from exc
