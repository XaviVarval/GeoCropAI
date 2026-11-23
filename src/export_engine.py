"""Standalone vector export engine for GeoCropAI Sprint 4.

This module mirrors the vector-file writing behavior currently implemented in
PredictionVectorizer.export_vectors(), without integrating into the official
runtime pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd


GENERATED_FILE_KEYS = ("gpkg", "shp", "geojson")


@dataclass(frozen=True)
class ExportPaths:
    """Explicit output paths for vector products."""

    gpkg: Path
    shp: Path
    geojson: Path


@dataclass(frozen=True)
class ExportResult:
    """Result returned by ExportEngine."""

    generated_files: dict[str, str]


class ExportEngine:
    """Export final polygon layers without non-export side effects."""

    def export(
        self,
        polygons: gpd.GeoDataFrame,
        output_paths: ExportPaths,
    ) -> ExportResult:
        """Write GeoPackage, Shapefile, and GeoJSON vector products."""

        self._validate_polygons(polygons)
        paths = self._validate_output_paths(output_paths)

        export_polygons = polygons.copy(deep=True)

        export_polygons.to_file(paths.gpkg, driver="GPKG")
        export_polygons.to_file(paths.shp, driver="ESRI Shapefile")
        export_polygons.to_file(paths.geojson, driver="GeoJSON")

        return ExportResult(
            generated_files={
                "gpkg": str(paths.gpkg),
                "shp": str(paths.shp),
                "geojson": str(paths.geojson),
            },
        )

    def _validate_polygons(self, polygons: gpd.GeoDataFrame) -> None:
        """Validate the explicit GeoDataFrame export contract."""

        if not isinstance(polygons, gpd.GeoDataFrame):
            raise TypeError("polygons must be a geopandas.GeoDataFrame.")

        geometry_column = polygons._geometry_column_name
        if geometry_column is None or geometry_column not in polygons.columns:
            raise ValueError("polygons must include an active geometry column.")

        if polygons.crs is None:
            raise ValueError("polygons must define a CRS.")

    def _validate_output_paths(self, output_paths: ExportPaths) -> ExportPaths:
        """Validate and normalize output path values."""

        if not isinstance(output_paths, ExportPaths):
            raise TypeError("output_paths must be an ExportPaths instance.")

        paths = ExportPaths(
            gpkg=self._coerce_path(output_paths.gpkg, "gpkg"),
            shp=self._coerce_path(output_paths.shp, "shp"),
            geojson=self._coerce_path(output_paths.geojson, "geojson"),
        )

        self._validate_extension(paths.gpkg, ".gpkg", "gpkg")
        self._validate_extension(paths.shp, ".shp", "shp")
        self._validate_extension(paths.geojson, ".geojson", "geojson")

        return paths

    def _coerce_path(self, path_value: Any, label: str) -> Path:
        """Coerce a path-like value to Path without creating directories."""

        try:
            return Path(path_value)
        except TypeError as exc:
            raise TypeError(f"{label} path must be path-like.") from exc

    def _validate_extension(
        self,
        path: Path,
        expected_extension: str,
        label: str,
    ) -> None:
        """Validate required vector-product extension."""

        if path.suffix.lower() != expected_extension:
            raise ValueError(
                f"{label} path must use the {expected_extension} extension."
            )
