"""Standalone geometry metrics engine for GeoCropAI Sprint 4.

This module mirrors the geometry-metrics behavior currently implemented in
PredictionVectorizer.calculate_final_attributes(), without integrating into the
official runtime pipeline.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import geopandas as gpd

from config import M2_TO_HA


M2_TO_ACRES = 0.000247105
M2_TO_KM2 = 1_000_000

METRIC_COLUMNS = [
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
]


@dataclass(frozen=True)
class GeometryMetricsResult:
    """Result returned by GeometryMetricsEngine."""

    polygons: gpd.GeoDataFrame
    statistics: dict[str, object]


class GeometryMetricsEngine:
    """Calculate polygon geometry metrics without runtime side effects."""

    def calculate(
        self,
        polygons: gpd.GeoDataFrame,
        projected_crs: str,
    ) -> GeometryMetricsResult:
        """Calculate current GeoCropAI geometry metrics on a GeoDataFrame copy."""

        self._validate_inputs(polygons, projected_crs)

        result_polygons = polygons.copy(deep=True)
        if result_polygons.empty:
            self._add_empty_metric_columns(result_polygons)
            return GeometryMetricsResult(
                polygons=result_polygons,
                statistics=self._empty_statistics(),
            )

        self._validate_supported_geometries(result_polygons)

        metric_gdf = result_polygons.to_crs(projected_crs)
        metric_geometries = metric_gdf.geometry

        self._calculate_area_and_perimeter_attributes(
            result_polygons,
            metric_geometries,
        )
        self._calculate_bbox_attributes(result_polygons, metric_geometries)
        self._calculate_spatial_attributes(result_polygons, metric_geometries)
        self._calculate_shape_metrics(result_polygons, metric_geometries)

        return GeometryMetricsResult(
            polygons=result_polygons,
            statistics=self._calculate_statistics(result_polygons),
        )

    def _validate_inputs(
        self,
        polygons: gpd.GeoDataFrame,
        projected_crs: str,
    ) -> None:
        """Validate explicit engine inputs."""

        if not isinstance(polygons, gpd.GeoDataFrame):
            raise TypeError("polygons must be a geopandas.GeoDataFrame.")

        if polygons.crs is None:
            raise ValueError("polygons must define a CRS.")

        if not isinstance(projected_crs, str) or not projected_crs.strip():
            raise ValueError("projected_crs must be a non-empty CRS string.")

        if polygons.geometry.name not in polygons.columns:
            raise ValueError("polygons must include an active geometry column.")

    def _validate_supported_geometries(self, polygons: gpd.GeoDataFrame) -> None:
        """Reject geometry families outside the current polygon metrics contract."""

        unsupported = set(polygons.geometry.geom_type) - {"Polygon", "MultiPolygon"}
        if unsupported:
            unsupported_names = ", ".join(sorted(unsupported))
            raise ValueError(
                "GeometryMetricsEngine supports Polygon and MultiPolygon only; "
                f"received: {unsupported_names}."
            )

    def _add_empty_metric_columns(self, polygons: gpd.GeoDataFrame) -> None:
        """Create metric columns on an empty GeoDataFrame without inventing rows."""

        for column in METRIC_COLUMNS:
            polygons[column] = []

    def _calculate_area_and_perimeter_attributes(
        self,
        polygons: gpd.GeoDataFrame,
        metric_geometries: Any,
    ) -> None:
        """Calculate area, perimeter, and compactness in metric CRS."""

        polygons["area_m2"] = metric_geometries.area
        polygons["area_ha"] = polygons["area_m2"] / M2_TO_HA
        polygons["area_km2"] = polygons["area_m2"] / M2_TO_KM2
        polygons["area_acres"] = polygons["area_m2"] * M2_TO_ACRES
        polygons["perimeter_m"] = metric_geometries.length
        polygons["compactness"] = (polygons["perimeter_m"] ** 2) / polygons[
            "area_m2"
        ]

    def _calculate_bbox_attributes(
        self,
        polygons: gpd.GeoDataFrame,
        metric_geometries: Any,
    ) -> None:
        """Calculate the serialized metric bounding box."""

        metric_bounds = metric_geometries.bounds
        polygons["bbox"] = metric_bounds.apply(
            lambda row: (
                f"{row.minx:.2f},"
                f"{row.miny:.2f},"
                f"{row.maxx:.2f},"
                f"{row.maxy:.2f}"
            ),
            axis=1,
        )

    def _calculate_spatial_attributes(
        self,
        polygons: gpd.GeoDataFrame,
        metric_geometries: Any,
    ) -> None:
        """Calculate centroids and bounding-box dimensions in metric CRS."""

        metric_bounds = metric_geometries.bounds
        centroids = metric_geometries.centroid
        polygons["centroid_x"] = centroids.x
        polygons["centroid_y"] = centroids.y
        polygons["bbox_width"] = metric_bounds["maxx"] - metric_bounds["minx"]
        polygons["bbox_height"] = metric_bounds["maxy"] - metric_bounds["miny"]
        polygons["bbox_area"] = polygons["bbox_width"] * polygons["bbox_height"]

    def _calculate_shape_metrics(
        self,
        polygons: gpd.GeoDataFrame,
        metric_geometries: Any,
    ) -> None:
        """Calculate circularity, rectangularity, and aspect ratio."""

        circularities: list[float] = []
        rectangularities: list[float] = []
        aspect_ratios: list[float] = []

        for geometry in metric_geometries:
            metrics = self._get_geometry_shape_metrics(geometry)
            circularities.append(metrics["circularity"])
            rectangularities.append(metrics["rectangularity"])
            aspect_ratios.append(metrics["aspect_ratio"])

        polygons["circularity"] = circularities
        polygons["rectangularity"] = rectangularities
        polygons["aspect_ratio"] = aspect_ratios

    def _get_geometry_shape_metrics(self, geometry: Any) -> dict[str, float]:
        """Return shape metrics for one geometry using current vectorizer formulas."""

        if geometry is None or geometry.is_empty:
            return {
                "circularity": 0.0,
                "rectangularity": 0.0,
                "aspect_ratio": 0.0,
            }

        perimeter = geometry.length
        area = geometry.area
        circularity = (4 * math.pi * area) / (perimeter**2) if perimeter > 0 else 0

        minimum_rotated_rectangle = geometry.minimum_rotated_rectangle
        rectangle_area = minimum_rotated_rectangle.area
        rectangularity = area / rectangle_area if rectangle_area > 0 else 0
        aspect_ratio = self._calculate_aspect_ratio(minimum_rotated_rectangle)

        return {
            "circularity": circularity,
            "rectangularity": rectangularity,
            "aspect_ratio": aspect_ratio,
        }

    def _calculate_aspect_ratio(self, rotated_rectangle: Any) -> float:
        """Calculate long-side/short-side ratio for a rotated rectangle."""

        coords = list(rotated_rectangle.exterior.coords)
        side_1 = math.hypot(
            coords[1][0] - coords[0][0],
            coords[1][1] - coords[0][1],
        )
        side_2 = math.hypot(
            coords[2][0] - coords[1][0],
            coords[2][1] - coords[1][1],
        )

        if side_1 > 0 and side_2 > 0:
            return max(side_1, side_2) / min(side_1, side_2)

        return 1.0

    def _calculate_statistics(self, polygons: gpd.GeoDataFrame) -> dict[str, object]:
        """Return the vector statistics generated by current metric calculation."""

        if polygons.empty:
            return self._empty_statistics()

        return {
            "total_area_ha": float(polygons["area_ha"].sum()),
            "total_area_m2": float(polygons["area_m2"].sum()),
            "mean_area_ha": float(polygons["area_ha"].mean()),
            "mean_area_m2": float(polygons["area_m2"].mean()),
            "largest_polygon_ha": float(polygons["area_ha"].max()),
            "smallest_polygon_ha": float(polygons["area_ha"].min()),
            "largest_polygon_m2": float(polygons["area_m2"].max()),
            "smallest_polygon_m2": float(polygons["area_m2"].min()),
            "total_perimeter_m": float(polygons["perimeter_m"].sum()),
        }

    def _empty_statistics(self) -> dict[str, object]:
        """Return coherent zero-geometry statistics for isolated engine use."""

        return {
            "total_area_ha": 0.0,
            "total_area_m2": 0.0,
            "mean_area_ha": 0.0,
            "mean_area_m2": 0.0,
            "largest_polygon_ha": 0.0,
            "smallest_polygon_ha": 0.0,
            "largest_polygon_m2": 0.0,
            "smallest_polygon_m2": 0.0,
            "total_perimeter_m": 0.0,
        }

