"""Standalone spatial processing engine for GeoCropAI Sprint 4.

This module mirrors the currently approved Phase A and Phase B spatial
responsibilities implemented in PredictionVectorizer, without integrating into
the official runtime pipeline.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from typing import Any

import geopandas as gpd
import numpy as np
from pyproj import CRS as PyprojCRS
from rasterio.features import geometry_mask, shapes
from shapely.geometry import MultiPolygon, Polygon, shape
from shapely.ops import unary_union

try:
    from scipy import ndimage
except ImportError:  # pragma: no cover - defensive fallback
    ndimage = None

from config import (
    DISSOLVE_BUFFER_RESOLUTION,
    DISSOLVE_DISTANCE_METERS,
    ENABLE_DISSOLVE,
    ENABLE_GEOMETRY_VALIDATION,
    ENABLE_MORPHOLOGY,
    ENABLE_REMOVE_SMALL_HOLES,
    ENABLE_REMOVE_SMALL_ISLANDS,
    ENABLE_SIMPLIFY,
    MIN_HOLE_AREA_M2,
    MIN_ISLAND_AREA_M2,
    MIN_POLYGON_PIXELS,
    MORPH_CLOSING_ITERATIONS,
    MORPH_KERNEL_SIZE,
    MORPH_OPENING_ITERATIONS,
    SIMPLIFY_TOLERANCE,
)


@dataclass(frozen=True)
class UTMDetectionResult:
    """Detected UTM metadata for a raster bounds object."""

    utm_zone: int
    projected_crs: str


@dataclass(frozen=True)
class MaskCleaningResult:
    """Cleaned binary mask and associated statistics/log entry."""

    binary: np.ndarray
    binary_statistics: dict[str, object]
    processing_log: dict[str, dict[str, object]]


@dataclass(frozen=True)
class PolygonizationResult:
    """Polygonized detections and vector statistics."""

    polygons: gpd.GeoDataFrame
    vector_statistics: dict[str, object]


@dataclass(frozen=True)
class RemoveSmallPolygonsResult:
    """Current preserve-all remove-small-polygons result."""

    polygons: gpd.GeoDataFrame
    vector_statistics: dict[str, object]
    processing_log: dict[str, dict[str, object]]


@dataclass(frozen=True)
class SpatialProcessingPhaseAResult:
    """Full Phase A result returned by SpatialProcessingEngine."""

    binary: np.ndarray
    polygons: gpd.GeoDataFrame
    utm_zone: int
    projected_crs: str
    binary_statistics: dict[str, object]
    vector_statistics: dict[str, object]
    processing_log: dict[str, dict[str, object]]


@dataclass(frozen=True)
class SpatialProcessingPhaseBResult:
    """Full Phase B result returned by SpatialProcessingEngine."""

    polygons: gpd.GeoDataFrame
    original_crs: Any
    projected_crs: str
    vector_statistics: dict[str, object]
    processing_log: dict[str, dict[str, object]]
    stage_timings: dict[str, float]


class SpatialProcessingEngine:
    """Run Sprint 4 spatial behavior without runtime side effects."""

    def __init__(self) -> None:
        """Initialize local config copies from current vectorizer constants."""

        self.morphology_config = {
            "enabled": ENABLE_MORPHOLOGY,
            "kernel_size": MORPH_KERNEL_SIZE,
            "opening_iterations": MORPH_OPENING_ITERATIONS,
            "closing_iterations": MORPH_CLOSING_ITERATIONS,
        }
        self.spatial_dissolve_config = {
            "enabled": ENABLE_DISSOLVE,
            "distance_m": DISSOLVE_DISTANCE_METERS,
            "buffer_resolution": DISSOLVE_BUFFER_RESOLUTION,
        }
        self.polygon_cleanup_config = {
            "minimum_pixels": MIN_POLYGON_PIXELS,
            "remove_small_holes_enabled": ENABLE_REMOVE_SMALL_HOLES,
            "minimum_hole_area_m2": MIN_HOLE_AREA_M2,
            "geometry_validation_enabled": ENABLE_GEOMETRY_VALIDATION,
            "remove_small_islands_enabled": ENABLE_REMOVE_SMALL_ISLANDS,
            "minimum_island_area_m2": MIN_ISLAND_AREA_M2,
            "simplify_enabled": ENABLE_SIMPLIFY,
            "simplify_tolerance_m": SIMPLIFY_TOLERANCE,
        }

    def process_phase_a(
        self,
        binary: np.ndarray,
        transform: Any,
        crs: Any,
        bounds: Any,
        binary_statistics: dict[str, object] | None = None,
    ) -> SpatialProcessingPhaseAResult:
        """Run UTM detection, mask cleaning, polygonization, and initial IDs."""

        utm_result = self.detect_utm_crs(bounds)
        cleaning_result = self.clean_binary_mask(binary, binary_statistics)
        polygonization_result = self.polygonize(
            cleaning_result.binary,
            transform,
            crs,
        )
        remove_result = self.remove_small_polygons(
            polygonization_result.polygons,
            polygonization_result.vector_statistics,
        )

        processing_log = {
            **cleaning_result.processing_log,
            **remove_result.processing_log,
        }

        return SpatialProcessingPhaseAResult(
            binary=cleaning_result.binary.copy(),
            polygons=remove_result.polygons.copy(deep=True),
            utm_zone=utm_result.utm_zone,
            projected_crs=utm_result.projected_crs,
            binary_statistics=copy.deepcopy(cleaning_result.binary_statistics),
            vector_statistics=copy.deepcopy(remove_result.vector_statistics),
            processing_log=processing_log,
        )

    def process_phase_b(
        self,
        polygons: gpd.GeoDataFrame,
        projected_crs: str,
        vector_statistics: dict[str, object] | None = None,
        binary_statistics: dict[str, object] | None = None,
    ) -> SpatialProcessingPhaseBResult:
        """Run projected spatial post-processing without runtime integration."""

        self._validate_phase_b_polygons(polygons)
        self._validate_projected_crs(projected_crs)

        result_polygons = polygons.copy(deep=True)
        result_vector_statistics = copy.deepcopy(vector_statistics or {})
        result_binary_statistics = copy.deepcopy(binary_statistics or {})
        processing_log: dict[str, dict[str, object]] = {}
        stage_timings: dict[str, float] = {}

        result_polygons, original_crs = self._run_timed_stage(
            stage_timings,
            "project_to_metric_crs",
            lambda: self.project_to_metric_crs(result_polygons, projected_crs),
        )

        result_polygons, dissolve_log = self._run_timed_stage(
            stage_timings,
            "dissolve_nearby_polygons",
            lambda: self.dissolve_nearby_polygons(
                result_polygons,
                result_binary_statistics,
            ),
        )
        if dissolve_log is not None:
            processing_log["dissolve"] = dissolve_log

        result_polygons, holes_log = self._run_timed_stage(
            stage_timings,
            "remove_small_holes",
            lambda: self.remove_small_holes(result_polygons),
        )
        if holes_log is not None:
            processing_log["remove_small_holes"] = holes_log

        result_polygons, validation_log = self._run_timed_stage(
            stage_timings,
            "validate_geometries",
            lambda: self.validate_geometries(result_polygons),
        )
        if validation_log is not None:
            processing_log["geometry_validation"] = validation_log

        result_polygons, islands_log = self._run_timed_stage(
            stage_timings,
            "remove_small_islands",
            lambda: self.remove_small_islands(result_polygons),
        )
        if islands_log is not None:
            processing_log["remove_small_islands"] = islands_log

        result_polygons, simplify_log = self._run_timed_stage(
            stage_timings,
            "geometry_simplification",
            lambda: self.geometry_simplification(result_polygons),
        )
        if simplify_log is not None:
            processing_log["geometry_simplification"] = simplify_log

        result_polygons = self._run_timed_stage(
            stage_timings,
            "restore_geographic_crs",
            lambda: self.restore_geographic_crs(result_polygons, original_crs),
        )

        return SpatialProcessingPhaseBResult(
            polygons=result_polygons.copy(deep=True),
            original_crs=original_crs,
            projected_crs=projected_crs,
            vector_statistics=result_vector_statistics,
            processing_log=copy.deepcopy(processing_log),
            stage_timings=copy.deepcopy(stage_timings),
        )

    def detect_utm_crs(self, bounds: Any) -> UTMDetectionResult:
        """Detect the current UTM CRS from raster bounds center."""

        self._validate_bounds(bounds)
        center_lon = (bounds.left + bounds.right) / 2
        center_lat = (bounds.top + bounds.bottom) / 2

        utm_zone = math.floor((center_lon + 180) / 6) + 1
        if center_lat >= 0:
            projected_crs = f"EPSG:326{utm_zone:02d}"
        else:
            projected_crs = f"EPSG:327{utm_zone:02d}"

        return UTMDetectionResult(
            utm_zone=utm_zone,
            projected_crs=projected_crs,
        )

    def clean_binary_mask(
        self,
        binary: np.ndarray,
        binary_statistics: dict[str, object] | None = None,
    ) -> MaskCleaningResult:
        """Apply current gentle morphology and return updated statistics."""

        self._validate_binary(binary)
        result_statistics = copy.deepcopy(binary_statistics or {})

        if not self.morphology_config["enabled"]:
            return MaskCleaningResult(
                binary=binary.copy(),
                binary_statistics=result_statistics,
                processing_log={},
            )

        before_pixels = int(binary.sum())
        cleaned_binary = self.apply_gentle_morphology(
            binary,
            self.morphology_config["kernel_size"],
            self.morphology_config["opening_iterations"],
            self.morphology_config["closing_iterations"],
        ).astype(np.uint8)
        after_pixels = int(cleaned_binary.sum())
        removed_pixels = before_pixels - after_pixels
        removed_percent = (
            round((removed_pixels / before_pixels) * 100, 2)
            if before_pixels > 0
            else 0.0
        )

        result_statistics.update(
            {
                "pixels_before_cleaning": before_pixels,
                "pixels_after_cleaning": after_pixels,
                "removed_pixels": removed_pixels,
                "removed_percent": removed_percent,
                "reduction_percent": removed_percent,
            }
        )

        return MaskCleaningResult(
            binary=cleaned_binary,
            binary_statistics=result_statistics,
            processing_log={
                "morphological_cleaning": {
                    "status": "completed",
                    "enabled": True,
                    "kernel_size": self.morphology_config["kernel_size"],
                    "opening_iterations": self.morphology_config[
                        "opening_iterations"
                    ],
                    "closing_iterations": self.morphology_config[
                        "closing_iterations"
                    ],
                    "pixels_before": before_pixels,
                    "pixels_after": after_pixels,
                    "removed_pixels": removed_pixels,
                    "reduction_percent": removed_percent,
                }
            },
        )

    def polygonize(
        self,
        binary: np.ndarray,
        transform: Any,
        crs: Any,
    ) -> PolygonizationResult:
        """Vectorize a binary mask and calculate current pixel_count values."""

        self._validate_binary(binary)
        if transform is None:
            raise ValueError("transform must be provided.")
        if crs is None:
            raise ValueError("crs must be provided.")

        geometries: list[dict[str, Any]] = []
        binary_mask = binary.astype(bool)

        for geometry, value in shapes(
            binary,
            mask=binary_mask,
            transform=transform,
        ):
            if value != 1:
                continue

            polygon = shape(geometry)
            polygon_mask = geometry_mask(
                [polygon],
                out_shape=binary.shape,
                transform=transform,
                invert=True,
            )
            pixel_count = int(np.logical_and(polygon_mask, binary == 1).sum())

            geometries.append(
                {
                    "polygon_uuid": f"POLY_{len(geometries) + 1:06d}",
                    "pixel_count": pixel_count,
                    "geometry": polygon,
                }
            )

        polygons = gpd.GeoDataFrame(
            geometries,
            geometry="geometry",
            crs=crs,
        )

        return PolygonizationResult(
            polygons=polygons,
            vector_statistics={"polygonized_polygons": len(polygons)},
        )

    def remove_small_polygons(
        self,
        polygons: gpd.GeoDataFrame,
        vector_statistics: dict[str, object] | None = None,
    ) -> RemoveSmallPolygonsResult:
        """Preserve all detections while assigning current initial IDs."""

        self._validate_polygons(polygons)
        result_polygons = polygons.copy(deep=True)
        result_statistics = copy.deepcopy(vector_statistics or {})

        polygons_before = len(result_polygons)
        result_polygons.reset_index(drop=True, inplace=True)
        result_polygons["polygon_id"] = np.arange(1, len(result_polygons) + 1)
        result_polygons["polygon_uuid"] = [
            f"POLY_{index + 1:06d}" for index in range(len(result_polygons))
        ]

        polygons_after = len(result_polygons)
        removed_polygons = polygons_before - polygons_after

        result_statistics.update(
            {
                "polygonized_polygons": result_statistics.get(
                    "polygonized_polygons",
                    polygons_before,
                ),
                "polygons_before": polygons_before,
                "polygons_removed": removed_polygons,
                "polygons_after": polygons_after,
            }
        )

        return RemoveSmallPolygonsResult(
            polygons=result_polygons,
            vector_statistics=result_statistics,
            processing_log={
                "remove_small_polygons": {
                    "status": "completed",
                    "before": polygons_before,
                    "after": polygons_after,
                    "removed": removed_polygons,
                    "minimum_pixels": self.polygon_cleanup_config[
                        "minimum_pixels"
                    ],
                    "preserve_all_detections": True,
                }
            },
        )

    def project_to_metric_crs(
        self,
        polygons: gpd.GeoDataFrame,
        projected_crs: str,
    ) -> tuple[gpd.GeoDataFrame, Any]:
        """Project polygons to the explicit metric CRS used by Phase B."""

        self._validate_phase_b_polygons(polygons)
        self._validate_projected_crs(projected_crs)

        result_polygons = polygons.copy(deep=True)
        original_crs = result_polygons.crs

        if str(result_polygons.crs) != projected_crs:
            result_polygons = result_polygons.to_crs(projected_crs)

        return result_polygons, original_crs

    def dissolve_nearby_polygons(
        self,
        polygons: gpd.GeoDataFrame,
        binary_statistics: dict[str, object] | None = None,
    ) -> tuple[gpd.GeoDataFrame, dict[str, object] | None]:
        """Run dissolve with the same conditional behavior as the vectorizer."""

        self._validate_phase_b_polygons(polygons)
        result_polygons = polygons.copy(deep=True)
        result_binary_statistics = copy.deepcopy(binary_statistics or {})

        if not self.spatial_dissolve_config["enabled"]:
            return result_polygons, None

        before = len(result_polygons)
        result_polygons = self.perform_spatial_dissolve(result_polygons)
        after = len(result_polygons)
        merged = before - after
        reduction = ((before - after) / before) * 100 if before > 0 else 0.0

        return result_polygons, {
            "status": "completed",
            "enabled": True,
            "distance_m": self.spatial_dissolve_config["distance_m"],
            "before": before,
            "after": after,
            "merged": merged,
            "reduction_percent": round(reduction, 2),
            "input_mask_cleaned": "pixels_after_cleaning" in result_binary_statistics,
            "morphology_removed_pixels": result_binary_statistics.get(
                "removed_pixels",
                0,
            ),
        }

    def remove_small_holes(
        self,
        polygons: gpd.GeoDataFrame,
    ) -> tuple[gpd.GeoDataFrame, dict[str, object] | None]:
        """Remove small holes with the current polygon-only reconstruction."""

        self._validate_phase_b_polygons(polygons)
        result_polygons = polygons.copy(deep=True)

        if not self.polygon_cleanup_config["remove_small_holes_enabled"]:
            return result_polygons, None

        before = len(result_polygons)
        result_polygons, holes_detected, holes_removed = (
            self.perform_remove_small_holes(result_polygons)
        )
        after = len(result_polygons)
        holes_kept = holes_detected - holes_removed

        return result_polygons, {
            "status": "completed",
            "before": before,
            "after": after,
            "holes_detected": holes_detected,
            "holes_removed": holes_removed,
            "holes_kept": holes_kept,
            "minimum_hole_area_m2": self.polygon_cleanup_config[
                "minimum_hole_area_m2"
            ],
        }

    def validate_geometries(
        self,
        polygons: gpd.GeoDataFrame,
    ) -> tuple[gpd.GeoDataFrame, dict[str, object] | None]:
        """Repair invalid geometries using buffer(0), like the vectorizer."""

        self._validate_phase_b_polygons(polygons)
        result_polygons = polygons.copy(deep=True)

        if not self.polygon_cleanup_config["geometry_validation_enabled"]:
            return result_polygons, None

        before_invalid = int((~result_polygons.geometry.is_valid).sum())
        repaired_geometries: list[Any] = []
        repaired_count = 0

        for geometry in result_polygons.geometry:
            if not geometry.is_valid:
                geometry = geometry.buffer(0)
                repaired_count += 1
            repaired_geometries.append(geometry)

        result_polygons.geometry = repaired_geometries
        after_invalid = int((~result_polygons.geometry.is_valid).sum())

        return result_polygons, {
            "status": "completed",
            "invalid_before": before_invalid,
            "invalid_after": after_invalid,
            "repaired": repaired_count,
        }

    def remove_small_islands(
        self,
        polygons: gpd.GeoDataFrame,
    ) -> tuple[gpd.GeoDataFrame, dict[str, object] | None]:
        """Remove small islands inside multipolygons with current rules."""

        self._validate_phase_b_polygons(polygons)
        result_polygons = polygons.copy(deep=True)

        if not self.polygon_cleanup_config["remove_small_islands_enabled"]:
            return result_polygons, None

        before = len(result_polygons)
        result_polygons, island_stats = self.perform_remove_small_islands(
            result_polygons
        )
        after = len(result_polygons)

        return result_polygons, {
            "status": "completed",
            "before": before,
            "after": after,
            "multipolygons_processed": island_stats["multipolygons_processed"],
            "removed_islands": island_stats["removed_islands"],
            "kept_islands": island_stats["kept_islands"],
            "minimum_area_m2": self.polygon_cleanup_config["minimum_island_area_m2"],
        }

    def geometry_simplification(
        self,
        polygons: gpd.GeoDataFrame,
    ) -> tuple[gpd.GeoDataFrame, dict[str, object] | None]:
        """Simplify projected geometries preserving topology."""

        self._validate_phase_b_polygons(polygons)
        result_polygons = polygons.copy(deep=True)

        if not self.polygon_cleanup_config["simplify_enabled"]:
            return result_polygons, None

        before_vertices = sum(
            self.count_vertices(geometry) for geometry in result_polygons.geometry
        )
        simplified_geometries: list[Any] = []

        for geometry in result_polygons.geometry:
            if geometry.is_empty:
                simplified_geometries.append(geometry)
                continue

            simplified_geometries.append(
                geometry.simplify(
                    self.polygon_cleanup_config["simplify_tolerance_m"],
                    preserve_topology=True,
                )
            )

        result_polygons.geometry = simplified_geometries

        before_polygons = len(result_polygons)
        result_polygons = result_polygons[~result_polygons.geometry.is_empty].copy()
        result_polygons.reset_index(drop=True, inplace=True)
        after_polygons = len(result_polygons)

        after_vertices = sum(
            self.count_vertices(geometry) for geometry in result_polygons.geometry
        )
        removed_vertices = before_vertices - after_vertices
        reduction = (
            (removed_vertices / before_vertices) * 100 if before_vertices > 0 else 0
        )

        return result_polygons, {
            "status": "completed",
            "enabled": True,
            "tolerance_m": self.polygon_cleanup_config["simplify_tolerance_m"],
            "polygons_before": before_polygons,
            "polygons_after": after_polygons,
            "vertices_before": before_vertices,
            "vertices_after": after_vertices,
            "vertices_removed": removed_vertices,
            "vertices_reduction_percent": round(reduction, 2),
        }

    def restore_geographic_crs(
        self,
        polygons: gpd.GeoDataFrame,
        original_crs: Any,
    ) -> gpd.GeoDataFrame:
        """Restore the original CRS after metric-space processing."""

        self._validate_phase_b_polygons(polygons)
        result_polygons = polygons.copy(deep=True)

        if original_crs is not None:
            result_polygons = result_polygons.to_crs(original_crs)

        return result_polygons

    def perform_remove_small_holes(
        self,
        polygons: gpd.GeoDataFrame,
    ) -> tuple[gpd.GeoDataFrame, int, int]:
        """Rebuild polygons skipping holes smaller than the configured area."""

        self._validate_phase_b_polygons(polygons)
        cleaned_geometries: list[Any] = []
        holes_detected = 0
        holes_removed = 0

        for geometry in polygons.geometry:
            if geometry.is_empty:
                cleaned_geometries.append(geometry)
                continue

            if geometry.geom_type == "Polygon":
                preserved_holes = []

                for interior in geometry.interiors:
                    holes_detected += 1
                    hole_polygon = Polygon(interior)

                    if (
                        hole_polygon.area
                        >= self.polygon_cleanup_config["minimum_hole_area_m2"]
                    ):
                        preserved_holes.append(interior)
                    else:
                        holes_removed += 1

                cleaned_geometries.append(
                    Polygon(
                        geometry.exterior,
                        preserved_holes,
                    )
                )
            else:
                cleaned_geometries.append(geometry)

        cleaned_gdf = polygons.copy(deep=True)
        cleaned_gdf.geometry = cleaned_geometries
        cleaned_gdf = cleaned_gdf[~cleaned_gdf.geometry.is_empty]
        cleaned_gdf.reset_index(drop=True, inplace=True)

        return cleaned_gdf, holes_detected, holes_removed

    def perform_remove_small_islands(
        self,
        polygons: gpd.GeoDataFrame,
    ) -> tuple[gpd.GeoDataFrame, dict[str, int]]:
        """Drop tiny multipolygon parts while preserving valid fragments."""

        self._validate_phase_b_polygons(polygons)
        cleaned_geometries: list[Any] = []
        minimum_area = self.polygon_cleanup_config["minimum_island_area_m2"]
        removed_islands = 0
        kept_islands = 0
        multipolygons_processed = 0

        for geometry in polygons.geometry:
            if geometry.geom_type == "Polygon":
                cleaned_geometries.append(geometry)
                continue

            if geometry.geom_type == "MultiPolygon":
                multipolygons_processed += 1
                parts = list(geometry.geoms)
                large_parts = [
                    part for part in parts if part.area >= minimum_area
                ]

                if not large_parts:
                    kept_islands += len(parts)
                    cleaned_geometries.append(geometry)
                    continue

                valid_parts = []

                for part in parts:
                    if part.area >= minimum_area:
                        valid_parts.append(part)
                        kept_islands += 1
                    else:
                        removed_islands += 1

                if len(valid_parts) == 1:
                    cleaned_geometries.append(valid_parts[0])
                else:
                    cleaned_geometries.append(MultiPolygon(valid_parts))

                continue

            cleaned_geometries.append(geometry)

        cleaned_gdf = polygons.copy(deep=True)
        cleaned_gdf.geometry = cleaned_geometries

        return cleaned_gdf, {
            "multipolygons_processed": multipolygons_processed,
            "removed_islands": removed_islands,
            "kept_islands": kept_islands,
        }

    def perform_spatial_dissolve(self, polygons: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """Run the current positive-buffer, unary-union, negative-buffer logic."""

        self._validate_phase_b_polygons(polygons)
        buffered = polygons.copy(deep=True)
        buffered["geometry"] = buffered.geometry.buffer(
            self.spatial_dissolve_config["distance_m"],
            resolution=self.spatial_dissolve_config["buffer_resolution"],
        )

        merged = unary_union(buffered.geometry)

        if isinstance(merged, MultiPolygon):
            geometries = list(merged.geoms)
        else:
            geometries = [merged]

        dissolved = gpd.GeoDataFrame(
            geometry=geometries,
            crs=polygons.crs,
        )
        dissolved["geometry"] = dissolved.geometry.buffer(
            -self.spatial_dissolve_config["distance_m"],
            resolution=self.spatial_dissolve_config["buffer_resolution"],
        )
        dissolved = dissolved[~dissolved.is_empty]
        dissolved = dissolved.reset_index(drop=True)

        return dissolved

    def apply_gentle_morphology(
        self,
        binary_mask: np.ndarray,
        kernel_size: int,
        opening_iterations: int,
        closing_iterations: int,
    ) -> np.ndarray:
        """Apply current gentle opening and closing morphology."""

        mask = binary_mask.astype(bool)
        structure = np.ones((kernel_size, kernel_size), dtype=bool)

        if ndimage is not None:
            for _ in range(opening_iterations):
                mask = ndimage.binary_opening(mask, structure=structure)
            for _ in range(closing_iterations):
                mask = ndimage.binary_closing(mask, structure=structure)
            return mask.astype(np.uint8)

        for _ in range(opening_iterations):
            mask = self.binary_dilate(
                self.binary_erode(mask, kernel_size),
                kernel_size,
            )

        for _ in range(closing_iterations):
            mask = self.binary_erode(
                self.binary_dilate(mask, kernel_size),
                kernel_size,
            )

        return mask.astype(np.uint8)

    def binary_erode(self, mask: np.ndarray, kernel_size: int) -> np.ndarray:
        """Apply the current square-kernel binary erosion fallback."""

        pad = kernel_size // 2
        padded = np.pad(mask, pad, mode="constant", constant_values=False)
        windows = np.lib.stride_tricks.sliding_window_view(
            padded,
            (kernel_size, kernel_size),
        )
        return np.all(windows, axis=(-2, -1))

    def binary_dilate(self, mask: np.ndarray, kernel_size: int) -> np.ndarray:
        """Apply the current square-kernel binary dilation fallback."""

        pad = kernel_size // 2
        padded = np.pad(mask, pad, mode="constant", constant_values=False)
        windows = np.lib.stride_tricks.sliding_window_view(
            padded,
            (kernel_size, kernel_size),
        )
        return np.any(windows, axis=(-2, -1))

    @staticmethod
    def count_vertices(geometry: Any) -> int:
        """Count vertices for Polygon and MultiPolygon geometries."""

        if geometry.is_empty:
            return 0

        if geometry.geom_type == "Polygon":
            return len(geometry.exterior.coords) + sum(
                len(interior.coords) for interior in geometry.interiors
            )

        if geometry.geom_type == "MultiPolygon":
            return sum(
                SpatialProcessingEngine.count_vertices(part)
                for part in geometry.geoms
            )

        return 0

    def _validate_binary(self, binary: np.ndarray) -> None:
        """Validate binary-mask inputs."""

        if not isinstance(binary, np.ndarray):
            raise TypeError("binary must be a numpy.ndarray.")
        if binary.ndim != 2:
            raise ValueError("binary must be a 2D array.")

    def _validate_bounds(self, bounds: Any) -> None:
        """Validate raster bounds-like input."""

        for attribute in ("left", "right", "top", "bottom"):
            if not hasattr(bounds, attribute):
                raise ValueError(
                    "bounds must expose left, right, top, and bottom attributes."
                )

    def _validate_polygons(self, polygons: gpd.GeoDataFrame) -> None:
        """Validate polygon GeoDataFrame inputs."""

        if not isinstance(polygons, gpd.GeoDataFrame):
            raise TypeError("polygons must be a geopandas.GeoDataFrame.")

        geometry_column = polygons._geometry_column_name
        if geometry_column is None or geometry_column not in polygons.columns:
            raise ValueError("polygons must include an active geometry column.")

    def _validate_phase_b_polygons(self, polygons: gpd.GeoDataFrame) -> None:
        """Validate explicit Phase B polygon inputs."""

        self._validate_polygons(polygons)

        if polygons.crs is None:
            raise ValueError("polygons must define a CRS.")

        for geometry in polygons.geometry:
            if geometry is None:
                raise ValueError("polygons must not contain null geometries.")

            if geometry.is_empty:
                continue

            if geometry.geom_type not in {"Polygon", "MultiPolygon"}:
                raise ValueError(
                    "polygons must contain only Polygon and MultiPolygon "
                    "geometries for Phase B."
                )

    def _validate_projected_crs(self, projected_crs: str) -> None:
        """Validate the explicit metric CRS required by Phase B."""

        if not isinstance(projected_crs, str) or not projected_crs.strip():
            raise ValueError("projected_crs must be a non-empty CRS string.")

        try:
            PyprojCRS.from_user_input(projected_crs)
        except Exception as error:  # pragma: no cover - delegated GIS parser
            raise ValueError("projected_crs must be a valid CRS definition.") from error

    def _run_timed_stage(
        self,
        stage_timings: dict[str, float],
        stage_name: str,
        stage_callable: Any,
    ) -> Any:
        """Execute a local stage and record a rounded duration."""

        start_time = time.perf_counter()
        result = stage_callable()
        stage_timings[stage_name] = round(time.perf_counter() - start_time, 2)
        return result
