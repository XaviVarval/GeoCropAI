"""Archived PredictionVectorizer V1 implementation.

PredictionVectorizer V1 was moved from ``src/prediction_vectorizer.py`` to this
legacy location during Sprint 5 closure. It is retained as historical reference
and compatibility support for characterization tests, not as an active
operational runtime.

Vectorizacion de predicciones raster para GeoCropAI.

Este modulo conserva el pipeline funcional existente y reorganiza la
implementacion para hacerla mas mantenible, sin alterar algoritmos,
parametros, formatos de salida ni el orden de procesamiento espacial.
"""

from __future__ import annotations

import json
import math
import time
import ctypes
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import geopandas as gpd
import joblib
import numpy as np
import rasterio
from rasterio.features import geometry_mask, shapes
from shapely.geometry import MultiPolygon, Polygon, shape
from shapely.ops import unary_union

try:
    from scipy import ndimage
except ImportError:  # pragma: no cover - fallback defensivo
    ndimage = None

from config import (
    DISSOLVE_BUFFER_RESOLUTION,
    DISSOLVE_DISTANCE_METERS,
    ENABLE_DISSOLVE,
    ENABLE_GEOMETRY_VALIDATION,
    ENABLE_MORPHOLOGY,
    ENABLE_REMOVE_SMALL_HOLES,
    ENABLE_REMOVE_SMALL_ISLANDS,
    ENABLE_SHAPE_SCORE,
    ENABLE_SIMPLIFY,
    FRAMEWORK_VERSION,
    MIN_HOLE_AREA_M2,
    MIN_ISLAND_AREA_M2,
    MIN_POLYGON_PIXELS,
    MORPH_CLOSING_ITERATIONS,
    MORPH_KERNEL_SIZE,
    MORPH_OPENING_ITERATIONS,
    M2_TO_HA,
    PREDICTION_OUTPUT,
    SHAPE_IDEAL_AREA_M2,
    SHAPE_IDEAL_ASPECT_RATIO,
    SHAPE_MAX_RECTANGULARITY,
    SHAPE_MIN_AREA_M2,
    SHAPE_MIN_RECTANGULARITY,
    SIMPLIFY_TOLERANCE,
    ACTIVE_THRESHOLD_FILE,
    VECTOR_GEOJSON,
    VECTOR_GPKG,
    VECTOR_SHP,
    VECTORIZATION_SUMMARY_JSON,
    VECTORIZATION_SUMMARY_TXT,
    VECTORIZER_VERSION,
    WEIGHT_AREA,
    WEIGHT_ASPECT_RATIO,
    WEIGHT_CIRCULARITY,
    WEIGHT_COMPACTNESS,
    WEIGHT_RECTANGULARITY,
)


class PredictionVectorizer:
    """Vectoriza predicciones raster conservando el pipeline validado.

    El modulo mantiene intactos los algoritmos existentes y agrega solamente
    capacidades de observabilidad, metadata, atributos derivados y puntos de
    extension para una operacion mas cercana a produccion.
    """

    # ==========================================================
    # INITIALIZATION
    # ==========================================================

    def __init__(self) -> None:
        """Inicializa rutas, estado y grupos de configuracion."""
        self.prediction_file = PREDICTION_OUTPUT
        self.threshold_file = ACTIVE_THRESHOLD_FILE

        self.threshold: Optional[float] = None
        self.profile: Optional[Dict[str, Any]] = None
        self.transform = None
        self.crs = None
        self.prediction: Optional[np.ndarray] = None
        self.binary: Optional[np.ndarray] = None
        self.gdf: Optional[gpd.GeoDataFrame] = None
        self.summary: Optional[Dict[str, Any]] = None

        self.original_crs = None
        self.projected_crs: Optional[str] = None
        self.utm_zone: Optional[int] = None
        self.bounds = None

        self.binary_statistics: Dict[str, Any] = {}
        self.vector_statistics: Dict[str, Any] = {}
        self.generated_files: Dict[str, str] = {}
        self.processing_log: Dict[str, Dict[str, Any]] = {}
        self.stage_timings: Dict[str, float] = {}
        self.processing_date = datetime.now().isoformat(timespec="seconds")
        self.total_runtime_seconds: float = 0.0
        self.pipeline_time_seconds: float = 0.0
        self.extension_points: Dict[str, str] = {
            "operational_score": (
                "Extension point para incorporar Operational Score sin "
                "modificar el quality_score actual."
            ),
            "context_engine": (
                "Extension point para enriquecer poligonos con contexto "
                "espacial externo."
            ),
            "temporal_engine": (
                "Extension point para sumar consistencia temporal multi-fecha."
            ),
            "decision_engine": (
                "Extension point para decisiones posteriores a la "
                "vectorizacion."
            ),
        }

        self.config: Dict[str, Dict[str, Any]] = {
            "morphology": {
                "enabled": ENABLE_MORPHOLOGY,
                "kernel_size": MORPH_KERNEL_SIZE,
                "opening_iterations": MORPH_OPENING_ITERATIONS,
                "closing_iterations": MORPH_CLOSING_ITERATIONS,
            },
            "spatial_dissolve": {
                "enabled": ENABLE_DISSOLVE,
                "distance_m": DISSOLVE_DISTANCE_METERS,
                "buffer_resolution": DISSOLVE_BUFFER_RESOLUTION,
            },
            "polygon_cleanup": {
                "minimum_pixels": MIN_POLYGON_PIXELS,
                "remove_small_holes_enabled": ENABLE_REMOVE_SMALL_HOLES,
                "minimum_hole_area_m2": MIN_HOLE_AREA_M2,
                "geometry_validation_enabled": ENABLE_GEOMETRY_VALIDATION,
                "remove_small_islands_enabled": ENABLE_REMOVE_SMALL_ISLANDS,
                "minimum_island_area_m2": MIN_ISLAND_AREA_M2,
                "simplify_enabled": ENABLE_SIMPLIFY,
                "simplify_tolerance_m": SIMPLIFY_TOLERANCE,
            },
            "quality_score": {
                "enabled": ENABLE_SHAPE_SCORE,
                "min_area_m2": SHAPE_MIN_AREA_M2,
                "ideal_area_m2": SHAPE_IDEAL_AREA_M2,
                "min_rectangularity": SHAPE_MIN_RECTANGULARITY,
                "max_rectangularity": SHAPE_MAX_RECTANGULARITY,
                "ideal_aspect_ratio": SHAPE_IDEAL_ASPECT_RATIO,
                "weights": {
                    "area": WEIGHT_AREA,
                    "compactness": WEIGHT_COMPACTNESS,
                    "circularity": WEIGHT_CIRCULARITY,
                    "rectangularity": WEIGHT_RECTANGULARITY,
                    "aspect_ratio": WEIGHT_ASPECT_RATIO,
                },
            },
        }

    def run(self) -> None:
        """Ejecuta el pipeline completo y registra metricas operativas."""
        total_start = time.perf_counter()

        print("=" * 60)
        print("PREDICTION VECTORIZER")
        print("=" * 60)

        self.run_timed_stage("validate_inputs", self.validate_inputs)
        self.run_timed_stage("load_prediction", self.load_prediction)
        self.run_timed_stage("detect_utm_crs", self.detect_utm_crs)
        self.run_timed_stage("create_binary_mask", self.create_binary_mask)
        self.run_timed_stage("clean_binary_mask", self.clean_binary_mask)
        self.run_timed_stage("polygonize", self.polygonize)
        self.run_timed_stage("run_spatial_pipeline", self.run_spatial_pipeline)
        self.run_timed_stage(
            "calculate_final_attributes",
            self.calculate_final_attributes,
        )
        self.run_timed_stage(
            "calculate_geometry_score",
            self.calculate_geometry_score,
        )
        self.run_timed_stage("rebuild_attributes", self.rebuild_attributes)
        self.run_timed_stage("run_data_quality_checks", self.run_data_quality_checks)
        self.run_timed_stage("export_vectors", self.export_vectors)
        self.total_runtime_seconds = round(time.perf_counter() - total_start, 2)
        self.run_timed_stage("create_summary", self.create_summary)
        self.run_timed_stage("save_summary_txt", self.save_summary_txt)
        self.run_timed_stage("save_summary_json", self.save_summary_json)
        self.total_runtime_seconds = round(time.perf_counter() - total_start, 2)

        print("\n" + "=" * 60)
        print("VECTORIZACION FINALIZADA")
        print("=" * 60)
        self.print_pipeline_quality_report()
        self.print_pipeline_performance(self.total_runtime_seconds)

    # ==========================================================
    # VALIDATION
    # ==========================================================

    def validate_inputs(self) -> None:
        """Verifica la existencia de los archivos de entrada."""
        print("\nVerificando archivos...")

        if not self.prediction_file.exists():
            raise FileNotFoundError(
                f"\nNo existe el raster de prediccion:\n{self.prediction_file}"
            )

        if not self.threshold_file.exists():
            raise FileNotFoundError(
                f"\nNo existe el threshold:\n{self.threshold_file}"
            )

        print("Archivos encontrados correctamente.")

    # ==========================================================
    # LOAD DATA
    # ==========================================================

    def load_prediction(self) -> None:
        """Carga el raster de probabilidades y el threshold."""
        print("\nCargando raster de probabilidades...")

        self.threshold = joblib.load(self.threshold_file)
        print(f"Threshold : {self.threshold:.2f}")

        with rasterio.open(self.prediction_file) as src:
            self.profile = src.profile.copy()
            self.transform = src.transform
            self.crs = src.crs
            self.bounds = src.bounds
            self.prediction = src.read(1)

        print("Raster cargado correctamente.")

    # ==========================================================
    # RASTER PROCESSING
    # ==========================================================

    def create_binary_mask(self) -> None:
        """Genera la mascara binaria a partir del raster de probabilidad."""
        print("\nCreando mascara binaria...")

        self.binary = (self.prediction >= self.threshold).astype(np.uint8)
        detected_pixels = int(self.binary.sum())

        self.binary_statistics = {
            "total_pixels": int(self.binary.size),
            "detected_pixels": detected_pixels,
            "coverage_percent": (self.binary.sum() / self.binary.size) * 100,
        }

        print(f"Pixeles detectados : {detected_pixels:,}")
        print("Mascara binaria creada correctamente.")

    def clean_binary_mask(self) -> None:
        """Aplica una limpieza morfologica suave para remover ruido minimo."""
        morphology_config = self.config["morphology"]

        if not morphology_config["enabled"]:
            print("\nLimpieza morfologica deshabilitada.")
            return

        print("\nAplicando limpieza morfologica suave...")

        before_pixels = int(self.binary.sum())
        cleaned_binary = self.apply_gentle_morphology(
            self.binary,
            morphology_config["kernel_size"],
            morphology_config["opening_iterations"],
            morphology_config["closing_iterations"],
        )
        self.binary = cleaned_binary.astype(np.uint8)
        after_pixels = int(self.binary.sum())
        removed_pixels = before_pixels - after_pixels
        removed_percent = (
            round((removed_pixels / before_pixels) * 100, 2)
            if before_pixels > 0
            else 0.0
        )

        self.binary_statistics.update(
            {
                "pixels_before_cleaning": before_pixels,
                "pixels_after_cleaning": after_pixels,
                "removed_pixels": removed_pixels,
                "removed_percent": removed_percent,
                "reduction_percent": removed_percent,
            }
        )

        self.log_processing_step(
            "morphological_cleaning",
            {
                "enabled": True,
                "kernel_size": morphology_config["kernel_size"],
                "opening_iterations": morphology_config["opening_iterations"],
                "closing_iterations": morphology_config["closing_iterations"],
                "pixels_before": before_pixels,
                "pixels_after": after_pixels,
                "removed_pixels": removed_pixels,
                "reduction_percent": removed_percent,
            },
        )

        print(f"Pixeles iniciales : {before_pixels:,}")
        print(f"Pixeles finales   : {after_pixels:,}")
        print(f"Pixeles eliminados: {removed_pixels:,}")
        print(f"Reduccion         : {removed_percent:.2f}%")
        print("Limpieza morfologica completada.")

    def polygonize(self) -> None:
        """Vectoriza la mascara binaria y calcula el conteo de pixeles."""
        print("\nVectorizando prediccion...")

        geometries: List[Dict[str, Any]] = []
        binary_mask = self.binary.astype(bool)

        for geometry, value in shapes(
            self.binary,
            mask=binary_mask,
            transform=self.transform,
        ):
            if value != 1:
                continue

            polygon = shape(geometry)
            polygon_mask = geometry_mask(
                [polygon],
                out_shape=self.binary.shape,
                transform=self.transform,
                invert=True,
            )

            pixel_count = int(
                np.logical_and(
                    polygon_mask,
                    self.binary == 1,
                ).sum()
            )

            geometries.append(
                {
                    "polygon_uuid": f"POLY_{len(geometries) + 1:06d}",
                    "pixel_count": pixel_count,
                    "geometry": polygon,
                }
            )

        self.gdf = gpd.GeoDataFrame(
            geometries,
            geometry="geometry",
            crs=self.crs,
        )

        self.vector_statistics["polygonized_polygons"] = len(self.gdf)

        print(f"Poligonos generados : {len(self.gdf):,}")
        print("Vectorizacion completada correctamente.")

    # ==========================================================
    # SPATIAL PROCESSING ENGINE
    # ==========================================================

    def run_spatial_pipeline(self) -> None:
        """Ejecuta el pipeline espacial sin modificar su secuencia validada."""
        pipeline_start = time.perf_counter()

        print("\n" + "=" * 60)
        print("SPATIAL PROCESSING PIPELINE")
        print("=" * 60)
        print("Etapas:")
        print("  - Remove Small Polygons")

        self.remove_small_polygons()

        print("  - Spatial Dissolve")
        self.project_to_metric_crs()
        self.dissolve_nearby_polygons()

        print("  - Remove Small Holes")
        self.remove_small_holes()

        print("  - Geometry Validation")
        self.validate_geometries()

        print("  - Remove Small Islands")
        self.remove_small_islands()

        print("  - Geometry Simplification")
        self.geometry_simplification()

        print("  - Restore CRS")
        self.restore_geographic_crs()

        pipeline_time = time.perf_counter() - pipeline_start

        print(f"Tiempo total del pipeline : {pipeline_time:.2f} s")
        print("\nPipeline espacial finalizado.")

        dissolve_info = self.processing_log["dissolve"]
        initial_polygons = dissolve_info["before"]
        final_polygons = dissolve_info["after"]
        removed_polygons = dissolve_info["merged"]
        reduction = dissolve_info["reduction_percent"]

        print("\n==================================================")
        print("SPATIAL PROCESSING SUMMARY")
        print("==================================================")
        print(f"Poligonos iniciales : {initial_polygons:,}")
        print(f"Poligonos finales   : {final_polygons:,}")
        print(f"Poligonos fusionados: {removed_polygons:,}")
        print(f"Reduccion           : {reduction:.1f}%")
        print(f"Tiempo total        : {pipeline_time:.2f} s")
        print("\nPipeline espacial finalizado.")
        self.pipeline_time_seconds = round(pipeline_time, 2)

    def remove_small_polygons(self) -> None:
        """Preserva todos los poligonos detectados por el modelo."""
        print("\nPreservando poligonos detectados...")

        polygons_before = len(self.gdf)
        minimum_pixels = self.config["polygon_cleanup"]["minimum_pixels"]

        self.gdf.reset_index(drop=True, inplace=True)
        self.gdf["polygon_id"] = np.arange(1, len(self.gdf) + 1)
        self.gdf["polygon_uuid"] = [
            f"POLY_{index + 1:06d}" for index in range(len(self.gdf))
        ]

        polygons_after = len(self.gdf)
        removed_polygons = polygons_before - polygons_after

        self.vector_statistics.update(
            {
                "polygonized_polygons": self.vector_statistics.get(
                    "polygonized_polygons",
                    polygons_before,
                ),
                "polygons_before": polygons_before,
                "polygons_removed": removed_polygons,
                "polygons_after": polygons_after,
            }
        )

        self.log_processing_step(
            "remove_small_polygons",
            {
                "before": polygons_before,
                "after": polygons_after,
                "removed": removed_polygons,
                "minimum_pixels": minimum_pixels,
                "preserve_all_detections": True,
            },
        )

        print(f"Poligonos iniciales : {polygons_before:,}")
        print(f"Poligonos eliminados: {removed_polygons:,}")
        print(f"Poligonos finales   : {polygons_after:,}")
        print("Detecciones preservadas sin filtrado por tamano.")

    def dissolve_nearby_polygons(self) -> None:
        """Ejecuta el dissolve espacial manteniendo la logica original."""
        dissolve_config = self.config["spatial_dissolve"]

        if not dissolve_config["enabled"]:
            print("\nSpatial Dissolve deshabilitado.")
            return

        print("\nAplicando Spatial Dissolve...")

        before = len(self.gdf)
        print(f"Poligonos iniciales : {before:,}")
        print("Mascara de entrada  : limpia")

        self.gdf = self.perform_spatial_dissolve(self.gdf)

        after = len(self.gdf)
        merged = before - after
        reduction = ((before - after) / before) * 100 if before > 0 else 0.0

        self.log_processing_step(
            "dissolve",
            {
                "enabled": True,
                "distance_m": dissolve_config["distance_m"],
                "before": before,
                "after": after,
                "merged": merged,
                "reduction_percent": round(reduction, 2),
                "input_mask_cleaned": "pixels_after_cleaning" in self.binary_statistics,
                "morphology_removed_pixels": self.binary_statistics.get(
                    "removed_pixels",
                    0,
                ),
            },
        )

        print(f"Poligonos finales   : {after:,}")
        print(f"Reduccion           : {reduction:.1f}%")
        print("Spatial Dissolve completado.")

    def remove_small_holes(self) -> None:
        """Elimina huecos menores al umbral configurado."""
        cleanup_config = self.config["polygon_cleanup"]

        if not cleanup_config["remove_small_holes_enabled"]:
            print("\nRemove Small Holes deshabilitado.")
            return

        print("\nEliminando huecos pequenos...")

        before = len(self.gdf)
        self.gdf, holes_detected, holes_removed = self.perform_remove_small_holes(
            self.gdf
        )
        after = len(self.gdf)
        holes_kept = holes_detected - holes_removed

        self.log_processing_step(
            "remove_small_holes",
            {
                "before": before,
                "after": after,
                "holes_detected": holes_detected,
                "holes_removed": holes_removed,
                "holes_kept": holes_kept,
                "minimum_hole_area_m2": cleanup_config["minimum_hole_area_m2"],
            },
        )

        print(f"Huecos detectados   : {holes_detected:,}")
        if holes_removed == 0:
            print("No fue necesario eliminar huecos.")
        else:
            print("Huecos pequenos eliminados correctamente.")
        print(f"Huecos conservados  : {holes_kept:,}")

    def validate_geometries(self) -> None:
        """Repara geometrias invalidas usando buffer(0)."""
        cleanup_config = self.config["polygon_cleanup"]

        if not cleanup_config["geometry_validation_enabled"]:
            print("\nGeometry Validation deshabilitada.")
            return

        print("\nValidando geometrias...")

        before_invalid = int((~self.gdf.geometry.is_valid).sum())
        repaired_geometries: List[Any] = []
        repaired_count = 0

        for geometry in self.gdf.geometry:
            if not geometry.is_valid:
                geometry = geometry.buffer(0)
                repaired_count += 1
            repaired_geometries.append(geometry)

        self.gdf.geometry = repaired_geometries
        after_invalid = int((~self.gdf.geometry.is_valid).sum())

        self.log_processing_step(
            "geometry_validation",
            {
                "invalid_before": before_invalid,
                "invalid_after": after_invalid,
                "repaired": repaired_count,
            },
        )

        print(f"Geometrias invalidas : {before_invalid}")
        print(f"Geometrias reparadas : {repaired_count}")
        print(f"Geometrias restantes : {after_invalid}")
        print("Validacion geometrica completada.")

    def remove_small_islands(self) -> None:
        """Elimina islas pequenas dentro de multipoligonos."""
        cleanup_config = self.config["polygon_cleanup"]

        if not cleanup_config["remove_small_islands_enabled"]:
            print("\nRemove Small Islands deshabilitado.")
            return

        print("\nEliminando islas pequenas...")

        before = len(self.gdf)
        self.gdf, island_stats = self.perform_remove_small_islands(self.gdf)
        after = len(self.gdf)

        self.log_processing_step(
            "remove_small_islands",
            {
                "before": before,
                "after": after,
                "multipolygons_processed": island_stats["multipolygons_processed"],
                "removed_islands": island_stats["removed_islands"],
                "kept_islands": island_stats["kept_islands"],
                "minimum_area_m2": cleanup_config["minimum_island_area_m2"],
            },
        )

        print(
            f"Multipoligonos procesados : "
            f"{island_stats['multipolygons_processed']}"
        )
        print(f"Islas eliminadas         : {island_stats['removed_islands']}")
        print(f"Islas conservadas        : {island_stats['kept_islands']}")
        print("Remove Small Islands completado.")

    def geometry_simplification(self) -> None:
        """Simplifica geometrias con Douglas-Peucker preservando topologia."""
        cleanup_config = self.config["polygon_cleanup"]

        if not cleanup_config["simplify_enabled"]:
            print("\nGeometry Simplification deshabilitada.")
            return

        print("\nSimplificando geometrias...")

        before_vertices = sum(
            self.count_vertices(geometry) for geometry in self.gdf.geometry
        )

        simplified_geometries: List[Any] = []

        for geometry in self.gdf.geometry:
            if geometry.is_empty:
                simplified_geometries.append(geometry)
                continue

            simplified_geometry = geometry.simplify(
                cleanup_config["simplify_tolerance_m"],
                preserve_topology=True,
            )
            simplified_geometries.append(simplified_geometry)

        self.gdf.geometry = simplified_geometries

        before_polygons = len(self.gdf)
        self.gdf = self.gdf[~self.gdf.geometry.is_empty].copy()
        self.gdf.reset_index(drop=True, inplace=True)
        after_polygons = len(self.gdf)

        after_vertices = sum(
            self.count_vertices(geometry) for geometry in self.gdf.geometry
        )
        removed_vertices = before_vertices - after_vertices
        reduction = (
            (removed_vertices / before_vertices) * 100 if before_vertices > 0 else 0
        )

        self.log_processing_step(
            "geometry_simplification",
            {
                "enabled": True,
                "tolerance_m": cleanup_config["simplify_tolerance_m"],
                "polygons_before": before_polygons,
                "polygons_after": after_polygons,
                "vertices_before": before_vertices,
                "vertices_after": after_vertices,
                "vertices_removed": removed_vertices,
                "vertices_reduction_percent": round(reduction, 2),
            },
        )

        print(f"Tolerancia (metros) : {cleanup_config['simplify_tolerance_m']}")
        print(f"Vertices iniciales  : {before_vertices:,}")
        print(f"Vertices finales    : {after_vertices:,}")
        print(f"Vertices eliminados : {removed_vertices:,}")
        print(f"Reduccion           : {reduction:.1f}%")
        print("Simplificacion completada.")

    # ==========================================================
    # GEOMETRY PROCESSING
    # ==========================================================

    def project_to_metric_crs(self) -> None:
        """Proyecta el GeoDataFrame al CRS metrico UTM detectado."""
        print("\nProyectando a CRS metrico...")

        self.original_crs = self.gdf.crs

        if str(self.gdf.crs) != self.projected_crs:
            self.gdf = self.gdf.to_crs(self.projected_crs)

        print(f"CRS proyectado : {self.projected_crs}")

    def restore_geographic_crs(self) -> None:
        """Restaura el CRS original del vector."""
        print("\nRestaurando CRS geografico...")

        if self.original_crs is not None:
            self.gdf = self.gdf.to_crs(self.original_crs)
            print(f"CRS restaurado : EPSG:{self.gdf.crs.to_epsg()}")

    def perform_remove_small_holes(
        self,
        gdf: gpd.GeoDataFrame,
    ) -> Tuple[gpd.GeoDataFrame, int, int]:
        """Reconstruye poligonos omitiendo huecos pequenos."""
        cleaned_geometries: List[Any] = []
        holes_detected = 0
        holes_removed = 0

        for geometry in gdf.geometry:
            if geometry.is_empty:
                cleaned_geometries.append(geometry)
                continue

            if geometry.geom_type == "Polygon":
                preserved_holes = []

                for interior in geometry.interiors:
                    holes_detected += 1
                    hole_polygon = Polygon(interior)

                    if hole_polygon.area >= self.config["polygon_cleanup"][
                        "minimum_hole_area_m2"
                    ]:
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

        cleaned_gdf = gdf.copy()
        cleaned_gdf.geometry = cleaned_geometries
        cleaned_gdf = cleaned_gdf[~cleaned_gdf.geometry.is_empty]
        cleaned_gdf.reset_index(drop=True, inplace=True)

        return cleaned_gdf, holes_detected, holes_removed

    def perform_remove_small_islands(
        self,
        gdf: gpd.GeoDataFrame,
    ) -> Tuple[gpd.GeoDataFrame, Dict[str, int]]:
        """Elimina islas extremadamente pequenas sin vaciar geometrias validas."""
        cleaned_geometries: List[Any] = []
        minimum_area = self.config["polygon_cleanup"]["minimum_island_area_m2"]
        removed_islands = 0
        kept_islands = 0
        multipolygons_processed = 0

        for geometry in gdf.geometry:
            if geometry.geom_type == "Polygon":
                cleaned_geometries.append(geometry)
                continue

            if geometry.geom_type == "MultiPolygon":
                multipolygons_processed += 1
                parts = list(geometry.geoms)
                large_parts = [
                    part for part in parts if part.area >= minimum_area
                ]

                # Si todas las partes son pequenas, se conserva la geometria
                # completa para no degradar una deteccion fragmentada valida.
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

        cleaned_gdf = gdf.copy()
        cleaned_gdf.geometry = cleaned_geometries

        return cleaned_gdf, {
            "multipolygons_processed": multipolygons_processed,
            "removed_islands": removed_islands,
            "kept_islands": kept_islands,
        }

    def perform_spatial_dissolve(self, gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """Ejecuta el motor de dissolve espacial por buffer positivo/negativo."""
        dissolve_config = self.config["spatial_dissolve"]

        print(f"Distancia de union : {dissolve_config['distance_m']} m")

        buffered = gdf.copy()
        buffered["geometry"] = buffered.geometry.buffer(
            dissolve_config["distance_m"],
            resolution=dissolve_config["buffer_resolution"],
        )

        merged = unary_union(buffered.geometry)

        if isinstance(merged, MultiPolygon):
            geometries = list(merged.geoms)
        else:
            geometries = [merged]

        dissolved = gpd.GeoDataFrame(
            geometry=geometries,
            crs=gdf.crs,
        )

        dissolved["geometry"] = dissolved.geometry.buffer(
            -dissolve_config["distance_m"],
            resolution=dissolve_config["buffer_resolution"],
        )

        dissolved = dissolved[~dissolved.is_empty]
        dissolved = dissolved.reset_index(drop=True)

        return dissolved

    # ==========================================================
    # POLYGON METRICS
    # ==========================================================

    def detect_utm_crs(self) -> None:
        """Detecta el CRS UTM mas adecuado a partir del centro del raster."""
        print("\nDetectando sistema UTM...")

        center_lon = (self.bounds.left + self.bounds.right) / 2
        center_lat = (self.bounds.top + self.bounds.bottom) / 2

        self.utm_zone = math.floor((center_lon + 180) / 6) + 1

        if center_lat >= 0:
            self.projected_crs = f"EPSG:326{self.utm_zone:02d}"
        else:
            self.projected_crs = f"EPSG:327{self.utm_zone:02d}"

        print(f"Centro Longitud : {center_lon:.6f}")
        print(f"Centro Latitud  : {center_lat:.6f}")
        print(f"Zona UTM        : {self.utm_zone}")
        print(f"CRS proyectado  : {self.projected_crs}")

    def calculate_final_attributes(self) -> None:
        """Calcula atributos geometricos y metricas derivadas en CRS proyectado."""
        print("\nCalculando atributos finales...")

        metric_gdf = self.gdf.to_crs(self.projected_crs)
        metric_geometries = metric_gdf.geometry

        self.calculate_area_and_perimeter_attributes(metric_geometries)
        self.calculate_bbox_attributes(metric_geometries)
        self.calculate_spatial_attributes(metric_geometries)
        print("Calculando metricas de forma...")
        self.calculate_shape_metrics(metric_geometries)
        print("Atributos geometricos calculados correctamente.")
        self.update_polygon_metric_statistics()

        self.log_processing_step(
            "calculate_final_attributes",
            {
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
                ]
            },
        )

    # ==========================================================
    # POLYGON QUALITY
    # ==========================================================

    def calculate_geometry_score(self) -> None:
        """Calcula el quality score actual y agrega atributos derivados."""
        quality_config = self.config["quality_score"]

        if not quality_config["enabled"]:
            print("\nShape Score Engine deshabilitado.")
            return

        print("\nCalculando Polygon Quality Index...")

        percentile_context = self.get_quality_percentile_context()
        scores = self.calculate_quality_scores(percentile_context)
        self.gdf["quality_score"] = scores
        self.add_quality_derived_attributes()

        mean_score, median_score = self.get_quality_score_summary()

        self.log_processing_step(
            "calculate_shape_score",
            {
                "enabled": True,
                "mean_quality_score": round(mean_score, 1),
                "median_quality_score": round(median_score, 1),
                "min_quality_score": round(self.gdf["quality_score"].min(), 1),
                "max_quality_score": round(self.gdf["quality_score"].max(), 1),
            },
        )

        print(f"Score promedio    : {mean_score:.1f} / 100")
        print(f"Score mediana     : {median_score:.1f} / 100")
        self.print_quality_statistics()
        print("Polygon Quality Index calculado correctamente.")

    # ==========================================================
    # ATTRIBUTE RECONSTRUCTION
    # ==========================================================

    def rebuild_attributes(self) -> None:
        """Reconstruye identificadores y agrega metadata de produccion."""
        print("\nReconstruyendo atributos...")

        polygon_count = len(self.gdf)
        self.gdf["polygon_id"] = np.arange(1, polygon_count + 1)
        self.gdf["polygon_uuid"] = [
            f"POLY_{index:06d}" for index in range(1, polygon_count + 1)
        ]
        self.gdf["polygon_name"] = [
            f"Cherry_{index:06d}" for index in range(1, polygon_count + 1)
        ]
        self.add_polygon_metadata_attributes()

        self.log_processing_step(
            "rebuild_polygon_attributes",
            {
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
            },
        )

        print(f"Poligonos reconstruidos : {polygon_count:,}")
        print("Atributos reconstruidos correctamente.")

    # ==========================================================
    # EXPORT
    # ==========================================================

    def export_vectors(self) -> None:
        """Exporta las capas vectoriales finales."""
        print("\nExportando capas vectoriales...")

        generated_files: Dict[str, str] = {}
        self.gdf["pipeline_time_seconds"] = round(sum(self.stage_timings.values()), 2)

        for output_path in (VECTOR_GPKG, VECTOR_SHP, VECTOR_GEOJSON):
            if output_path.exists():
                print(f"Reemplazando: {output_path.name}")

        self.gdf.to_file(VECTOR_GPKG, driver="GPKG")
        generated_files["gpkg"] = str(VECTOR_GPKG)
        print("GeoPackage exportado correctamente.")

        self.gdf.to_file(VECTOR_SHP, driver="ESRI Shapefile")
        generated_files["shp"] = str(VECTOR_SHP)
        print("Shapefile exportado correctamente.")

        self.gdf.to_file(VECTOR_GEOJSON, driver="GeoJSON")
        generated_files["geojson"] = str(VECTOR_GEOJSON)
        print("GeoJSON exportado correctamente.")

        self.generated_files = generated_files

        print(f"Entidades exportadas : {len(self.gdf):,}")
        print(f"Formatos generados   : {len(generated_files)}")
        print("\nArchivos generados")

        for file_path in generated_files.values():
            print(f"   - {file_path}")

    # ==========================================================
    # SUMMARY
    # ==========================================================

    def create_summary(self) -> None:
        """Construye el resumen operativo y de calidad del procesamiento."""
        print("\nCreando resumen de vectorizacion...")

        quality_summary = self.get_summary_quality_metrics()
        polygon_summary = self.get_summary_polygon_metrics()
        quality_distribution = self.get_quality_distribution()
        processing_statistics = self.get_processing_statistics()

        self.summary = {
            "framework_version": FRAMEWORK_VERSION,
            "vectorizer_version": VECTORIZER_VERSION,
            "threshold": float(self.threshold),
            "binary_statistics": self.binary_statistics,
            "vector_statistics": self.vector_statistics,
            "processing_log": self.processing_log,
            "generated_files": self.generated_files,
            "prediction_raster": str(self.prediction_file),
            "crs": str(self.crs),
            "coordinate_systems": {
                "original_crs": str(self.crs),
                "projected_crs": self.projected_crs,
                "utm_zone": self.utm_zone,
            },
            "quality_summary": quality_summary,
            "polygon_summary": polygon_summary,
            "quality_distribution": quality_distribution,
            "processing_statistics": processing_statistics,
        }

        print("Resumen creado correctamente.")

    def save_summary_txt(self) -> None:
        """Exporta el resumen en formato TXT."""
        print("\nExportando resumen TXT...")

        with open(VECTORIZATION_SUMMARY_TXT, "w", encoding="utf-8") as file:
            file.write("=" * 60 + "\n")
            file.write("VECTORIZATION SUMMARY\n")
            file.write("=" * 60 + "\n\n")
            file.write(f"Framework Version : {FRAMEWORK_VERSION}\n")
            file.write(f"Vectorizer Version: {VECTORIZER_VERSION}\n")
            file.write(f"Threshold         : {self.threshold:.2f}\n\n")

            file.write("BINARY MASK\n")
            file.write("-" * 40 + "\n")
            for key, value in self.binary_statistics.items():
                file.write(f"{key:20}: {value}\n")

            file.write("\nVECTOR STATISTICS\n")
            file.write("-" * 40 + "\n")
            for key, value in self.vector_statistics.items():
                file.write(f"{key:20}: {value}\n")

            file.write("\nGENERATED FILES\n")
            file.write("-" * 40 + "\n")
            for file_path in self.generated_files.values():
                file.write(f"{file_path}\n")

        print(f"\nResumen TXT exportado:\n{VECTORIZATION_SUMMARY_TXT}")

    def save_summary_json(self) -> None:
        """Exporta el resumen en formato JSON."""
        print("\nExportando resumen JSON...")

        with open(VECTORIZATION_SUMMARY_JSON, "w", encoding="utf-8") as file:
            json.dump(
                self.summary,
                file,
                indent=4,
                ensure_ascii=False,
            )

        print(f"\nResumen JSON exportado:\n{VECTORIZATION_SUMMARY_JSON}")

    # ==========================================================
    # UTILITIES
    # ==========================================================

    def log_processing_step(
        self,
        step_name: str,
        information: Dict[str, Any],
    ) -> None:
        """Registra una etapa completada dentro del processing_log."""
        self.processing_log[step_name] = {
            "status": "completed",
            **information,
        }

    def run_timed_stage(self, stage_name: str, stage_callable: Any) -> None:
        """Ejecuta una etapa y registra su duracion."""
        start_time = time.perf_counter()
        stage_callable()
        self.stage_timings[stage_name] = round(
            time.perf_counter() - start_time,
            2,
        )

    def apply_gentle_morphology(
        self,
        binary_mask: np.ndarray,
        kernel_size: int,
        opening_iterations: int,
        closing_iterations: int,
    ) -> np.ndarray:
        """Aplica opening y closing suaves para remover ruido de 1-2 pixeles."""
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
        """Aplica una erosion binaria 2D con kernel cuadrado."""
        pad = kernel_size // 2
        padded = np.pad(mask, pad, mode="constant", constant_values=False)
        windows = np.lib.stride_tricks.sliding_window_view(
            padded,
            (kernel_size, kernel_size),
        )
        return np.all(windows, axis=(-2, -1))

    def binary_dilate(self, mask: np.ndarray, kernel_size: int) -> np.ndarray:
        """Aplica una dilatacion binaria 2D con kernel cuadrado."""
        pad = kernel_size // 2
        padded = np.pad(mask, pad, mode="constant", constant_values=False)
        windows = np.lib.stride_tricks.sliding_window_view(
            padded,
            (kernel_size, kernel_size),
        )
        return np.any(windows, axis=(-2, -1))

    def run_data_quality_checks(self) -> None:
        """Verifica inconsistencias de datos sin interrumpir el pipeline."""
        print("\nVerificando calidad de datos...")

        warnings_found: List[str] = []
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

        nan_count = int(self.gdf[numeric_columns].isna().sum().sum())
        empty_geometries = int(self.gdf.geometry.is_empty.sum())
        negative_areas = int((self.gdf["area_m2"] < 0).sum())
        negative_perimeters = int((self.gdf["perimeter_m"] < 0).sum())
        quality_out_of_range = int(
            ((self.gdf["quality_score"] < 0) | (self.gdf["quality_score"] > 100)).sum()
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

        self.log_processing_step(
            "data_quality_checks",
            {
                "nan_values": nan_count,
                "empty_geometries": empty_geometries,
                "negative_areas": negative_areas,
                "negative_perimeters": negative_perimeters,
                "quality_score_out_of_range": quality_out_of_range,
                "warnings": warnings_found,
            },
        )

        if warnings_found:
            print("ADVERTENCIAS DE CALIDAD")
            for warning in warnings_found:
                print(f"  - {warning}")
        else:
            print("No se detectaron advertencias de calidad.")

    def get_summary_quality_metrics(self) -> Dict[str, Optional[float]]:
        """Retorna metricas agregadas de quality_score para el resumen."""
        if self.gdf is None or self.gdf.empty or "quality_score" not in self.gdf:
            return {
                "mean_quality_score": None,
                "median_quality_score": None,
                "min_quality_score": None,
                "max_quality_score": None,
            }

        return {
            "mean_quality_score": round(float(self.gdf["quality_score"].mean()), 1),
            "median_quality_score": round(
                float(self.gdf["quality_score"].median()),
                1,
            ),
            "min_quality_score": round(float(self.gdf["quality_score"].min()), 1),
            "max_quality_score": round(float(self.gdf["quality_score"].max()), 1),
        }

    def get_summary_polygon_metrics(self) -> Dict[str, float]:
        """Retorna conteos y areas finales para el resumen JSON."""
        if self.gdf is None or self.gdf.empty:
            return {
                "polygon_count": 0,
                "total_area_m2": 0.0,
                "mean_area_m2": 0.0,
            }

        return {
            "polygon_count": int(len(self.gdf)),
            "total_area_m2": float(self.gdf["area_m2"].sum()),
            "mean_area_m2": float(self.gdf["area_m2"].mean()),
        }

    def get_quality_distribution(self) -> Dict[str, int]:
        """Calcula la distribucion agregada de clases de calidad."""
        if self.gdf is None or self.gdf.empty or "quality_class" not in self.gdf:
            return {
                "excellent": 0,
                "very_good": 0,
                "good": 0,
                "fair": 0,
                "poor": 0,
                "very_poor": 0,
            }

        return {
            "excellent": int((self.gdf["quality_class"] == "Excellent").sum()),
            "very_good": int((self.gdf["quality_class"] == "Very Good").sum()),
            "good": int((self.gdf["quality_class"] == "Good").sum()),
            "fair": int((self.gdf["quality_class"] == "Fair").sum()),
            "poor": int((self.gdf["quality_class"] == "Poor").sum()),
            "very_poor": int((self.gdf["quality_class"] == "Very Poor").sum()),
        }

    def get_processing_statistics(self) -> Dict[str, float]:
        """Consolida tiempos clave para el resumen JSON."""
        pipeline_time = self.total_runtime_seconds or round(
            sum(self.stage_timings.values()),
            2,
        )
        return {
            "pipeline_time": pipeline_time,
            "polygonization_time": self.stage_timings.get("polygonize", 0.0),
            "spatial_time": self.stage_timings.get("run_spatial_pipeline", 0.0),
            "export_time": self.stage_timings.get("export_vectors", 0.0),
            "quality_time": self.stage_timings.get("calculate_geometry_score", 0.0),
        }

    def print_pipeline_quality_report(self) -> None:
        """Imprime un bloque ejecutivo con estadisticas de calidad."""
        quality_summary = self.get_summary_quality_metrics()
        polygon_summary = self.get_summary_polygon_metrics()
        mean_quality = quality_summary.get("mean_quality_score")
        median_quality = quality_summary.get("median_quality_score")

        print("\n==================================================")
        print("PIPELINE QUALITY REPORT")
        print("==================================================")
        print(
            f"Total raster pixels    : "
            f"{self.binary_statistics.get('total_pixels', 0):,}"
        )
        print(
            f"Detected pixels        : "
            f"{self.binary_statistics.get('detected_pixels', 0):,}"
        )
        print(
            f"Detected %             : "
            f"{self.binary_statistics.get('coverage_percent', 0):.2f}%"
        )
        print(f"Polygons               : {len(self.gdf):,}")
        print(
            f"Average polygon size   : "
            f"{self.vector_statistics.get('mean_area_m2', 0.0):,.2f} m2"
        )
        print(
            f"Largest polygon        : "
            f"{self.vector_statistics.get('largest_polygon_m2', 0.0):,.2f} m2"
        )
        print(
            f"Smallest polygon       : "
            f"{self.vector_statistics.get('smallest_polygon_m2', 0.0):,.2f} m2"
        )
        print(
            f"Average Quality Score  : "
            f"{0.0 if mean_quality is None else mean_quality:.1f}"
        )
        print(
            f"Median Quality Score   : "
            f"{0.0 if median_quality is None else median_quality:.1f}"
        )
        print(
            f"Area covered           : "
            f"{polygon_summary.get('total_area_m2', 0.0):,.2f} m2"
        )
        print(
            f"Pipeline execution time: "
            f"{self.get_processing_statistics()['pipeline_time']:.2f} s"
        )

    def print_pipeline_performance(self, total_time: float) -> None:
        """Imprime un resumen final de rendimiento del pipeline."""
        initial_polygons = self.vector_statistics.get(
            "polygonized_polygons",
            self.processing_log.get("remove_small_polygons", {}).get("before", 0),
        )
        final_polygons = len(self.gdf) if self.gdf is not None else 0
        memory_mb = self.get_memory_usage_mb()
        polygons_per_second = (
            final_polygons / total_time if total_time > 0 else 0.0
        )
        pixels_per_second = (
            self.binary_statistics.get("total_pixels", 0) / total_time
            if total_time > 0
            else 0.0
        )
        export_time = self.stage_timings.get("export_vectors", 0.0)
        export_speed = final_polygons / export_time if export_time > 0 else 0.0

        print("\n==================================================")
        print("PIPELINE PERFORMANCE")
        print("==================================================")
        print(
            f"Raster pixels     : "
            f"{self.binary_statistics.get('total_pixels', 0):,}"
        )
        print(
            f"Pixels detectados : "
            f"{self.binary_statistics.get('detected_pixels', 0):,}"
        )
        print(f"Poligonos iniciales : {initial_polygons:,}")
        print(f"Poligonos finales   : {final_polygons:,}")
        print(f"Tiempo total        : {total_time:.2f} s")
        print(f"Polygons / second   : {polygons_per_second:,.2f}")
        print(f"Pixels / second     : {pixels_per_second:,.2f}")
        print(f"Export speed        : {export_speed:,.2f} polygons/s")
        print("Tiempo por etapa")

        for stage_name, duration in self.stage_timings.items():
            print(f"  {stage_name:25}: {duration:.2f} s")

        if memory_mb is not None:
            print(f"Memoria utilizada   : {memory_mb:.2f} MB")

    def get_memory_usage_mb(self) -> Optional[float]:
        """Obtiene memoria residente del proceso actual en Windows."""
        if not hasattr(ctypes, "windll"):
            return None

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(ProcessMemoryCounters)
        process_handle = ctypes.windll.kernel32.GetCurrentProcess()
        success = ctypes.windll.psapi.GetProcessMemoryInfo(
            process_handle,
            ctypes.byref(counters),
            counters.cb,
        )

        if not success:
            return None

        return counters.WorkingSetSize / (1024 * 1024)

    def get_extension_hooks(self) -> Dict[str, str]:
        """Expone puntos de extension futuros sin acoplar nuevos motores hoy."""
        return self.extension_points.copy()

    def calculate_area_and_perimeter_attributes(self, metric_geometries: Any) -> None:
        """Calcula area, perimetro y compacidad en CRS metrico."""
        self.gdf["area_m2"] = metric_geometries.area
        self.gdf["area_ha"] = self.gdf["area_m2"] / M2_TO_HA
        self.gdf["area_km2"] = self.gdf["area_m2"] / 1_000_000
        self.gdf["area_acres"] = self.gdf["area_m2"] * 0.000247105
        self.gdf["perimeter_m"] = metric_geometries.length
        self.gdf["compactness"] = (
            self.gdf["perimeter_m"] ** 2
        ) / self.gdf["area_m2"]

    def calculate_bbox_attributes(self, metric_geometries: Any) -> None:
        """Calcula el bounding box serializado por poligono."""
        metric_bounds = metric_geometries.bounds
        self.gdf["bbox"] = metric_bounds.apply(
            lambda row: (
                f"{row.minx:.2f},"
                f"{row.miny:.2f},"
                f"{row.maxx:.2f},"
                f"{row.maxy:.2f}"
            ),
            axis=1,
        )

    def calculate_spatial_attributes(self, metric_geometries: Any) -> None:
        """Calcula centroides y dimensiones del bounding box en CRS proyectado."""
        metric_bounds = metric_geometries.bounds
        centroids = metric_geometries.centroid
        self.gdf["centroid_x"] = centroids.x
        self.gdf["centroid_y"] = centroids.y
        self.gdf["bbox_width"] = metric_bounds["maxx"] - metric_bounds["minx"]
        self.gdf["bbox_height"] = metric_bounds["maxy"] - metric_bounds["miny"]
        self.gdf["bbox_area"] = self.gdf["bbox_width"] * self.gdf["bbox_height"]

    def calculate_shape_metrics(self, metric_geometries: Any) -> None:
        """Calcula circularidad, rectangularidad y aspect ratio."""
        circularities: List[float] = []
        rectangularities: List[float] = []
        aspect_ratios: List[float] = []

        for geometry in metric_geometries:
            metrics = self.get_geometry_shape_metrics(geometry)
            circularities.append(metrics["circularity"])
            rectangularities.append(metrics["rectangularity"])
            aspect_ratios.append(metrics["aspect_ratio"])

        self.gdf["circularity"] = circularities
        self.gdf["rectangularity"] = rectangularities
        self.gdf["aspect_ratio"] = aspect_ratios

    def get_geometry_shape_metrics(self, geometry: Any) -> Dict[str, float]:
        """Obtiene metricas de forma para una geometria individual."""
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
        aspect_ratio = self.calculate_aspect_ratio(minimum_rotated_rectangle)

        return {
            "circularity": circularity,
            "rectangularity": rectangularity,
            "aspect_ratio": aspect_ratio,
        }

    def calculate_aspect_ratio(self, rotated_rectangle: Any) -> float:
        """Calcula la relacion largo/ancho del rectangulo rotado."""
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

    def update_polygon_metric_statistics(self) -> None:
        """Actualiza estadisticas agregadas de metricas poligonales."""
        self.vector_statistics.update(
            {
                "total_area_ha": float(self.gdf["area_ha"].sum()),
                "total_area_m2": float(self.gdf["area_m2"].sum()),
                "mean_area_ha": float(self.gdf["area_ha"].mean()),
                "mean_area_m2": float(self.gdf["area_m2"].mean()),
                "largest_polygon_ha": float(self.gdf["area_ha"].max()),
                "smallest_polygon_ha": float(self.gdf["area_ha"].min()),
                "largest_polygon_m2": float(self.gdf["area_m2"].max()),
                "smallest_polygon_m2": float(self.gdf["area_m2"].min()),
                "total_perimeter_m": float(self.gdf["perimeter_m"].sum()),
            }
        )

    def add_quality_derived_attributes(self) -> None:
        """Agrega clase, ranking y percentil sin alterar el score base."""
        scores = self.gdf["quality_score"]
        self.gdf["quality_class"] = scores.apply(self.get_quality_class)
        self.gdf["quality_rank"] = (
            scores.rank(method="min", ascending=False).astype(int)
        )

        polygon_count = len(self.gdf)
        if polygon_count <= 1:
            self.gdf["quality_percentile"] = 100.0
            return

        self.gdf["quality_percentile"] = (
            (polygon_count - self.gdf["quality_rank"]) / (polygon_count - 1)
        ) * 100
        self.gdf["quality_percentile"] = self.gdf["quality_percentile"].round(1)

    def get_quality_class(self, score: float) -> str:
        """Clasifica el quality score en categorias legibles de exportacion."""
        if score >= 90:
            return "Excellent"
        if score >= 75:
            return "Very Good"
        if score >= 60:
            return "Good"
        if score >= 45:
            return "Fair"
        if score >= 30:
            return "Poor"
        return "Very Poor"

    def add_polygon_metadata_attributes(self) -> None:
        """Agrega metadata de procesamiento como atributos exportables."""
        self.gdf["processing_date"] = self.processing_date
        self.gdf["framework_version"] = FRAMEWORK_VERSION
        self.gdf["vectorizer_version"] = VECTORIZER_VERSION
        self.gdf["prediction_threshold"] = float(self.threshold)
        self.gdf["utm_zone"] = self.utm_zone
        self.gdf["crs_projected"] = self.projected_crs
        self.gdf["crs_original"] = str(self.original_crs or self.crs)
        self.gdf["pipeline_time_seconds"] = self.pipeline_time_seconds

    def get_quality_percentile_context(self) -> Dict[str, float]:
        """Obtiene percentiles necesarios para el quality score."""
        return {
            "compactness_p05": self.gdf["compactness"].quantile(0.05),
            "compactness_p95": self.gdf["compactness"].quantile(0.95),
            "circularity_p05": self.gdf["circularity"].quantile(0.05),
            "circularity_p95": self.gdf["circularity"].quantile(0.95),
        }

    def calculate_quality_scores(
        self,
        percentile_context: Dict[str, float],
    ) -> List[float]:
        """Calcula el quality score para todos los poligonos."""
        scores: List[float] = []

        for _, row in self.gdf.iterrows():
            scores.append(
                round(
                    self.calculate_single_quality_score(
                        row,
                        percentile_context,
                    ),
                    1,
                )
            )

        return scores

    def calculate_single_quality_score(
        self,
        row: Any,
        percentile_context: Dict[str, float],
    ) -> float:
        """Calcula el quality score de un poligono individual."""
        quality_config = self.config["quality_score"]
        weights = quality_config["weights"]

        area_score = self.calculate_area_score(row["area_m2"])
        compactness_score = self.calculate_compactness_score(
            row["compactness"],
            percentile_context,
        )
        circularity_score = self.calculate_circularity_score(
            row["circularity"],
            percentile_context,
        )
        rectangularity_score = self.calculate_rectangularity_score(
            row["rectangularity"]
        )
        aspect_score = self.calculate_aspect_score(row["aspect_ratio"])

        return (
            (area_score * weights["area"])
            + (compactness_score * weights["compactness"])
            + (circularity_score * weights["circularity"])
            + (rectangularity_score * weights["rectangularity"])
            + (aspect_score * weights["aspect_ratio"])
        ) * 100

    def calculate_area_score(self, area: float) -> float:
        """Calcula el subscore de area."""
        quality_config = self.config["quality_score"]

        if area <= quality_config["min_area_m2"]:
            return 0.0

        if area <= quality_config["ideal_area_m2"]:
            return (
                (area - quality_config["min_area_m2"])
                / (
                    quality_config["ideal_area_m2"]
                    - quality_config["min_area_m2"]
                )
            )

        excess = area / quality_config["ideal_area_m2"]
        return max(0.60, 1 / excess)

    def calculate_compactness_score(
        self,
        compactness: float,
        percentile_context: Dict[str, float],
    ) -> float:
        """Calcula el subscore de compacidad."""
        compactness_p05 = percentile_context["compactness_p05"]
        compactness_p95 = percentile_context["compactness_p95"]

        if compactness <= compactness_p05:
            return 1.0

        if compactness >= compactness_p95:
            return 0.0

        return 1 - (
            (compactness - compactness_p05)
            / (compactness_p95 - compactness_p05)
        )

    def calculate_circularity_score(
        self,
        circularity: float,
        percentile_context: Dict[str, float],
    ) -> float:
        """Calcula el subscore de circularidad."""
        circularity_p05 = percentile_context["circularity_p05"]
        circularity_p95 = percentile_context["circularity_p95"]

        if circularity <= circularity_p05:
            return 0.0

        if circularity >= circularity_p95:
            return 1.0

        return (
            (circularity - circularity_p05)
            / (circularity_p95 - circularity_p05)
        )

    def calculate_rectangularity_score(self, rectangularity: float) -> float:
        """Calcula el subscore de rectangularidad."""
        quality_config = self.config["quality_score"]

        if rectangularity >= quality_config["max_rectangularity"]:
            return 1.0

        if rectangularity <= quality_config["min_rectangularity"]:
            return 0.0

        return (
            (rectangularity - quality_config["min_rectangularity"])
            / (
                quality_config["max_rectangularity"]
                - quality_config["min_rectangularity"]
            )
        )

    def calculate_aspect_score(self, aspect_ratio: float) -> float:
        """Calcula el subscore de aspect ratio."""
        ideal_aspect_ratio = self.config["quality_score"]["ideal_aspect_ratio"]
        difference = abs(aspect_ratio - ideal_aspect_ratio)
        return max(
            0.20,
            1 - (difference / ideal_aspect_ratio),
        )

    def get_quality_score_summary(self) -> Tuple[float, float]:
        """Retorna promedio y mediana del quality score."""
        return (
            self.gdf["quality_score"].mean(),
            self.gdf["quality_score"].median(),
        )

    def print_quality_statistics(self) -> None:
        """Imprime la distribucion del quality_score exportado."""
        print("\nDistribucion del Quality Score")
        print("-" * 40)
        print(self.gdf["quality_score"].describe())
        print("\nPercentiles")

        for percentile in [5, 10, 25, 50, 75, 90, 95]:
            value = self.gdf["quality_score"].quantile(percentile / 100)
            print(f"{percentile:>2}% : {value:.1f}")

    @staticmethod
    def count_vertices(geometry: Any) -> int:
        """Cuenta vertices de poligonos y multipoligonos."""
        if geometry.is_empty:
            return 0

        if geometry.geom_type == "Polygon":
            return len(geometry.exterior.coords) + sum(
                len(interior.coords) for interior in geometry.interiors
            )

        if geometry.geom_type == "MultiPolygon":
            return sum(
                PredictionVectorizer.count_vertices(part)
                for part in geometry.geoms
            )

        return 0


# ==========================================================
# MAIN
# ==========================================================

def main() -> None:
    """Punto de entrada del vectorizador."""
    vectorizer = PredictionVectorizer()
    vectorizer.run()


if __name__ == "__main__":
    main()
