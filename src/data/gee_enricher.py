"""
Enriquecimiento multitemporal de shapefiles mediante Google Earth Engine.

Reemplaza a spectral_enricher.py (Microsoft Planetary Computer, una sola
temporada). Flujo:
  1. Recibe un GeoDataFrame (catastro de parcelas).
  2. Convierte sus geometrías a ee.FeatureCollection ad-hoc (no requiere un
     asset GEE pre-cargado, a diferencia del script de entrenamiento original
     que usaba un asset fijo "SECTOR_2").
  3. Construye 5 composites estacionales Sentinel-2 (inv/pre/flor/ver/oto)
     vía src.data.gee_common.
  4. Agrega cada banda/índice por polígono server-side con reduceRegions
     (no se descargan rásters localmente).
  5. Retorna el GeoDataFrame enriquecido con las 50 columnas de features,
     en el mismo orden de nombres que produjo el entrenamiento (Fase 0).
"""

from __future__ import annotations

from typing import Optional

import geopandas as gpd
import numpy as np
import pandas as pd
from loguru import logger

from src.data.gee_common import build_multitemporal_stack, ensure_initialized


class GEESpectralEnricher:
    """
    Enriquece un GeoDataFrame con features multitemporales Sentinel-2
    calculadas server-side en Google Earth Engine.
    """

    def __init__(
        self,
        date_reference_year: int,
        feature_suffix: str = "23",
        project_id: Optional[str] = None,
    ):
        """
        Args:
            date_reference_year: año real cuyo ciclo agrícola (inv→oto) se consulta
                en Sentinel-2 (debe ser el ciclo completo más reciente disponible
                para inferencia en vivo, p.ej. el año pasado si el otoño del año
                actual aún no concluyó).
            feature_suffix: sufijo de los nombres de columna (p.ej. "23"). DEBE
                coincidir exactamente con el sufijo usado al entrenar el modelo
                (CherryRandomForest.feature_names) — es independiente del año real
                de las imágenes consultadas (ver docstring de
                gee_common.build_multitemporal_stack).
            project_id: proyecto de Google Cloud con Earth Engine habilitado.
                Si es None, se lee de la variable de entorno GEE_PROJECT_ID.
        """
        self.date_reference_year = date_reference_year
        self.feature_suffix = feature_suffix
        self.project_id = project_id

    # ------------------------------------------------------------------
    # Inicialización GEE por operación (ee.Initialize comparte estado global)
    # ------------------------------------------------------------------

    def _ensure_initialized(self):
        ensure_initialized(self.project_id)

    # ------------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------------

    def enrich(
        self, gdf: gpd.GeoDataFrame, progress_cb=None
    ) -> tuple[gpd.GeoDataFrame, dict]:
        """
        Calcula las 50 features multitemporales y las añade al GeoDataFrame.

        Args:
            gdf:         GeoDataFrame de parcelas.
            progress_cb: Callable(msg: str) para reportar progreso (opcional).

        Returns:
            (gdf_enriquecido, metadata)
        """
        def log(msg: str):
            logger.info(msg)
            if progress_cb:
                progress_cb(msg)

        import ee

        self._ensure_initialized()

        log(
            f"Conectado a Google Earth Engine "
            f"(imágenes de {self.date_reference_year}, columnas sufijo '{self.feature_suffix}')"
        )

        gdf_wgs = gdf.to_crs(epsg=4326) if gdf.crs and gdf.crs.to_epsg() != 4326 else gdf.copy()

        log("Construyendo FeatureCollection ad-hoc a partir de las geometrías subidas...")
        fc = ee.FeatureCollection(
            [
                ee.Feature(ee.Geometry(geom.__geo_interface__), {"row_id": idx})
                for idx, geom in zip(gdf_wgs.index, gdf_wgs.geometry)
            ]
        )
        aoi = fc.geometry()

        log("Construyendo composites estacionales (inv/pre/flor/ver/oto)...")
        stack, feature_names = build_multitemporal_stack(
            aoi, self.date_reference_year, feature_suffix=self.feature_suffix
        )

        log("Agregando features por parcela (reduceRegions, server-side)...")
        reduced = stack.reduceRegions(
            collection=fc,
            reducer=ee.Reducer.mean(),
            scale=10,
            tileScale=8,
        )

        features_info = reduced.getInfo()["features"]
        log(f"Features calculadas para {len(features_info)} parcelas.")

        rows = []
        for feat in features_info:
            props = feat["properties"]
            row = {"row_id": props.get("row_id")}
            for name in feature_names:
                row[name] = props.get(name, np.nan)
            rows.append(row)

        stats_df = pd.DataFrame(rows).set_index("row_id").reindex(gdf_wgs.index)

        gdf_out = gdf.copy()
        for col in feature_names:
            gdf_out[col] = stats_df[col].values

        scene_meta = {
            "source": "google-earth-engine",
            "date_reference_year": self.date_reference_year,
            "feature_suffix": self.feature_suffix,
            "feature_names": feature_names,
            "n_features": len(feature_names),
        }

        log(f"Enriquecimiento completado. Columnas añadidas: {len(feature_names)}")
        return gdf_out, scene_meta
