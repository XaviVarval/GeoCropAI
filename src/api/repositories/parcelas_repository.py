"""
Capa de acceso a datos para la tabla `parcelas`.

Mantiene SQLAlchemy fuera de las rutas — las rutas llaman a estas funciones
con una sesión (`Depends(get_db)`) y reciben/entregan tipos simples.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

import geopandas as gpd
import numpy as np
from loguru import logger
from sqlalchemy import Integer, case, func
from sqlalchemy.orm import Session

from src.api.models_orm import Parcela, ParcelaVerificacion
from src.data.chile_regions import normalize_region

_REGION_KEYS = ["region", "nom_region", "región"]
_COMUNA_KEYS = ["comuna", "nom_comuna"]


def _find_attr(attrs: dict, candidates: list[str]) -> Optional[str]:
    lower_map = {str(k).lower(): v for k, v in attrs.items()}
    for cand in candidates:
        v = lower_map.get(cand)
        if v not in (None, ""):
            return str(v)
    return None


def _row_area_ha(geom_wgs84, proj_crs) -> float:
    """Área en hectáreas de una geometría WGS84, reproyectada a un CRS métrico."""
    try:
        gs = gpd.GeoSeries([geom_wgs84], crs="EPSG:4326").to_crs(proj_crs)
        return float(gs.area.iloc[0] / 10_000)
    except Exception:
        return 0.0


def _seasonal_mean(attrs: dict, prefix: str) -> Optional[float]:
    """Promedio de columnas '{prefix}_<estacion><sufijo>' (p.ej. NDVI_inv23, NDVI_flor23, ...)."""
    vals = [
        float(v) for k, v in attrs.items()
        if str(k).startswith(f"{prefix}_") and isinstance(v, (int, float)) and v == v
    ]
    if vals:
        return float(np.mean(vals))
    # Fallback: columna de una sola temporada (p.ej. pipeline legado "NDVI" plano)
    v = attrs.get(prefix)
    if isinstance(v, (int, float)) and v == v:
        return float(v)
    return None


def _extract_features_gee(attrs: dict, gee_feature_columns: Optional[list[str]]) -> Optional[dict]:
    if not gee_feature_columns:
        return None
    present = {c: attrs[c] for c in gee_feature_columns if c in attrs}
    return present or None


def bulk_insert_from_shapefile(
    db: Session,
    gdf: gpd.GeoDataFrame,
    predictions: list[dict],
    model_version: str = "rf_gee_v1",
    gee_feature_columns: Optional[list[str]] = None,
) -> int:
    """
    Inserta una fila en `parcelas` por cada geometría de `gdf` con su predicción
    correspondiente. Best-effort por fila: una geometría inválida no aborta el resto.

    Args:
        gdf: GeoDataFrame de parcelas (con geometría real, no solo centroides).
            Si viene de GEESpectralEnricher, ya incluye las 50 columnas GEE.
        predictions: lista alineada con `gdf` — [{"is_cherry": bool, "confidence": float}, ...]
        model_version: identificador del modelo usado (para auditoría).
        gee_feature_columns: nombres de las columnas GEE a guardar en `features_gee`
            (None si no aplica, p.ej. modo catastro).

    Returns:
        Número de filas insertadas.
    """
    gdf_wgs = gdf.to_crs(epsg=4326) if gdf.crs and gdf.crs.to_epsg() != 4326 else gdf.copy()
    proj_crs = None
    try:
        proj_crs = gdf_wgs.estimate_utm_crs()
    except Exception:
        pass

    from geoalchemy2.shape import from_shape

    inserted = 0
    now = datetime.now(timezone.utc)

    for idx, (_, row) in enumerate(gdf_wgs.iterrows()):
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        try:
            pred = predictions[idx] if idx < len(predictions) else {}
            centroid = geom.centroid

            attrs = {}
            for k, v in row.items():
                if k == "geometry":
                    continue
                if hasattr(v, "item"):
                    v = v.item()
                if isinstance(v, float) and v != v:
                    v = None
                attrs[k] = v

            region = normalize_region(_find_attr(attrs, _REGION_KEYS)) or "Sin región"
            comuna = _find_attr(attrs, _COMUNA_KEYS)
            area_ha = attrs.get("area_ha") or attrs.get("AREA_HA")
            if not isinstance(area_ha, (int, float)) or area_ha <= 0:
                area_ha = _row_area_ha(geom, proj_crs) if proj_crs is not None else 0.0001

            parcela = Parcela(
                region=region,
                comuna=comuna,
                latitude=round(float(centroid.y), 6),
                longitude=round(float(centroid.x), 6),
                area_ha=max(float(area_ha), 0.0001),
                is_cherry=bool(pred.get("is_cherry", False)),
                confidence=float(pred.get("confidence", 0.0)),
                detection_date=now,
                ndvi_mean=_seasonal_mean(attrs, "NDVI"),
                ndre_mean=_seasonal_mean(attrs, "NDRE"),
                model_version=model_version,
                features_gee=_extract_features_gee(attrs, gee_feature_columns),
                geom=from_shape(geom, srid=4326),
            )
            db.add(parcela)
            inserted += 1
        except Exception as exc:
            logger.warning(f"No se pudo persistir la geometría #{idx}: {exc}")
            continue

    if inserted:
        db.commit()
    return inserted


def bulk_insert_polygons(
    db: Session,
    polygons: list[dict],
    model_version: str = "rf_gee_raster_v1",
    region: Optional[str] = None,
) -> int:
    """
    Inserta los polígonos vectorizados desde el raster de probabilidad
    (ver scripts/geocropai_run_batch.py) — cada uno ya trae geometría real
    (no solo centroide) y su confianza promedio.

    Args:
        polygons: [{"geometry": shapely geometry WGS84, "confidence": float,
                    "area_m2": float}, ...]
        model_version: identificador del modelo (distingue estos polígonos
            de los provenientes de shapefiles subidos).
        region: región a asignar a los polígonos del batch.

    Returns:
        Número de filas insertadas.
    """
    from geoalchemy2.shape import from_shape

    inserted = 0
    now = datetime.now(timezone.utc)
    region_value = normalize_region(region) or "Sin región"

    for idx, poly in enumerate(polygons):
        geom = poly.get("geometry")
        if geom is None or geom.is_empty:
            continue
        try:
            centroid = geom.centroid
            area_m2 = poly.get("area_m2")
            area_ha = max(float(area_m2) / 10_000, 0.0001) if area_m2 else 0.0001

            parcela = Parcela(
                region=region_value,
                comuna=None,
                latitude=round(float(centroid.y), 6),
                longitude=round(float(centroid.x), 6),
                area_ha=area_ha,
                is_cherry=True,  # solo se vectorizan regiones >= umbral de probabilidad
                confidence=float(poly.get("confidence", 0.0)),
                detection_date=now,
                model_version=model_version,
                geom=from_shape(geom, srid=4326),
            )
            db.add(parcela)
            inserted += 1
        except Exception as exc:
            logger.warning(f"No se pudo persistir el polígono #{idx}: {exc}")
            continue

    if inserted:
        db.commit()
    return inserted


def bulk_insert_verification(
    db: Session,
    gdf: gpd.GeoDataFrame,
    label_col: Optional[str],
    source_filename: Optional[str] = None,
) -> int:
    """
    Persiste las geometrías ORIGINALES del shapefile subido (ground truth de
    catastro, p.ej. columna ESPECIE con "CEREZO"/"VID DE MESA") en la "capa
    de verificación" (`parcelas_verificacion`) — independiente de `parcelas`,
    que guarda los polígonos inferidos por el Random Forest.

    Best-effort por fila: una geometría inválida no aborta el resto.

    Args:
        gdf: GeoDataFrame tal como se leyó del shapefile (sin enriquecer).
        label_col: nombre de la columna de especie/cultivo (de
            ``ShapefileProcessor.detect_label_column``). Si es ``None`` no
            se inserta nada (no hay ground truth que verificar).
        source_filename: nombre del shapefile/zip de origen, para trazabilidad.

    Returns:
        Número de filas insertadas.
    """
    if label_col is None or gdf.empty:
        return 0

    from geoalchemy2.shape import from_shape
    from src.data.shapefile_processor import ShapefileProcessor, AREA_COLUMN_ALIASES

    processor = ShapefileProcessor()
    gdf_wgs = gdf.to_crs(epsg=4326) if gdf.crs and gdf.crs.to_epsg() != 4326 else gdf.copy()
    proj_crs = None
    try:
        proj_crs = gdf_wgs.estimate_utm_crs()
    except Exception:
        pass

    area_col = processor._find_column(gdf_wgs, AREA_COLUMN_ALIASES)

    inserted = 0
    now = datetime.now(timezone.utc)

    for idx, (_, row) in enumerate(gdf_wgs.iterrows()):
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        try:
            attrs = {}
            for k, v in row.items():
                if k == "geometry":
                    continue
                if hasattr(v, "item"):
                    v = v.item()
                if isinstance(v, float) and v != v:
                    v = None
                attrs[k] = v

            especie = attrs.get(label_col)
            region = normalize_region(_find_attr(attrs, _REGION_KEYS)) or "Sin región"
            comuna = _find_attr(attrs, _COMUNA_KEYS)
            area_ha = attrs.get(area_col) if area_col else None
            if not isinstance(area_ha, (int, float)) or area_ha <= 0:
                area_ha = _row_area_ha(geom, proj_crs) if proj_crs is not None else 0.0001

            parcela = ParcelaVerificacion(
                region=region,
                comuna=comuna,
                especie=str(especie) if especie is not None else None,
                is_cherry=processor.is_cherry(especie),
                area_ha=max(float(area_ha), 0.0001),
                source_filename=source_filename,
                uploaded_at=now,
                geom=from_shape(geom, srid=4326),
            )
            db.add(parcela)
            inserted += 1
        except Exception as exc:
            logger.warning(f"No se pudo persistir la geometría de verificación #{idx}: {exc}")
            continue

    if inserted:
        db.commit()
    return inserted


def list_verificacion_geojson(
    db: Session,
    region: Optional[str] = None,
    only_cherry: bool = False,
    limit: int = 5000,
    offset: int = 0,
) -> dict:
    """
    Devuelve un GeoJSON FeatureCollection con la "capa de verificación":
    las geometrías originales del shapefile (ground truth), tal como se ven
    en QGIS/Google Maps — para contrastar visualmente contra los polígonos
    inferidos por el Random Forest (`/parcelas/geojson`).
    """
    from geoalchemy2.shape import to_shape
    from shapely.geometry import mapping as shapely_mapping

    query = db.query(ParcelaVerificacion)
    if region:
        query = query.filter(ParcelaVerificacion.region == region)
    if only_cherry:
        query = query.filter(ParcelaVerificacion.is_cherry.is_(True))

    rows = (
        query.order_by(ParcelaVerificacion.uploaded_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )

    features = []
    for p in rows:
        if p.geom is None:
            continue
        try:
            geom_shape = to_shape(p.geom)
        except Exception:
            continue

        features.append({
            "type": "Feature",
            "geometry": shapely_mapping(geom_shape),
            "properties": {
                "id": p.id,
                "especie": p.especie,
                "is_cherry": p.is_cherry,
                "area_ha": round(float(p.area_ha), 3),
                "region": p.region,
                "comuna": p.comuna,
                "source_filename": p.source_filename,
            },
        })

    return {"type": "FeatureCollection", "features": features}


def _apply_filters(
    query,
    region: Optional[str] = None,
    confidence_min: Optional[float] = None,
    area_min_ha: Optional[float] = None,
    area_max_ha: Optional[float] = None,
    only_cherry: bool = False,
):
    if region:
        query = query.filter(Parcela.region == region)
    if confidence_min is not None:
        query = query.filter(Parcela.confidence >= confidence_min)
    if area_min_ha is not None:
        query = query.filter(Parcela.area_ha >= area_min_ha)
    if area_max_ha is not None:
        query = query.filter(Parcela.area_ha <= area_max_ha)
    if only_cherry:
        query = query.filter(Parcela.is_cherry.is_(True))
    return query


def list_parcelas(
    db: Session,
    region: Optional[str] = None,
    confidence_min: Optional[float] = None,
    area_min_ha: Optional[float] = None,
    area_max_ha: Optional[float] = None,
    only_cherry: bool = False,
    limit: int = 50,
    offset: int = 0,
) -> list[Parcela]:
    query = _apply_filters(
        db.query(Parcela), region, confidence_min, area_min_ha, area_max_ha, only_cherry
    )
    return (
        query.order_by(Parcela.detection_date.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )


def count_parcelas(
    db: Session,
    region: Optional[str] = None,
    confidence_min: Optional[float] = None,
    area_min_ha: Optional[float] = None,
    area_max_ha: Optional[float] = None,
    only_cherry: bool = False,
) -> int:
    query = _apply_filters(
        db.query(func.count(Parcela.id)), region, confidence_min, area_min_ha, area_max_ha, only_cherry
    )
    return int(query.scalar() or 0)


def list_parcelas_geojson(
    db: Session,
    region: Optional[str] = None,
    confidence_min: Optional[float] = None,
    area_min_ha: Optional[float] = None,
    area_max_ha: Optional[float] = None,
    only_cherry: bool = False,
    limit: int = 5000,
    offset: int = 0,
) -> dict:
    """
    Devuelve un GeoJSON FeatureCollection con los polígonos reales almacenados
    en la columna `geom` (WGS84), tal como venían de los shapefiles originales.

    Los polígonos son los que el usuario ve con bordes en QGIS/Google Maps
    (no puntos en el centroide): la geometría completa de cada parcela.
    """
    from geoalchemy2.shape import to_shape
    from shapely.geometry import mapping as shapely_mapping, Point

    parcelas = _apply_filters(
        db.query(Parcela), region, confidence_min, area_min_ha, area_max_ha, only_cherry
    ).order_by(Parcela.detection_date.desc()).offset(offset).limit(limit).all()

    features = []
    for p in parcelas:
        try:
            if p.geom is not None:
                geom_shape = to_shape(p.geom)
            else:
                geom_shape = Point(p.longitude, p.latitude)
        except Exception:
            geom_shape = Point(p.longitude, p.latitude)

        features.append({
            "type": "Feature",
            "geometry": shapely_mapping(geom_shape),
            "properties": {
                "id": p.id,
                "is_cherry": p.is_cherry,
                "confidence": round(float(p.confidence), 4),
                "area_ha": round(float(p.area_ha), 3),
                "region": p.region,
                "model_version": p.model_version,
            },
        })

    return {"type": "FeatureCollection", "features": features}


def get_parcela(db: Session, parcela_id: int) -> Optional[Parcela]:
    return db.query(Parcela).filter(Parcela.id == parcela_id).first()


def region_stats(db: Session) -> list[dict]:
    """Estadísticas agregadas por región, usadas por /estadisticas/region."""
    rows = (
        db.query(
            Parcela.region,
            func.count(Parcela.id).label("total_parcelas"),
            func.sum(case((Parcela.is_cherry.is_(True), 1), else_=0).cast(Integer)).label("parcelas_cerezo"),
            func.sum(Parcela.area_ha).label("superficie_total_ha"),
            func.avg(Parcela.ndvi_mean).label("ndvi_promedio"),
            func.avg(Parcela.confidence).label("confidence_promedio"),
        )
        .group_by(Parcela.region)
        .all()
    )
    out = []
    for r in rows:
        cherry_area = (
            db.query(func.coalesce(func.sum(Parcela.area_ha), 0.0))
            .filter(Parcela.region == r.region, Parcela.is_cherry.is_(True))
            .scalar()
        )
        out.append({
            "region": r.region,
            "total_parcelas": int(r.total_parcelas or 0),
            "parcelas_cerezo": int(r.parcelas_cerezo or 0),
            "superficie_total_ha": round(float(r.superficie_total_ha or 0.0), 2),
            "superficie_cerezo_ha": round(float(cherry_area or 0.0), 2),
            "ndvi_promedio": round(float(r.ndvi_promedio), 4) if r.ndvi_promedio is not None else None,
            "confidence_promedio": round(float(r.confidence_promedio or 0.0), 4),
        })
    return out
