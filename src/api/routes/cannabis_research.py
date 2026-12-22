"""Herramientas de anotacion y analisis espectral para investigacion Cannabis.

Este router mantiene contratos y persistencia propios. Solo lee los raster
registrados en Studio; no publica resultados en entrenamiento ni modifica las
capas fuente.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import math
from datetime import date, datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from fastapi.responses import StreamingResponse
from rasterio.features import geometry_mask
from rasterio.windows import Window
from sqlalchemy.orm import Session

from src.api.database import get_db
from src.api.models_orm import (
    CannabisResearchSample,
    CannabisResearchScene,
    StudioLayer,
    StudioProject,
    StudioProjectMember,
    StudioUser,
)
from src.api.studio_auth import current_user

router = APIRouter(prefix="/api/v1/cannabis", tags=["Investigacion Cannabis"])
logger = logging.getLogger(__name__)

INDEXES: dict[str, dict] = {
    "ndvi": {"name": "NDVI", "category": "Vegetacion", "roles": ["nir", "red"], "formula": "(NIR - Rojo) / (NIR + Rojo)", "description": "Vigor vegetal; exploratorio si la radiometria no esta confirmada."},
    "evi": {"name": "EVI", "category": "Vegetacion", "roles": ["nir", "red", "blue"], "formula": "2.5 × (NIR - Rojo) / (NIR + 6×Rojo - 7.5×Azul + 1)", "description": "El factor aditivo requiere reflectancia escalada a 0-1.", "requires_reflectance": True},
    "savi": {"name": "SAVI", "category": "Vegetacion", "roles": ["nir", "red"], "formula": "(NIR - Rojo) / (NIR + Rojo + L) × (1 + L)", "description": "L configurable; por defecto 0.5 y reflectancia 0-1.", "requires_reflectance": True},
    "msavi2": {"name": "MSAVI2", "category": "Vegetacion", "roles": ["nir", "red"], "formula": "(2×NIR + 1 - √((2×NIR + 1)² - 8×(NIR - Rojo))) / 2", "description": "La forma estandar supone reflectancia 0-1.", "requires_reflectance": True},
    "gndvi": {"name": "GNDVI", "category": "Vegetacion", "roles": ["nir", "green"], "formula": "(NIR - Verde) / (NIR + Verde)", "description": "Indice verde normalizado."},
    "arvi": {"name": "ARVI", "category": "Vegetacion", "roles": ["nir", "red", "blue"], "formula": "(NIR - (2×Rojo - Azul)) / (NIR + (2×Rojo - Azul))", "description": "Gamma=1; explorar solo con escala radiometrica conocida."},
    "gci": {"name": "GCI", "category": "Vegetacion", "roles": ["nir", "green"], "formula": "NIR / Verde - 1", "description": "Cociente verde de clorofila."},
    "sipi": {"name": "SIPI", "category": "Vegetacion", "roles": ["nir", "blue", "red"], "formula": "(NIR - Azul) / (NIR - Rojo)", "description": "SIPI variante 2; sensible a offsets y asignacion de bandas."},
    "ndwi_mcfeeters": {"name": "NDWI McFeeters", "category": "Agua", "roles": ["green", "nir"], "formula": "(Verde - NIR) / (Verde + NIR)", "description": "Variante para agua superficial; distinta de NDWI Gao."},
    "ndwi_gao": {"name": "NDWI Gao", "category": "Humedad", "roles": ["nir", "swir1"], "formula": "(NIR - SWIR1) / (NIR + SWIR1)", "description": "Humedad de vegetacion; misma expresion comunmente llamada NDMI."},
    "ndmi": {"name": "NDMI", "category": "Humedad", "roles": ["nir", "swir1"], "formula": "(NIR - SWIR1) / (NIR + SWIR1)", "description": "Humedad de vegetacion; expresion equivalente a NDWI Gao."},
    "mndwi": {"name": "MNDWI", "category": "Agua", "roles": ["green", "swir1"], "formula": "(Verde - SWIR1) / (Verde + SWIR1)", "description": "NDWI modificado."},
    "msi": {"name": "MSI", "category": "Humedad", "roles": ["swir1", "nir"], "formula": "SWIR1 / NIR", "description": "Cociente de estres hidrico; no es normalizado."},
    "bsi": {"name": "BSI", "category": "Suelo", "roles": ["swir1", "red", "nir", "blue"], "formula": "((SWIR1 + Rojo) - (NIR + Azul)) / ((SWIR1 + Rojo) + (NIR + Azul))", "description": "Indice de suelo desnudo."},
    "ndbi": {"name": "NDBI", "category": "Suelo", "roles": ["swir1", "nir"], "formula": "(SWIR1 - NIR) / (SWIR1 + NIR)", "description": "Indice urbano basado en SWIR1 y NIR."},
    "ui": {"name": "UI", "category": "Suelo", "roles": ["swir2", "nir"], "formula": "(SWIR2 - NIR) / (SWIR2 + NIR)", "description": "Variante de indice urbano con SWIR2."},
    "nbr": {"name": "NBR", "category": "Incendios", "roles": ["nir", "swir2"], "formula": "(NIR - SWIR2) / (NIR + SWIR2)", "description": "Indice normalizado de area quemada."},
    "nbr2": {"name": "NBR2", "category": "Incendios", "roles": ["swir1", "swir2"], "formula": "(SWIR1 - SWIR2) / (SWIR1 + SWIR2)", "description": "Variante SWIR."},
    "ndsi": {"name": "NDSI", "category": "Nieve", "roles": ["green", "swir1"], "formula": "(Verde - SWIR1) / (Verde + SWIR1)", "description": "Indice de nieve; misma formula de MNDWI con otra aplicacion."},
    "ndgi": {"name": "NDGI", "category": "Vegetacion", "roles": ["green", "red"], "formula": "(Verde - Rojo) / (Verde + Rojo)", "description": "Variante verde-rojo; verificar definicion para el sensor y estudio."},
}
ROLE_LABELS = {"blue": "Azul", "green": "Verde", "red": "Rojo", "nir": "NIR", "swir1": "SWIR 1", "swir2": "SWIR 2"}
REFLECTANCE_UNITS = {"toa_reflectance", "surface_reflectance"}
SCENE_SENSORS = {"unknown", "worldview2", "worldview3", "fasat_charlie", "other"}
RADIOMETRIC_UNITS = {"unknown", "dn", "radiance", "toa_reflectance", "surface_reflectance"}
LABELS = {"cannabis", "otra_especie", "sin_confirmar"}
VERIFICATION = {"unverified", "field_confirmed", "reference"}
def _authorized_project(db: Session, project_id: int, user: StudioUser) -> StudioProject:
    project = (
        db.query(StudioProject)
        .join(StudioProjectMember, StudioProjectMember.project_id == StudioProject.id)
        .filter(StudioProject.id == project_id, StudioProjectMember.user_id == user.id)
        .first()
    )
    if project is None or "cannabis" not in project.name.casefold():
        raise HTTPException(status_code=404, detail="Proyecto Cannabis no encontrado")
    return project


def _authorized_layer(db: Session, project_id: int, layer_id: int, user: StudioUser) -> StudioLayer:
    _authorized_project(db, project_id, user)
    layer = db.query(StudioLayer).filter(StudioLayer.id == layer_id, StudioLayer.project_id == project_id).first()
    if layer is None or layer.layer_type != "raster":
        raise HTTPException(status_code=404, detail="Raster no encontrado en este proyecto")
    if not Path(layer.storage_path).is_file():
        raise HTTPException(status_code=410, detail="El archivo raster de esta capa no esta disponible")
    return layer


def _scene_view(scene: CannabisResearchScene | None, layer: StudioLayer) -> dict:
    return {
        "layer_id": layer.id,
        "sensor": scene.sensor if scene else "unknown",
        "product_id": scene.product_identifier if scene else "",
        "acquisition_date": scene.acquisition_date.isoformat() if scene and scene.acquisition_date else "",
        "processing_level": scene.processing_level if scene else "",
        "radiometric_unit": scene.radiometric_unit if scene else "unknown",
        "scale_factor": float(scene.scale_factor) if scene else 1.0,
        "additive_offset": float(scene.additive_offset) if scene else 0.0,
        "zero_is_nodata": bool(scene.zero_is_nodata) if scene else False,
        "band_mapping": scene.band_mapping if scene else {},
        "notes": scene.notes if scene else "",
        "source_checksum_sha256": layer.checksum_sha256,
        "updated_at": scene.updated_at.isoformat() if scene and scene.updated_at else None,
    }


def _sample_view(sample: CannabisResearchSample) -> dict:
    return {
        "id": sample.id,
        "project_id": sample.project_id,
        "layer_id": sample.layer_id,
        "class_label": sample.class_label,
        "species_name": sample.species_name,
        "verification_status": sample.verification_status,
        "notes": sample.notes,
        "geometry_pixel": sample.geometry_pixel,
        "source_checksum_sha256": sample.source_checksum_sha256,
        "created_at": sample.created_at.isoformat() if sample.created_at else None,
        "updated_at": sample.updated_at.isoformat() if sample.updated_at else None,
    }


def _validate_geometry(raw: object, width: int, height: int) -> list[list[float]]:
    if not isinstance(raw, list) or len(raw) < 3 or len(raw) > 1000:
        raise HTTPException(status_code=422, detail="Dibuja un poligono de 3 a 1000 vertices")
    points: list[list[float]] = []
    for point in raw:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise HTTPException(status_code=422, detail="Cada vertice debe ser [columna, fila]")
        try:
            x, y = float(point[0]), float(point[1])
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail="Coordenada de pixel invalida") from exc
        if not math.isfinite(x) or not math.isfinite(y) or x < 0 or y < 0 or x > width or y > height:
            raise HTTPException(status_code=422, detail="El poligono debe quedar dentro de la imagen")
        points.append([x, y])
    twice_area = sum(points[i][0] * points[(i + 1) % len(points)][1] - points[(i + 1) % len(points)][0] * points[i][1] for i in range(len(points)))
    if abs(twice_area) < 1.0:
        raise HTTPException(status_code=422, detail="El poligono es demasiado pequeno para cubrir un pixel")
    return points


def _read_dimensions(layer: StudioLayer) -> tuple[int, int, int, list[str], list[float], list[float]]:
    try:
        with rasterio.open(layer.storage_path) as dataset:
            names = [dataset.descriptions[i] or f"Banda {i + 1}" for i in range(dataset.count)]
            return dataset.width, dataset.height, dataset.count, names, list(dataset.scales), list(dataset.offsets)
    except Exception as exc:
        raise HTTPException(status_code=422, detail="No se pudo leer el raster") from exc


def _number(value: object, name: str, minimum: float, maximum: float) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"{name} debe ser numerico") from exc
    if not math.isfinite(result) or result < minimum or result > maximum:
        raise HTTPException(status_code=422, detail=f"{name} fuera del rango permitido")
    return result


@router.get("/projects/{project_id}/samples")
def list_samples(
    project_id: int,
    layer_id: int | None = Query(default=None, ge=1),
    user: StudioUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    _authorized_project(db, project_id, user)
    query = db.query(CannabisResearchSample).filter(CannabisResearchSample.project_id == project_id)
    if layer_id is not None:
        _authorized_layer(db, project_id, layer_id, user)
        query = query.filter(CannabisResearchSample.layer_id == layer_id)
    return [_sample_view(row) for row in query.order_by(CannabisResearchSample.id).limit(5000).all()]


@router.post("/projects/{project_id}/samples", status_code=201)
def create_sample(project_id: int, payload: dict, user: StudioUser = Depends(current_user), db: Session = Depends(get_db)):
    try:
        layer_id = int(payload.get("layer_id"))
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="layer_id requerido") from exc
    layer = _authorized_layer(db, project_id, layer_id, user)
    width, height, count, names, _scales, _offsets = _read_dimensions(layer)
    geometry = _validate_geometry(payload.get("geometry_pixel"), width, height)
    label = str(payload.get("class_label", "sin_confirmar"))
    verification = str(payload.get("verification_status", "unverified"))
    species = str(payload.get("species_name", "")).strip()
    notes = str(payload.get("notes", "")).strip()
    if label not in LABELS or verification not in VERIFICATION or not species or len(species) > 180 or len(notes) > 10000:
        raise HTTPException(status_code=422, detail="Etiqueta, especie, verificacion o notas invalidas")
    if db.query(CannabisResearchSample.id).filter_by(project_id=project_id, layer_id=layer_id).count() >= 1000:
        raise HTTPException(status_code=409, detail="Este raster alcanzo el limite de 1000 poligonos de investigacion")
    sample = CannabisResearchSample(
        project_id=project_id,
        layer_id=layer_id,
        created_by=user.id,
        class_label=label,
        species_name=species,
        verification_status=verification,
        notes=notes,
        geometry_pixel=geometry,
        source_checksum_sha256=layer.checksum_sha256,
        source_metadata_manifest={
            "source_filename": layer.source_filename,
            "source_checksum_sha256": layer.checksum_sha256,
            "width": width,
            "height": height,
            "band_count": count,
            "band_names": names,
            "created_by_user_id": user.id,
        },
    )
    db.add(sample)
    db.commit()
    db.refresh(sample)
    return _sample_view(sample)


@router.patch("/projects/{project_id}/samples/{sample_id}")
def update_sample(project_id: int, sample_id: int, payload: dict, user: StudioUser = Depends(current_user), db: Session = Depends(get_db)):
    _authorized_project(db, project_id, user)
    sample = db.query(CannabisResearchSample).filter(
        CannabisResearchSample.id == sample_id, CannabisResearchSample.project_id == project_id
    ).first()
    if sample is None:
        raise HTTPException(status_code=404, detail="Poligono de investigacion no encontrado")
    _authorized_layer(db, project_id, sample.layer_id, user)
    label = sample.class_label
    verification = sample.verification_status
    species = sample.species_name
    for key, allowed in (("class_label", LABELS), ("verification_status", VERIFICATION)):
        if key in payload:
            value = str(payload[key])
            if value not in allowed:
                raise HTTPException(status_code=422, detail=f"{key} invalido")
            if key == "class_label":
                label = value
            else:
                verification = value
    if "species_name" in payload:
        species = str(payload["species_name"]).strip()
        if not species or len(species) > 180:
            raise HTTPException(status_code=422, detail="Nombre de especie invalido")
    sample.class_label = label
    sample.verification_status = verification
    sample.species_name = species
    if "notes" in payload:
        value = str(payload["notes"]).strip()
        if len(value) > 10000:
            raise HTTPException(status_code=422, detail="Notas demasiado extensas")
        sample.notes = value
    sample.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(sample)
    return _sample_view(sample)


@router.delete("/projects/{project_id}/samples/{sample_id}", status_code=204)
def delete_sample(project_id: int, sample_id: int, user: StudioUser = Depends(current_user), db: Session = Depends(get_db)):
    _authorized_project(db, project_id, user)
    sample = db.query(CannabisResearchSample).filter(
        CannabisResearchSample.id == sample_id, CannabisResearchSample.project_id == project_id
    ).first()
    if sample is None:
        raise HTTPException(status_code=404, detail="Poligono de investigacion no encontrado")
    _authorized_layer(db, project_id, sample.layer_id, user)
    db.delete(sample)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/projects/{project_id}/layers/{layer_id}/index-catalog")
def index_catalog(project_id: int, layer_id: int, user: StudioUser = Depends(current_user), db: Session = Depends(get_db)):
    layer = _authorized_layer(db, project_id, layer_id, user)
    width, height, count, names, scales, offsets = _read_dimensions(layer)
    scene = db.query(CannabisResearchScene).filter_by(project_id=project_id, layer_id=layer_id).first()
    indices = []
    for index_id, definition in INDEXES.items():
        required_count = len(definition["roles"])
        available = count >= required_count
        reason = None if available else f"El raster solo tiene {count} bandas y esta formula requiere mas."
        if definition.get("requires_reflectance") and (scene is None or scene.radiometric_unit not in REFLECTANCE_UNITS):
            available = False
            reason = "Esta formula requiere una unidad de reflectancia declarada en la ficha de escena."
        indices.append({
            "id": index_id,
            **definition,
            "role_labels": {role: ROLE_LABELS[role] for role in definition["roles"]},
            "available": available,
            "reason": reason,
        })
    indices.extend([
        {"id": "dnbr", "name": "dNBR", "category": "Incendios", "roles": ["nir", "swir2"], "role_labels": {"nir": "NIR", "swir2": "SWIR 2"}, "formula": "NBR pre - NBR post", "description": "Requiere dos escenas y una herramienta temporal; aun no disponible.", "available": False, "reason": "Selecciona y registra dos fechas antes de calcular diferencias."},
        {"id": "cmri", "name": "CMRI / arcillas", "category": "Suelo", "roles": ["swir1", "swir2"], "role_labels": {"swir1": "SWIR 1", "swir2": "SWIR 2"}, "formula": "Depende de la definicion publicada", "description": "El acronimo se usa para indices distintos.", "available": False, "reason": "Hace falta elegir una definicion cientifica y su fuente."},
    ])
    tags: dict[str, str | int | float] = {}
    parsed_band_list: list[int] = []
    try:
        with rasterio.open(layer.storage_path) as dataset:
            raw_tags = dataset.tags()
            for key in ("TIFFTAG_IMAGEDESCRIPTION", "TIFFTAG_DATETIME", "TIFFTAG_MINSAMPLEVALUE", "TIFFTAG_MAXSAMPLEVALUE", "TIFFTAG_SOFTWARE"):
                if key in raw_tags:
                    value = raw_tags[key]
                    if len(value) > 1000:
                        value = value[:1000]
                    tags[key] = value
            description = str(tags.get("TIFFTAG_IMAGEDESCRIPTION", ""))
            import re
            match = re.search(r"bandList\s*=\s*\[([^\]]+)\]", description, re.I)
            if match:
                parsed_band_list = [int(value) for value in re.split(r"[;,\s]+", match.group(1)) if value.isdigit()]
    except Exception:
        logger.debug("No se pudieron leer tags TIFF para capa %s", layer_id, exc_info=True)
    return {
        "bands": [{"index": i + 1, "name": names[i]} for i in range(count)],
        "scales": scales,
        "offsets": offsets,
        "indices": indices,
        "raster_metadata": {
            "width": width,
            "height": height,
            "count": count,
            "dtype": str(_raster_dtype(layer.storage_path)),
            "crs": _raster_crs(layer.storage_path),
            "tiff_tags": tags,
            "parsed_band_list": parsed_band_list,
            "sensor_confirmed": False,
            "calibration_confirmed": bool(scene and scene.radiometric_unit in REFLECTANCE_UNITS),
        },
    }


def _raster_dtype(path: str) -> str:
    with rasterio.open(path) as dataset:
        return dataset.dtypes[0] if dataset.count else "unknown"


def _raster_crs(path: str) -> str | None:
    with rasterio.open(path) as dataset:
        return str(dataset.crs) if dataset.crs else None


@router.get("/projects/{project_id}/scenes/{layer_id}")
def get_scene(project_id: int, layer_id: int, user: StudioUser = Depends(current_user), db: Session = Depends(get_db)):
    layer = _authorized_layer(db, project_id, layer_id, user)
    scene = db.query(CannabisResearchScene).filter_by(project_id=project_id, layer_id=layer_id).first()
    return _scene_view(scene, layer)


@router.put("/projects/{project_id}/scenes/{layer_id}")
def put_scene(project_id: int, layer_id: int, payload: dict, user: StudioUser = Depends(current_user), db: Session = Depends(get_db)):
    layer = _authorized_layer(db, project_id, layer_id, user)
    _width, _height, count, _names, _scales, _offsets = _read_dimensions(layer)
    sensor = str(payload.get("sensor", "unknown"))
    unit = str(payload.get("radiometric_unit", "unknown"))
    if sensor not in SCENE_SENSORS or unit not in RADIOMETRIC_UNITS:
        raise HTTPException(status_code=422, detail="Sensor o unidad radiometrica invalida")
    mapping = payload.get("band_mapping", {})
    if not isinstance(mapping, dict):
        raise HTTPException(status_code=422, detail="La asignacion de bandas debe ser un objeto")
    clean_mapping: dict[str, int] = {}
    for role, band in mapping.items():
        if role not in ROLE_LABELS:
            raise HTTPException(status_code=422, detail=f"Rol espectral no admitido: {role}")
        if band is None or str(band).strip() == "":
            continue
        try:
            index = int(band)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=f"Banda invalida para {role}") from exc
        if not 1 <= index <= count:
            raise HTTPException(status_code=422, detail=f"La banda asignada a {role} no existe")
        clean_mapping[role] = index
    if len(set(clean_mapping.values())) != len(clean_mapping):
        raise HTTPException(status_code=422, detail="Asigna bandas distintas a cada rol espectral")
    product = str(payload.get("product_id", "")).strip()
    processing = str(payload.get("processing_level", "")).strip()
    notes = str(payload.get("notes", "")).strip()
    if len(product) > 255 or len(processing) > 80 or len(notes) > 10000:
        raise HTTPException(status_code=422, detail="La ficha de escena supera el largo permitido")
    acquisition = payload.get("acquisition_date") or None
    try:
        acquisition_date = date.fromisoformat(acquisition) if acquisition else None
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="Fecha de adquisicion invalida") from exc
    scale_factor = _number(payload.get("scale_factor", 1), "Factor de escala", -1_000_000, 1_000_000)
    additive_offset = _number(payload.get("additive_offset", 0), "Offset radiometrico", -1_000_000, 1_000_000)
    zero_is_nodata = payload.get("zero_is_nodata", False)
    if not isinstance(zero_is_nodata, bool):
        raise HTTPException(status_code=422, detail="La opcion de tratar ceros como NoData debe ser booleana")
    if unit not in REFLECTANCE_UNITS and (scale_factor != 1 or additive_offset != 0):
        raise HTTPException(status_code=422, detail="Declara reflectancia antes de aplicar factor y offset espectral")
    if scale_factor <= 0:
        raise HTTPException(status_code=422, detail="El factor de escala de reflectancia debe ser mayor que cero")
    scene = db.query(CannabisResearchScene).filter_by(project_id=project_id, layer_id=layer_id).first()
    if scene is None:
        scene = CannabisResearchScene(project_id=project_id, layer_id=layer_id)
        db.add(scene)
    scene.sensor = sensor
    scene.product_identifier = product or None
    scene.acquisition_date = acquisition_date
    scene.processing_level = processing or None
    scene.radiometric_unit = unit
    scene.scale_factor = scale_factor
    scene.additive_offset = additive_offset
    scene.zero_is_nodata = zero_is_nodata
    scene.band_mapping = clean_mapping
    scene.notes = notes
    scene.source_checksum_sha256 = layer.checksum_sha256
    scene.updated_by = user.id
    scene.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(scene)
    return _scene_view(scene, layer)


def _safe_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    result = np.full(np.broadcast_shapes(numerator.shape, denominator.shape), np.nan, dtype="float32")
    np.divide(numerator, denominator, out=result, where=np.isfinite(denominator) & (np.abs(denominator) > 1e-9))
    return result


def _index_values(index_id: str, bands: list[np.ndarray], l_factor: float) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if index_id == "ndvi" or index_id in {"ndwi_gao", "ndmi", "mndwi", "ndwi_mcfeeters", "gndvi", "ndbi", "ui", "nbr", "nbr2", "ndsi", "ndgi"}:
            first, second = bands[0], bands[1]
            if index_id in {"ndwi_mcfeeters", "mndwi", "ndsi", "ndgi"}:
                return _safe_ratio(first - second, first + second)
            return _safe_ratio(first - second, first + second)
        if index_id == "evi":
            nir, red, blue = bands
            return 2.5 * _safe_ratio(nir - red, nir + 6 * red - 7.5 * blue + 1)
        if index_id == "savi":
            nir, red = bands
            return (1 + l_factor) * _safe_ratio(nir - red, nir + red + l_factor)
        if index_id == "msavi2":
            nir, red = bands
            radicand = np.maximum((2 * nir + 1) ** 2 - 8 * (nir - red), 0)
            return (2 * nir + 1 - np.sqrt(radicand)) / 2
        if index_id == "arvi":
            nir, red, blue = bands
            rb = 2 * red - blue
            return _safe_ratio(nir - rb, nir + rb)
        if index_id == "gci":
            nir, green = bands
            return _safe_ratio(nir, green) - 1
        if index_id == "sipi":
            nir, blue, red = bands
            return _safe_ratio(nir - blue, nir - red)
        if index_id == "msi":
            swir, nir = bands
            return _safe_ratio(swir, nir)
        if index_id == "bsi":
            swir, red, nir, blue = bands
            return _safe_ratio((swir + red) - (nir + blue), (swir + red) + (nir + blue))
    raise HTTPException(status_code=422, detail="Indice espectral no disponible")


@lru_cache(maxsize=48)
def _index_display_range(path: str, modified_ns: int, index_id: str, band_indexes: tuple[int, ...], scale: float, offset: float, l_factor: float) -> tuple[float, float]:
    from rasterio.enums import Resampling
    with rasterio.open(path) as dataset:
        values = dataset.read(list(band_indexes), out_shape=(len(band_indexes), min(dataset.height, 512), min(dataset.width, 512)), masked=True, resampling=Resampling.bilinear)
    inputs = [np.asarray(band.astype("float32").filled(np.nan), dtype="float32") * scale + offset for band in values]
    result = _index_values(index_id, inputs, l_factor)
    valid = result[np.isfinite(result)]
    if not valid.size:
        return -1.0, 1.0
    low, high = np.percentile(valid, [2, 98])
    if high - low < 1e-9:
        low, high = float(valid.min()), float(valid.max())
    return float(low), float(high if high - low >= 1e-9 else low + 1.0)


@router.get("/projects/{project_id}/layers/{layer_id}/tiles/{zoom}/{tile_x}/{tile_y}")
def cannabis_raster_tile(
    project_id: int,
    layer_id: int,
    zoom: int,
    tile_x: int,
    tile_y: int,
    bands: str = Query(default="", max_length=80),
    index: str | None = Query(default=None, max_length=40),
    l_factor: float = Query(default=0.5, ge=0, le=1),
    user: StudioUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    layer = _authorized_layer(db, project_id, layer_id, user)
    if not -12 <= zoom <= 5:
        raise HTTPException(status_code=422, detail="Zoom de tesela invalido")
    if tile_x < 0 or tile_y < 0:
        return Response(status_code=204)
    try:
        selected = tuple(int(value.strip()) for value in bands.split(",")) if bands else ()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Bandas invalidas") from exc
    from PIL import Image
    from rasterio.enums import Resampling
    try:
        with rasterio.open(layer.storage_path) as dataset:
            if index:
                definition = INDEXES.get(index)
                if definition is None:
                    raise HTTPException(status_code=422, detail="Indice no reconocido")
                if len(selected) != len(definition["roles"]) or any(value < 1 or value > dataset.count for value in selected):
                    raise HTTPException(status_code=422, detail="Asigna una banda valida a cada rol del indice")
                scene = db.query(CannabisResearchScene).filter_by(project_id=project_id, layer_id=layer_id).first()
                if definition.get("requires_reflectance") and (scene is None or scene.radiometric_unit not in REFLECTANCE_UNITS):
                    raise HTTPException(status_code=422, detail="La formula requiere reflectancia declarada")
                scale = float(scene.scale_factor) if scene else 1.0
                offset = float(scene.additive_offset) if scene else 0.0
            else:
                if len(selected) != 3 or any(value < 1 or value > dataset.count for value in selected):
                    raise HTTPException(status_code=422, detail="Selecciona tres bandas RGB validas")
                scene = None
                scale = 1.0
                offset = 0.0
            span = 256 * (2.0 ** -zoom)
            left, top = tile_x * span, tile_y * span
            if left >= dataset.width or top >= dataset.height:
                return Response(status_code=204)
            pixels = dataset.read(list(selected), window=Window(left, top, span, span), out_shape=(len(selected), 256, 256), masked=True, boundless=True, resampling=Resampling.bilinear)
            modified_ns = Path(layer.storage_path).stat().st_mtime_ns
        if index:
            inputs = [np.asarray(band.astype("float32").filled(np.nan), dtype="float32") * scale + offset for band in pixels]
            values = _index_values(index, inputs, l_factor)
            low, high = _index_display_range(layer.storage_path, modified_ns, index, selected, scale, offset, l_factor)
            normalized = np.clip((values - low) / max(high - low, 1e-9), 0, 1)
            # Continuous brown-white-green palette for exploratory index display.
            red = np.interp(normalized, [0, 0.5, 1], [120, 235, 25]).astype("uint8")
            green = np.interp(normalized, [0, 0.5, 1], [65, 238, 145]).astype("uint8")
            blue = np.interp(normalized, [0, 0.5, 1], [35, 235, 35]).astype("uint8")
            mask = np.any(np.ma.getmaskarray(pixels), axis=0) | ~np.isfinite(values)
            if scene and scene.zero_is_nodata:
                mask |= np.all(np.asarray(pixels.data) == 0, axis=0)
            rgba = np.dstack((red, green, blue, np.where(mask, 0, 255).astype("uint8")))
        else:
            stretch_bands = tuple(selected)
            limits = _rgb_display_range(layer.storage_path, modified_ns, stretch_bands)
            channels = []
            for channel, (low, high) in zip(pixels, limits):
                values = np.nan_to_num(channel.astype("float32").filled(low), nan=low, posinf=high, neginf=low)
                channels.append(np.asarray(np.clip((values - low) / max(high - low, 1e-9) * 255, 0, 255), dtype="uint8"))
            mask = np.any(np.ma.getmaskarray(pixels), axis=0)
            if scene and scene.zero_is_nodata:
                mask |= np.all(np.asarray(pixels.data) == 0, axis=0)
            rgba = np.dstack((*channels, np.where(mask, 0, 255).astype("uint8")))
        buffer = io.BytesIO()
        Image.fromarray(rgba, mode="RGBA").save(buffer, format="PNG")
        return Response(content=buffer.getvalue(), media_type="image/png", headers={"Cache-Control": "private, max-age=300"})
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Error al renderizar tesela de investigacion para capa %s", layer_id)
        raise HTTPException(status_code=422, detail="No se pudo renderizar la tesela") from exc


@lru_cache(maxsize=64)
def _rgb_display_range(path: str, modified_ns: int, band_indexes: tuple[int, ...]) -> tuple[tuple[float, float], ...]:
    from rasterio.enums import Resampling
    with rasterio.open(path) as dataset:
        values = dataset.read(list(band_indexes), out_shape=(len(band_indexes), min(dataset.height, 512), min(dataset.width, 512)), masked=True, resampling=Resampling.bilinear)
    result = []
    for band in values:
        valid = band.compressed()
        valid = valid[np.isfinite(valid)]
        low, high = np.percentile(valid, [2, 98]) if valid.size else (0.0, 1.0)
        result.append((float(low), float(high)))
    return tuple(result)


def _sample_polygon_spectrum(
    dataset,
    points: list[list[float]],
    checksum: str,
    sample_id: int,
    requested: int,
    zero_is_nodata: bool,
) -> tuple[int, np.ndarray, np.ndarray, int]:
    """Return a reproducible sample of spectra and (row, column) pixel positions."""
    x_values = [point[0] for point in points]
    y_values = [point[1] for point in points]
    left, top = max(0, math.floor(min(x_values))), max(0, math.floor(min(y_values)))
    right, bottom = min(dataset.width, math.ceil(max(x_values))), min(dataset.height, math.ceil(max(y_values)))
    seed_bytes = hashlib.sha256(f"{checksum}:{sample_id}:{requested}".encode("utf-8")).digest()[:8]
    seed = int.from_bytes(seed_bytes, byteorder="big", signed=False)
    rng = np.random.default_rng(seed)
    polygon = {"type": "Polygon", "coordinates": [[*points, points[0]]]}
    available = 0
    priorities = np.empty(0, dtype="float64")
    spectra = np.empty((0, dataset.count), dtype="float32")
    coordinates = np.empty((0, 2), dtype="int32")
    block_size = 512

    for row_start in range(top, bottom, block_size):
        row_stop = min(bottom, row_start + block_size)
        for col_start in range(left, right, block_size):
            col_stop = min(right, col_start + block_size)
            window = Window(col_start, row_start, col_stop - col_start, row_stop - row_start)
            inside = geometry_mask(
                [polygon],
                out_shape=(row_stop - row_start, col_stop - col_start),
                transform=Affine.translation(col_start, row_start),
                invert=True,
                all_touched=True,
            )
            if not inside.any():
                continue
            pixels = dataset.read(window=window, masked=True, out_dtype="float32")
            data_cube = np.asarray(pixels.data, dtype="float32")
            valid_cube = ~np.ma.getmaskarray(pixels) & np.isfinite(data_cube)
            valid_region = inside & np.all(valid_cube, axis=0)
            if zero_is_nodata:
                valid_region &= np.any(data_cube != 0, axis=0)
            local_rows, local_cols = np.nonzero(valid_region)
            if not local_rows.size:
                continue

            available += int(local_rows.size)
            chunk_spectra = np.asarray(data_cube[:, local_rows, local_cols].T, dtype="float32")
            chunk_coordinates = np.column_stack((local_rows + row_start, local_cols + col_start)).astype("int32", copy=False)
            chunk_priorities = rng.random(local_rows.size)
            merged_priorities = np.concatenate((priorities, chunk_priorities))
            merged_spectra = np.concatenate((spectra, chunk_spectra), axis=0)
            merged_coordinates = np.concatenate((coordinates, chunk_coordinates), axis=0)
            if merged_priorities.size > requested:
                keep = np.argpartition(merged_priorities, -requested)[-requested:]
                priorities = merged_priorities[keep]
                spectra = merged_spectra[keep]
                coordinates = merged_coordinates[keep]
            else:
                priorities = merged_priorities
                spectra = merged_spectra
                coordinates = merged_coordinates

    return available, spectra, coordinates, seed


def _training_label_issue(sample: CannabisResearchSample) -> str | None:
    if sample.class_label not in {"cannabis", "otra_especie"}:
        return "clase sin confirmar"
    if sample.verification_status not in {"field_confirmed", "reference"}:
        return "verificación pendiente"
    return None


@router.get("/projects/{project_id}/layers/{layer_id}/spectral-signatures.csv")
def export_signatures(
    project_id: int,
    layer_id: int,
    points_per_polygon: int | None = Query(default=None, ge=1, le=10000),
    output_mode: str = Query(default="summary"),
    user: StudioUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    if output_mode not in {"summary", "pixels"}:
        raise HTTPException(status_code=422, detail="output_mode debe ser summary o pixels")
    if output_mode == "pixels" and points_per_polygon is None:
        points_per_polygon = 100
    layer = _authorized_layer(db, project_id, layer_id, user)
    samples = db.query(CannabisResearchSample).filter_by(project_id=project_id, layer_id=layer_id).order_by(CannabisResearchSample.id).limit(1000).all()
    current_samples = [sample for sample in samples if sample.source_checksum_sha256 == layer.checksum_sha256]
    if output_mode == "pixels":
        issues = [(sample.id, _training_label_issue(sample)) for sample in current_samples]
        issues = [(sample_id, issue) for sample_id, issue in issues if issue]
        if issues:
            details = ", ".join(f"#{sample_id}: {issue}" for sample_id, issue in issues[:10])
            raise HTTPException(
                status_code=422,
                detail=f"CSV de píxeles detenido: corrige primero las etiquetas no aptas para entrenamiento ({details}). El CSV resumen sigue disponible para auditoría.",
            )
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    scene = db.query(CannabisResearchScene).filter_by(project_id=project_id, layer_id=layer_id).first()
    with rasterio.open(layer.storage_path) as dataset:
        band_names = [dataset.descriptions[i] or f"Banda {i + 1}" for i in range(dataset.count)]
        total_sampled_pixels = 0
        if output_mode == "pixels":
            base_columns = [
                "sample_id", "project_id", "layer_id", "source_filename", "source_checksum_sha256",
                "pixel_index", "pixel_row", "pixel_column", "class_label", "label_scope", "species_name", "verification_status",
                "available_valid_pixels", "sampled_points_count", "requested_points_per_polygon", "sampling_method", "sampling_seed",
                "sensor", "product_id", "processing_level", "radiometric_unit", "scale_factor", "additive_offset",
                "zero_is_nodata", "acquisition_date", "raster_crs", "raster_transform", "band_mapping_json",
            ]
            roles_by_band: dict[int, list[str]] = {}
            if scene:
                for role, value in scene.band_mapping.items():
                    try:
                        band_index = int(value)
                    except (TypeError, ValueError):
                        continue
                    if 1 <= band_index <= dataset.count:
                        roles_by_band.setdefault(band_index, []).append(role)
            band_columns = []
            for index, name in enumerate(band_names, 1):
                semantic_name = "_".join(sorted(roles_by_band.get(index, [])))
                base_name = semantic_name or name
                safe_name = "".join(char if char.isalnum() or char in "._-" else "_" for char in base_name)[:80]
                band_columns.append(f"band_{index}_{safe_name}_stored")
            writer.writerow([*base_columns, *band_columns])
            for sample in current_samples:
                valid_count, spectra, pixel_coordinates, seed = _sample_polygon_spectrum(
                    dataset,
                    sample.geometry_pixel,
                    sample.source_checksum_sha256,
                    sample.id,
                    points_per_polygon or 100,
                    bool(scene.zero_is_nodata) if scene else False,
                )
                count = int(spectra.shape[0])
                if count == 0:
                    continue
                method = "deterministic_random_without_replacement" if valid_count > (points_per_polygon or 100) else "all_valid_pixels"
                metadata_row: list[object] = [
                    sample.id, project_id, layer_id, layer.source_filename, sample.source_checksum_sha256,
                    sample.class_label, "binary_presence", sample.species_name, sample.verification_status,
                    valid_count, count, points_per_polygon or 100, method, seed,
                    scene.sensor if scene else "unknown", scene.product_identifier if scene else "",
                    scene.processing_level if scene else "", scene.radiometric_unit if scene else "unknown",
                    float(scene.scale_factor) if scene else 1.0, float(scene.additive_offset) if scene else 0.0,
                    bool(scene.zero_is_nodata) if scene else False,
                    scene.acquisition_date.isoformat() if scene and scene.acquisition_date else "",
                    dataset.crs.to_string() if dataset.crs else "", json.dumps(list(dataset.transform)[:6]),
                    json.dumps(scene.band_mapping if scene else {}, ensure_ascii=False, sort_keys=True),
                ]
                for pixel_index, ((pixel_row, pixel_column), spectrum) in enumerate(zip(pixel_coordinates, spectra), 1):
                    writer.writerow([
                        *metadata_row[:5], pixel_index, int(pixel_row), int(pixel_column), *metadata_row[5:],
                        *[float(value) for value in spectrum],
                    ])
                total_sampled_pixels += count
        else:
            base_columns = [
                "sample_id", "project_id", "layer_id", "source_filename", "source_checksum_sha256",
                "class_label", "species_name", "verification_status", "pixel_count",
                "valid_pixel_count_available", "requested_points_per_polygon", "sampled_points_count",
                "sampling_method", "sampling_seed",
                "sensor", "product_id", "processing_level", "radiometric_unit", "scale_factor",
                "additive_offset", "zero_is_nodata", "acquisition_date", "raster_crs",
                "raster_transform", "band_mapping_json", "geometry_pixel_json",
            ]
            columns = list(base_columns)
            for index, name in enumerate(band_names, 1):
                safe_name = "".join(char if char.isalnum() or char in "._-" else "_" for char in name)[:80]
                columns.extend([f"band_{index}_{safe_name}_n", f"band_{index}_{safe_name}_mean_stored", f"band_{index}_{safe_name}_median_stored", f"band_{index}_{safe_name}_std_stored", f"band_{index}_{safe_name}_p10_stored", f"band_{index}_{safe_name}_p90_stored"])
            writer.writerow(columns)
            for sample in current_samples:
                points = sample.geometry_pixel
                sampled_spectra: np.ndarray | None = None
                if points_per_polygon is not None:
                    valid_pixel_count, sampled_spectra, _pixel_coordinates, sampling_seed = _sample_polygon_spectrum(
                        dataset,
                        points,
                        sample.source_checksum_sha256,
                        sample.id,
                        points_per_polygon,
                        bool(scene.zero_is_nodata) if scene else False,
                    )
                    pixel_count = int(sampled_spectra.shape[0])
                    sampling_method = "deterministic_random_without_replacement" if valid_pixel_count > points_per_polygon else "all_valid_pixels"
                else:
                    x_values = [point[0] for point in points]
                    y_values = [point[1] for point in points]
                    left, top = max(0, math.floor(min(x_values))), max(0, math.floor(min(y_values)))
                    right, bottom = min(dataset.width, math.ceil(max(x_values))), min(dataset.height, math.ceil(max(y_values)))
                    if right <= left or bottom <= top:
                        continue
                    window = Window(left, top, right - left, bottom - top)
                    polygon = {"type": "Polygon", "coordinates": [[*points, points[0]]]}
                    inside = geometry_mask([polygon], out_shape=(bottom - top, right - left), transform=Affine.translation(left, top), invert=True, all_touched=True)
                    values = dataset.read(window=window, masked=True, out_dtype="float32")
                    data_cube = np.asarray(values.data, dtype="float32")
                    valid_cube = ~np.ma.getmaskarray(values) & np.isfinite(data_cube)
                    valid_pixels = np.all(valid_cube, axis=0)
                    if scene and scene.zero_is_nodata:
                        valid_pixels &= np.any(data_cube != 0, axis=0)
                    signature_region = inside & valid_pixels
                    valid_pixel_count = int(np.count_nonzero(signature_region))
                    pixel_count = valid_pixel_count
                    sampling_method = "all_valid_pixels"
                    sampling_seed = ""
                row: list[object] = [
                    sample.id, project_id, layer_id, layer.source_filename, sample.source_checksum_sha256,
                    sample.class_label, sample.species_name, sample.verification_status, pixel_count,
                    valid_pixel_count, points_per_polygon if points_per_polygon is not None else "",
                    pixel_count, sampling_method, sampling_seed,
                    scene.sensor if scene else "unknown", scene.product_identifier if scene else "",
                    scene.processing_level if scene else "", scene.radiometric_unit if scene else "unknown",
                    float(scene.scale_factor) if scene else 1.0, float(scene.additive_offset) if scene else 0.0,
                    bool(scene.zero_is_nodata) if scene else False,
                    scene.acquisition_date.isoformat() if scene and scene.acquisition_date else "",
                    dataset.crs.to_string() if dataset.crs else "", json.dumps(list(dataset.transform)[:6]),
                    json.dumps(scene.band_mapping if scene else {}, ensure_ascii=False, sort_keys=True),
                    json.dumps(sample.geometry_pixel, separators=(",", ":")),
                ]
                for band_index in range(dataset.count):
                    if sampled_spectra is not None:
                        selected_values = sampled_spectra[:, band_index]
                    else:
                        band = values[band_index]
                        data = np.asarray(band.data, dtype="float32")
                        valid = signature_region & ~np.ma.getmaskarray(band) & np.isfinite(data)
                        selected_values = data[valid]
                    if selected_values.size:
                        row.extend([int(selected_values.size), float(np.mean(selected_values)), float(np.median(selected_values)), float(np.std(selected_values)), float(np.percentile(selected_values, 10)), float(np.percentile(selected_values, 90))])
                    else:
                        row.extend([0, "", "", "", "", ""])
                writer.writerow(row)
                total_sampled_pixels += pixel_count
        if samples and total_sampled_pixels == 0:
            raise HTTPException(
                status_code=422,
                detail="No hay píxeles válidos dentro de los polígonos de esta capa; revisa la geometría y la cobertura raster.",
            )
    content = "\ufeff" + buffer.getvalue()
    filename = f"cannabis_firmas_layer_{layer_id}_pixeles.csv" if output_mode == "pixels" else f"cannabis_firmas_layer_{layer_id}.csv"
    return StreamingResponse(iter([content]), media_type="text/csv; charset=utf-8", headers={"Content-Disposition": f'attachment; filename="{filename}"'})
