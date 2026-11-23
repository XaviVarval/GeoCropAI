"""
Endpoints para gestión y búsqueda de parcelas detectadas.
"""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from src.api.database import get_db
from src.api.repositories import parcelas_repository
from src.api.schemas import ParcelaResponse

router = APIRouter()


@router.get("/", response_model=list[ParcelaResponse])
def listar_parcelas(
    region: Optional[str] = Query(None, description="Filtrar por región"),
    confidence_min: Optional[float] = Query(None, ge=0, le=1),
    only_cherry: bool = Query(True, description="Solo parcelas de cerezo"),
    limit: int = Query(500, ge=1, le=20000),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
):
    """
    Lista parcelas detectadas con filtros opcionales.

    Las parcelas provienen de análisis reales subidos vía /upload/shapefile
    o /upload/enrich/submit — no hay datos de ejemplo precargados.
    """
    return parcelas_repository.list_parcelas(
        db,
        region=region,
        confidence_min=confidence_min,
        only_cherry=only_cherry,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/geojson",
    summary="Polígonos reales de parcelas como GeoJSON (para dibujarlos en el mapa con sus bordes)",
)
def parcelas_geojson(
    region: Optional[str] = Query(None),
    confidence_min: Optional[float] = Query(None, ge=0, le=1),
    only_cherry: bool = Query(True),
    limit: int = Query(2000, ge=1, le=10000),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
):
    """
    Devuelve un GeoJSON FeatureCollection con la geometría REAL de cada parcela
    (los polígonos tal como venían del shapefile subido — con sus bordes, no solo
    puntos en el centroide). Usado por el dashboard para dibujarlos con
    ``folium.GeoJson`` igual que se ven en QGIS o Google Maps.
    """
    return parcelas_repository.list_parcelas_geojson(
        db,
        region=region,
        confidence_min=confidence_min,
        only_cherry=only_cherry,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/verificacion/geojson",
    summary="Capa de verificación: geometrías ORIGINALES del shapefile (ground truth, no inferencia RF)",
)
def parcelas_verificacion_geojson(
    region: Optional[str] = Query(None),
    only_cherry: bool = Query(False),
    limit: int = Query(5000, ge=1, le=20000),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
):
    """
    Devuelve un GeoJSON FeatureCollection con la "capa de verificación":
    los polígonos tal como vienen declarados en el shapefile subido (columna
    de especie/cultivo, p.ej. "CEREZO"/"VID DE MESA"), independiente de los
    polígonos que infiere el Random Forest. Pensada para dibujarse en el
    dashboard con un color de contraste y compararse visualmente contra la
    capa verde de inferencia.
    """
    return parcelas_repository.list_verificacion_geojson(
        db, region=region, only_cherry=only_cherry, limit=limit, offset=offset,
    )


@router.get("/count", summary="Conteo total de parcelas (para detectar truncamiento de /parcelas/)")
def contar_parcelas(
    region: Optional[str] = Query(None),
    confidence_min: Optional[float] = Query(None, ge=0, le=1),
    only_cherry: bool = Query(True),
    db: Session = Depends(get_db),
):
    total = parcelas_repository.count_parcelas(
        db, region=region, confidence_min=confidence_min, only_cherry=only_cherry
    )
    return {"total": total}


@router.get("/{parcela_id}", response_model=ParcelaResponse)
def obtener_parcela(parcela_id: int, db: Session = Depends(get_db)):
    """Obtiene detalles de una parcela específica."""
    parcela = parcelas_repository.get_parcela(db, parcela_id)
    if parcela is None:
        raise HTTPException(status_code=404, detail="Parcela no encontrada")
    return parcela


@router.get("/{parcela_id}/historial")
def historial_parcela(parcela_id: int, db: Session = Depends(get_db)):
    """
    Obtiene la serie temporal de índices espectrales de una parcela.

    NOTA: aún no existe una tabla de series temporales (cada análisis solo
    guarda el snapshot vigente al momento de subir el shapefile) — se
    devuelve un perfil fenológico simulado, marcado explícitamente con
    `"sintetico": true` para no aparentar ser dato real.
    """
    parcela = parcelas_repository.get_parcela(db, parcela_id)
    if parcela is None:
        raise HTTPException(status_code=404, detail="Parcela no encontrada")

    import numpy as np

    meses = [f"2024-{m:02d}-15" for m in range(1, 13)]
    rng = np.random.default_rng(parcela_id)
    base_ndvi = 0.3 + 0.4 * np.sin(np.linspace(0, 2 * np.pi, 12) - np.pi / 3)
    noise = rng.normal(0, 0.03, 12)

    return {
        "parcela_id": parcela_id,
        "sintetico": True,
        "fechas": meses,
        "indices": {
            "NDVI": (base_ndvi + noise).clip(0, 1).tolist(),
            "NDRE": (base_ndvi * 0.6 + noise * 0.5).clip(0, 1).tolist(),
            "EVI": (base_ndvi * 0.8 + noise * 0.7).clip(0, 1).tolist(),
        },
    }
