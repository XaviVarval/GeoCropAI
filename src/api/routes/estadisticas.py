"""
Endpoints para estadísticas agregadas.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Depends
from sqlalchemy import func
from sqlalchemy.orm import Session

from src.api.database import get_db
from src.api.models_orm import Parcela
from src.api.repositories import parcelas_repository

router = APIRouter()

# Mismo sidecar que actualiza POST /modelo/promover/{id} (ver
# src/api/routes/modelo.py) — refleja el algoritmo y las métricas del
# checkpoint realmente en producción, en vez de asumir siempre Random Forest.
PRODUCTION_SIDECAR_PATH = Path("models/checkpoints/modelo_cerezo_rf.json")


def _modelo_activo_info() -> dict:
    """`model_version` + métricas del modelo de producción, si existe sidecar."""
    if not PRODUCTION_SIDECAR_PATH.exists():
        return {"modelo_activo": None, "f1_score": None}
    try:
        sidecar = json.loads(PRODUCTION_SIDECAR_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {"modelo_activo": None, "f1_score": None}
    model_type = sidecar.get("model_type", "random_forest")
    return {
        "modelo_activo": f"{model_type}_gee_v1",
        "f1_score": sidecar.get("metrics", {}).get("f1_score"),
    }


@router.get("/region")
def estadisticas_por_region(db: Session = Depends(get_db)):
    """
    Retorna estadísticas agregadas de detección por región, calculadas
    en tiempo real desde las parcelas persistidas (subidas vía /upload/*).
    """
    regiones = parcelas_repository.region_stats(db)
    for r in regiones:
        r["fecha_actualizacion"] = datetime.now(timezone.utc).isoformat()

    return {
        "regiones": regiones,
        "totales": {
            "total_parcelas": sum(r["total_parcelas"] for r in regiones),
            "parcelas_cerezo": sum(r["parcelas_cerezo"] for r in regiones),
            "superficie_cerezo_ha": round(sum(r["superficie_cerezo_ha"] for r in regiones), 2),
        },
    }


@router.get("/tendencias")
async def tendencias_historicas():
    """
    Retorna tendencias históricas de superficie plantada.

    NOTA: aún no existe una tabla de snapshots históricos por año (cada
    análisis sobrescribe el estado vigente) — se devuelve una serie
    simulada, marcada explícitamente con `"sintetico": true`.
    """
    return {
        "sintetico": True,
        "años": [2019, 2020, 2021, 2022, 2023, 2024],
        "superficie_cerezo_ha": [3200, 3450, 3800, 4100, 4350, 4551.6],
        "crecimiento_anual_pct": [None, 7.8, 10.1, 7.9, 6.1, 4.6],
        "nota": "Serie simulada — pendiente tabla de snapshots históricos",
    }


@router.get("/resumen")
def resumen_general(db: Session = Depends(get_db)):
    """
    Resumen general del sistema de detección, calculado desde las
    parcelas realmente persistidas.
    """
    total = db.query(func.count(Parcela.id)).scalar() or 0
    cerezos = db.query(func.count(Parcela.id)).filter(Parcela.is_cherry.is_(True)).scalar() or 0
    avg_conf = db.query(func.avg(Parcela.confidence)).scalar()
    ultima = db.query(func.max(Parcela.detection_date)).scalar()

    return {
        "ultima_actualizacion": ultima.isoformat() if ultima else None,
        "parcelas_detectadas": int(total),
        "cerezos_detectados": int(cerezos),
        "confidence_promedio": round(float(avg_conf), 4) if avg_conf is not None else None,
        **_modelo_activo_info(),
    }
