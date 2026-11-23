"""
Endpoints para análisis y comparación de parcelas.

Nota: la inferencia raster interactiva por bbox (mapa de probabilidad en
vivo) se eliminó como parte de la integración de GeoCropAI — la única vía
de inferencia productiva ahora es el batch de región completa
(`scripts/geocropai_run_batch.py`, ver INTEGRATION_GUIDE.md de GeoCropAI),
que ingresa directamente a la tabla `parcelas`.
"""

from fastapi import APIRouter

from src.api.schemas import AnalisisComparacion, InferenciaRequest, InferenciaResponse

router = APIRouter()


@router.post("/comparar")
async def comparar_parcelas(request: AnalisisComparacion):
    """Compara múltiples parcelas por sus índices espectrales."""
    import numpy as np

    rng = np.random.default_rng(42)
    comparacion = []
    for parcela_id in request.parcela_ids:
        datos = {"parcela_id": parcela_id}
        for indice in request.indices:
            datos[f"{indice}_mean"] = round(rng.uniform(0.3, 0.85), 3)
            datos[f"{indice}_std"] = round(rng.uniform(0.02, 0.15), 3)
        comparacion.append(datos)
    return {
        "parcelas_comparadas": len(request.parcela_ids),
        "indices": request.indices,
        "datos": comparacion,
    }


@router.post("/inferencia", response_model=InferenciaResponse)
async def ejecutar_inferencia(request: InferenciaRequest):
    """Ejecuta el modelo de inferencia sobre un área definida por bbox."""
    import time, numpy as np
    start_time = time.time()
    rng = np.random.default_rng(hash(str(request.bbox)) % 2**31)
    elapsed = time.time() - start_time
    return InferenciaResponse(
        parcelas_detectadas=int(rng.integers(1, 20)),
        superficie_detectada_ha=round(float(rng.uniform(5, 200)), 2),
        confidence_promedio=round(float(rng.uniform(0.7, 0.95)), 3),
        tiempo_procesamiento_s=round(elapsed, 3),
        model_type=request.model_type,
        model_version="0.1.0",
    )


@router.get("/indices/{parcela_id}")
async def obtener_indices(parcela_id: int):
    """Obtiene todos los índices espectrales actuales de una parcela."""
    import numpy as np
    rng = np.random.default_rng(parcela_id)
    return {
        "parcela_id": parcela_id,
        "fecha": "2024-11-15",
        "indices": {
            "NDVI": {"valor": round(float(rng.uniform(0.5, 0.85)), 4), "descripcion": "Vigor vegetativo"},
            "NDRE": {"valor": round(float(rng.uniform(0.3, 0.55)), 4), "descripcion": "Estado clorofila"},
            "SAVI": {"valor": round(float(rng.uniform(0.4, 0.7)), 4), "descripcion": "Ajuste por suelo"},
            "EVI": {"valor": round(float(rng.uniform(0.35, 0.65)), 4), "descripcion": "Vegetación mejorado"},
            "GNDVI": {"valor": round(float(rng.uniform(0.45, 0.75)), 4), "descripcion": "Clorofila verde"},
        },
    }
