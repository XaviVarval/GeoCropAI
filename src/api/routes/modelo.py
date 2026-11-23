"""
Endpoints del Gestor de Modelos: experimentar con hiperparámetros de distintos
algoritmos (Random Forest, XGBoost, ...) y gestionar checkpoints candidatos
(usado por el tab "🧠 Gestor de Modelos" del dashboard).

Flujo:
  1. GET  /modelo/algoritmos     → algoritmos soportados (para el selector del dashboard).
  2. POST /modelo/entrenar       → entrena con los hiperparámetros y algoritmo dados,
                                    guarda un checkpoint CANDIDATO (no toca
                                    el modelo de producción), devuelve métricas.
  3. GET  /modelo/candidatos     → lista candidatos generados (persistidos en
                                    disco, sobreviven a reinicios del dashboard).
  4. POST /modelo/promover/{id}  → copia un candidato a producción
                                    (models/checkpoints/modelo_cerezo_rf.pkl).

Los candidatos NUNCA reemplazan producción automáticamente — promoverlos es
una decisión explícita del usuario, después de revisar las métricas. Para
métricas más detalladas por consola (incluyendo comparación entre todos los
candidatos + producción), ver `scripts/model_metrics_cli.py`.
"""

import json
import shutil
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import yaml
from fastapi import APIRouter, HTTPException, status
from loguru import logger

from src.api.schemas import EntrenamientoRequest
from src.models.registry import DEFAULT_MODEL_TYPE, MODEL_REGISTRY, available_model_types

router = APIRouter()

CANDIDATES_DIR = Path("models/checkpoints/candidates")
PRODUCTION_MODEL_PATH = Path("models/checkpoints/modelo_cerezo_rf.pkl")
PRODUCTION_SIDECAR_PATH = PRODUCTION_MODEL_PATH.with_suffix(".json")
CONFIG_PATH = "config/model_config.yaml"


@router.get("/algoritmos", summary="Algoritmos de ML soportados por el Gestor de Modelos")
async def listar_algoritmos():
    """Lista de `model_type` disponibles para /modelo/entrenar (ej. dashboard)."""
    return {"disponibles": available_model_types(), "default": DEFAULT_MODEL_TYPE}


@router.get(
    "/hiperparametros/defecto",
    summary="Hiperparámetros por defecto de un algoritmo (config/model_config.yaml)",
)
async def hiperparametros_defecto(model_type: str = DEFAULT_MODEL_TYPE):
    """Valores por defecto para precargar el formulario del dashboard, según algoritmo."""
    if model_type not in MODEL_REGISTRY:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"model_type inválido: '{model_type}'. Disponibles: {available_model_types()}",
        )

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    defaults = dict(config.get("models", {}).get(model_type, {}))
    defaults["model_type"] = model_type
    defaults.setdefault("test_size", config.get("data", {}).get("test_split", 0.30))
    defaults["produccion_existe"] = PRODUCTION_MODEL_PATH.exists()
    return defaults


@router.post("/entrenar", summary="Entrenar un nuevo checkpoint candidato con algoritmo/hiperparámetros custom")
def entrenar_modelo(request: EntrenamientoRequest):
    """
    Entrena el algoritmo elegido (`request.model_type`) con los hiperparámetros
    dados sobre el dataset de la Fase 0
    (data/raw/dataset_cerezo_SECTOR_2_2023_a_2024.csv) y guarda el resultado
    como checkpoint CANDIDATO — el modelo de producción usado por /upload/*
    no se modifica hasta que se llame a /modelo/promover/{id}.

    Nota: corre de forma síncrona (puede tardar decenas de segundos con
    n_estimators alto); FastAPI ejecuta los endpoints `def` en un threadpool,
    así que no bloquea el resto de la API mientras entrena.
    """
    if request.model_type not in MODEL_REGISTRY:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"model_type inválido: '{request.model_type}'. Disponibles: {available_model_types()}",
        )

    from src.models.train import train_model

    candidate_id = f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    candidate_path = CANDIDATES_DIR / f"{candidate_id}.pkl"
    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)

    overrides = request.model_dump(exclude={"nombre", "test_size", "model_type"}, exclude_none=True)

    start = time.time()
    try:
        metrics = train_model(
            model_type=request.model_type,
            config_path=CONFIG_PATH,
            model_output=str(candidate_path),
            test_size=request.test_size,
            **overrides,
        )
    except FileNotFoundError:
        logger.exception("Dataset de entrenamiento no encontrado")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="No se encontró el dataset de entrenamiento en el servidor.",
        )
    except ValueError as exc:
        # Mensaje de validación de negocio (ej. hiperparámetro inválido) — se
        # genera en nuestro propio código, no expone detalle del sistema.
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception:
        logger.exception("Error entrenando checkpoint candidato")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                            detail="Error interno al entrenar el modelo.")

    elapsed_s = round(time.time() - start, 1)

    # feature_importances es grande (50 entradas) y no se necesita para listar
    # candidatos — se guarda en el sidecar completo, pero se recorta en la
    # respuesta a las top 15 para no inflar el payload innecesariamente.
    top_features = sorted(
        metrics.get("feature_importances", {}).items(), key=lambda x: -x[1]
    )[:15]

    sidecar = {
        "candidate_id": candidate_id,
        "nombre": request.nombre or candidate_id,
        "model_type": request.model_type,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": elapsed_s,
        "hyperparams": metrics["hyperparams"],
        "metrics": {
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1_score": metrics["f1_score"],
            "roc_auc": metrics.get("roc_auc"),
            "train_accuracy": metrics["train_accuracy"],
            "confusion_matrix": metrics["confusion_matrix"],
        },
        "top_features": [{"feature": f, "importance": round(float(v), 4)} for f, v in top_features],
        "promoted": False,
    }
    sidecar_path = CANDIDATES_DIR / f"{candidate_id}.json"
    sidecar_path.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")

    logger.info(f"Checkpoint candidato '{candidate_id}' ({request.model_type}) entrenado en {elapsed_s}s "
                f"(F1={metrics['f1_score']:.4f})")

    return sidecar


@router.post(
    "/cargar",
    summary="Importación .pkl deshabilitada por seguridad",
    deprecated=True,
)
def cargar_modelo():
    """La importación de pickles debe pasar por el worker aislado de Studio."""
    raise HTTPException(
        status_code=status.HTTP_410_GONE,
        detail=(
            "La importación directa de .pkl en la API fue deshabilitada. "
            "Usa GeoCrop Studio → Usar un modelo ya entrenado, que convierte "
            "el archivo mediante el servicio aislado model-importer."
        ),
    )


@router.get("/candidatos", summary="Listar checkpoints candidatos generados (todos los algoritmos)")
async def listar_candidatos():
    """Lista todos los candidatos persistidos en disco (sobreviven a reinicios)."""
    if not CANDIDATES_DIR.exists():
        return []

    candidatos = []
    for sidecar_path in sorted(CANDIDATES_DIR.glob("*.json"), reverse=True):
        try:
            data = json.loads(sidecar_path.read_text(encoding="utf-8"))
            data.setdefault("model_type", DEFAULT_MODEL_TYPE)  # compat. candidatos legacy sin este campo
            candidatos.append(data)
        except Exception as exc:
            logger.warning(f"No se pudo leer {sidecar_path}: {exc}")
    return candidatos


@router.post("/promover/{candidate_id}", summary="Promover un candidato a modelo de producción")
async def promover_candidato(candidate_id: str):
    """
    Copia el checkpoint candidato (.pkl + sidecar .json con su metadata) a la
    ruta de producción (models/checkpoints/modelo_cerezo_rf.{pkl,json}), usada
    por /upload/shapefile, /upload/enrich/submit y `scripts/model_metrics_cli.py`.
    Efecto inmediato sobre toda la API,
    independientemente del algoritmo del candidato (Random Forest, XGBoost, ...).
    """
    candidate_path = CANDIDATES_DIR / f"{candidate_id}.pkl"
    sidecar_path = CANDIDATES_DIR / f"{candidate_id}.json"

    if not candidate_path.exists():
        raise HTTPException(status_code=404, detail=f"Candidato '{candidate_id}' no encontrado")

    PRODUCTION_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(candidate_path, PRODUCTION_MODEL_PATH)
    logger.info(f"Candidato '{candidate_id}' promovido a producción ({PRODUCTION_MODEL_PATH}).")

    if sidecar_path.exists():
        try:
            sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
            sidecar["promoted"] = True
            sidecar_path.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
            # Copia también la metadata a producción: permite que
            # scripts/model_metrics_cli.py y el propio dashboard sepan qué
            # algoritmo/hiperparámetros/split de test tiene el modelo en uso.
            shutil.copy2(sidecar_path, PRODUCTION_SIDECAR_PATH)
        except Exception:
            logger.warning(f"No se pudo actualizar/copiar el sidecar de '{candidate_id}'.")

    return {"status": "ok", "candidate_id": candidate_id, "promoted_to": str(PRODUCTION_MODEL_PATH)}

