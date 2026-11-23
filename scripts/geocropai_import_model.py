"""
Entrena el modelo certificado de GeoCropAI (XGBoost, hiperparámetros
completos con reg_lambda/reg_alpha/gamma, threshold optimizado por barrido
F1) invocando `geocropai_vendor/run_training.py` como subproceso aislado, y
lo registra como checkpoint CANDIDATO de Proyecto_2 — mismo contrato que
`POST /modelo/entrenar` (src/api/routes/modelo.py): no toca el modelo de
producción, la promoción sigue siendo una decisión manual vía
`POST /modelo/promover/{candidate_id}`.

GeoCropAI se ejecuta siempre como subproceso (cwd=geocropai_vendor/) para
que `from config import *` resuelva a su config.py vendorizado sin colisionar
con la carpeta config/ de Proyecto_2 (ver INTEGRATION_GUIDE.md y el plan de
integración).

Uso:
    python -m scripts.geocropai_import_model
    python -m scripts.geocropai_import_model --nombre "geocropai_xgboost_v1"
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

VENDOR_DIR = Path(__file__).resolve().parent.parent / "geocropai_vendor"
CANDIDATES_DIR = Path("models/checkpoints/candidates")


def _sanitize_for_json(value):
    """
    XGBClassifier.get_params() trae `missing=nan` por defecto; FastAPI
    serializa las respuestas con allow_nan=False (Starlette), así que un NaN
    en el sidecar JSON rompe GET /modelo/candidatos con 500. Se reemplaza
    cualquier float no finito por None antes de guardar.
    """
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _sanitize_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_for_json(v) for v in value]
    return value


def _parse_last_json_line(stdout: str) -> dict:
    """
    GeoCropAI usa `print()` para parte de su logging (ver DatasetBuilder.py),
    así que stdout puede traer líneas de progreso además del JSON final.
    Se busca desde el final la última línea que parsee como JSON.
    """
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    raise RuntimeError(f"No se encontró una línea JSON válida en la salida:\n{stdout}")


def run_geocropai_training() -> dict:
    proc = subprocess.run(
        [sys.executable, "run_training.py"],
        cwd=str(VENDOR_DIR),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"run_training.py falló (código {proc.returncode}).\n"
            f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
        )
    return _parse_last_json_line(proc.stdout)


def _load_expected_feature_names(dataset_path: str) -> list[str]:
    """Mismo criterio de columnas-no-feature que src/models/train.py."""
    import pandas as pd

    from src.models.train import NON_FEATURE_COLUMNS

    df = pd.read_csv(dataset_path, nrows=1)
    columnas_eliminar = [c for c in NON_FEATURE_COLUMNS if c in df.columns and c != "clase"]
    return [c for c in df.columns if c not in columnas_eliminar and c != "clase"]


def import_as_candidate(training_result: dict, nombre: str | None) -> dict:
    from src.models.train import DEFAULT_DATASET_PATH
    from src.models.xgboost_model import XGBoostCherryModel

    with open(training_result["model_file"], "rb") as f:
        raw_model = pickle.load(f)
    with open(training_result["variables_file"], "rb") as f:
        variables: list[str] = pickle.load(f)
    with open(training_result["threshold_file"], "rb") as f:
        optimal_threshold: float = pickle.load(f)

    expected_features = set(_load_expected_feature_names(DEFAULT_DATASET_PATH))
    missing = set(variables) - expected_features
    if missing:
        raise ValueError(
            f"El modelo GeoCropAI espera {len(missing)} features que no están "
            f"en el dataset de Proyecto_2 ({DEFAULT_DATASET_PATH}): {sorted(missing)[:5]}..."
        )

    # Construcción de bajo nivel (igual que BaseCherryModel.load()): NO pasar
    # por _build_estimator(), el estimador ya viene entrenado por GeoCropAI.
    model = XGBoostCherryModel.__new__(XGBoostCherryModel)
    model.model = raw_model
    model.feature_names = list(variables)
    model.is_fitted = True
    model.hyperparams = dict(raw_model.get_params()) if hasattr(raw_model, "get_params") else {}
    model.trained_at = datetime.now(timezone.utc).isoformat()

    candidate_id = f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    candidate_path = CANDIDATES_DIR / f"{candidate_id}.pkl"
    model.save(candidate_path)

    # IMPORTANTE: no se re-evalúa con src.models.train.evaluate_model() sobre
    # el dataset de Proyecto_2 — ese dataset (dataset_cerezo_SECTOR_2_2023_a_2024.csv,
    # ~28k filas) es un subconjunto/solapa con el dataset ampliado con el que
    # GeoCropAI entrenó (SECTOR_2_MOD_XGBOOST.csv, ~53k filas), así que un
    # split aleatorio nuevo filtraría filas ya vistas en entrenamiento
    # (fuga de datos, métricas infladas). Se reportan las métricas que ya
    # calculó GeoCropAI sobre SU PROPIO split de test real (nunca visto en
    # entrenamiento) — `metrics_optimal` de TrainingPipeline.run().
    geocropai_metrics = training_result.get("metrics_optimal") or {}

    top_features = sorted(model.get_feature_importances().items(), key=lambda x: -x[1])[:15]

    sidecar = {
        "candidate_id": candidate_id,
        "nombre": nombre or f"geocropai_{candidate_id}",
        "model_type": model.model_type,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": training_result.get("total_time_seconds"),
        "importado": True,
        "origen": "geocropai_training_pipeline",
        "hyperparams": _sanitize_for_json(model.hyperparams),
        "optimal_threshold": optimal_threshold,
        "metrics_origen": "geocropai_held_out_split",
        "metrics": _sanitize_for_json({
            "accuracy": geocropai_metrics.get("accuracy"),
            "precision": geocropai_metrics.get("precision"),
            "recall": geocropai_metrics.get("recall"),
            "f1_score": geocropai_metrics.get("f1", geocropai_metrics.get("f1_score")),
            "roc_auc": geocropai_metrics.get("roc_auc"),
            "train_accuracy": None,
            "confusion_matrix": geocropai_metrics.get("confusion_matrix"),
        }),
        "top_features": [{"feature": f, "importance": round(float(v), 4)} for f, v in top_features],
        "promoted": False,
    }
    sidecar_path = CANDIDATES_DIR / f"{candidate_id}.json"
    sidecar_path.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")

    return sidecar


def main() -> int:
    parser = argparse.ArgumentParser(description="Importar modelo certificado GeoCropAI como candidato")
    parser.add_argument("--nombre", default=None, help="Nombre visible del candidato en el dashboard")
    args = parser.parse_args()

    print(f"Entrenando con GeoCropAI (subproceso, cwd={VENDOR_DIR})...")
    training_result = run_geocropai_training()
    print(f"Entrenamiento GeoCropAI completo. Threshold óptimo: {training_result.get('best_threshold')}")

    sidecar = import_as_candidate(training_result, args.nombre)

    f1 = sidecar["metrics"].get("f1_score")
    f1_str = f"{f1:.4f}" if f1 is not None else "N/D"
    print(
        f"\nCandidato '{sidecar['candidate_id']}' creado "
        f"(F1={f1_str}, threshold_optimo={sidecar['optimal_threshold']:.3f}).\n"
        f"Revísalo en GET /modelo/candidatos y promuévelo con "
        f"POST /modelo/promover/{sidecar['candidate_id']} si corresponde."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
