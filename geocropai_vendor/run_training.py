"""
Driver de entrenamiento GeoCropAI, pensado para invocarse como subproceso
aislado (cwd=esta carpeta) desde scripts/geocropai_import_model.py en
Proyecto_2. Se ejecuta como script (no se importa desde otro paquete) para
que `import config`/`from config import *` resuelvan siempre al config.py
vendorizado en esta carpeta, sin colisionar con la carpeta config/ de
Proyecto_2 (ver plan de integración).

Entrena con TrainingPipeline() (hiperparámetros certificados de config.py:
XGBoost con reg_lambda/reg_alpha/gamma, optimización real de threshold) e
imprime a stdout un único JSON de una línea con las rutas de los 3 artefactos
crudos (modelo, variables, threshold) y las métricas obtenidas.
"""

from __future__ import annotations

import json
import sys

import config
from training_pipeline import TrainingPipeline


def main() -> int:
    pipeline = TrainingPipeline()
    result = pipeline.run()

    output = {
        "algorithm": result.algorithm,
        "best_threshold": result.best_threshold,
        "metrics_default": result.metrics_default,
        "metrics_optimal": result.metrics_optimal,
        "experiment_id": result.experiment_id,
        "model_id": result.model_id,
        "total_time_seconds": result.total_time_seconds,
        "model_file": str(config.TRAINING_MODEL_FILE),
        "variables_file": str(config.TRAINING_VARIABLES_FILE),
        "threshold_file": str(config.TRAINING_THRESHOLD_FILE),
        "threshold_table_file": str(config.THRESHOLD_TABLE),
    }

    print(json.dumps(output))
    return 0


if __name__ == "__main__":
    sys.exit(main())
