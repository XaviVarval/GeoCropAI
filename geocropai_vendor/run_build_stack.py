"""
Driver para construir el stack de predicción de una región completa vía
Earth Engine (PredictionStackBuilder). La exportación de GeoCropAI es
ASÍNCRONA hacia Google Drive (no hay descarga directa) — este script solo
dispara la tarea y devuelve su task_id; el .tif resultante debe descargarse
manualmente desde Drive antes de correr run_inference.py.

Requiere que config.PREDICTION_STACK_ASSET_ID/PROJECT_ID apunten a un asset
GEE real y accesible (ver "Punto abierto" del plan de integración).
"""

from __future__ import annotations

import json
import sys

from prediction_stack_builder import PredictionStackBuilder


def main() -> int:
    builder = PredictionStackBuilder()
    task = builder.run()

    task_id = getattr(task, "id", None)
    print(json.dumps({"task_id": task_id, "status": "started"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
