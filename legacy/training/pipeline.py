"""DEPRECATED

Legacy training orchestrator archived outside ``src/``.

Replaced by: ``src/training_pipeline.py``
Deprecated on: 2026-07-12
Reason: the official training route now runs exclusively through TrainingPipeline v2.
New location: ``legacy/training/pipeline.py``
This module is retained only for historical reference and is not part of the official API.
"""

# ==========================================================
# PIPELINE.PY
# GeoCropAI Framework
# Orquestador principal del entrenamiento
# Release 2.2
# ==========================================================

import warnings
from datetime import datetime

from config import *

try:
    from .evaluation import run_evaluation
    from .threshold import run_threshold
    from .plots import create_all_plots
    from .report import create_report
except ImportError:  # pragma: no cover - compatibility for script execution
    from legacy.training.evaluation import run_evaluation
    from legacy.training.threshold import run_threshold
    from legacy.training.plots import create_all_plots
    from legacy.training.report import create_report

from GeoCropAI.src.dataset import load_dataset
from src.trainer import run_training


_DEPRECATION_WARNING_EMITTED = False


def _warn_deprecated() -> None:
    """Emit a single deprecation warning for the legacy training pipeline."""

    global _DEPRECATION_WARNING_EMITTED
    if _DEPRECATION_WARNING_EMITTED:
        return

    warnings.warn(
        "src.pipeline.py es una ruta legacy temporal. Usa src.geocropai.GeoCropAI "
        "como fachada publica.",
        DeprecationWarning,
        stacklevel=2,
    )
    _DEPRECATION_WARNING_EMITTED = True


# ==========================================================
# CLASE PRINCIPAL
# ==========================================================

class GeoCropAI:

    def __init__(self):
        _warn_deprecated()

        self.start_time = None

    # ======================================================
    # BANNER
    # ======================================================

    def banner(self):

        print("\n" + "=" * 60)

        print(FRAMEWORK_NAME)

        print(f"Versión : {FRAMEWORK_VERSION}")

        print(f"Autor   : {AUTHOR}")

        print(f"Cultivo : {CROP}")

        print("=" * 60)

    # ======================================================
    # ENTRENAMIENTO
    # ======================================================

    def train(self):

        # ---------------------------------------------
        # DATASET
        # ---------------------------------------------

        print("\n[1/4] Cargando dataset...")

        X_train, X_test, y_train, y_test, variables, _ = load_dataset()

        # ---------------------------------------------
        # ENTRENAMIENTO
        # ---------------------------------------------

        print("\n[2/4] Entrenando modelo...")

        modelo, importancia, variables = run_training(
            X_train,
            y_train,
            variables
        )

        # ---------------------------------------------
        # EVALUACIÓN
        # ---------------------------------------------

        print("\nEvaluando modelo...")

        evaluation = run_evaluation(
            modelo,
            X_test,
            y_test
        )

        # ---------------------------------------------
        # THRESHOLD
        # ---------------------------------------------

        print("\n[3/4] Optimizando threshold...")

        mejor, tabla = run_threshold(
            evaluation,
            y_test
        )

        # ---------------------------------------------
        # GRÁFICOS
        # ---------------------------------------------

        print("\n[4/4] Generando gráficos...")

        create_all_plots(
            evaluation,
            tabla
        )

        # ---------------------------------------------
        # REPORTE
        # ---------------------------------------------

        create_report(

            evaluation,

            float(mejor.threshold),

            variables,

            len(X_train),

            len(X_test),

            importancia

        )

        return {

            "modelo": modelo,

            "variables": variables,

            "importancia": importancia,

            "evaluation": evaluation,

            "threshold": mejor,

            "tabla": tabla

        }

    # ======================================================
    # FINALIZAR
    # ======================================================

    def finish(self, resultados):

        tiempo = datetime.now() - self.start_time

        print("\n" + "=" * 60)

        print("ENTRENAMIENTO FINALIZADO")

        print("=" * 60)

        print(f"Modelo              : {TRAINING_MODEL_FILE.name}")

        print(
            f"Threshold óptimo    : "
            f"{resultados['threshold'].threshold:.2f}"
        )

        print(
            f"Accuracy            : "
            f"{resultados['threshold'].accuracy:.4f}"
        )

        print(
            f"Precision           : "
            f"{resultados['threshold'].precision:.4f}"
        )

        print(
            f"Recall              : "
            f"{resultados['threshold'].recall:.4f}"
        )

        print(
            f"F1 Score            : "
            f"{resultados['threshold'].f1:.4f}"
        )

        print(
            f"Specificity         : "
            f"{resultados['threshold'].specificity:.4f}"
        )

        print(
            f"Sensitivity         : "
            f"{resultados['threshold'].sensitivity:.4f}"
        )

        print(
            f"Variables           : "
            f"{len(resultados['variables'])}"
        )

        print(f"Tiempo total        : {tiempo}")

        print(f"Algoritmo           : {TRAINING_ALGORITHM}")

        print(f"Modelo              : {TRAINING_MODEL_FILE.name}")

        print("=" * 60)
        
    # ======================================================
    # EJECUCIÓN COMPLETA
    # ======================================================

    def run(self):

        self.start_time = datetime.now()

        self.banner()

        resultados = self.train()

        self.finish(resultados)
