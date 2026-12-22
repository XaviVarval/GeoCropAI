"""DEPRECATED

Legacy training report generator archived outside ``src/``.

Replaced by: ``src/training_report_engine.py``
Deprecated on: 2026-07-12
Reason: training reporting now lives in the dedicated modern TXT/JSON report engine.
New location: ``legacy/training/report.py``
This module is retained only for historical reference and is not part of the official API.
"""

# ==========================================================
# REPORT.PY
# GeoCropAI Framework
# Generación automática del reporte del modelo
# Release 2.2
# ==========================================================

import warnings
from datetime import datetime

from config import *


_DEPRECATION_WARNING_EMITTED = False


def _warn_deprecated() -> None:
    """Emit a single deprecation warning for the legacy report module."""

    global _DEPRECATION_WARNING_EMITTED
    if _DEPRECATION_WARNING_EMITTED:
        return

    warnings.warn(
        "src.report.py es legacy temporal y se conserva por compatibilidad con "
        "src.pipeline.py.",
        DeprecationWarning,
        stacklevel=2,
    )
    _DEPRECATION_WARNING_EMITTED = True


# ==========================================================
# CREAR REPORTE
# ==========================================================

def create_report(

    evaluation,

    best_threshold,

    variables,

    train_size,

    test_size,

    importance

):
    _warn_deprecated()

    print("\n" + "=" * 60)
    print("GENERANDO REPORTE")
    print("=" * 60)

    now = datetime.now().strftime(DATETIME_FORMAT)

    with open(REPORT_FILE, "w", encoding="utf-8") as report:

        report.write("=" * 60 + "\n")
        report.write("GeoCropAI Framework\n")
        report.write("=" * 60 + "\n\n")

        report.write("INFORMACIÓN GENERAL\n")
        report.write("-" * 60 + "\n")

        report.write(f"Proyecto           : {PROJECT_NAME}\n")
        report.write(f"Versión            : {FRAMEWORK_VERSION}\n")
        report.write(f"Autor              : {AUTHOR}\n")
        report.write(f"Cultivo            : {CROP}\n")
        report.write(f"Institución        : {INSTITUTION}\n")
        report.write(f"Fecha              : {now}\n\n")

        report.write("MODELO\n")
        report.write("-" * 60 + "\n")

        report.write(f"Algoritmo          : {MODEL_NAME}\n")
        report.write(f"Threshold óptimo   : {best_threshold:.2f}\n\n")

        report.write("MÉTRICAS\n")
        report.write("-" * 60 + "\n")

        report.write(f"Accuracy           : {evaluation['accuracy']:.4f}\n")
        report.write(f"Precision          : {evaluation['precision']:.4f}\n")
        report.write(f"Recall             : {evaluation['recall']:.4f}\n")
        report.write(f"F1 Score           : {evaluation['f1']:.4f}\n")
        report.write(f"AUC ROC            : {evaluation['auc']:.4f}\n")
        report.write(f"Specificity        : {evaluation['specificity']:.4f}\n")
        report.write(f"Sensitivity        : {evaluation['sensitivity']:.4f}\n\n")

        report.write("DATASET\n")
        report.write("-" * 60 + "\n")

        report.write(f"Variables          : {len(variables)}\n")
        report.write(f"Train              : {train_size:,}\n")
        report.write(f"Test               : {test_size:,}\n\n")

        report.write("TOP VARIABLES\n")
        report.write("-" * 60 + "\n")

        top = importance.head(20)

        for i, row in enumerate(top.itertuples(), start=1):

            report.write(
                f"{i:02d}. "
                f"{row.variable:<20} "
                f"{row.importancia:.6f}\n"
            )

        report.write("\n")

        report.write("ARCHIVOS GENERADOS\n")
        report.write("-" * 60 + "\n")

        report.write(f"Modelo             : {TRAINING_MODEL_FILE.name}\n")
        report.write(f"Variables          : {TRAINING_VARIABLES_FILE.name}\n")
        report.write(f"Threshold          : {TRAINING_THRESHOLD_FILE.name}\n")
        report.write(f"Importancias       : {IMPORTANCE_FILE.name}\n")
        report.write(f"Métricas           : {THRESHOLD_TABLE.name}\n")
        report.write(f"Curvas             : {CURVES_DIR}\n")

        report.write("\n")
        report.write("=" * 60 + "\n")
        report.write("RESUMEN DEL ENTRENAMIENTO\n")
        report.write("=" * 60 + "\n")

        report.write(f"Modelo              : {MODEL_NAME}\n")
        report.write(f"Variables           : {len(variables)}\n")
        report.write(f"Threshold óptimo    : {best_threshold:.2f}\n")
        report.write(f"F1 Score            : {evaluation['f1']:.4f}\n")
        report.write(f"AUC ROC             : {evaluation['auc']:.4f}\n")
        report.write("Estado              : APROBADO\n")
        
        report.write("\n")
        report.write(f"Framework           : {FRAMEWORK_NAME}\n")
        report.write(f"Versión Framework   : {FRAMEWORK_VERSION}\n")
        
        print("\nReporte generado correctamente.")
        print(REPORT_FILE)
    
        report.write(
        f"Fecha entrenamiento : {now}\n"
    )

        
