"""DEPRECATED

Legacy threshold optimizer archived outside ``src/``.

Replaced by: ``src/threshold_optimizer.py``
Deprecated on: 2026-07-12
Reason: threshold optimization now lives in a reusable, tested modern component.
New location: ``legacy/training/threshold.py``
This module is retained only for historical reference and is not part of the official API.
"""

# ==========================================================
# THRESHOLD.PY
# Optimización automática del umbral
# GeoCropAI
# ==========================================================

import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from config import *


_DEPRECATION_WARNING_EMITTED = False


def _warn_deprecated() -> None:
    """Emit a single deprecation warning for the legacy threshold module."""

    global _DEPRECATION_WARNING_EMITTED
    if _DEPRECATION_WARNING_EMITTED:
        return

    warnings.warn(
        "src.threshold.py es legacy temporal y sigue activo por compatibilidad "
        "con src.pipeline.py.",
        DeprecationWarning,
        stacklevel=2,
    )
    _DEPRECATION_WARNING_EMITTED = True

# ==========================================================
# CALCULAR MÉTRICAS
# ==========================================================

def calculate_metrics(y_true, y_pred):

    cm = confusion_matrix(y_true, y_pred)

    tn, fp, fn, tp = cm.ravel()

    specificity = tn / (tn + fp)

    sensitivity = tp / (tp + fn)

    return {

        "accuracy": accuracy_score(y_true, y_pred),

        "precision": precision_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "recall": recall_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "f1": f1_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "specificity": specificity,

        "sensitivity": sensitivity

    }

# ==========================================================
# OPTIMIZAR THRESHOLD
# ==========================================================

def optimize_threshold(
        evaluation,
        y_test
):

    print("=" * 60)
    print("OPTIMIZANDO THRESHOLD")
    print("=" * 60)

    probabilidades = evaluation["probabilities"]

    resultados = []

    thresholds = np.arange(

        THRESHOLD_MIN,

        THRESHOLD_MAX + THRESHOLD_STEP,

        THRESHOLD_STEP

    )

    for threshold in thresholds:

        pred = (

            probabilidades >= threshold

        ).astype(int)

        metricas = calculate_metrics(

            y_test,

            pred

        )

        metricas["threshold"] = round(
            float(threshold),
            2
        )

        resultados.append(metricas)

    resultados = pd.DataFrame(resultados)

    resultados = resultados.sort_values(

        by="f1",

        ascending=False

    )

    mejor = resultados.iloc[0]

    print("\nMEJOR THRESHOLD")

    print(f"\nEvaluaciones realizadas : {len(resultados)}")

    print("--------------------------------")

    print(f"Threshold   : {mejor.threshold:.2f}")

    print(f"Accuracy    : {mejor.accuracy:.4f}")

    print(f"Precision   : {mejor.precision:.4f}")

    print(f"Recall      : {mejor.recall:.4f}")

    print(f"F1 Score    : {mejor.f1:.4f}")

    print(f"Specificity : {mejor.specificity:.4f}")

    print(f"Sensitivity : {mejor.sensitivity:.4f}")

    print("--------------------------------")

    return mejor, resultados

# ==========================================================
# GUARDAR THRESHOLD
# ==========================================================

def save_threshold(mejor):

    if SAVE_THRESHOLD:

        joblib.dump(

            float(mejor.threshold),

            TRAINING_THRESHOLD_FILE

        )

        print("\nThreshold guardado:")

        print(TRAINING_THRESHOLD_FILE)

# ==========================================================
# EXPORTAR MÉTRICAS
# ==========================================================

def save_threshold_table(resultados):

    if SAVE_METRICS:

        resultados.to_csv(
            THRESHOLD_TABLE,
            index=False
        )

        print("\nTabla exportada:")
        print(THRESHOLD_TABLE)

# ==========================================================
# EJECUCIÓN COMPLETA
# ==========================================================

def run_threshold(
        evaluation,
        y_test
):
    _warn_deprecated()

    mejor, resultados = optimize_threshold(

        evaluation,

        y_test

    )

    save_threshold(

        mejor

    )

    save_threshold_table(

        resultados

    )

    return mejor, resultados
