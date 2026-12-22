"""DEPRECATED

Legacy training evaluation module archived outside ``src/``.

Replaced by: ``src/evaluation_engine.py``
Deprecated on: 2026-07-12
Reason: evaluation metrics were consolidated into the reusable modern evaluation engine.
New location: ``legacy/training/evaluation.py``
This module is retained only for historical reference and is not part of the official API.
"""

# ==========================================================
# EVALUATION.PY
# GeoCropAI Framework
# Evaluación completa del modelo
# Release 2.2
# ==========================================================

import warnings

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve
)

from config import *


_DEPRECATION_WARNING_EMITTED = False


def _warn_deprecated() -> None:
    """Emit a single deprecation warning for the legacy evaluation module."""

    global _DEPRECATION_WARNING_EMITTED
    if _DEPRECATION_WARNING_EMITTED:
        return

    warnings.warn(
        "src.evaluation.py es legacy temporal. Usa src.evaluation_engine.py "
        "para la capa moderna de metricas.",
        DeprecationWarning,
        stacklevel=2,
    )
    _DEPRECATION_WARNING_EMITTED = True


# ==========================================================
# PROBABILIDADES
# ==========================================================

def predict_probabilities(modelo, X_test):

    return modelo.predict_proba(X_test)[:, 1]


# ==========================================================
# MÉTRICAS DE CLASIFICACIÓN
# ==========================================================

def classification_metrics(y_true, y_pred):

    return {

        "accuracy": accuracy_score(y_true, y_pred),

        "precision": precision_score(y_true, y_pred),

        "recall": recall_score(y_true, y_pred),

        "f1": f1_score(y_true, y_pred)

    }


# ==========================================================
# MATRIZ DE CONFUSIÓN
# ==========================================================

def confusion_metrics(y_true, y_pred):

    cm = confusion_matrix(y_true, y_pred)

    tn, fp, fn, tp = cm.ravel()

    specificity = tn / (tn + fp)

    sensitivity = tp / (tp + fn)

    return {

        "matrix": cm,

        "specificity": specificity,

        "sensitivity": sensitivity

    }


# ==========================================================
# MÉTRICAS ROC
# ==========================================================

def roc_metrics(y_true, probabilities):

    auc = roc_auc_score(
        y_true,
        probabilities
    )

    fpr, tpr, roc_thresholds = roc_curve(
        y_true,
        probabilities
    )

    precision, recall, pr_thresholds = precision_recall_curve(
        y_true,
        probabilities
    )

    return {

        "auc": auc,

        "fpr": fpr,

        "tpr": tpr,

        "roc_thresholds": roc_thresholds,

        "precision_curve": precision,

        "recall_curve": recall,

        "pr_thresholds": pr_thresholds

    }


# ==========================================================
# IMPRESIÓN
# ==========================================================

def print_summary(resultados):

    print("\n" + "=" * 60)

    print("EVALUACIÓN DEL MODELO")

    print("=" * 60)

    print(f"Accuracy    : {resultados['accuracy']:.4f}")

    print(f"Precision   : {resultados['precision']:.4f}")

    print(f"Recall      : {resultados['recall']:.4f}")

    print(f"F1 Score    : {resultados['f1']:.4f}")

    print(f"AUC ROC     : {resultados['auc']:.4f}")

    print(f"Specificity : {resultados['specificity']:.4f}")

    print(f"Sensitivity : {resultados['sensitivity']:.4f}")

    print("=" * 60)


# ==========================================================
# EVALUACIÓN COMPLETA
# ==========================================================

def run_evaluation(

        modelo,

        X_test,

        y_test,

        threshold=0.50

):
    _warn_deprecated()

    print("\n" + "=" * 60)

    print("EVALUANDO MODELO")

    print("=" * 60)

    probabilities = predict_probabilities(
        modelo,
        X_test
    )

    y_pred = (
        probabilities >= threshold
    ).astype(int)

    class_metrics = classification_metrics(
        y_test,
        y_pred
    )

    conf_metrics = confusion_metrics(
        y_test,
        y_pred
    )

    roc = roc_metrics(
        y_test,
        probabilities
    )

    resultados = {

        "probabilities": probabilities,

        "predictions": y_pred,

        **class_metrics,

        **conf_metrics,

        **roc

    }

    print_summary(
        resultados
    )

    return resultados
