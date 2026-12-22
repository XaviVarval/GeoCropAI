"""DEPRECATED

Legacy training plotting module archived outside ``src/``.

Replaced by: ``src/training_plot_engine.py``
Deprecated on: 2026-07-12
Reason: evaluation plot generation now lives in the dedicated modern plot engine.
New location: ``legacy/training/plots.py``
This module is retained only for historical reference and is not part of the official API.
"""

# ==========================================================
# PLOTS.PY
# Visualización del modelo
# GeoCropAI
# ==========================================================

import warnings

import matplotlib.pyplot as plt

from config import *


_DEPRECATION_WARNING_EMITTED = False


def _warn_deprecated() -> None:
    """Emit a single deprecation warning for the legacy plots module."""

    global _DEPRECATION_WARNING_EMITTED
    if _DEPRECATION_WARNING_EMITTED:
        return

    warnings.warn(
        "src.plots.py es legacy temporal y se conserva por compatibilidad con "
        "src.pipeline.py.",
        DeprecationWarning,
        stacklevel=2,
    )
    _DEPRECATION_WARNING_EMITTED = True

# ==========================================================
# ROC
# ==========================================================

def plot_roc(evaluation):

    fpr = evaluation["fpr"]

    tpr = evaluation["tpr"]

    roc_auc = evaluation["auc"]

    plt.figure(figsize=(8,8))

    plt.plot(

        fpr,

        tpr,

        linewidth=2,

        label=f"AUC = {roc_auc:.3f}"

    )

    plt.plot(

        [0,1],

        [0,1],

        "--"

    )

    plt.xlabel("False Positive Rate")

    plt.ylabel("True Positive Rate")

    plt.title("ROC Curve")

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(

        CURVES_DIR / "roc_curve.png",

        dpi=FIGURE_DPI

    )

    plt.close()

# ==========================================================
# PRECISION RECALL
# ==========================================================

def plot_precision_recall(
    evaluation
):

    precision = evaluation["precision_curve"]
    
    recall = evaluation["recall_curve"]

    plt.figure(figsize=(8,8))

    plt.plot(

        recall,

        precision,

        linewidth=2

    )

    plt.xlabel("Recall")

    plt.ylabel("Precision")

    plt.title("Precision Recall Curve")

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(

        CURVES_DIR / "precision_recall_curve.png",

        dpi=FIGURE_DPI

    )

    plt.close()

# ==========================================================
# F1 VS THRESHOLD
# ==========================================================

def plot_f1_threshold(

    tabla

):

    plt.figure(figsize=(10,6))

    plt.plot(

        tabla["threshold"],

        tabla["f1"],

        linewidth=2

    )

    plt.xlabel("Threshold")

    plt.ylabel("F1")

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(

        CURVES_DIR / "f1_vs_threshold.png",

        dpi=FIGURE_DPI

    )

    plt.close()

# ==========================================================
# PRECISION VS THRESHOLD
# ==========================================================

def plot_precision_threshold(

    tabla

):

    plt.figure(figsize=(10,6))

    plt.plot(

        tabla["threshold"],

        tabla["precision"],

        linewidth=2

    )

    plt.xlabel("Threshold")

    plt.ylabel("Precision")

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(

        CURVES_DIR / "precision_vs_threshold.png",

        dpi=FIGURE_DPI

    )

    plt.close()

# ==========================================================
# RECALL VS THRESHOLD
# ==========================================================

def plot_recall_threshold(

    tabla

):

    plt.figure(figsize=(10,6))

    plt.plot(

        tabla["threshold"],

        tabla["recall"],

        linewidth=2

    )

    plt.xlabel("Threshold")

    plt.ylabel("Recall")

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(

        CURVES_DIR / "recall_vs_threshold.png",

        dpi=FIGURE_DPI

    )

    plt.close()

# ==========================================================
# GENERAR TODOS LOS GRÁFICOS
# ==========================================================

def create_all_plots(

    evaluation,

    tabla

):
    _warn_deprecated()

    print("="*60)

    print("GENERANDO GRÁFICOS")

    print("="*60)

    plot_roc(
        evaluation
)

    plot_precision_recall(
        evaluation
)

    plot_f1_threshold(

        tabla

    )

    plot_precision_threshold(

        tabla

    )

    plot_recall_threshold(

        tabla

    )

    print("Gráficos generados correctamente.")
    print(f"\nCarpeta de salida:\n{CURVES_DIR}")
