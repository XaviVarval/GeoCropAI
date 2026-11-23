"""Compact, serializable model diagnostics for the Studio experiment history."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    precision_recall_curve,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def _curve_points(x_values: Any, y_values: Any, limit: int = 120) -> list[dict[str, float]]:
    x_array = np.asarray(x_values, dtype="float64")
    y_array = np.asarray(y_values, dtype="float64")
    if x_array.size == 0 or y_array.size == 0:
        return []
    indexes = np.linspace(0, x_array.size - 1, min(limit, x_array.size), dtype=int)
    return [
        {"x": float(x_array[index]), "y": float(y_array[index])}
        for index in np.unique(indexes)
    ]


def _metrics_at(y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, Any]:
    predictions = (probabilities >= threshold).astype("uint8")
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if tn + fp else None
    has_two_classes = np.unique(y_true).size == 2
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)) if has_two_classes else None,
        "pr_auc": float(average_precision_score(y_true, probabilities)) if has_two_classes else None,
        "specificity": specificity,
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)) if has_two_classes else None,
        "support": {"negative": int(tn + fp), "positive": int(fn + tp)},
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def build_training_report(
    *,
    y_train: Any,
    y_test: Any,
    probabilities: Any,
    threshold: float,
    threshold_selection: dict[str, Any],
    random_state: int,
    test_size: float,
    class_distribution: dict[str, int],
    feature_importances: dict[str, float] | None = None,
    validation_metadata: dict[str, Any] | None = None,
    source_labels: Any | None = None,
) -> dict[str, Any]:
    """Build a bounded report and state exactly what the holdout can validate."""

    truth = np.asarray(y_test, dtype="uint8").reshape(-1)
    scores = np.asarray(probabilities, dtype="float64").reshape(-1)
    if truth.size != scores.size or truth.size == 0:
        raise ValueError("Las etiquetas y probabilidades de prueba deben tener el mismo tamaño no nulo")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Las probabilidades del modelo deben ser finitas y estar entre 0 y 1")

    unique_labels = np.unique(truth)
    roc = {"points": [], "auc": None}
    precision_recall = {"points": [], "average_precision": None}
    if unique_labels.size == 2:
        fpr, tpr, _ = roc_curve(truth, scores, pos_label=1, drop_intermediate=True)
        precision, recall, _ = precision_recall_curve(truth, scores, pos_label=1)
        from sklearn.metrics import average_precision_score, roc_auc_score

        roc = {"points": _curve_points(fpr, tpr), "auc": float(roc_auc_score(truth, scores))}
        precision_recall = {
            "points": _curve_points(recall, precision),
            "average_precision": float(average_precision_score(truth, scores)),
        }

    thresholds = np.linspace(0.0, 1.0, 21)
    threshold_curve = []
    for point in thresholds:
        result = _metrics_at(truth, scores, float(point))
        threshold_curve.append(
            {
                "threshold": float(point),
                "precision": float(result["precision"]),
                "recall": float(result["recall"]),
                "f1": float(result["f1"]),
                "specificity": result["specificity"],
            }
        )

    calibration_bins = []
    edges = np.linspace(0.0, 1.0, 11)
    for index in range(10):
        in_bin = (scores >= edges[index]) & (scores < edges[index + 1] if index < 9 else scores <= 1.0)
        if in_bin.any():
            calibration_bins.append(
                {
                    "predicted": float(scores[in_bin].mean()),
                    "observed": float(truth[in_bin].mean()),
                    "samples": int(in_bin.sum()),
                }
            )

    importances = feature_importances or {}
    top_features = [
        {"feature": str(name), "importance": float(value)}
        for name, value in sorted(importances.items(), key=lambda item: item[1], reverse=True)[:20]
    ]
    validation = {
        "protocol": "stratified_random_holdout",
        "scope": "internal_only",
        "warning": "La partición aleatoria es una evaluación interna; no equivale a validación en terreno.",
        **(validation_metadata or {}),
        "random_state": int(random_state),
        "test_fraction": float(
            (validation_metadata or {}).get("actual_test_fraction", test_size)
        ),
        "train_samples": int(len(y_train)),
        "test_samples": int(truth.size),
        "test_class_support": {
            str(label): int(count)
            for label, count in zip(*np.unique(truth, return_counts=True))
        },
    }
    protocol = str(validation.get("protocol", ""))
    if protocol == "stratified_group_holdout_by_polygon":
        limitations = [
            "Los puntos de cada polígono se mantuvieron juntos al separar train y test.",
            "Polígonos cercanos todavía pueden compartir condiciones; estas métricas no sustituyen la validación de campo independiente.",
            "La calidad de las etiquetas y la cobertura de negativos difíciles condicionan el resultado.",
        ]
    else:
        limitations = [
            "El CSV no contiene un identificador de polígono verificable; la partición por filas puede compartir parcelas entre train y test.",
            "Las métricas internas no demuestran transferencia a otra parcela o región.",
            "La calidad de las etiquetas y la cobertura de negativos difíciles condicionan el resultado.",
        ]

    label_slices: list[dict[str, Any]] = []
    if source_labels is not None:
        source = np.asarray(source_labels, dtype=object).reshape(-1)
        if source.size != truth.size:
            raise ValueError("Las etiquetas de origen deben corresponder a las muestras de prueba")
        # Each slice is descriptive: a single species can contain either class,
        # so retain both supports instead of assuming labels identify a class.
        labels = np.array([str(value) if value is not None else "Sin etiqueta" for value in source], dtype=object)
        predictions = scores >= threshold
        unique_source_labels, inverse = np.unique(labels, return_inverse=True)
        counts = np.bincount(inverse)
        positive_counts = np.bincount(inverse, weights=(truth == 1), minlength=len(unique_source_labels))
        negative_counts = counts - positive_counts
        true_positives = np.bincount(inverse, weights=(predictions & (truth == 1)), minlength=len(unique_source_labels))
        false_positives = np.bincount(inverse, weights=(predictions & (truth == 0)), minlength=len(unique_source_labels))
        # Bound the saved report when a user-supplied CSV has many labels.
        for index in np.argsort(-counts, kind="stable")[:30]:
            positive_count = int(positive_counts[index])
            negative_count = int(negative_counts[index])
            label_slices.append({
                "label": str(unique_source_labels[index]),
                "samples": int(counts[index]),
                "positive_samples": positive_count,
                "negative_samples": negative_count,
                "positive_recall": float(true_positives[index] / positive_count) if positive_count else None,
                "false_positive_rate": float(false_positives[index] / negative_count) if negative_count else None,
            })

    return {
        "schema_version": 2,
        "validation": validation,
        "dataset_class_distribution": {str(label): int(count) for label, count in class_distribution.items()},
        "threshold": {
            "fixed_050": _metrics_at(truth, scores, 0.5),
            "adjusted": _metrics_at(truth, scores, float(threshold)),
            "value": float(threshold),
            "selection": threshold_selection,
        },
        "probability_quality": {
            "brier_score": float(brier_score_loss(truth, scores)) if unique_labels.size == 2 else None,
            "calibration_bins": calibration_bins,
        },
        "charts": {
            "roc": roc,
            "precision_recall": precision_recall,
            "thresholds": threshold_curve,
        },
        "top_features": top_features,
        "source_label_slices": label_slices,
        "limitations": limitations,
    }
