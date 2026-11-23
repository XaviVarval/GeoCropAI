"""Machine learning evaluation metrics for the GeoCropAI framework.

This module centralizes generic evaluation helpers for classification
results that have already been generated elsewhere in the framework.
It does not train models, load models, or include domain-specific logic.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

try:
    from .utils import ensure_parent_dir, save_csv, save_json, save_txt, timestamp
except ImportError:  # pragma: no cover - compatibility for script-style execution
    from utils import ensure_parent_dir, save_csv, save_json, save_txt, timestamp


PathLike = str | Path
ArrayLike = Sequence[Any] | pd.Series


def _to_series(values: ArrayLike, name: str) -> pd.Series:
    """Convert supported array-like values to a pandas Series."""

    if isinstance(values, pd.Series):
        return values.reset_index(drop=True)

    return pd.Series(list(values), name=name)


def _validate_binary_targets(y_true: pd.Series, y_pred: pd.Series) -> None:
    """Validate that targets correspond to a binary classification problem."""

    labels = pd.Index(pd.concat([y_true, y_pred], ignore_index=True).dropna().unique())

    if len(labels) > 2:
        raise ValueError(
            "Binary classification metrics require at most two unique classes."
        )


def _get_binary_labels(y_true: pd.Series, y_pred: pd.Series) -> list[Any]:
    """Resolve the negative and positive labels for binary evaluation."""

    labels = list(pd.concat([y_true, y_pred], ignore_index=True).dropna().unique())

    if len(labels) == 2:
        if set(labels) == {0, 1}:
            return [0, 1]

        return labels

    if len(labels) == 1 and labels[0] in {0, 1}:
        return [0, 1]

    raise ValueError(
        "Binary confusion-matrix outputs require two classes or a single observed "
        "class encoded as 0 or 1."
    )


def _prepare_inputs(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    y_proba: ArrayLike | None = None,
) -> tuple[pd.Series, pd.Series, pd.Series | None]:
    """Normalize evaluation inputs and validate that lengths match."""

    true_series = _to_series(y_true, "y_true")
    pred_series = _to_series(y_pred, "y_pred")

    if len(true_series) != len(pred_series):
        raise ValueError("y_true and y_pred must have the same length.")

    proba_series: pd.Series | None = None

    if y_proba is not None:
        proba_series = _to_series(y_proba, "y_proba")

        if len(true_series) != len(proba_series):
            raise ValueError("y_true and y_proba must have the same length.")

    _validate_binary_targets(true_series, pred_series)

    return true_series, pred_series, proba_series


def _normalize_metric_value(value: Any) -> Any:
    """Convert metric values into JSON-serializable Python objects."""

    if isinstance(value, pd.DataFrame):
        return value.to_dict(orient="records")

    if isinstance(value, pd.Series):
        return value.to_list()

    if hasattr(value, "tolist"):
        return value.tolist()

    return value


def calculate_classification_metrics(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    y_proba: ArrayLike | None = None,
) -> dict[str, float | int | None | list[list[int]]]:
    """Calculate core binary classification metrics."""

    true_series, pred_series, proba_series = _prepare_inputs(y_true, y_pred, y_proba)
    confusion_df = calculate_confusion_matrix(true_series, pred_series)

    true_negative = int(confusion_df.iloc[0, 0])
    false_positive = int(confusion_df.iloc[0, 1])
    false_negative = int(confusion_df.iloc[1, 0])
    true_positive = int(confusion_df.iloc[1, 1])

    return {
        "accuracy": float(accuracy_score(true_series, pred_series)),
        "precision": float(precision_score(true_series, pred_series, zero_division=0)),
        "recall": float(recall_score(true_series, pred_series, zero_division=0)),
        "f1": float(f1_score(true_series, pred_series, zero_division=0)),
        "roc_auc": calculate_roc_auc(true_series, proba_series),
        "pr_auc": calculate_pr_auc(true_series, proba_series),
        "confusion_matrix": confusion_df.values.tolist(),
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_positive": true_positive,
    }


def calculate_confusion_matrix(
    y_true: ArrayLike,
    y_pred: ArrayLike,
) -> pd.DataFrame:
    """Calculate a binary confusion matrix as a labeled DataFrame."""

    true_series, pred_series, _ = _prepare_inputs(y_true, y_pred)
    labels = _get_binary_labels(true_series, pred_series)
    matrix = confusion_matrix(true_series, pred_series, labels=labels)

    return pd.DataFrame(
        matrix,
        index=[f"true_{labels[0]}", f"true_{labels[1]}"],
        columns=[f"pred_{labels[0]}", f"pred_{labels[1]}"],
    )


def calculate_roc_auc(
    y_true: ArrayLike,
    y_proba: ArrayLike | None,
) -> float | None:
    """Calculate ROC AUC when probability scores are available."""

    if y_proba is None:
        return None

    true_series = _to_series(y_true, "y_true")
    proba_series = _to_series(y_proba, "y_proba")

    if len(true_series) != len(proba_series):
        raise ValueError("y_true and y_proba must have the same length.")

    return float(roc_auc_score(true_series, proba_series))


def calculate_pr_auc(
    y_true: ArrayLike,
    y_proba: ArrayLike | None,
) -> float | None:
    """Calculate PR AUC when probability scores are available."""

    if y_proba is None:
        return None

    true_series = _to_series(y_true, "y_true")
    proba_series = _to_series(y_proba, "y_proba")

    if len(true_series) != len(proba_series):
        raise ValueError("y_true and y_proba must have the same length.")

    return float(average_precision_score(true_series, proba_series))


def calculate_feature_importance(
    feature_names: Iterable[str] | None = None,
    feature_importances: Iterable[float] | None = None,
) -> pd.DataFrame:
    """Build a feature importance table sorted from highest to lowest."""

    if feature_names is None and feature_importances is None:
        return pd.DataFrame(columns=["feature", "importance"])

    if feature_names is None or feature_importances is None:
        raise ValueError(
            "feature_names and feature_importances must be provided together."
        )

    features = list(feature_names)
    importances = list(feature_importances)

    if len(features) != len(importances):
        raise ValueError(
            "feature_names and feature_importances must have the same length."
        )

    importance_df = pd.DataFrame(
        {
            "feature": features,
            "importance": importances,
        }
    )

    return importance_df.sort_values("importance", ascending=False).reset_index(
        drop=True
    )


def generate_metrics_report(
    metrics: dict[str, Any],
    confusion_df: pd.DataFrame | None = None,
    feature_importance_df: pd.DataFrame | None = None,
) -> str:
    """Generate a plain-text evaluation report from computed outputs."""

    report_lines = [
        "=" * 60,
        "GEOCROPAI MODEL EVALUATION REPORT",
        "=" * 60,
        f"Generated at: {timestamp()}",
        "",
        "Classification Metrics",
        "-" * 60,
        f"Accuracy        : {metrics.get('accuracy')}",
        f"Precision       : {metrics.get('precision')}",
        f"Recall          : {metrics.get('recall')}",
        f"F1 Score        : {metrics.get('f1')}",
        f"ROC AUC         : {metrics.get('roc_auc')}",
        f"PR AUC          : {metrics.get('pr_auc')}",
        f"True Negative   : {metrics.get('true_negative')}",
        f"False Positive  : {metrics.get('false_positive')}",
        f"False Negative  : {metrics.get('false_negative')}",
        f"True Positive   : {metrics.get('true_positive')}",
    ]

    if confusion_df is not None:
        report_lines.extend(
            [
                "",
                "Confusion Matrix",
                "-" * 60,
                confusion_df.to_string(),
            ]
        )

    if feature_importance_df is not None and not feature_importance_df.empty:
        report_lines.extend(
            [
                "",
                "Feature Importance",
                "-" * 60,
                feature_importance_df.to_string(index=False),
            ]
        )

    return "\n".join(report_lines)


def save_metrics_outputs(
    metrics: dict[str, Any],
    confusion_df: pd.DataFrame,
    output_dir: PathLike,
    *,
    feature_importance_df: pd.DataFrame | None = None,
    report_text: str | None = None,
    file_prefix: str = "metrics",
) -> dict[str, Path]:
    """Save metrics outputs to CSV, JSON, and TXT files."""

    output_path = Path(output_dir)
    ensure_parent_dir(output_path / "placeholder.txt")

    metrics_csv_path = output_path / f"{file_prefix}.csv"
    metrics_json_path = output_path / f"{file_prefix}.json"
    report_txt_path = output_path / f"{file_prefix}_report.txt"
    confusion_csv_path = output_path / f"{file_prefix}_confusion_matrix.csv"

    metrics_row = {
        key: _normalize_metric_value(value)
        for key, value in metrics.items()
    }
    metrics_df = pd.DataFrame([metrics_row])

    save_csv(metrics_df, metrics_csv_path, index=False)
    save_json(metrics_row, metrics_json_path)
    save_csv(confusion_df, confusion_csv_path, index=True)

    if report_text is None:
        report_text = generate_metrics_report(
            metrics=metrics,
            confusion_df=confusion_df,
            feature_importance_df=feature_importance_df,
        )

    save_txt(report_text, report_txt_path)

    saved_paths: dict[str, Path] = {
        "metrics_csv": metrics_csv_path,
        "metrics_json": metrics_json_path,
        "report_txt": report_txt_path,
        "confusion_matrix_csv": confusion_csv_path,
    }

    if feature_importance_df is not None and not feature_importance_df.empty:
        feature_importance_path = output_path / f"{file_prefix}_feature_importance.csv"
        save_csv(feature_importance_df, feature_importance_path, index=False)
        saved_paths["feature_importance_csv"] = feature_importance_path

    return saved_paths
