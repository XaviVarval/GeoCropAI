"""Focused tests for the modern evaluation engine."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import evaluation_engine


def test_calculate_classification_metrics_exposes_expected_core_fields() -> None:
    """The modern metrics engine should expose the legacy script's key outputs."""

    metrics = evaluation_engine.calculate_classification_metrics(
        y_true=[0, 0, 1, 1],
        y_pred=[0, 1, 1, 1],
        y_proba=[0.1, 0.8, 0.7, 0.9],
    )

    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(0.8)
    assert metrics["roc_auc"] == pytest.approx(0.75)
    assert metrics["pr_auc"] == pytest.approx(5 / 6)
    assert metrics["confusion_matrix"] == [[1, 1], [0, 2]]
    assert metrics["true_negative"] == 1
    assert metrics["false_positive"] == 1
    assert metrics["false_negative"] == 0
    assert metrics["true_positive"] == 2


def test_calculate_confusion_matrix_returns_labeled_dataframe() -> None:
    """Confusion outputs should keep the explicit binary labels used downstream."""

    confusion_df = evaluation_engine.calculate_confusion_matrix(
        y_true=[0, 0, 1, 1],
        y_pred=[0, 1, 1, 1],
    )

    assert list(confusion_df.index) == ["true_0", "true_1"]
    assert list(confusion_df.columns) == ["pred_0", "pred_1"]
    assert confusion_df.values.tolist() == [[1, 1], [0, 2]]
