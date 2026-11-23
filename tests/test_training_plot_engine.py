"""Tests for the modern TrainingPlotEngine."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training_plot_engine import TrainingPlotEngine


def test_generate_all_creates_legacy_expected_plot_files(tmp_path: Path) -> None:
    """The engine should create the legacy plot product set."""

    engine = TrainingPlotEngine(output_dir=tmp_path)
    evaluation = {
        "fpr": [0.0, 0.1, 1.0],
        "tpr": [0.0, 0.8, 1.0],
        "auc": 0.95,
        "recall_curve": [0.0, 0.5, 1.0],
        "precision_curve": [1.0, 0.8, 0.6],
    }
    threshold_table = pd.DataFrame(
        {
            "threshold": [0.1, 0.5, 0.9],
            "f1": [0.7, 0.8, 0.6],
            "precision": [0.6, 0.75, 0.9],
            "recall": [0.9, 0.8, 0.4],
        }
    )
    feature_importance = pd.DataFrame(
        {
            "variable": ["f1", "f2"],
            "importancia": [0.7, 0.3],
        }
    )

    outputs = engine.generate_all(
        evaluation=evaluation,
        threshold_table=threshold_table,
        feature_importance=feature_importance,
        confusion_matrix=[[8, 2], [1, 9]],
    )

    expected_files = {
        "roc_curve": tmp_path / "roc_curve.png",
        "precision_recall_curve": tmp_path / "precision_recall_curve.png",
        "f1_vs_threshold": tmp_path / "f1_vs_threshold.png",
        "precision_vs_threshold": tmp_path / "precision_vs_threshold.png",
        "recall_vs_threshold": tmp_path / "recall_vs_threshold.png",
        "confusion_matrix": tmp_path / "confusion_matrix.png",
        "feature_importance": tmp_path / "feature_importance.png",
    }

    assert outputs == expected_files
    for path in expected_files.values():
        assert path.exists()
        assert path.stat().st_size > 0


def test_plot_threshold_metrics_requires_expected_columns(tmp_path: Path) -> None:
    """Threshold plots should fail clearly when required columns are missing."""

    engine = TrainingPlotEngine(output_dir=tmp_path)
    threshold_table = pd.DataFrame({"threshold": [0.5], "f1": [0.8]})

    try:
        engine.plot_threshold_metrics(threshold_table)
    except ValueError as error:
        assert "precision" in str(error)
        assert "recall" in str(error)
    else:
        raise AssertionError("Expected ValueError for missing threshold metric columns.")


def test_plot_feature_importance_requires_expected_columns(tmp_path: Path) -> None:
    """Feature importance plots should validate their required columns."""

    engine = TrainingPlotEngine(output_dir=tmp_path)
    invalid_importance = pd.DataFrame({"feature": ["f1"], "importance": [1.0]})

    try:
        engine.plot_feature_importance(invalid_importance)
    except ValueError as error:
        assert "variable" in str(error)
        assert "importancia" in str(error)
    else:
        raise AssertionError("Expected ValueError for invalid feature importance columns.")
