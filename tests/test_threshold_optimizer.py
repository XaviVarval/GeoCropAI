"""Tests for the modern threshold optimization component."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.threshold_optimizer import ThresholdOptimizationResult, ThresholdOptimizer
from src.utils import load_csv, load_pickle


def test_optimize_selects_best_threshold_by_f1() -> None:
    """The optimizer should maximize F1 by default."""

    optimizer = ThresholdOptimizer(
        threshold_min=0.2,
        threshold_max=0.8,
        threshold_step=0.1,
        optimization_metric="f1",
    )

    result = optimizer.optimize(
        y_true=[0, 0, 1, 1, 1],
        y_proba=[0.10, 0.40, 0.35, 0.80, 0.90],
    )

    assert isinstance(result, ThresholdOptimizationResult)
    assert result.best_threshold == pytest.approx(0.2)
    assert result.best_metrics["f1"] == pytest.approx(6 / 7)
    assert result.optimization_metric == "f1"
    assert result.evaluations_count == 7


def test_optimize_breaks_ties_using_lower_threshold() -> None:
    """When scores tie, the optimizer should keep the smaller threshold."""

    optimizer = ThresholdOptimizer(
        threshold_min=0.3,
        threshold_max=0.5,
        threshold_step=0.1,
        optimization_metric="f1",
    )

    result = optimizer.optimize(
        y_true=[0, 0, 1, 1],
        y_proba=[0.2, 0.55, 0.7, 0.9],
    )

    assert result.best_threshold == pytest.approx(0.3)
    assert result.best_metrics["f1"] == pytest.approx(0.8)


def test_evaluate_threshold_supports_extreme_thresholds() -> None:
    """Thresholds at 0.0 and 1.0 should be evaluated correctly."""

    optimizer = ThresholdOptimizer()

    low_metrics = optimizer.evaluate_threshold(
        y_true=[0, 1, 1],
        y_proba=[0.1, 0.6, 0.9],
        threshold=0.0,
    )
    high_metrics = optimizer.evaluate_threshold(
        y_true=[0, 1, 1],
        y_proba=[0.1, 0.6, 0.9],
        threshold=1.0,
    )

    assert low_metrics["true_positive"] == 2
    assert low_metrics["false_positive"] == 1
    assert high_metrics["true_negative"] == 1
    assert high_metrics["false_negative"] == 2


@pytest.mark.parametrize(
    "invalid_probabilities",
    [
        [0.1, 1.2, 0.3],
        [0.1, -0.1, 0.3],
        [0.1, float("nan"), 0.3],
    ],
)
def test_invalid_probabilities_raise_value_error(
    invalid_probabilities: list[float],
) -> None:
    """Probabilities must be numeric and constrained to [0, 1]."""

    optimizer = ThresholdOptimizer(
        threshold_min=0.5,
        threshold_max=0.5,
        threshold_step=0.1,
    )

    with pytest.raises(ValueError, match="y_proba"):
        optimizer.optimize([0, 1, 1], invalid_probabilities)


def test_incompatible_lengths_raise_value_error() -> None:
    """Targets and probabilities must have the same length."""

    optimizer = ThresholdOptimizer(
        threshold_min=0.5,
        threshold_max=0.5,
        threshold_step=0.1,
    )

    with pytest.raises(ValueError, match="same length"):
        optimizer.optimize([0, 1], [0.1, 0.2, 0.9])


@pytest.mark.parametrize(
    ("threshold_min", "threshold_max", "threshold_step", "expected_message"),
    [
        (0.8, 0.2, 0.1, "threshold_min"),
        (0.0, 1.0, 0.0, "threshold_step"),
        (-0.1, 1.0, 0.1, "range"),
        (0.0, 1.1, 0.1, "range"),
    ],
)
def test_invalid_threshold_ranges_raise_value_error(
    threshold_min: float,
    threshold_max: float,
    threshold_step: float,
    expected_message: str,
) -> None:
    """Constructor validation should reject invalid threshold configurations."""

    with pytest.raises(ValueError, match=expected_message):
        ThresholdOptimizer(
            threshold_min=threshold_min,
            threshold_max=threshold_max,
            threshold_step=threshold_step,
        )


def test_save_results_persists_threshold_and_table(tmp_path: Path) -> None:
    """Persistence should save the best threshold and the metrics table."""

    optimizer = ThresholdOptimizer(
        threshold_min=0.2,
        threshold_max=0.4,
        threshold_step=0.1,
    )
    result = optimizer.optimize(
        y_true=[0, 0, 1, 1],
        y_proba=[0.1, 0.3, 0.7, 0.9],
    )

    threshold_path = tmp_path / "threshold.pkl"
    table_path = tmp_path / "thresholds.csv"
    saved_paths = optimizer.save_results(
        result,
        threshold_file=threshold_path,
        table_file=table_path,
    )

    assert saved_paths["threshold_file"] == threshold_path
    assert saved_paths["metrics_table_file"] == table_path
    assert load_pickle(threshold_path) == pytest.approx(result.best_threshold)

    persisted_table = load_csv(table_path)
    assert list(persisted_table.columns) == list(result.metrics_table.columns)
    assert len(persisted_table) == result.evaluations_count


def test_evaluate_threshold_returns_expected_metrics() -> None:
    """One threshold evaluation should expose the expected metric values."""

    optimizer = ThresholdOptimizer()
    metrics = optimizer.evaluate_threshold(
        y_true=[0, 0, 1, 1],
        y_proba=[0.1, 0.8, 0.7, 0.9],
        threshold=0.5,
    )

    assert metrics["threshold"] == pytest.approx(0.5)
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(0.8)
    assert metrics["specificity"] == pytest.approx(0.5)
    assert metrics["sensitivity"] == pytest.approx(1.0)
    assert metrics["roc_auc"] == pytest.approx(0.75)
    assert metrics["pr_auc"] == pytest.approx(5 / 6)
    assert metrics["true_negative"] == 1
    assert metrics["false_positive"] == 1
    assert metrics["false_negative"] == 0
    assert metrics["true_positive"] == 2


def test_summary_reflects_latest_result() -> None:
    """summary() should expose configuration and latest optimization outcome."""

    optimizer = ThresholdOptimizer(
        threshold_min=0.2,
        threshold_max=0.4,
        threshold_step=0.1,
        optimization_metric="accuracy",
    )

    empty_summary = optimizer.summary()
    assert empty_summary["has_result"] is False

    result = optimizer.optimize(
        y_true=[0, 1, 1],
        y_proba=[0.2, 0.6, 0.9],
    )
    summary = optimizer.summary()

    assert summary["has_result"] is True
    assert summary["best_threshold"] == pytest.approx(result.best_threshold)
    assert summary["best_metrics"] == result.best_metrics
    assert summary["evaluations_count"] == result.evaluations_count


def test_metrics_table_is_a_dataframe() -> None:
    """The optimization result should expose the sweep as a DataFrame."""

    optimizer = ThresholdOptimizer(
        threshold_min=0.4,
        threshold_max=0.5,
        threshold_step=0.1,
    )

    result = optimizer.optimize(
        y_true=[0, 1],
        y_proba=[0.3, 0.8],
    )

    assert isinstance(result.metrics_table, pd.DataFrame)
    assert list(result.metrics_table["threshold"]) == pytest.approx([0.4, 0.5])
