"""Modern reusable threshold optimization component for training workflows."""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import config as config_module
except ImportError:  # pragma: no cover - compatibility for package execution
    from .. import config as config_module

try:
    from . import evaluation_engine
    from .utils import save_csv, save_pickle
except ImportError:  # pragma: no cover - compatibility for script-style execution
    import evaluation_engine
    from utils import save_csv, save_pickle


SUPPORTED_OPTIMIZATION_METRICS = {"f1", "precision", "recall", "accuracy"}
FLOAT_TOLERANCE = 1e-12


@dataclass(slots=True)
class ThresholdOptimizationResult:
    """Structured result for a threshold optimization sweep."""

    best_threshold: float
    best_metrics: dict[str, Any]
    metrics_table: pd.DataFrame
    optimization_metric: str
    evaluations_count: int


class ThresholdOptimizer:
    """Evaluate and optimize binary decision thresholds from probabilities."""

    def __init__(
        self,
        threshold_min: float | None = None,
        threshold_max: float | None = None,
        threshold_step: float | None = None,
        optimization_metric: str | None = None,
    ) -> None:
        """Initialize optimizer configuration from explicit values or config."""

        self.threshold_min = (
            config_module.THRESHOLD_MIN if threshold_min is None else threshold_min
        )
        self.threshold_max = (
            config_module.THRESHOLD_MAX if threshold_max is None else threshold_max
        )
        self.threshold_step = (
            config_module.THRESHOLD_STEP if threshold_step is None else threshold_step
        )
        configured_metric = (
            config_module.OPTIMIZATION_METRIC
            if optimization_metric is None
            else optimization_metric
        )
        self.optimization_metric = self._normalize_optimization_metric(configured_metric)
        self._last_result: ThresholdOptimizationResult | None = None

        self._validate_threshold_range()

    def evaluate_threshold(
        self,
        y_true: Any,
        y_proba: Any,
        threshold: float,
    ) -> dict[str, float | int | None | list[list[int]]]:
        """Evaluate one threshold and return the computed metrics."""

        true_series, proba_series = self._prepare_inputs(y_true, y_proba)
        threshold_value = self._validate_threshold_value(threshold)
        predictions = (proba_series >= threshold_value).astype(int)

        metrics = evaluation_engine.calculate_classification_metrics(
            true_series,
            predictions,
            proba_series,
        )
        confusion_df = evaluation_engine.calculate_confusion_matrix(
            true_series,
            predictions,
        )

        true_negative = int(confusion_df.iloc[0, 0])
        false_positive = int(confusion_df.iloc[0, 1])
        false_negative = int(confusion_df.iloc[1, 0])
        true_positive = int(confusion_df.iloc[1, 1])

        specificity = self._safe_ratio(true_negative, true_negative + false_positive)
        sensitivity = self._safe_ratio(true_positive, true_positive + false_negative)

        return {
            "threshold": threshold_value,
            "accuracy": float(metrics["accuracy"]),
            "precision": float(metrics["precision"]),
            "recall": float(metrics["recall"]),
            "f1": float(metrics["f1"]),
            "specificity": float(specificity),
            "sensitivity": float(sensitivity),
            "roc_auc": self._optional_float(metrics["roc_auc"]),
            "pr_auc": self._optional_float(metrics["pr_auc"]),
            "true_negative": true_negative,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "true_positive": true_positive,
        }

    def optimize(self, y_true: Any, y_proba: Any) -> ThresholdOptimizationResult:
        """Sweep thresholds and return the best result for the target metric."""

        true_series, proba_series = self._prepare_inputs(y_true, y_proba)
        threshold_values = self._build_thresholds()

        evaluations = [
            self.evaluate_threshold(true_series, proba_series, threshold)
            for threshold in threshold_values
        ]
        metrics_table = pd.DataFrame(evaluations)

        best_row = evaluations[0]
        for current_row in evaluations[1:]:
            if self._is_better_candidate(current_row, best_row):
                best_row = current_row

        result = ThresholdOptimizationResult(
            best_threshold=float(best_row["threshold"]),
            best_metrics=dict(best_row),
            metrics_table=metrics_table,
            optimization_metric=self.optimization_metric,
            evaluations_count=len(evaluations),
        )
        self._last_result = result
        return result

    def save_results(
        self,
        result: ThresholdOptimizationResult | None = None,
        *,
        threshold_file: str | Path | None = None,
        table_file: str | Path | None = None,
    ) -> dict[str, Path]:
        """Persist a prior optimization result when explicitly requested."""

        optimization_result = self._resolve_result(result)
        resolved_threshold_file = Path(
            config_module.TRAINING_THRESHOLD_FILE
            if threshold_file is None
            else threshold_file
        )
        resolved_table_file = Path(
            config_module.THRESHOLD_TABLE if table_file is None else table_file
        )

        saved_threshold_path = save_pickle(
            optimization_result.best_threshold,
            resolved_threshold_file,
        )
        saved_table_path = save_csv(
            optimization_result.metrics_table,
            resolved_table_file,
            index=False,
        )

        return {
            "threshold_file": saved_threshold_path,
            "metrics_table_file": saved_table_path,
        }

    def summary(self) -> dict[str, Any]:
        """Return a lightweight summary for the latest optimization run."""

        if self._last_result is None:
            return {
                "configured_threshold_min": self.threshold_min,
                "configured_threshold_max": self.threshold_max,
                "configured_threshold_step": self.threshold_step,
                "optimization_metric": self.optimization_metric,
                "has_result": False,
            }

        return {
            "configured_threshold_min": self.threshold_min,
            "configured_threshold_max": self.threshold_max,
            "configured_threshold_step": self.threshold_step,
            "optimization_metric": self._last_result.optimization_metric,
            "has_result": True,
            "best_threshold": self._last_result.best_threshold,
            "best_metrics": self._last_result.best_metrics,
            "evaluations_count": self._last_result.evaluations_count,
        }

    def _resolve_result(
        self,
        result: ThresholdOptimizationResult | None,
    ) -> ThresholdOptimizationResult:
        """Resolve an explicit result or fall back to the latest stored result."""

        if result is not None:
            return result

        if self._last_result is None:
            raise ValueError("No optimization result is available to persist.")

        return self._last_result

    def _build_thresholds(self) -> np.ndarray:
        """Build an inclusive threshold grid respecting the configured step."""

        return np.arange(
            self.threshold_min,
            self.threshold_max + (self.threshold_step / 2.0),
            self.threshold_step,
            dtype=float,
        )

    def _validate_threshold_range(self) -> None:
        """Validate the configured threshold search range."""

        if self.threshold_step <= 0:
            raise ValueError("threshold_step must be greater than zero.")

        if self.threshold_min > self.threshold_max:
            raise ValueError("threshold_min must be less than or equal to threshold_max.")

        self._validate_threshold_value(self.threshold_min)
        self._validate_threshold_value(self.threshold_max)

    def _validate_threshold_value(self, threshold: float) -> float:
        """Validate a single threshold value."""

        threshold_value = float(threshold)
        if threshold_value < 0.0 or threshold_value > 1.0:
            raise ValueError("Threshold values must be within the [0.0, 1.0] range.")
        return threshold_value

    def _prepare_inputs(
        self,
        y_true: Any,
        y_proba: Any,
    ) -> tuple[pd.Series, pd.Series]:
        """Normalize targets and probabilities and validate their shape."""

        true_series = pd.Series(list(y_true), name="y_true").reset_index(drop=True)
        proba_series = pd.to_numeric(
            pd.Series(list(y_proba), name="y_proba").reset_index(drop=True),
            errors="raise",
        )

        if len(true_series) != len(proba_series):
            raise ValueError("y_true and y_proba must have the same length.")

        if true_series.empty:
            raise ValueError("y_true and y_proba must not be empty.")

        if true_series.isna().any():
            raise ValueError("y_true contains null values.")

        if proba_series.isna().any():
            raise ValueError("y_proba contains null values.")

        if ((proba_series < 0.0) | (proba_series > 1.0)).any():
            raise ValueError("y_proba must contain probabilities within [0.0, 1.0].")

        return true_series, proba_series

    def _is_better_candidate(
        self,
        candidate: dict[str, Any],
        incumbent: dict[str, Any],
    ) -> bool:
        """Compare two candidate thresholds using metric score and tie-breaking."""

        candidate_score = float(candidate[self.optimization_metric])
        incumbent_score = float(incumbent[self.optimization_metric])

        if candidate_score > incumbent_score and not isclose(
            candidate_score,
            incumbent_score,
            rel_tol=0.0,
            abs_tol=FLOAT_TOLERANCE,
        ):
            return True

        if isclose(
            candidate_score,
            incumbent_score,
            rel_tol=0.0,
            abs_tol=FLOAT_TOLERANCE,
        ):
            return float(candidate["threshold"]) < float(incumbent["threshold"])

        return False

    @staticmethod
    def _normalize_optimization_metric(metric_name: str) -> str:
        """Validate and normalize the configured optimization metric."""

        normalized_metric = str(metric_name).strip().lower()
        if normalized_metric not in SUPPORTED_OPTIMIZATION_METRICS:
            supported = ", ".join(sorted(SUPPORTED_OPTIMIZATION_METRICS))
            raise ValueError(
                f"Unsupported optimization_metric='{metric_name}'. "
                f"Supported metrics: {supported}."
            )
        return normalized_metric

    @staticmethod
    def _optional_float(value: Any) -> float | None:
        """Convert optional numeric values to float when present."""

        if value is None:
            return None
        return float(value)

    @staticmethod
    def _safe_ratio(numerator: int, denominator: int) -> float:
        """Return a safe ratio for confusion-derived metrics."""

        if denominator == 0:
            return 0.0
        return numerator / denominator
