"""Reusable, bounded hyperparameter tuning for GeoCropAI classifiers.

The original GeoCropAI experiments used ``RandomizedSearchCV`` but the Studio
worker was bypassing that code and training a single estimator with a small
fixed configuration.  This module keeps the search in the shared training
path so every algorithm selected in Studio gets the same reproducible
contract:

* a stratified CV search on the training partition;
* an untouched holdout for the final report;
* a separate calibration split for the decision threshold;
* JSON-safe metadata that can be persisted in the experiment record.

This is intentionally a bounded search.  It reports the best measured
configuration; it does not claim a global optimum.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import (
    ParameterSampler,
    RandomizedSearchCV,
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_validate,
)

from src.models.reporting import aggregate_group_probabilities

from src.models.base import resolve_n_jobs
from src.models.registry import create_model
from src.models.splitting import groups_per_class
from src.threshold_optimizer import ThresholdOptimizer


SUPPORTED_TUNING_METRICS = {"f1", "roc_auc", "average_precision"}


@dataclass(slots=True)
class TuningResult:
    """The compact output needed by the training and Studio layers."""

    estimator: Any
    best_params: dict[str, Any]
    best_cv_score: float
    cv_mean: float
    cv_std: float
    cv_folds: int
    search_iterations: int
    candidates_evaluated: int
    top_results: list[dict[str, Any]]
    metric: str
    selection_source: str

    def as_dict(self) -> dict[str, Any]:
        """Return JSON-safe tuning metadata."""

        return {
            "enabled": True,
            "metric": self.metric,
            "best_cv_score": self.best_cv_score,
            "cv_mean": self.cv_mean,
            "cv_std": self.cv_std,
            "cv_folds": self.cv_folds,
            "search_iterations": self.search_iterations,
            "candidates_evaluated": self.candidates_evaluated,
            "best_params": _json_safe(self.best_params),
            "top_results": _json_safe(self.top_results),
            "selection_source": self.selection_source,
        }


class _CatBoostSearchAdapter(ClassifierMixin, BaseEstimator):
    """Small sklearn compatibility shim for older CatBoost/sklearn pairs.

    CatBoost exposes the sklearn API but older releases do not implement the
    ``__sklearn_tags__`` protocol introduced by newer scikit-learn versions.
    The adapter keeps CatBoost's native estimator for fitting while providing
    the tags and parameter semantics required by ``RandomizedSearchCV``.
    """

    def __init__(self, **params: Any) -> None:
        self.params = dict(params)
        self.estimator = None
        self._rebuild()

    def _rebuild(self) -> None:
        from catboost import CatBoostClassifier

        self.estimator = CatBoostClassifier(**self.params)

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        return dict(self.params)

    def set_params(self, **params: Any) -> "_CatBoostSearchAdapter":
        self.params.update(params)
        self._rebuild()
        return self

    def fit(self, X: Any, y: Any, **fit_params: Any) -> "_CatBoostSearchAdapter":
        self.estimator.fit(X, y, **fit_params)
        self.classes_ = self.estimator.classes_
        return self

    def predict(self, X: Any) -> Any:
        return self.estimator.predict(X)

    def predict_proba(self, X: Any) -> Any:
        return self.estimator.predict_proba(X)

    @property
    def feature_importances_(self) -> Any:
        return self.estimator.feature_importances_


def _json_safe(value: Any) -> Any:
    """Convert numpy/scikit-learn values into values accepted by JSON."""

    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _positive_class_ratio(y_train: Any) -> float:
    """Return the negative/positive ratio for optional imbalance handling."""

    values = pd.Series(y_train)
    counts = values.value_counts()
    if 0 not in counts or 1 not in counts or counts[1] == 0:
        return 1.0
    return float(counts[0] / counts[1])


def search_space(model_type: str, y_train: Any) -> dict[str, list[Any]]:
    """Return an algorithm-specific bounded search space.

    The ranges preserve the successful historical XGBoost search and add
    equivalent regularization/capacity controls for RF, CatBoost and
    LightGBM.  All values are deliberately explicit to make runs reproducible
    and easy to inspect in an experiment report.
    """

    imbalance_ratio = _positive_class_ratio(y_train)
    spaces: dict[str, dict[str, list[Any]]] = {
        "random_forest": {
            "n_estimators": [300, 500, 700, 900],
            "max_depth": [None, 10, 20, 30, 40],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "max_features": ["sqrt", "log2", None],
            "bootstrap": [True, False],
            "class_weight": ["balanced", "balanced_subsample"],
        },
        "xgboost": {
            "n_estimators": [300, 500, 700, 900, 1100],
            "max_depth": [3, 4, 5, 6, 8],
            "learning_rate": [0.01, 0.03, 0.05, 0.07, 0.1],
            "subsample": [0.7, 0.8, 0.9, 1.0],
            "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
            "min_child_weight": [1, 3, 5, 7],
            "gamma": [0.0, 0.1, 0.2, 0.5],
            "reg_alpha": [0.0, 0.01, 0.1, 1.0],
            "reg_lambda": [1.0, 1.5, 2.0, 3.0],
            "scale_pos_weight": [1.0, max(1.0, imbalance_ratio * 0.5), imbalance_ratio],
        },
        "catboost": {
            "iterations": [300, 500, 700, 900],
            "depth": [4, 6, 8, 10],
            "learning_rate": [0.02, 0.05, 0.1],
            "l2_leaf_reg": [1.0, 3.0, 5.0, 10.0],
            "random_strength": [0.0, 0.5, 1.0, 2.0],
            "auto_class_weights": [None, "Balanced"],
        },
        "lightgbm": {
            "n_estimators": [300, 500, 700, 900],
            "num_leaves": [15, 31, 63, 127],
            "max_depth": [-1, 5, 10, 15],
            "learning_rate": [0.02, 0.05, 0.1],
            "subsample": [0.7, 0.8, 0.9, 1.0],
            "subsample_freq": [1],
            "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
            "min_child_samples": [10, 20, 30, 50],
            "reg_alpha": [0.0, 0.01, 0.1, 1.0],
            "reg_lambda": [0.0, 0.1, 1.0, 3.0],
        },
    }
    try:
        return spaces[model_type]
    except KeyError as exc:
        raise ValueError(f"No hay espacio de tuning para '{model_type}'.") from exc


def _historical_candidate(model_type: str) -> dict[str, Any] | None:
    """Return proven project configurations as explicit CV candidates.

    These values come from the checked-in GeoCropAI experiment artifacts.  A
    randomized search is allowed to beat them, but never to silently discard
    a configuration that was already validated on this project.
    """

    candidates: dict[str, dict[str, Any]] = {
        "random_forest": {
            "n_estimators": 700,
            "max_depth": 30,
            "min_samples_split": 5,
            "min_samples_leaf": 4,
            "max_features": "sqrt",
            "bootstrap": True,
            "class_weight": "balanced_subsample",
            "random_state": 42,
        },
        "xgboost": {
            "n_estimators": 700,
            "max_depth": 8,
            "learning_rate": 0.07,
            "subsample": 0.8,
            "colsample_bytree": 1.0,
            "min_child_weight": 3,
            "gamma": 0.0,
            "reg_alpha": 0.01,
            "reg_lambda": 3.0,
            "random_state": 42,
            "eval_metric": "logloss",
        },
    }
    return candidates.get(model_type)


def _set_single_worker(estimator: Any) -> None:
    """Avoid nested CPU oversubscription during parallel CV."""

    for attribute in ("n_jobs", "thread_count"):
        if hasattr(estimator, attribute):
            try:
                setattr(estimator, attribute, 1)
            except (AttributeError, TypeError):
                pass


def _set_runtime_workers(estimator: Any) -> None:
    """Restore the configured worker count after the search."""

    for attribute in ("n_jobs", "thread_count"):
        if hasattr(estimator, attribute):
            try:
                setattr(estimator, attribute, resolve_n_jobs())
            except (AttributeError, TypeError):
                pass


def run_auto_tuning(
    model_type: str,
    X_train: Any,
    y_train: Any,
    base_params: dict[str, Any],
    *,
    cv_folds: int = 5,
    search_iterations: int = 20,
    scoring: str = "f1",
    random_state: int = 42,
    groups: Any | None = None,
    allow_mixed_groups: bool = False,
    progress_callback: Callable[[int, int], None] | None = None,
) -> TuningResult:
    """Fit a bounded randomized CV search for one registered algorithm."""

    normalized_scoring = str(scoring).strip().lower()
    if normalized_scoring not in SUPPORTED_TUNING_METRICS:
        supported = ", ".join(sorted(SUPPORTED_TUNING_METRICS))
        raise ValueError(f"Métrica de tuning no soportada: '{scoring}'. Usa: {supported}.")
    if cv_folds < 3:
        raise ValueError("cv_folds debe ser al menos 3.")
    if search_iterations < 1:
        raise ValueError("search_iterations debe ser positivo.")

    class_counts = pd.Series(y_train).value_counts()
    if len(class_counts) < 2:
        raise ValueError("El target debe contener dos clases para entrenar un clasificador.")
    groups_array = None if groups is None else np.asarray(groups, dtype=object).reshape(-1)
    effective_cv_folds = int(cv_folds)
    if groups_array is None:
        if int(class_counts.min()) < cv_folds:
            raise ValueError(
                f"La clase minoritaria tiene {int(class_counts.min())} muestras; "
                f"no alcanza para {cv_folds} folds estratificados."
            )
    else:
        group_support = groups_per_class(
            y_train,
            groups_array,
            allow_mixed_groups=allow_mixed_groups,
        )
        effective_cv_folds = min(int(cv_folds), min(group_support.values(), default=0))
        if effective_cv_folds < 3:
            group_kind = "bloques espaciales" if allow_mixed_groups else "polígonos"
            raise ValueError(
                f"La búsqueda con validación por {group_kind} necesita al menos tres {group_kind} "
                "distintos por clase dentro de train. Reduce el tamaño de prueba o añade grupos."
            )

    model = create_model(model_type, **base_params)
    estimator = model.model
    if model_type == "catboost":
        # CatBoost otherwise uses every core inside each parallel CV fold,
        # multiplying the outer joblib workers and making training appear hung.
        estimator.set_params(thread_count=1)
        estimator = _CatBoostSearchAdapter(**estimator.get_params())
    _set_single_worker(estimator)
    cv = (
        StratifiedGroupKFold(n_splits=effective_cv_folds, shuffle=True, random_state=random_state)
        if groups_array is not None
        else StratifiedKFold(n_splits=effective_cv_folds, shuffle=True, random_state=random_state)
    )
    if groups_array is not None:
        # Stratification is approximate with groups of unequal sizes. Validate
        # the actual folds, not just the number of groups available per class.
        cv = list(cv.split(X_train, y_train, groups_array))
        labels = np.asarray(y_train)
        for fold, (fit_indexes, validation_indexes) in enumerate(cv, start=1):
            if (np.unique(labels[fit_indexes]).size != 2
                    or np.unique(labels[validation_indexes]).size != 2):
                raise ValueError(
                    f"El pliegue agrupado {fold} no contiene ambas clases en entrenamiento y validación. "
                    "Reduce los pliegues o añade polígonos de ambas clases."
                )
            if set(groups_array[fit_indexes]).intersection(groups_array[validation_indexes]):
                raise ValueError(f"El pliegue agrupado {fold} comparte polígonos entre entrenamiento y validación.")
    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=search_space(model_type, y_train),
        n_iter=search_iterations,
        scoring=normalized_scoring,
        n_jobs=resolve_n_jobs(),
        cv=cv,
        refit=True,
        random_state=random_state,
        return_train_score=True,
        error_score="raise",
    )
    if progress_callback is not None:
        # Evaluate one full CV candidate at a time. Each callback therefore
        # reports completed fits, not just work submitted to joblib.
        candidates = list(ParameterSampler(
            search.param_distributions,
            n_iter=search.n_iter,
            random_state=search.random_state,
        ))

        def evaluate_candidates_with_progress(evaluate_candidates) -> None:
            total_candidates = len(candidates)
            for completed, candidate in enumerate(candidates, start=1):
                evaluate_candidates([candidate])
                progress_callback(completed, total_candidates)

        # RandomizedSearchCV exposes _run_search for choosing how candidate
        # batches are dispatched. Keeping the default path untouched avoids
        # changing CLI training behavior when no callback was requested.
        search._run_search = evaluate_candidates_with_progress
    search.fit(X_train, y_train, groups=groups_array)
    best_estimator = search.best_estimator_
    if isinstance(best_estimator, _CatBoostSearchAdapter):
        best_estimator = best_estimator.estimator
    _set_runtime_workers(best_estimator)

    cv_results = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    top_results: list[dict[str, Any]] = []
    for _, row in cv_results.head(10).iterrows():
        top_results.append(
            {
                "rank": int(row["rank_test_score"]),
                "mean_test_score": float(row["mean_test_score"]),
                "std_test_score": float(row["std_test_score"]),
                "mean_train_score": float(row["mean_train_score"]),
                "params": row["params"],
            }
        )

    best_score = float(search.best_score_)
    selection_source = "randomized_search"

    # Compare the known project winner using the exact same folds.  This adds
    # a small, transparent validation cost but prevents a bounded random draw
    # from regressing a previously measured configuration.
    historical_params = _historical_candidate(model_type)
    if historical_params:
        historical_model = create_model(model_type, **historical_params).model
        _set_single_worker(historical_model)
        historical_scores = cross_validate(
            historical_model,
            X_train,
            y_train,
            cv=cv,
            scoring=normalized_scoring,
            n_jobs=resolve_n_jobs(),
            return_train_score=True,
            groups=groups_array,
        )
        historical_mean = float(np.mean(historical_scores["test_score"]))
        historical_std = float(np.std(historical_scores["test_score"]))
        top_results.append(
            {
                "rank": None,
                "mean_test_score": historical_mean,
                "std_test_score": historical_std,
                "mean_train_score": float(np.mean(historical_scores["train_score"])),
                "params": historical_params,
                "source": "historical_baseline",
            }
        )
        if historical_mean > best_score:
            historical_model.fit(X_train, y_train)
            _set_runtime_workers(historical_model)
            best_estimator = historical_model
            best_score = historical_mean
            selection_source = "historical_baseline"

    # Store the parameters of the actual native estimator, including defaults
    # and runtime settings, rather than only the sampled search dimensions.
    best_params = best_estimator.get_params(deep=False)
    return TuningResult(
        estimator=best_estimator,
        best_params=_json_safe(best_params),
        best_cv_score=best_score,
        cv_mean=best_score,
        cv_std=(historical_std if selection_source == "historical_baseline" else float(search.cv_results_["std_test_score"][search.best_index_])),
        cv_folds=effective_cv_folds,
        search_iterations=search_iterations,
        candidates_evaluated=len(search.cv_results_["params"]) + (1 if historical_params else 0),
        top_results=top_results,
        metric=normalized_scoring,
        selection_source=selection_source,
    )


def optimize_calibration_threshold(
    estimator: Any,
    X_calibration: Any,
    y_calibration: Any,
    *,
    optimization_metric: str = "f1",
    calibration_metadata: dict[str, Any] | None = None,
    groups: Any | None = None,
) -> tuple[float, dict[str, Any]]:
    """Choose a threshold for the fitted estimator on previously reserved data."""
    labels = np.asarray(getattr(estimator, "classes_", []))
    positive_index = np.flatnonzero(labels == 1)
    if positive_index.size != 1:
        raise ValueError("El estimador no contiene exactamente una clase positiva 1.")
    probabilities = estimator.predict_proba(X_calibration)[:, positive_index[0]]
    labels_for_threshold = np.asarray(y_calibration)
    selection_unit = "sample"
    calibration_units = int(len(labels_for_threshold))
    if groups is not None:
        labels_for_threshold, probabilities, _group_sizes = aggregate_group_probabilities(
            labels_for_threshold,
            np.asarray(probabilities, dtype="float64"),
            groups,
        )
        selection_unit = "group_mean_probability"
        calibration_units = int(len(labels_for_threshold))

    optimizer = ThresholdOptimizer(
        threshold_min=0.05,
        threshold_max=0.95,
        threshold_step=0.01,
        optimization_metric=optimization_metric,
    )
    result = optimizer.optimize(labels_for_threshold, probabilities)
    return float(result.best_threshold), {
        "enabled": True,
        "calibration_samples": int(len(y_calibration)),
        "calibration_units": calibration_units,
        "selection_unit": selection_unit,
        "optimization_metric": optimization_metric,
        "best_metrics": _json_safe(result.best_metrics),
        "evaluations_count": int(result.evaluations_count),
        **(calibration_metadata or {}),
    }


def metrics_at_threshold(y_true: Any, probabilities: Any, threshold: float) -> dict[str, Any]:
    """Compute the public metric names used by the Studio experiment view."""

    from src.evaluation_engine import calculate_classification_metrics

    predictions = (np.asarray(probabilities) >= float(threshold)).astype(int)
    metrics = calculate_classification_metrics(y_true, predictions, probabilities)
    metrics["f1_score"] = float(metrics["f1"])
    metrics["threshold"] = float(threshold)
    metrics["optimal_threshold"] = float(threshold)
    return _json_safe(metrics)
