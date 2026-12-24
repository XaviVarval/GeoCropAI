"""Regression tests for the Studio automatic ML tuning path."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from src.models.registry import available_model_types, create_model, load_model
from src.models.train import train_model
from src.models.tuning import metrics_at_threshold, optimize_calibration_threshold, run_auto_tuning
from src.models import tuning as tuning_module
from src.models import train as train_module
from src.models.splitting import stratified_group_holdout_indices


def _sample_matrix(seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(120, 5)).astype("float32")
    y = ((X[:, 0] + 0.75 * X[:, 1] - 0.35 * X[:, 2] + rng.normal(0, 0.6, 120)) > 0).astype("int8")
    return X, y


def test_threshold_calibration_can_optimize_mean_group_probability() -> None:
    class ProbabilityEstimator:
        classes_ = np.asarray([0, 1])

        @staticmethod
        def predict_proba(values):
            positive = values[:, 0]
            return np.column_stack((1.0 - positive, positive))

    labels = np.asarray([0, 0, 0, 0, 1, 1, 1, 1], dtype="uint8")
    probabilities = np.asarray([0.1, 0.2, 0.2, 0.3, 0.6, 0.7, 0.7, 0.9], dtype="float64")
    groups = np.asarray(["a", "a", "b", "b", "c", "c", "d", "d"])

    _, metadata = optimize_calibration_threshold(
        ProbabilityEstimator(),
        probabilities.reshape(-1, 1),
        labels,
        groups=groups,
    )

    assert metadata["calibration_samples"] == 8
    assert metadata["calibration_units"] == 4
    assert metadata["selection_unit"] == "group_mean_probability"


@pytest.mark.parametrize("model_type", available_model_types())
def test_auto_tuning_supports_every_registered_algorithm(model_type: str) -> None:
    """Each registered estimator must survive the shared CV search contract."""

    X, y = _sample_matrix()
    X_train, X_test, y_train, _ = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    progress: list[tuple[int, int]] = []
    result = run_auto_tuning(
        model_type=model_type,
        X_train=X_train,
        y_train=y_train,
        base_params=create_model(model_type).hyperparams,
        cv_folds=3,
        search_iterations=1,
        random_state=42,
        progress_callback=lambda completed, total: progress.append((completed, total)),
    )

    assert result.candidates_evaluated >= 1
    assert progress == [(1, 1)]
    assert result.best_params
    assert result.estimator.predict_proba(X_test).shape == (len(X_test), 2)


def test_train_model_persists_calibrated_threshold(tmp_path) -> None:
    """The model artifact and result must expose the learned decision threshold."""

    X, y = _sample_matrix()
    dataset = pd.DataFrame(X, columns=["b1", "b2", "b3", "b4", "b5"])
    dataset["clase"] = y
    dataset_path = tmp_path / "training.csv"
    model_path = tmp_path / "model.pkl"
    dataset.to_csv(dataset_path, index=False)
    progress: list[tuple[float, str]] = []

    result = train_model(
        model_type="random_forest",
        config_path="config/model_config.yaml",
        dataset_path=str(dataset_path),
        model_output=str(model_path),
        test_size=0.25,
        auto_tune=True,
        cv_folds=3,
        search_iterations=1,
        optimize_threshold=True,
        progress_callback=lambda value, stage: progress.append((value, stage)),
    )

    assert progress
    assert [value for value, _stage in progress] == sorted(value for value, _stage in progress)
    assert any("configuración 1/1" in stage for _value, stage in progress)
    assert progress[-1][0] == pytest.approx(0.96)
    assert 0.05 <= result["optimal_threshold"] <= 0.95
    assert result["tuning"]["enabled"] is True
    loaded = load_model(model_path)
    assert loaded.decision_threshold == pytest.approx(result["optimal_threshold"])
    assert loaded.tuning_metadata["calibration"]["enabled"] is True


def test_catboost_cv_caps_native_workers(monkeypatch, tmp_path) -> None:
    """Parallel CV folds must not each start a CatBoost all-core worker pool."""

    pytest.importorskip("catboost")
    monkeypatch.setattr(tuning_module, "resolve_n_jobs", lambda: 1)
    observed_thread_counts: list[int] = []
    original_fit = tuning_module._CatBoostSearchAdapter.fit

    def inspect_fit(estimator, X, y, **fit_params):
        observed_thread_counts.append(estimator.estimator.get_param("thread_count"))
        return original_fit(estimator, X, y, **fit_params)

    monkeypatch.setattr(tuning_module._CatBoostSearchAdapter, "fit", inspect_fit)
    X, y = _sample_matrix()
    X_train, X_test, y_train, _ = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    result = run_auto_tuning(
        model_type="catboost",
        X_train=X_train,
        y_train=y_train,
        base_params=create_model("catboost").hyperparams,
        cv_folds=3,
        search_iterations=1,
        random_state=42,
    )

    assert observed_thread_counts
    assert set(observed_thread_counts) == {1}
    assert result.estimator.predict_proba(X_test).shape == (len(X_test), 2)
    from catboost import CatBoostClassifier
    assert isinstance(result.estimator, CatBoostClassifier)
    native_path = tmp_path / "model.cbm"
    result.estimator.save_model(str(native_path), format="cbm")
    restored = CatBoostClassifier().load_model(str(native_path), format="cbm")
    np.testing.assert_allclose(restored.predict_proba(X_test), result.estimator.predict_proba(X_test))


def test_metrics_at_threshold_keeps_f1_alias() -> None:
    """Studio keeps both legacy ``f1`` and UI-facing ``f1_score`` fields."""

    metrics = metrics_at_threshold([0, 0, 1, 1], [0.1, 0.4, 0.6, 0.9], 0.5)
    assert metrics["f1"] == metrics["f1_score"]
    assert metrics["optimal_threshold"] == 0.5


@pytest.mark.parametrize("grouped", [True, False])
def test_threshold_reservation_precedes_search_and_report_receives_only_test_labels(
    tmp_path, monkeypatch, grouped: bool,
) -> None:
    """Search, threshold selection and final evaluation use disjoint rows."""
    monkeypatch.setattr(tuning_module, "resolve_n_jobs", lambda: 1)
    monkeypatch.setattr(tuning_module, "_historical_candidate", lambda _model: None)
    monkeypatch.setattr(tuning_module, "search_space", lambda _model, _y: {"n_estimators": [8]})
    row_count = 120
    labels = np.repeat([0, 1], row_count // 2)
    frame = pd.DataFrame({
        "row_id": np.arange(row_count),
        "signal": labels + np.arange(row_count) / 1000,
        "clase": labels,
        "especie_original": [f"source-{i}" for i in range(row_count)],
    })
    if grouped:
        frame["polygon_id"] = np.repeat(np.arange(40), 3)
    dataset_path = tmp_path / "data.csv"
    model_path = tmp_path / "model.pkl"
    frame.to_csv(dataset_path, index=False)
    captured = {}
    original_search = train_module.run_auto_tuning
    original_optimize = train_module.optimize_calibration_threshold
    original_report = train_module.build_training_report

    def record_search(**kwargs):
        captured["fit"] = kwargs["X_train"][:, 0].astype(int)
        captured["fit_groups"] = kwargs["groups"]
        return original_search(**kwargs)

    def record_threshold(**kwargs):
        captured["calibration"] = kwargs["X_calibration"][:, 0].astype(int)
        captured["estimator"] = kwargs["estimator"]
        return original_optimize(**kwargs)

    def record_report(**kwargs):
        captured["source_labels"] = kwargs["source_labels"]
        return original_report(**kwargs)

    monkeypatch.setattr(train_module, "run_auto_tuning", record_search)
    monkeypatch.setattr(train_module, "optimize_calibration_threshold", record_threshold)
    monkeypatch.setattr(train_module, "build_training_report", record_report)
    result = train_model(
        dataset_path=str(dataset_path), model_output=str(model_path),
        test_size=0.25, cv_folds=3, search_iterations=1,
    )

    fit = set(captured["fit"])
    calibration = set(captured["calibration"])
    test = {int(value.removeprefix("source-")) for value in captured["source_labels"]}
    if grouped:
        _, expected_test, _ = stratified_group_holdout_indices(
            labels, frame["polygon_id"].astype(str).to_numpy(), test_size=0.25, random_state=42,
        )
    else:
        _, expected_test = train_test_split(
            np.arange(row_count), test_size=0.25, random_state=42, stratify=labels,
        )
    assert captured["source_labels"].tolist() == frame["especie_original"].iloc[expected_test].tolist()
    assert not (fit & calibration or fit & test or calibration & test)
    assert fit | calibration | test == set(range(row_count))
    if grouped:
        partition_groups = [{row // 3 for row in part} for part in (fit, calibration, test)]
        assert not (partition_groups[0] & partition_groups[1]
                    or partition_groups[0] & partition_groups[2]
                    or partition_groups[1] & partition_groups[2])
    loaded = load_model(model_path)
    assert loaded.model.n_estimators == 8
    assert result["hyperparams"]["n_estimators"] == loaded.model.n_estimators
    assert loaded.hyperparams["n_estimators"] == loaded.model.n_estimators
    X_test = frame.loc[sorted(test), ["row_id", "signal"]].to_numpy(dtype="float32")
    y_test = frame.loc[sorted(test), "clase"].to_numpy()
    assert result["f1_score"] == pytest.approx(
        metrics_at_threshold(y_test, loaded.predict_proba(X_test), loaded.decision_threshold)["f1_score"]
    )
    assert result["calibration"]["fit_samples"] == len(fit)
    assert result["calibration"]["calibration_samples"] == len(calibration)
    np.testing.assert_allclose(
        captured["estimator"].predict_proba(frame.loc[sorted(calibration), ["row_id", "signal"]].to_numpy()),
        loaded.model.predict_proba(frame.loc[sorted(calibration), ["row_id", "signal"]].to_numpy()),
    )


@pytest.mark.parametrize("overlap", [False, True])
def test_grouped_search_rejects_invalid_actual_folds(monkeypatch, overlap: bool) -> None:
    class InvalidSplitter:
        def __init__(self, **_kwargs):
            pass

        def split(self, X, y, groups):
            if overlap:
                yield np.array([0, 2, 4, 6]), np.array([1, 3, 5, 7])
            else:
                yield np.arange(4, 12), np.arange(4)

    monkeypatch.setattr(tuning_module, "StratifiedGroupKFold", InvalidSplitter)
    X = np.arange(12, dtype="float32").reshape(-1, 1)
    y = np.repeat([0, 1], 6)
    groups = np.repeat(np.arange(6), 2)
    expected = "comparte polígonos" if overlap else "no contiene ambas clases"
    with pytest.raises(ValueError, match=expected):
        run_auto_tuning("random_forest", X, y, {}, cv_folds=3, groups=groups)


def test_auto_tuning_allows_mixed_labels_only_for_explicit_spatial_groups() -> None:
    rng = np.random.default_rng(27)
    groups = np.repeat(np.arange(15), 4)
    y = np.tile(np.asarray([0, 1, 0, 1], dtype="int8"), 15)
    X = np.column_stack((y + rng.normal(0, 0.1, y.size), rng.normal(size=y.size))).astype("float32")

    with pytest.raises(ValueError, match="Un mismo polygon_id"):
        run_auto_tuning(
            "random_forest", X, y, {}, cv_folds=3, search_iterations=1, groups=groups,
        )

    result = run_auto_tuning(
        "random_forest", X, y, {}, cv_folds=3, search_iterations=1, groups=groups,
        allow_mixed_groups=True,
    )
    assert result.best_params
    assert result.cv_folds == 3


def test_unavailable_threshold_split_uses_default_and_all_training_data(tmp_path, monkeypatch) -> None:
    frame = pd.DataFrame({
        "signal": np.arange(60, dtype=float),
        "clase": np.repeat([0, 1], 30),
        "polygon_id": np.repeat(np.arange(20), 3),
    })
    dataset_path = tmp_path / "data.csv"
    frame.to_csv(dataset_path, index=False)
    original_split = train_module.stratified_group_holdout_indices
    calls = 0

    def split_once(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ValueError("sin polígonos suficientes")
        return original_split(*args, **kwargs)

    monkeypatch.setattr(train_module, "stratified_group_holdout_indices", split_once)
    result = train_model(
        dataset_path=str(dataset_path), model_output=str(tmp_path / "model.pkl"),
        auto_tune=False, n_estimators=5, test_size=0.25,
    )
    calibration = result["calibration"]
    assert calibration["enabled"] is False
    assert "sin polígonos suficientes" in calibration["reason"]
    assert result["decision_threshold"] == 0.5
    assert calibration["fit_samples"] == result["report"]["validation"]["train_samples"]
    assert calibration["fit_samples"] + result["report"]["validation"]["test_samples"] == len(frame)


def test_lightgbm_search_enables_subsampling_and_preserves_effective_parameter(monkeypatch) -> None:
    pytest.importorskip("lightgbm")
    monkeypatch.setattr(tuning_module, "resolve_n_jobs", lambda: 1)
    space = tuning_module.search_space("lightgbm", [0, 1])
    assert space["subsample_freq"] == [1]
    monkeypatch.setattr(tuning_module, "search_space", lambda _model, _y: {
        "n_estimators": [5], "subsample": [0.7], "subsample_freq": [1],
    })
    X, y = _sample_matrix()
    result = run_auto_tuning("lightgbm", X, y, {}, cv_folds=3, search_iterations=1)
    assert result.estimator.get_params()["subsample_freq"] == 1
    assert result.best_params["subsample_freq"] == 1
    assert result.as_dict()["best_params"]["subsample_freq"] == 1
