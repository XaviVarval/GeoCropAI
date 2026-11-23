"""Focused contracts for grouped multiclass training and model interchange."""

from __future__ import annotations

import importlib.util
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import confusion_matrix, f1_score

from src.models.multiclass import _holdout, _partitions, train_multiclass_model
from src.models.registry import load_model
from src.models.random_forest_model import RandomForestCherryModel
from src.models.safe_pickle import safe_pickle_load


@pytest.fixture
def dataset(tmp_path):
    rows = []
    for class_id, label in enumerate(["cerezo", "manzano", "nogal"]):
        for polygon in range(6):
            for sample in range(3):
                rows.append({"especie_original": label, "clase": class_id % 2,
                             "polygon_id": f"{class_id}-{polygon}", "system:index": "x",
                             ".geo": "{}", "signal": class_id * 10 + sample / 10,
                             "other": polygon + sample / 10})
    frame = pd.DataFrame(rows)
    path = tmp_path / "samples.csv"
    frame.to_csv(path, index=False)
    config = tmp_path / "config.yaml"
    config.write_text("models: {}\n", encoding="utf-8")
    return frame, path, config


def _train(dataset, tmp_path, **options):
    frame, path, config = dataset
    model_path = tmp_path / "model.pkl"
    arguments = dict(model_type="random_forest", config_path=config, dataset_path=path,
                     model_output=model_path, test_size=0.3, auto_tune=False,
                     cv_folds=3, search_iterations=2, n_estimators=8, random_state=42)
    arguments.update(options)
    return train_multiclass_model(**arguments), model_path


def test_roundtrip_metrics_and_probability_contract(dataset, tmp_path):
    frame, _, _ = dataset
    progress = []
    metrics, path = _train(dataset, tmp_path, feature_contract="gee_50_v1",
                           optimize_threshold=True, tuning_metric="f1",
                           progress_callback=lambda value, stage: progress.append(value))
    restored = load_model(path)
    assert restored.classification_mode == "multiclass"
    assert restored.feature_contract == "gee_50_v1"
    assert restored.class_names == metrics["class_names"] == ["cerezo", "manzano", "nogal"]
    assert metrics["class_to_id"] == {"cerezo": 0, "manzano": 1, "nogal": 2}
    assert restored.feature_names == ["signal", "other"] == metrics["feature_names"]
    assert metrics["threshold"]["enabled"] is False
    assert progress == sorted(progress) and progress[-1] == 1.0
    X = frame[restored.feature_names].to_numpy(dtype=np.float32)
    probabilities = restored.predict_class_proba(X)
    np.testing.assert_allclose(probabilities, restored.model.predict_proba(X))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    with pytest.raises(ValueError, match="multiclase"):
        restored.predict_proba(X)
    y = frame.especie_original.map(metrics["class_to_id"]).to_numpy()
    groups = frame.polygon_id.to_numpy()
    train, test = _holdout(y, groups, 0.3, 42, None)
    predicted = np.argmax(probabilities[test], axis=1)
    assert metrics["confusion_matrix"] == confusion_matrix(y[test], predicted, labels=[0, 1, 2]).tolist()
    assert metrics["f1_macro"] == pytest.approx(f1_score(y[test], predicted, average="macro"))
    assert not set(groups[train]) & set(groups[test])
    json.dumps(metrics, allow_nan=False)


def test_grouped_auto_tuning_and_fold_integrity(dataset, tmp_path):
    frame, _, _ = dataset
    metrics, path = _train(dataset, tmp_path, auto_tune=True, search_iterations=2)
    assert metrics["tuning"]["metric"] == "f1_macro"
    assert metrics["tuning"]["candidates_evaluated"] == 2
    assert load_model(path).feature_contract is None
    y = frame.especie_original.map(metrics["class_to_id"]).to_numpy()
    groups = frame.polygon_id.to_numpy()
    train, test = _holdout(y, groups, 0.3, 42, 3)
    assert not set(groups[train]) & set(groups[test])
    for fit, val in _partitions(y[train], groups[train], 3, 42):
        assert set(y[train][fit]) == set(y[train][val]) == {0, 1, 2}
        assert not set(groups[train][fit]) & set(groups[train][val])


def test_group_support_and_no_output_on_failure(dataset, tmp_path):
    frame, path, _ = dataset
    frame = frame[~frame.polygon_id.isin(["0-2", "0-3", "0-4", "0-5"])]
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="cerezo.*2 polígonos"):
        _train(dataset, tmp_path)
    assert not (tmp_path / "model.pkl").exists()


def test_selected_classes_filter_before_split_and_are_persisted(dataset, tmp_path):
    frame, path, _ = dataset
    frame = frame[~frame.polygon_id.isin(["2-1", "2-2", "2-3", "2-4", "2-5"])]
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="nogal.*1 polígonos"):
        _train(dataset, tmp_path)
    metrics, checkpoint = _train(dataset, tmp_path, selected_classes=["manzano", "cerezo"])
    restored = load_model(checkpoint)
    assert metrics["class_names"] == ["cerezo", "manzano"]
    assert restored.selected_classes == metrics["selected_classes"] == ["cerezo", "manzano"]
    assert restored.class_distribution == metrics["class_distribution"] == {
        "cerezo": {"samples": 18, "polygons": 6},
        "manzano": {"samples": 18, "polygons": 6},
    }
    assert len(metrics["confusion_matrix"]) == 2
    X = frame[restored.feature_names].to_numpy(dtype=np.float32)
    assert restored.predict_class_proba(X).shape == (len(frame), 2)
    with pytest.raises(ValueError, match="multiclase"):
        restored.predict_proba(X)


@pytest.mark.parametrize("selection, message", [
    (["cerezo"], "al menos dos"),
    (["cerezo", "cerezo"], "duplicados"),
    (["cerezo", "desconocida"], "desconocida"),
])
def test_invalid_selected_classes_fail(dataset, tmp_path, selection, message):
    with pytest.raises(ValueError, match=message):
        _train(dataset, tmp_path, selected_classes=selection)
    assert not (tmp_path / "model.pkl").exists()


def test_rejects_mixed_polygon_and_unsupported_tuning(dataset, tmp_path):
    frame, path, _ = dataset
    frame.loc[0, "polygon_id"] = frame.loc[20, "polygon_id"]
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="más de una clase"):
        _train(dataset, tmp_path)
    with pytest.raises(ValueError, match="tuning_metric"):
        _train(dataset, tmp_path, tuning_metric="roc_auc")


def test_three_groups_cannot_satisfy_three_cv_folds_after_holdout(dataset, tmp_path):
    frame, path, _ = dataset
    frame = frame[frame.polygon_id.str[-1].isin(["0", "1", "2"])]
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="soporte suficiente"):
        _train(dataset, tmp_path, auto_tune=True)
    assert not (tmp_path / "model.pkl").exists()


def test_binary_roundtrip_preserves_positive_class_probability(tmp_path):
    model = RandomForestCherryModel(n_estimators=5, random_state=42)
    X = np.arange(40, dtype=np.float32).reshape(-1, 2)
    y = np.array([0, 1] * 10)
    model.train(X, y, feature_names=["a", "b"])
    expected = model.predict_proba(X)
    path = tmp_path / "binary.pkl"
    model.save(path)
    assert "feature_contract" not in safe_pickle_load(path)
    restored = load_model(path)
    np.testing.assert_array_equal(restored.predict_proba(X), expected)
    np.testing.assert_array_equal(restored.predict_class_proba(X), restored.model.predict_proba(X))
    assert restored.classification_mode == "binary" and restored.class_names == []
    restored.feature_contract = "gee_60_v1"
    restored.save(path)
    loaded_with_contract = load_model(path)
    assert loaded_with_contract.feature_contract == "gee_60_v1"
    np.testing.assert_array_equal(loaded_with_contract.predict_proba(X), expected)


def test_probability_columns_follow_class_names_when_estimator_order_differs():
    class ReorderedEstimator:
        classes_ = np.array([2, 0, 1])

        def predict_proba(self, values):
            return np.tile([0.6, 0.1, 0.3], (len(values), 1))

    model = RandomForestCherryModel(n_estimators=1)
    model.model = ReorderedEstimator()
    model.is_fitted = True
    model.class_names = ["cerezo", "manzano", "nogal"]
    model.classification_mode = "multiclass"
    np.testing.assert_allclose(model.predict_class_proba(np.zeros((1, 2))), [[0.1, 0.3, 0.6]])


@pytest.mark.parametrize("algorithm,package,overrides", [
    ("xgboost", "xgboost", {"n_estimators": 4, "max_depth": 2, "n_jobs": 1}),
    ("lightgbm", "lightgbm", {"n_estimators": 4, "n_jobs": 1}),
    ("catboost", "catboost", {"iterations": 4, "depth": 2, "thread_count": 1}),
])
def test_optional_algorithms_roundtrip(dataset, tmp_path, algorithm, package, overrides):
    if importlib.util.find_spec(package) is None:
        pytest.skip(f"{package} no instalado")
    frame, _, _ = dataset
    metrics, path = _train(dataset, tmp_path, model_type=algorithm, **overrides)
    restored = load_model(path)
    probabilities = restored.predict_class_proba(frame[metrics["feature_names"]].to_numpy(dtype=np.float32))
    np.testing.assert_allclose(probabilities, restored.model.predict_proba(frame[metrics["feature_names"]].to_numpy(dtype=np.float32)))
    assert probabilities.shape == (len(frame), 3)
