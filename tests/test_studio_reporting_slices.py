"""Regression tests for the model report consumed by GeoCrop Studio."""

import numpy as np
import pandas as pd
import pytest

from src.models.reporting import build_training_report
from src.models.train import evaluate_model


def make_report(**kwargs):
    values = {
        "y_train": np.array([0, 1, 0, 1]),
        "y_test": np.array([0, 1, 1, 0]),
        "probabilities": np.array([0.1, 0.8, 0.4, 0.7]),
        "threshold": 0.5,
        "threshold_selection": {},
        "random_state": 42,
        "test_size": 0.3,
        "class_distribution": {"0": 2, "1": 2},
    }
    values.update(kwargs)
    return build_training_report(**values)


def test_precision_recall_curve_uses_recall_as_x_axis():
    report = make_report()
    assert report["schema_version"] == 2
    points = report["charts"]["precision_recall"]["points"]
    assert points[0] == {"x": 1.0, "y": 0.5}
    assert points[-1] == {"x": 0.0, "y": 1.0}


def test_slices_distinguish_recall_from_false_positive_rate():
    report = make_report(source_labels=["CEREZO", "CEREZO", "OTRO", "OTRO"])
    slices = {item["label"]: item for item in report["source_label_slices"]}
    assert slices["CEREZO"]["positive_recall"] == 1.0
    assert slices["CEREZO"]["false_positive_rate"] == 0.0
    assert slices["OTRO"]["positive_recall"] == 0.0
    assert slices["OTRO"]["false_positive_rate"] == 1.0


def test_slice_labels_must_match_holdout_size():
    with pytest.raises(ValueError, match="muestras de prueba"):
        make_report(source_labels=["CEREZO"])


def test_brier_depends_on_binary_target_not_number_of_source_labels():
    report = make_report(source_labels=["MANZANO", "CEREZO", "CEREZO", "PERAL"])
    assert report["probability_quality"]["brier_score"] == pytest.approx(0.225)


def test_loaded_model_evaluation_does_not_claim_independence(tmp_path):
    dataset = tmp_path / "data.csv"
    pd.DataFrame({"band": list(range(20)), "clase": [0, 1] * 10}).to_csv(dataset, index=False)

    class Model:
        feature_names = ["band"]

        def evaluate(self, x, y):
            return {"evaluated_rows": len(y)}

    result = evaluate_model(Model(), test_size=0.3, random_state=42, dataset_path=str(dataset))
    assert result["metrics"]["evaluated_rows"] == 6
    assert result["validation"]["scope"] == "descriptive_independence_unverified"
    assert "No se pudo verificar" in result["validation"]["warning"]
