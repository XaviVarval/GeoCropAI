"""Tests for the shared TrainingContext data contract."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training_context import TrainingContext


def test_default_values_are_safe() -> None:
    """A new context should start with neutral defaults."""

    context = TrainingContext()

    assert context.algorithm is None
    assert context.parameters == {}
    assert context.dataset_file is None
    assert context.target_column == ""
    assert context.excluded_columns == []
    assert context.variables == []
    assert context.metrics_default == {}
    assert context.metrics_optimal == {}
    assert context.plot_files == {}
    assert context.artifact_paths == {}
    assert context.warnings == []
    assert context.errors == []
    assert context.stage_durations == {}


def test_mutable_defaults_are_not_shared_between_instances() -> None:
    """Each instance should own its own lists and dictionaries."""

    first = TrainingContext()
    second = TrainingContext()

    first.excluded_columns.append("geometry")
    first.parameters["max_depth"] = 6
    first.warnings.append("warn")
    first.plot_files["roc"] = Path("roc.png")

    assert second.excluded_columns == []
    assert second.parameters == {}
    assert second.warnings == []
    assert second.plot_files == {}


def test_add_warning_appends_message() -> None:
    """Warnings should be accumulated in insertion order."""

    context = TrainingContext()
    context.add_warning("column geometry excluded")

    assert context.warnings == ["column geometry excluded"]


def test_add_error_appends_message() -> None:
    """Errors should be accumulated in insertion order."""

    context = TrainingContext()
    context.add_error("dataset file missing")

    assert context.errors == ["dataset file missing"]


def test_register_artifact_converts_to_path() -> None:
    """Artifact registration should normalize the incoming path value."""

    context = TrainingContext()
    artifact_path = context.register_artifact("model", "modelos/xgboost_model.pkl")

    assert artifact_path == Path("modelos/xgboost_model.pkl")
    assert context.artifact_paths["model"] == Path("modelos/xgboost_model.pkl")


def test_register_stage_duration_stores_seconds() -> None:
    """Stage durations should be tracked by stage name."""

    context = TrainingContext()
    context.register_stage_duration("train", 12.5)

    assert context.stage_durations == {"train": 12.5}


def test_to_summary_dict_is_json_serializable() -> None:
    """The summary payload should be safe to serialize with json.dumps()."""

    context = TrainingContext(
        algorithm="XGBoost",
        parameters={"max_depth": 6},
        dataset_file=Path("datasets/training.csv"),
        target_column="clase",
        excluded_columns=["geometry"],
        test_size=0.3,
        random_state=42,
        variables=["B2_inv23", "NDVI_inv23"],
        initial_samples=100,
        final_samples=95,
        dropped_null_rows=5,
        training_samples=66,
        test_samples=29,
        features_count=2,
        class_distribution={"0": 70, "1": 25},
        dataset_summary={"null_policy": "dropna"},
        training_time_seconds=15.2,
        default_threshold=0.5,
        optimal_threshold=0.33,
        metrics_default={"f1": 0.88},
        metrics_optimal={"f1": 0.9, "roc_auc": 0.98},
        model_file=Path("modelos/xgboost_model.pkl"),
        variables_file=Path("modelos/xgboost_variables.pkl"),
        threshold_file=Path("modelos/xgboost_threshold.pkl"),
        importance_file=Path("resultados/importance.csv"),
        threshold_table_file=Path("resultados/thresholds.csv"),
        report_txt_file=Path("resultados/report.txt"),
        report_json_file=Path("resultados/report.json"),
        plot_files={"roc_curve": Path("resultados/roc_curve.png")},
        experiment_id="exp-001",
        model_id="model-001",
        experiment_record={"status": "completed"},
        model_record={"status": "registered"},
        total_time_seconds=23.7,
        started_at="2026-07-12T10:00:00",
        finished_at="2026-07-12T10:00:24",
    )
    context.register_artifact("model", Path("modelos/xgboost_model.pkl"))
    context.register_stage_duration("dataset", 1.2)
    context.add_warning("dropped 5 null rows")
    context.add_error("example error")
    context.dataframe = object()
    context.X_train = object()
    context.X_test = object()
    context.y_train = object()
    context.y_test = object()
    context.model = object()
    context.probabilities = object()
    context.predictions_default = object()
    context.predictions_optimal = object()
    context.feature_importance = object()
    context.confusion_matrix_default = object()
    context.confusion_matrix_optimal = object()
    context.threshold_table = object()

    summary = context.to_summary_dict()

    json.dumps(summary)

    forbidden_keys = {
        "dataframe",
        "X_train",
        "X_test",
        "y_train",
        "y_test",
        "model",
        "probabilities",
        "predictions_default",
        "predictions_optimal",
        "feature_importance",
        "confusion_matrix_default",
        "confusion_matrix_optimal",
        "threshold_table",
    }
    assert forbidden_keys.isdisjoint(summary)
    assert summary["dataset_file"] == str(Path("datasets/training.csv"))
    assert summary["model_file"] == str(Path("modelos/xgboost_model.pkl"))
    assert summary["plot_files"] == {
        "roc_curve": str(Path("resultados/roc_curve.png"))
    }
    assert summary["artifact_paths"] == {
        "model": str(Path("modelos/xgboost_model.pkl"))
    }
    assert summary["metrics_default"] == {"f1": 0.88}
    assert summary["metrics_optimal"] == {"f1": 0.9, "roc_auc": 0.98}
    assert summary["warnings"] == ["dropped 5 null rows"]
    assert summary["errors"] == ["example error"]
