"""Tests for the modern TrainingReportEngine."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training_report_engine import TrainingReportEngine
from src.utils import load_json


def _sample_inputs(tmp_path: Path) -> dict[str, object]:
    """Build a compact but realistic training report payload."""

    return {
        "pipeline_version": "v2",
        "algorithm": "XGBoost",
        "parameters": {"max_depth": 6, "learning_rate": 0.05},
        "dataset": Path("datasets/training.csv"),
        "train_samples": 70,
        "test_samples": 30,
        "variables": ["f1", "f2", "f3"],
        "null_policy": "dropna (sin filas eliminadas)",
        "training_time_seconds": 12.34,
        "default_threshold": 0.50,
        "optimal_threshold": 0.33,
        "metrics_default": {
            "accuracy": 0.94,
            "precision": 0.91,
            "recall": 0.85,
            "f1": 0.88,
            "specificity": 0.96,
            "sensitivity": 0.85,
            "roc_auc": 0.98,
            "pr_auc": 0.96,
        },
        "metrics_optimal": {
            "accuracy": 0.95,
            "precision": 0.90,
            "recall": 0.88,
            "f1": 0.89,
            "specificity": 0.97,
            "sensitivity": 0.88,
            "roc_auc": 0.98,
            "pr_auc": 0.96,
        },
        "confusion_matrix": pd.DataFrame(
            [[18, 1], [2, 9]],
            index=["true_0", "true_1"],
            columns=["pred_0", "pred_1"],
        ),
        "artifact_paths": {
            "model": tmp_path / "xgboost_model.pkl",
            "variables": tmp_path / "xgboost_variables.pkl",
        },
        "feature_importance": pd.DataFrame(
            {
                "variable": ["f1", "f2"],
                "importancia": [0.7, 0.3],
            }
        ),
        "experiment_id": "EXP-001",
        "model_id": "MODEL-001",
        "stage_durations": {"train_model": 0.5, "register_model": 0.1},
        "total_time_seconds": 12.78,
        "generated_at": "2026-07-12 12:00:00",
    }


def test_build_summary_is_serializable_and_contains_expected_sections(
    tmp_path: Path,
) -> None:
    """Summary output should include framework, metrics, artifacts, and top variables."""

    engine = TrainingReportEngine(
        report_txt_file=tmp_path / "report.txt",
        report_json_file=tmp_path / "report.json",
    )
    summary = engine.build_summary(**_sample_inputs(tmp_path))

    assert summary["pipeline_version"] == "v2"
    assert summary["training"]["algorithm"] == "XGBoost"
    assert summary["training"]["variables_count"] == 3
    assert summary["metrics_default"]["roc_auc"] == 0.98
    assert summary["metrics_optimal"]["f1"] == 0.89
    assert summary["artifacts"]["model"].endswith("xgboost_model.pkl")
    assert summary["top_variables"][0]["variable"] == "f1"
    assert summary["confusion_matrix"]["columns"] == ["pred_0", "pred_1"]


def test_generate_writes_txt_and_json_reports(tmp_path: Path) -> None:
    """generate() should persist both report outputs."""

    txt_path = tmp_path / "reporte_modelo_Sector_2.txt"
    json_path = tmp_path / "reporte_modelo_Sector_2.json"
    engine = TrainingReportEngine(
        report_txt_file=txt_path,
        report_json_file=json_path,
    )

    outputs = engine.generate(**_sample_inputs(tmp_path))

    assert outputs == {"report_txt": txt_path, "report_json": json_path}
    assert txt_path.exists()
    assert json_path.exists()

    report_text = txt_path.read_text(encoding="utf-8")
    assert "Pipeline" in report_text
    assert "Algoritmo" in report_text
    assert "Threshold 0.50" in report_text
    assert "Threshold optimo" in report_text
    assert "ROC AUC" in report_text
    assert "MATRIZ DE CONFUSION" in report_text
    assert "TOP VARIABLES" in report_text

    report_json = load_json(json_path)
    assert report_json["generated_at"] == "2026-07-12 12:00:00"
    assert report_json["metrics_optimal"]["pr_auc"] == 0.96
    assert report_json["experiment_id"] == "EXP-001"


def test_build_summary_validates_feature_importance_columns(tmp_path: Path) -> None:
    """Feature importance inputs should validate the expected legacy columns."""

    engine = TrainingReportEngine(
        report_txt_file=tmp_path / "report.txt",
        report_json_file=tmp_path / "report.json",
    )
    payload = _sample_inputs(tmp_path)
    payload["feature_importance"] = pd.DataFrame({"feature": ["f1"], "importance": [1.0]})

    try:
        engine.build_summary(**payload)
    except ValueError as error:
        assert "variable" in str(error)
        assert "importancia" in str(error)
    else:
        raise AssertionError("Expected ValueError for invalid feature importance columns.")
