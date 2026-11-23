"""Tests for the modern TrainingPipeline v2 orchestration."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_loader import DatasetSplit
from src.threshold_optimizer import ThresholdOptimizationResult
from src.trainer import TrainingResult
from src.training_pipeline import TrainingPipeline, TrainingPipelineResult


class FakeDatasetLoader:
    """Tiny deterministic dataset loader stub."""

    dataset_file = Path("datasets/fake.csv")
    target_column = "clase"
    excluded_columns = ["geometry"]
    test_size = 0.3
    random_state = 42

    def __init__(self) -> None:
        self.calls = 0

    def run(self) -> DatasetSplit:
        self.calls += 1
        X_train = pd.DataFrame({"f1": [0.1, 0.2, 0.8, 0.9], "f2": [1, 2, 3, 4]})
        X_test = pd.DataFrame({"f1": [0.3, 0.7], "f2": [5, 6]})
        y_train = pd.Series([0, 0, 1, 1], name="clase")
        y_test = pd.Series([0, 1], name="clase")
        summary = {
            "dataset_file": str(self.dataset_file),
            "initial_samples": 6,
            "final_samples": 6,
            "dropped_null_rows": 0,
            "training_samples": 4,
            "test_samples": 2,
            "features_count": 2,
            "class_distribution": {"counts": {"0": 3, "1": 3}},
        }
        return DatasetSplit(
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            variables=["f1", "f2"],
            dataframe=pd.concat([X_train, X_test], ignore_index=True),
            summary=summary,
        )


class FakeModel:
    """Predictable probability model stub."""

    def predict_proba(self, X_test: pd.DataFrame) -> list[list[float]]:
        return [[0.8, 0.2], [0.1, 0.9]]


class FakeThresholdOptimizer:
    """Threshold optimizer stub that records persistence."""

    def __init__(self) -> None:
        self.optimize_calls = 0
        self.save_calls = 0

    def optimize(self, y_true: pd.Series, y_proba: pd.Series) -> ThresholdOptimizationResult:
        self.optimize_calls += 1
        metrics_table = pd.DataFrame(
            {
                "threshold": [0.3, 0.5],
                "accuracy": [1.0, 1.0],
                "precision": [1.0, 1.0],
                "recall": [1.0, 1.0],
                "f1": [1.0, 1.0],
                "specificity": [1.0, 1.0],
                "sensitivity": [1.0, 1.0],
                "roc_auc": [1.0, 1.0],
                "pr_auc": [1.0, 1.0],
                "true_negative": [1, 1],
                "false_positive": [0, 0],
                "false_negative": [0, 0],
                "true_positive": [1, 1],
            }
        )
        return ThresholdOptimizationResult(
            best_threshold=0.3,
            best_metrics=metrics_table.iloc[0].to_dict(),
            metrics_table=metrics_table,
            optimization_metric="f1",
            evaluations_count=2,
        )

    def save_results(self, result: ThresholdOptimizationResult) -> dict[str, Path]:
        self.save_calls += 1
        return {
            "threshold_file": Path("modelos/xgboost_threshold.pkl"),
            "metrics_table_file": Path("resultados/metricas/metricas_threshold_Sector_2.csv"),
        }


class FakePlotEngine:
    """Plot engine stub."""

    def __init__(self) -> None:
        self.calls = 0

    def generate_all(self, **kwargs: object) -> dict[str, Path]:
        self.calls += 1
        return {
            "roc_curve": Path("resultados/curvas/roc_curve.png"),
            "precision_recall_curve": Path("resultados/curvas/precision_recall_curve.png"),
        }


class FakeReportEngine:
    """Report engine stub."""

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, **kwargs: object) -> dict[str, Path]:
        self.calls += 1
        return {
            "report_txt": Path("resultados/reportes/reporte_modelo_Sector_2.txt"),
            "report_json": Path("resultados/reportes/reporte_modelo_Sector_2.json"),
        }


class FakeTracker:
    """Experiment tracker stub."""

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def register_experiment(self, **kwargs: object) -> dict[str, str]:
        self.calls.append(kwargs)
        return {"experiment_id": "EXP-001"}

    def prepare_clean_active_history(self, timestamp_token: str | None = None) -> dict[str, Path]:
        return {
            "history_csv": Path("resultados/experiments/experiment_history.csv"),
            "history_json": Path("resultados/experiments/experiment_history.json"),
        }


class FakeRegistry:
    """Model registry stub."""

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def register_model(self, **kwargs: object) -> dict[str, str]:
        self.calls.append(kwargs)
        return {"model_id": "MODEL-001"}

    def prepare_clean_active_registry(self, timestamp_token: str | None = None) -> dict[str, Path]:
        return {
            "registry_csv": Path("resultados/model_registry/model_registry.csv"),
            "registry_json": Path("resultados/model_registry/model_registry.json"),
        }


def _patch_training_dependencies(
    monkeypatch: pytest.MonkeyPatch,
    *,
    algorithm: str,
    events: list[str] | None = None,
) -> None:
    """Patch trainer and evaluation dependencies for fast orchestration tests."""

    fake_model = FakeModel()

    def fake_run_training(X_train: pd.DataFrame, y_train: pd.Series, variables: list[str], register_run: bool = False) -> TrainingResult:
        if events is not None:
            events.append("train")
        return TrainingResult(
            model=fake_model,
            feature_importance=pd.DataFrame(
                {
                    "variable": ["f1", "f2"],
                    "importancia": [0.7, 0.3],
                }
            ),
            variables=list(variables),
            algorithm=algorithm,
            parameters={"n_estimators": 10},
            training_samples=len(X_train),
            features_count=len(variables),
            training_time_seconds=0.5,
            model_file=Path(f"modelos/{algorithm.lower()}_model.pkl"),
            variables_file=Path(f"modelos/{algorithm.lower()}_variables.pkl"),
        )

    monkeypatch.setattr("src.training_pipeline.trainer_module.run_training", fake_run_training)
    monkeypatch.setattr(
        "src.training_pipeline.trainer_module._resolve_algorithm_parameters",
        lambda algorithm_name: {"algorithm": algorithm_name},
    )
    monkeypatch.setattr(
        "src.training_pipeline.evaluation_engine.calculate_classification_metrics",
        lambda y_true, y_pred, y_proba=None: {
            "accuracy": 1.0,
            "precision": 1.0,
            "recall": 1.0,
            "f1": 1.0,
            "roc_auc": 1.0,
            "pr_auc": 1.0,
            "true_negative": 1,
            "false_positive": 0,
            "false_negative": 0,
            "true_positive": 1,
        },
    )
    monkeypatch.setattr(
        "src.training_pipeline.evaluation_engine.calculate_confusion_matrix",
        lambda y_true, y_pred: pd.DataFrame(
            [[1, 0], [0, 1]],
            index=["true_0", "true_1"],
            columns=["pred_0", "pred_1"],
        ),
    )
    monkeypatch.setattr(
        "src.training_pipeline.roc_curve",
        lambda y_true, y_proba: ([0.0, 1.0], [0.0, 1.0], [1.0, 0.0]),
    )
    monkeypatch.setattr(
        "src.training_pipeline.precision_recall_curve",
        lambda y_true, y_proba: ([1.0, 1.0], [0.0, 1.0], [0.5]),
    )


def test_run_executes_expected_stage_sequence(monkeypatch: pytest.MonkeyPatch) -> None:
    """The pipeline should execute stages in the required order."""

    events: list[str] = []
    _patch_training_dependencies(monkeypatch, algorithm="XGBoost", events=events)

    dataset_loader = FakeDatasetLoader()
    threshold_optimizer = FakeThresholdOptimizer()
    tracker = FakeTracker()
    registry = FakeRegistry()
    plot_engine = FakePlotEngine()
    report_engine = FakeReportEngine()

    class SequencedPipeline(TrainingPipeline):
        def load_dataset(self) -> DatasetSplit:
            events.append("load")
            return super().load_dataset()

        def evaluate_default_threshold(self) -> dict[str, object]:
            events.append("evaluate_default")
            return super().evaluate_default_threshold()

        def optimize_threshold(self) -> ThresholdOptimizationResult:
            events.append("optimize")
            return super().optimize_threshold()

        def generate_plots(self) -> dict[str, Path]:
            events.append("plots")
            return super().generate_plots()

        def generate_reports(self) -> dict[str, Path]:
            events.append("reports")
            return super().generate_reports()

        def register_experiment(self) -> dict[str, object] | None:
            events.append("register_experiment")
            return super().register_experiment()

        def register_model(self) -> dict[str, object] | None:
            events.append("register_model")
            return super().register_model()

    pipeline = SequencedPipeline(
        dataset_loader=dataset_loader,
        threshold_optimizer=threshold_optimizer,
        experiment_tracker=tracker,
        model_registry=registry,
        plot_engine=plot_engine,
        report_engine=report_engine,
    )
    result = pipeline.run()

    assert isinstance(result, TrainingPipelineResult)
    assert events == [
        "load",
        "train",
        "evaluate_default",
        "optimize",
        "plots",
        "register_experiment",
        "register_model",
        "reports",
    ]


@pytest.mark.parametrize("algorithm", ["XGBoost", "RandomForest"])
def test_run_supports_expected_algorithms(
    monkeypatch: pytest.MonkeyPatch,
    algorithm: str,
) -> None:
    """The result should reflect the trained algorithm."""

    _patch_training_dependencies(monkeypatch, algorithm=algorithm)
    pipeline = TrainingPipeline(
        dataset_loader=FakeDatasetLoader(),
        threshold_optimizer=FakeThresholdOptimizer(),
        experiment_tracker=FakeTracker(),
        model_registry=FakeRegistry(),
        plot_engine=FakePlotEngine(),
        report_engine=FakeReportEngine(),
    )

    result = pipeline.run()

    assert result.algorithm == algorithm
    assert result.variables == ["f1", "f2"]


def test_registers_experiment_and_model_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tracker and registry should each be called exactly once."""

    _patch_training_dependencies(monkeypatch, algorithm="XGBoost")
    tracker = FakeTracker()
    registry = FakeRegistry()
    pipeline = TrainingPipeline(
        dataset_loader=FakeDatasetLoader(),
        threshold_optimizer=FakeThresholdOptimizer(),
        experiment_tracker=tracker,
        model_registry=registry,
        plot_engine=FakePlotEngine(),
        report_engine=FakeReportEngine(),
    )

    result = pipeline.run()

    assert len(tracker.calls) == 1
    assert len(registry.calls) == 1
    assert tracker.calls[0]["f1"] == 1.0
    assert tracker.calls[0]["threshold"] == pytest.approx(0.3)
    assert registry.calls[0]["experiment_id"] == "EXP-001"
    assert registry.calls[0]["f1"] == 1.0
    assert result.experiment_id == "EXP-001"
    assert result.model_id == "MODEL-001"


def test_tracker_failure_does_not_lose_training_outputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the tracker fails, the pipeline should still return model and metrics."""

    _patch_training_dependencies(monkeypatch, algorithm="XGBoost")

    class FailingTracker(FakeTracker):
        def register_experiment(self, **kwargs: object) -> dict[str, str]:
            raise RuntimeError("tracker offline")

    registry = FakeRegistry()
    pipeline = TrainingPipeline(
        dataset_loader=FakeDatasetLoader(),
        threshold_optimizer=FakeThresholdOptimizer(),
        experiment_tracker=FailingTracker(),
        model_registry=registry,
        plot_engine=FakePlotEngine(),
        report_engine=FakeReportEngine(),
    )

    result = pipeline.run()

    assert result.model is not None
    assert result.metrics_optimal["f1"] == 1.0
    assert result.experiment_id is None
    assert result.model_id is None
    assert registry.calls == []


def test_registry_failure_does_not_lose_experiment_or_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Registry failures should not discard a successful experiment registration."""

    _patch_training_dependencies(monkeypatch, algorithm="XGBoost")

    class FailingRegistry(FakeRegistry):
        def register_model(self, **kwargs: object) -> dict[str, str]:
            raise RuntimeError("registry offline")

    tracker = FakeTracker()
    pipeline = TrainingPipeline(
        dataset_loader=FakeDatasetLoader(),
        threshold_optimizer=FakeThresholdOptimizer(),
        experiment_tracker=tracker,
        model_registry=FailingRegistry(),
        plot_engine=FakePlotEngine(),
        report_engine=FakeReportEngine(),
    )

    result = pipeline.run()

    assert result.experiment_id == "EXP-001"
    assert result.model_id is None
    assert result.model is not None


def test_artifact_paths_keep_separate_routes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Artifact outputs should keep model, threshold, plots, and reports separated."""

    _patch_training_dependencies(monkeypatch, algorithm="XGBoost")
    pipeline = TrainingPipeline(
        dataset_loader=FakeDatasetLoader(),
        threshold_optimizer=FakeThresholdOptimizer(),
        experiment_tracker=FakeTracker(),
        model_registry=FakeRegistry(),
        plot_engine=FakePlotEngine(),
        report_engine=FakeReportEngine(),
    )

    result = pipeline.run()

    assert result.artifact_paths["model_file"] == Path("modelos/xgboost_model.pkl")
    assert result.artifact_paths["threshold_file"] == Path("modelos/xgboost_threshold.pkl")
    assert result.artifact_paths["report_txt_file"] == Path(
        "resultados/reportes/reporte_modelo_Sector_2.txt"
    )
    assert result.artifact_paths["report_json_file"] == Path(
        "resultados/reportes/reporte_modelo_Sector_2.json"
    )
    assert result.artifact_paths["roc_curve"] == Path("resultados/curvas/roc_curve.png")


def test_pipeline_prepares_clean_tracking_files(monkeypatch: pytest.MonkeyPatch) -> None:
    """The certification run should archive/reset active tracking files first."""

    _patch_training_dependencies(monkeypatch, algorithm="XGBoost")
    tracker = FakeTracker()
    registry = FakeRegistry()
    pipeline = TrainingPipeline(
        dataset_loader=FakeDatasetLoader(),
        threshold_optimizer=FakeThresholdOptimizer(),
        experiment_tracker=tracker,
        model_registry=registry,
        plot_engine=FakePlotEngine(),
        report_engine=FakeReportEngine(),
    )

    result = pipeline.run()

    assert result.artifact_paths["archive_history_csv"] == Path(
        "resultados/experiments/experiment_history.csv"
    )
    assert result.artifact_paths["archive_registry_csv"] == Path(
        "resultados/model_registry/model_registry.csv"
    )


def test_threshold_is_persisted_via_threshold_optimizer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The threshold optimizer should persist both threshold and table artifacts."""

    _patch_training_dependencies(monkeypatch, algorithm="XGBoost")
    threshold_optimizer = FakeThresholdOptimizer()
    pipeline = TrainingPipeline(
        dataset_loader=FakeDatasetLoader(),
        threshold_optimizer=threshold_optimizer,
        experiment_tracker=FakeTracker(),
        model_registry=FakeRegistry(),
        plot_engine=FakePlotEngine(),
        report_engine=FakeReportEngine(),
    )

    result = pipeline.run()

    assert threshold_optimizer.save_calls == 1
    assert result.best_threshold == pytest.approx(0.3)


def test_run_returns_complete_result(monkeypatch: pytest.MonkeyPatch) -> None:
    """The pipeline should return the complete TrainingPipelineResult contract."""

    _patch_training_dependencies(monkeypatch, algorithm="XGBoost")
    pipeline = TrainingPipeline(
        dataset_loader=FakeDatasetLoader(),
        threshold_optimizer=FakeThresholdOptimizer(),
        experiment_tracker=FakeTracker(),
        model_registry=FakeRegistry(),
        plot_engine=FakePlotEngine(),
        report_engine=FakeReportEngine(),
    )

    result = pipeline.run()

    assert isinstance(result, TrainingPipelineResult)
    assert result.metrics_default["accuracy"] == 1.0
    assert result.metrics_optimal["accuracy"] == 1.0
    assert list(result.confusion_matrix.columns) == ["pred_0", "pred_1"]
    assert list(result.feature_importance.columns) == ["variable", "importancia"]
    assert result.total_time_seconds >= 0.0


def test_invalid_algorithm_bubbles_up_and_skips_registration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unsupported algorithms should fail before any registry side effect."""

    tracker = FakeTracker()
    registry = FakeRegistry()

    monkeypatch.setattr(
        "src.training_pipeline.trainer_module._resolve_algorithm_parameters",
        lambda algorithm_name: (_ for _ in ()).throw(ValueError("Algoritmo no soportado")),
    )

    pipeline = TrainingPipeline(
        dataset_loader=FakeDatasetLoader(),
        threshold_optimizer=FakeThresholdOptimizer(),
        experiment_tracker=tracker,
        model_registry=registry,
        plot_engine=FakePlotEngine(),
        report_engine=FakeReportEngine(),
    )

    with pytest.raises(ValueError, match="Algoritmo no soportado"):
        pipeline.run()

    assert tracker.calls == []
    assert registry.calls == []
