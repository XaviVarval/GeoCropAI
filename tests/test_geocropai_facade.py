"""Tests for the GeoCropAI public facade."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import geocropai as geocropai_module


def test_run_training_pipeline_delegates_to_v2_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The public facade should delegate the full v2 training pipeline."""

    calls: list[str] = []

    class FakeTrainingPipeline:
        def run(self) -> dict[str, str]:
            calls.append("run")
            return {"status": "trained"}

    monkeypatch.setattr(geocropai_module, "_TrainingPipeline", FakeTrainingPipeline)

    facade = geocropai_module.GeoCropAI()
    results = facade.run_training_pipeline()

    assert results == {"status": "trained"}
    assert calls == ["run"]


def test_run_inference_delegates_to_inference_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The public facade should delegate inference to InferenceEngine.run()."""

    class FakeInferenceEngine:
        def run(self) -> dict[str, str]:
            return {"mode": "inference"}

    monkeypatch.setattr(geocropai_module, "_InferenceEngine", FakeInferenceEngine)

    facade = geocropai_module.GeoCropAI()
    assert facade.run_inference() == {"mode": "inference"}


def test_run_operational_pipeline_delegates_and_forwards_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The facade should forward run_inference_stage to OperationalPipeline."""

    created_flags: list[bool] = []

    class FakeOperationalPipeline:
        def __init__(self, run_inference_stage: bool = True) -> None:
            created_flags.append(run_inference_stage)

        def run(self) -> dict[str, bool]:
            return {"pipeline": True}

    monkeypatch.setattr(
        geocropai_module,
        "_OperationalPipeline",
        FakeOperationalPipeline,
    )

    facade = geocropai_module.GeoCropAI()
    result = facade.run_operational_pipeline(run_inference_stage=False)

    assert result == {"pipeline": True}
    assert created_flags == [False]


def test_framework_status_includes_new_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """framework_status() should report the expanded facade availability."""

    class FakeTracker:
        def load_history(self) -> list[str]:
            return ["exp-001", "exp-002"]

    class FakeRegistry:
        def active_model(self) -> dict[str, str]:
            return {"model_id": "model-001"}

    monkeypatch.setattr(geocropai_module, "_ExperimentTracker", lambda: FakeTracker())
    monkeypatch.setattr(geocropai_module, "_ModelRegistry", lambda **kwargs: FakeRegistry())
    monkeypatch.setattr(geocropai_module, "_BenchmarkEngine", lambda **kwargs: object())
    monkeypatch.setattr(geocropai_module, "_DatasetBuilder", object)
    monkeypatch.setattr(geocropai_module, "_PredictionStackBuilder", object)
    monkeypatch.setattr(geocropai_module, "_run_training", object())
    monkeypatch.setattr(geocropai_module, "_TrainingPipeline", object)
    monkeypatch.setattr(geocropai_module, "_InferenceEngine", object)
    monkeypatch.setattr(geocropai_module, "_OperationalPipeline", object)
    monkeypatch.setattr(geocropai_module, "_evaluation_engine", object())

    facade = geocropai_module.GeoCropAI()
    status = facade.framework_status()

    assert status["inference_engine_available"] is True
    assert status["operational_pipeline_available"] is True
    assert status["training_pipeline_available"] is True
    assert status["experiments_count"] == 2
    assert status["active_model_id"] == "model-001"
    assert "legacy_training_pipeline_available" not in status


@pytest.mark.parametrize(
    ("attribute_name", "method_name", "expected_message"),
    [
        ("_InferenceEngine", "run_inference", "InferenceEngine"),
        ("_OperationalPipeline", "run_operational_pipeline", "OperationalPipeline"),
        ("_TrainingPipeline", "run_training_pipeline", "training_pipeline.TrainingPipeline"),
    ],
)
def test_missing_optional_components_raise_clear_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
    attribute_name: str,
    method_name: str,
    expected_message: str,
) -> None:
    """Optional components should fail with a clear RuntimeError."""

    monkeypatch.setattr(geocropai_module, attribute_name, None)
    facade = geocropai_module.GeoCropAI()

    method = getattr(facade, method_name)

    with pytest.raises(RuntimeError, match=expected_message):
        method()
