"""Tests for the pure Training Engine in trainer.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import trainer as trainer_module


class FakeModel:
    """Small fitted model stub with feature_importances_ support."""

    def __init__(self, feature_importances: list[float] | None = None) -> None:
        self.feature_importances_ = feature_importances or [0.7, 0.3]
        self.fit_calls: list[tuple[int, int]] = []

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        self.fit_calls.append((len(X_train), len(y_train)))


def _training_inputs() -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Create a tiny deterministic training sample."""

    X_train = pd.DataFrame(
        {
            "f1": [0.1, 0.2, 0.8, 0.9],
            "f2": [1.0, 1.2, 2.1, 2.3],
        }
    )
    y_train = pd.Series([0, 0, 1, 1], name="clase")
    variables = ["f1", "f2"]
    return X_train, y_train, variables


def test_run_training_returns_training_result_and_skips_registration_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_training() should return metadata without auto-registering runs."""

    saved_calls: list[tuple[str, object]] = []
    register_calls: list[dict[str, float | int]] = []
    fake_model = FakeModel()

    monkeypatch.setattr(trainer_module, "create_model", lambda algorithm: fake_model)
    monkeypatch.setattr(
        trainer_module,
        "save_pickle",
        lambda data, path: saved_calls.append(("pickle", path)),
    )
    monkeypatch.setattr(
        trainer_module,
        "save_csv",
        lambda data, path, index=False: saved_calls.append(("csv", path)),
    )
    monkeypatch.setattr(
        trainer_module,
        "register_training_run",
        lambda **kwargs: register_calls.append(kwargs),
    )

    X_train, y_train, variables = _training_inputs()
    result = trainer_module.run_training(X_train, y_train, variables)

    assert isinstance(result, trainer_module.TrainingResult)
    assert result.model is fake_model
    assert result.variables == variables
    assert result.algorithm == trainer_module.TRAINING_ALGORITHM
    assert result.parameters == trainer_module._resolve_algorithm_parameters(
        trainer_module.TRAINING_ALGORITHM
    )
    assert result.training_samples == 4
    assert result.features_count == 2
    assert result.model_file == trainer_module.TRAINING_MODEL_FILE
    assert result.variables_file == trainer_module.TRAINING_VARIABLES_FILE
    assert fake_model.fit_calls == [(4, 4)]
    assert register_calls == []
    assert ("pickle", trainer_module.TRAINING_MODEL_FILE) in saved_calls
    assert ("pickle", trainer_module.TRAINING_VARIABLES_FILE) in saved_calls
    assert ("csv", trainer_module.IMPORTANCE_FILE) in saved_calls


def test_run_training_can_trigger_legacy_registration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """register_run=True should preserve the old registration side effect."""

    register_calls: list[dict[str, float | int]] = []
    monkeypatch.setattr(trainer_module, "create_model", lambda algorithm: FakeModel())
    monkeypatch.setattr(trainer_module, "save_pickle", lambda data, path: path)
    monkeypatch.setattr(trainer_module, "save_csv", lambda data, path, index=False: path)
    monkeypatch.setattr(
        trainer_module,
        "register_training_run",
        lambda **kwargs: register_calls.append(kwargs) or ("exp-1", "model-1"),
    )

    X_train, y_train, variables = _training_inputs()
    trainer_module.run_training(X_train, y_train, variables, register_run=True)

    assert len(register_calls) == 1
    assert register_calls[0]["training_samples"] == 4
    assert register_calls[0]["features"] == 2


def test_training_result_supports_legacy_unpacking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TrainingResult should remain unpackable for legacy callers."""

    monkeypatch.setattr(trainer_module, "create_model", lambda algorithm: FakeModel())
    monkeypatch.setattr(trainer_module, "save_pickle", lambda data, path: path)
    monkeypatch.setattr(trainer_module, "save_csv", lambda data, path, index=False: path)

    X_train, y_train, variables = _training_inputs()
    result = trainer_module.run_training(X_train, y_train, variables)

    model, importance, returned_variables = result

    assert model is result.model
    assert importance.equals(result.feature_importance)
    assert returned_variables == variables


def test_run_training_legacy_returns_historical_tuple(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_training_legacy() should expose the explicit tuple adapter."""

    monkeypatch.setattr(trainer_module, "create_model", lambda algorithm: FakeModel())
    monkeypatch.setattr(trainer_module, "save_pickle", lambda data, path: path)
    monkeypatch.setattr(trainer_module, "save_csv", lambda data, path, index=False: path)

    X_train, y_train, variables = _training_inputs()
    model, importance, returned_variables = trainer_module.run_training_legacy(
        X_train,
        y_train,
        variables,
    )

    assert isinstance(model, FakeModel)
    assert list(importance.columns) == ["variable", "importancia"]
    assert returned_variables == variables


def test_variable_importance_requires_feature_importances() -> None:
    """Models without feature_importances_ should fail clearly."""

    class ModelWithoutImportances:
        pass

    with pytest.raises(ValueError, match="feature_importances_"):
        trainer_module.variable_importance(ModelWithoutImportances(), ["f1"])


def test_variable_importance_validates_length_match() -> None:
    """Feature importance length must match the provided variables."""

    with pytest.raises(ValueError, match="no coincide"):
        trainer_module.variable_importance(FakeModel([1.0]), ["f1", "f2"])


def test_run_training_validates_X_y_length_match() -> None:
    """Training should fail when X_train and y_train lengths diverge."""

    X_train, y_train, variables = _training_inputs()

    with pytest.raises(ValueError, match="same number of rows"):
        trainer_module.run_training(X_train, y_train.iloc[:3], variables)


def test_run_training_validates_variable_columns_match() -> None:
    """Training should fail when the declared variables do not match X columns."""

    X_train, y_train, _ = _training_inputs()

    with pytest.raises(ValueError, match="do not match"):
        trainer_module.run_training(X_train, y_train, ["f2", "f1"])


def test_register_training_run_emits_deprecation_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Legacy registration should remain callable but warn callers."""

    class FakeTracker:
        def register_experiment(self, **kwargs: object) -> dict[str, str]:
            return {"experiment_id": "exp-001"}

    class FakeRegistry:
        def __init__(self, tracker: object) -> None:
            self.tracker = tracker

        def register_model(self, **kwargs: object) -> dict[str, str]:
            return {"model_id": "model-001"}

    monkeypatch.setattr(trainer_module, "ExperimentTracker", FakeTracker)
    monkeypatch.setattr(trainer_module, "ModelRegistry", FakeRegistry)
    monkeypatch.setattr(trainer_module, "_DEPRECATION_WARNING_EMITTED", False)

    with pytest.deprecated_call():
        experiment_id, model_id = trainer_module.register_training_run(
            training_samples=10,
            features=2,
            training_time_seconds=1.23,
        )

    assert experiment_id == "exp-001"
    assert model_id == "model-001"


def test_train_model_supports_configured_algorithms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """train_model() should delegate supported algorithm creation to model_factory."""

    captured_algorithms: list[str] = []

    def fake_create_model(algorithm_name: str) -> FakeModel:
        captured_algorithms.append(algorithm_name)
        return FakeModel()

    monkeypatch.setattr(trainer_module, "create_model", fake_create_model)

    X_train, y_train, _ = _training_inputs()
    model = trainer_module.train_model(X_train, y_train)

    assert isinstance(model, FakeModel)
    assert captured_algorithms == [trainer_module.TRAINING_ALGORITHM]
