"""Tests for model artifact routing between training and active inference."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config as config_module
from src import inference_engine as inference_engine_module
from src import model_factory as model_factory_module
from src import trainer as trainer_module


def test_training_artifact_name_matches_configured_algorithm() -> None:
    """Training artifacts should derive their token from TRAINING_ALGORITHM."""

    expected_token = config_module.TRAINING_ALGORITHM.lower()
    assert config_module.TRAINING_MODEL_FILE.name == f"{expected_token}_model.pkl"
    assert (
        config_module.TRAINING_VARIABLES_FILE.name
        == f"{expected_token}_variables.pkl"
    )
    assert (
        config_module.TRAINING_THRESHOLD_FILE.name
        == f"{expected_token}_threshold.pkl"
    )


def test_active_artifact_name_matches_configured_algorithm() -> None:
    """Active inference artifacts should derive from ACTIVE_MODEL_ALGORITHM."""

    expected_token = config_module.ACTIVE_MODEL_ALGORITHM.lower()
    assert config_module.ACTIVE_MODEL_FILE.name == f"{expected_token}_model.pkl"
    assert config_module.ACTIVE_VARIABLES_FILE.name == f"{expected_token}_variables.pkl"
    assert config_module.ACTIVE_THRESHOLD_FILE.name == f"{expected_token}_threshold.pkl"


def test_inference_engine_uses_active_model_routes_by_default() -> None:
    """InferenceEngine should point to ACTIVE_* routes by default."""

    engine = inference_engine_module.InferenceEngine()

    assert engine.model_file == Path(config_module.ACTIVE_MODEL_FILE)
    assert engine.variables_file == Path(config_module.ACTIVE_VARIABLES_FILE)
    assert engine.threshold_file == Path(config_module.ACTIVE_THRESHOLD_FILE)


def test_training_save_model_uses_training_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Training saves should target TRAINING_MODEL_FILE only."""

    saved_calls: list[tuple[Any, Path]] = []

    def fake_save_pickle(data: Any, output_path: Path) -> Path:
        saved_calls.append((data, output_path))
        return output_path

    monkeypatch.setattr(trainer_module, "save_pickle", fake_save_pickle)

    trainer_module.save_model(object())

    assert saved_calls
    assert saved_calls[0][1] == config_module.TRAINING_MODEL_FILE


def test_training_and_active_routes_follow_their_own_configuration() -> None:
    """Training and active routes should be generated from their own algorithm."""

    training_paths = config_module._build_model_artifact_paths(
        config_module.TRAINING_ALGORITHM
    )
    active_paths = config_module._build_model_artifact_paths(
        config_module.ACTIVE_MODEL_ALGORITHM
    )

    assert training_paths == (
        config_module.TRAINING_MODEL_FILE,
        config_module.TRAINING_VARIABLES_FILE,
        config_module.TRAINING_THRESHOLD_FILE,
    )
    assert active_paths == (
        config_module.ACTIVE_MODEL_FILE,
        config_module.ACTIVE_VARIABLES_FILE,
        config_module.ACTIVE_THRESHOLD_FILE,
    )


@pytest.mark.parametrize(
    "algorithm_name",
    ["RandomForest", "XGBoost"],
)
def test_build_model_artifact_paths_supports_expected_algorithms(
    algorithm_name: str,
) -> None:
    """Artifact path builder should support current configured algorithms."""

    model_file, variables_file, threshold_file = (
        config_module._build_model_artifact_paths(algorithm_name)
    )

    algorithm_token = algorithm_name.lower()
    assert model_file.name == f"{algorithm_token}_model.pkl"
    assert variables_file.name == f"{algorithm_token}_variables.pkl"
    assert threshold_file.name == f"{algorithm_token}_threshold.pkl"


def test_invalid_algorithm_validation_is_clear() -> None:
    """Unsupported algorithms should fail with a clear error."""

    with pytest.raises(ValueError, match="Valores soportados"):
        config_module._validate_algorithm_name("UnsupportedModel", "TEST_ALGORITHM")


def test_model_factory_builds_randomforest_with_configured_parameters() -> None:
    """Stable factory should build RandomForest from RF_PARAMETERS."""

    model = model_factory_module.create_model("RandomForest")

    assert model.__class__.__name__ == "RandomForestClassifier"
    assert model.n_estimators == config_module.RF_PARAMETERS["n_estimators"]
    assert model.random_state == config_module.RF_PARAMETERS["random_state"]


def test_model_factory_builds_xgboost_with_configured_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stable factory should reuse the validated XGBoost hyperparameters."""

    captured_parameters: dict[str, Any] = {}

    class FakeXGBClassifier:
        def __init__(self, **kwargs: Any) -> None:
            captured_parameters.update(kwargs)

    monkeypatch.setattr(
        model_factory_module,
        "_resolve_xgboost_classifier",
        lambda: FakeXGBClassifier,
    )

    model = model_factory_module.create_model("XGBoost")

    assert isinstance(model, FakeXGBClassifier)
    assert captured_parameters == config_module.XGB_PARAMETERS


def test_xgboost_parameters_match_validated_experiment_json() -> None:
    """Stable XGB parameters should match the validated experiment reference."""

    best_params_path = (
        PROJECT_ROOT
        / "resultados"
        / "experimentos_xgboost"
        / "xgboost_best_params.json"
    )
    if not best_params_path.exists():
        pytest.skip("Historical XGBoost tuning artifact is not in this checkout")
    expected_parameters = json.loads(best_params_path.read_text(encoding="utf-8"))

    assert config_module.XGB_PARAMETERS == expected_parameters


def test_train_model_delegates_construction_to_model_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Trainer should delegate stable model creation to model_factory."""

    captured_algorithms: list[str] = []

    class FakeModel:
        def fit(self, X_train: Any, y_train: Any) -> None:
            self.fitted_rows = len(X_train)
            self.fitted_targets = len(y_train)

    def fake_create_model(algorithm_name: str) -> FakeModel:
        captured_algorithms.append(algorithm_name)
        return FakeModel()

    monkeypatch.setattr(trainer_module, "create_model", fake_create_model)

    model = trainer_module.train_model(
        X_train=pd.DataFrame({"a": [1, 2], "b": [3, 4]}),
        y_train=pd.Series([0, 1]),
    )

    assert captured_algorithms == [config_module.TRAINING_ALGORITHM]
    assert isinstance(model, FakeModel)
