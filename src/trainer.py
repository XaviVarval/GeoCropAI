"""Pure model training engine for the GeoCropAI framework."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

import pandas as pd

try:
    from .utils import (
        Timer,
        print_header,
        print_info,
        print_success,
        print_warning,
        save_csv,
        save_pickle,
    )
    from .evaluation_engine import calculate_feature_importance
    from .model_factory import create_model, get_model_parameters
except ImportError:  # pragma: no cover - compatibility for script-style execution
    from utils import (
        Timer,
        print_header,
        print_info,
        print_success,
        print_warning,
        save_csv,
        save_pickle,
    )
    from evaluation_engine import calculate_feature_importance
    from model_factory import create_model, get_model_parameters

try:
    from .experiment_tracker import ExperimentTracker
    from .model_registry import ModelRegistry
except ImportError:  # pragma: no cover - compatibility for script-style execution
    from experiment_tracker import ExperimentTracker
    from model_registry import ModelRegistry

try:
    from ..config import (
        IMPORTANCE_FILE,
        RF_PARAMETERS,
        SAVE_METRICS,
        SAVE_MODEL,
        SAVE_VARIABLES,
        TOP_VARIABLES,
        TRAINING_ALGORITHM,
        TRAINING_MODEL_FILE,
        TRAINING_VARIABLES_FILE,
        XGB_PARAMETERS,
    )
except ImportError:  # pragma: no cover - compatibility for script-style execution
    from config import (
        IMPORTANCE_FILE,
        RF_PARAMETERS,
        SAVE_METRICS,
        SAVE_MODEL,
        SAVE_VARIABLES,
        TOP_VARIABLES,
        TRAINING_ALGORITHM,
        TRAINING_MODEL_FILE,
        TRAINING_VARIABLES_FILE,
        XGB_PARAMETERS,
    )


_DEPRECATION_WARNING_EMITTED = False


@dataclass(slots=True)
class TrainingResult:
    """Structured result for a completed model training run."""

    model: Any
    feature_importance: pd.DataFrame
    variables: list[str]
    algorithm: str
    parameters: dict[str, Any]
    training_samples: int
    features_count: int
    training_time_seconds: float
    model_file: Path | None
    variables_file: Path | None

    def __iter__(self) -> Iterator[Any]:
        """Temporarily preserve tuple-style unpacking for legacy callers."""

        yield self.model
        yield self.feature_importance
        yield self.variables


def _warn_register_training_run_deprecated() -> None:
    """Emit a single deprecation warning for legacy registry side effects."""

    global _DEPRECATION_WARNING_EMITTED
    if _DEPRECATION_WARNING_EMITTED:
        return

    warnings.warn(
        "trainer.register_training_run() es legacy temporal. El registro de "
        "experimentos y modelos debe ocurrir después de la evaluación final.",
        DeprecationWarning,
        stacklevel=2,
    )
    _DEPRECATION_WARNING_EMITTED = True


def _resolve_algorithm_parameters(algorithm_name: str) -> dict[str, Any]:
    """Return stable configured parameters for a supported algorithm."""

    if algorithm_name == "RandomForest":
        return dict(RF_PARAMETERS)

    if algorithm_name == "XGBoost":
        return dict(XGB_PARAMETERS)

    return get_model_parameters(algorithm_name)


def _validate_training_inputs(
    X_train: Any,
    y_train: Any,
    variables: Iterable[str],
) -> list[str]:
    """Validate training inputs before fitting the model."""

    if X_train is None or y_train is None:
        raise ValueError("X_train and y_train are required for training.")

    if not hasattr(X_train, "__len__") or not hasattr(y_train, "__len__"):
        raise TypeError("X_train and y_train must be sized array-like objects.")

    if len(X_train) == 0 or len(y_train) == 0:
        raise ValueError("X_train and y_train must not be empty.")

    if len(X_train) != len(y_train):
        raise ValueError("X_train and y_train must have the same number of rows.")

    variables_list = list(variables)
    if not variables_list:
        raise ValueError("At least one predictor variable is required.")

    if hasattr(X_train, "columns"):
        training_columns = list(X_train.columns)
        if training_columns != variables_list:
            raise ValueError(
                "The provided variables do not match the training feature columns."
            )

    return variables_list


def train_model(X_train: Any, y_train: Any) -> Any:
    """Train the configured RandomForest or XGBoost model."""

    print_header("ENTRENANDO MODELO")
    print_info(f"Algoritmo configurado: {TRAINING_ALGORITHM}")
    print_info(f"Muestras de entrenamiento: {len(X_train):,}")

    if hasattr(X_train, "columns"):
        print_info(f"Variables de entrada: {len(X_train.columns):,}")

    model = create_model(TRAINING_ALGORITHM)
    print_info("Iniciando ajuste del modelo...")
    model.fit(X_train, y_train)
    print_success("Modelo entrenado correctamente.")

    return model


def variable_importance(
    modelo: Any,
    variables: Iterable[str],
) -> pd.DataFrame:
    """Calculate feature importance for a trained supported model."""

    variables_list = list(variables)

    if not hasattr(modelo, "feature_importances_"):
        raise ValueError(
            "El modelo entrenado no expone feature_importances_, por lo que no "
            "se puede calcular la importancia de variables."
        )

    importances = list(modelo.feature_importances_)
    if len(importances) != len(variables_list):
        raise ValueError(
            "La cantidad de feature_importances_ no coincide con las variables."
        )

    return calculate_feature_importance(
        feature_names=variables_list,
        feature_importances=importances,
    ).rename(columns={"feature": "variable", "importance": "importancia"})


def save_model(modelo: Any) -> Path | None:
    """Persist the trained model to disk when enabled in configuration."""

    if not SAVE_MODEL:
        return None

    save_pickle(modelo, TRAINING_MODEL_FILE)
    print_success(f"Modelo guardado en: {TRAINING_MODEL_FILE}")
    return TRAINING_MODEL_FILE


def save_variables(variables: Iterable[str]) -> Path | None:
    """Persist the training variable list to disk when enabled."""

    if not SAVE_VARIABLES:
        return None

    save_pickle(list(variables), TRAINING_VARIABLES_FILE)
    print_success(f"Variables guardadas en: {TRAINING_VARIABLES_FILE}")
    return TRAINING_VARIABLES_FILE


def save_importance(importancia: pd.DataFrame) -> Path | None:
    """Persist feature importance results to disk when enabled."""

    if not SAVE_METRICS:
        return None

    save_csv(importancia, IMPORTANCE_FILE, index=False)
    print_success(f"Importancia exportada en: {IMPORTANCE_FILE}")
    return IMPORTANCE_FILE


def register_training_run(
    *,
    training_samples: int,
    features: int,
    training_time_seconds: float,
) -> tuple[str | None, str | None]:
    """Legacy registry side effect kept for temporary compatibility."""

    _warn_register_training_run_deprecated()

    experiment_id: str | None = None
    model_id: str | None = None

    try:
        tracker = ExperimentTracker()
        experiment_record = tracker.register_experiment(
            algorithm=TRAINING_ALGORITHM,
            model_file=TRAINING_MODEL_FILE,
            variables_file=TRAINING_VARIABLES_FILE,
            accuracy=None,
            precision=None,
            recall=None,
            f1=None,
            roc_auc=None,
            pr_auc=None,
            threshold=None,
            training_samples=training_samples,
            features=features,
            training_time_seconds=training_time_seconds,
            observations="Training run registered without evaluation metrics",
        )
        experiment_id = experiment_record.get("experiment_id")
        print_info(f"Experimento registrado: {experiment_id}")
    except Exception as error:  # pragma: no cover - defensive integration
        print_warning(f"No se pudo registrar el experimento/modelo: {error}")
        return experiment_id, model_id

    try:
        registry = ModelRegistry(tracker=tracker)
        model_record = registry.register_model(
            experiment_id=experiment_id,
            algorithm=TRAINING_ALGORITHM,
            model_file=TRAINING_MODEL_FILE,
            variables_file=TRAINING_VARIABLES_FILE,
            training_samples=training_samples,
            features=features,
            status="Registered",
            active=False,
            observations="Model registered from training run without evaluation metrics",
        )
        model_id = model_record.get("model_id")
        print_success(f"Modelo registrado: {model_id}")
    except Exception as error:  # pragma: no cover - defensive integration
        print_warning(f"No se pudo registrar el experimento/modelo: {error}")

    return experiment_id, model_id


def run_training(
    X_train: Any,
    y_train: Any,
    variables: Iterable[str],
    register_run: bool = False,
) -> TrainingResult:
    """Run a pure training workflow and optionally trigger legacy registration."""

    timer = Timer()
    variables_list = _validate_training_inputs(X_train, y_train, variables)
    algorithm = TRAINING_ALGORITHM
    parameters = _resolve_algorithm_parameters(algorithm)

    modelo = train_model(X_train, y_train)
    importancia = variable_importance(modelo, variables_list)

    model_file = save_model(modelo)
    variables_file = save_variables(variables_list)
    save_importance(importancia)

    elapsed_seconds = timer.stop()

    if register_run:
        register_training_run(
            training_samples=len(X_train),
            features=len(variables_list),
            training_time_seconds=elapsed_seconds,
        )

    print_header("RESUMEN DEL ENTRENAMIENTO")
    print_info(f"Algoritmo: {algorithm}")
    print_info(f"Variables: {len(variables_list):,}")
    print_info(f"Muestras: {len(X_train):,}")
    print_info(f"Duracion: {timer.elapsed()} ({elapsed_seconds:.2f} s)")
    print_info(f"Top {TOP_VARIABLES} variables:")
    print(importancia.head(TOP_VARIABLES).to_string(index=False))
    print_success("Proceso de entrenamiento finalizado.")

    return TrainingResult(
        model=modelo,
        feature_importance=importancia,
        variables=variables_list,
        algorithm=algorithm,
        parameters=parameters,
        training_samples=len(X_train),
        features_count=len(variables_list),
        training_time_seconds=elapsed_seconds,
        model_file=model_file,
        variables_file=variables_file,
    )


def run_training_legacy(
    X_train: Any,
    y_train: Any,
    variables: Iterable[str],
    register_run: bool = False,
) -> tuple[Any, pd.DataFrame, list[str]]:
    """Explicit legacy adapter that returns the historical tuple contract."""

    result = run_training(
        X_train=X_train,
        y_train=y_train,
        variables=variables,
        register_run=register_run,
    )
    return result.model, result.feature_importance, result.variables
