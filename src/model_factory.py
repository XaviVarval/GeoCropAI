"""Factory helpers for stable model creation in the GeoCropAI framework."""

from __future__ import annotations

from typing import Any

from sklearn.ensemble import RandomForestClassifier

try:
    from ..config import (
        RF_PARAMETERS,
        SUPPORTED_ALGORITHMS,
        TRAINING_ALGORITHM,
        XGB_PARAMETERS,
        _validate_algorithm_name,
    )
except ImportError:  # pragma: no cover - compatibility for script-style execution
    from config import (
        RF_PARAMETERS,
        SUPPORTED_ALGORITHMS,
        TRAINING_ALGORITHM,
        XGB_PARAMETERS,
        _validate_algorithm_name,
    )


def _resolve_xgboost_classifier() -> type[Any]:
    """Import and return ``XGBClassifier`` with a clear installation error."""

    try:
        from xgboost import XGBClassifier
    except ImportError as error:  # pragma: no cover - depends on local environment
        raise ImportError(
            "XGBoost no esta instalado. Instala la dependencia 'xgboost-cpu' para "
            "entrenar o reconstruir modelos con ACTIVE_MODEL_ALGORITHM='XGBoost' "
            "o TRAINING_ALGORITHM='XGBoost'."
        ) from error

    return XGBClassifier


def get_model_parameters(algorithm_name: str) -> dict[str, Any]:
    """Return a copy of the stable parameters configured for an algorithm."""

    validated_algorithm = _validate_algorithm_name(
        algorithm_name,
        "algorithm_name",
    )

    if validated_algorithm == "RandomForest":
        return dict(RF_PARAMETERS)

    if validated_algorithm == "XGBoost":
        return dict(XGB_PARAMETERS)

    supported = ", ".join(SUPPORTED_ALGORITHMS)
    raise ValueError(
        f"Algoritmo no soportado: {validated_algorithm}. Valores soportados: {supported}"
    )


def create_model(algorithm_name: str | None = None) -> Any:
    """Create a stable model instance for the requested algorithm."""

    selected_algorithm = algorithm_name or TRAINING_ALGORITHM
    parameters = get_model_parameters(selected_algorithm)

    if selected_algorithm == "RandomForest":
        return RandomForestClassifier(**parameters)

    if selected_algorithm == "XGBoost":
        classifier_class = _resolve_xgboost_classifier()
        return classifier_class(**parameters)

    supported = ", ".join(SUPPORTED_ALGORITHMS)
    raise ValueError(
        f"Algoritmo no soportado: {selected_algorithm}. Valores soportados: {supported}"
    )
