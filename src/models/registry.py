"""
Registro de algoritmos de ML soportados por el sistema de detección de cerezos.

Punto único para:
  1) Crear un modelo nuevo dado un `model_type` string (usado por el dashboard
     y por `POST /modelo/entrenar`).
  2) Cargar cualquier modelo serializado sin tener que saber de antemano de
     qué algoritmo se trata (`load_model`) — necesario porque el modelo de
     producción puede ser un Random Forest hoy y un XGBoost mañana, según lo
     que el usuario promueva desde el Gestor de Modelos.

Para agregar un nuevo algoritmo: crear una subclase de `BaseCherryModel` en
su propio módulo y registrarla acá.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.models.base import BaseCherryModel
from src.models.catboost_model import CatBoostCherryModel
from src.models.lightgbm_model import LightGBMCherryModel
from src.models.random_forest_model import RandomForestCherryModel
from src.models.safe_pickle import safe_pickle_load
from src.models.xgboost_model import XGBoostCherryModel

MODEL_REGISTRY: dict[str, type[BaseCherryModel]] = {
    RandomForestCherryModel.model_type: RandomForestCherryModel,
    XGBoostCherryModel.model_type: XGBoostCherryModel,
    CatBoostCherryModel.model_type: CatBoostCherryModel,
    LightGBMCherryModel.model_type: LightGBMCherryModel,
}

DEFAULT_MODEL_TYPE = RandomForestCherryModel.model_type


def available_model_types() -> list[str]:
    """Lista de `model_type` registrados (ej. ["random_forest", "xgboost"])."""
    return list(MODEL_REGISTRY)


def create_model(model_type: str, **hyperparams: Any) -> BaseCherryModel:
    """Instancia un modelo nuevo (sin entrenar) del algoritmo indicado."""
    try:
        model_cls = MODEL_REGISTRY[model_type]
    except KeyError:
        raise ValueError(
            f"Tipo de modelo desconocido: '{model_type}'. "
            f"Disponibles: {available_model_types()}"
        )
    return model_cls(**hyperparams)


def load_model(filepath: str | Path) -> BaseCherryModel:
    """
    Carga cualquier modelo serializado, detectando el algoritmo automáticamente
    a partir de la metadata guardada por `BaseCherryModel.save()`.

    Compatibilidad: pickles legado (guardados antes de que existiera el campo
    `model_type`) se asumen Random Forest.
    """
    filepath = Path(filepath)
    if filepath.suffix.lower() == ".zip":
        from src.models.portable import load_portable_model

        return load_portable_model(filepath)  # type: ignore[return-value]
    model_data = safe_pickle_load(filepath)

    model_type = model_data.get("model_type", DEFAULT_MODEL_TYPE)
    model_cls = MODEL_REGISTRY.get(model_type, RandomForestCherryModel)
    return model_cls.load(filepath)
