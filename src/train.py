"""
Pipeline de entrenamiento de los modelos de detección de cerezos.

Soporta cualquier algoritmo registrado en `src.models.registry`
(Random Forest, XGBoost, ...) sobre el dataset multitemporal Sentinel-2
(50 features: 7 bandas + 3 índices × 5 estaciones) extraído vía Google
Earth Engine. Adaptado de modelo_Vargas/02_train_model_v2.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import pandas as pd
import yaml
from loguru import logger
from sklearn.model_selection import train_test_split

from src.models.registry import DEFAULT_MODEL_TYPE, MODEL_REGISTRY, create_model

DEFAULT_DATASET_PATH = "data/raw/dataset_cerezo_SECTOR_2_2023_a_2024.csv"
DEFAULT_MODEL_OUTPUT = "models/checkpoints/modelo_cerezo_rf.pkl"

# Columnas de metadata exportadas por Earth Engine que no son features predictoras.
NON_FEATURE_COLUMNS = [
    "system:index", "especie_original", ".geo", "clase", "polygon_id",
    "sample_id", "source_polygon_id", "longitude", "latitude",
]


def _load_training_dataframe(dataset_path: str) -> pd.DataFrame:
    df = pd.read_csv(dataset_path)
    logger.info(f"Dataset cargado: {len(df)} registros, {len(df.columns)} columnas")
    return df


def _extract_features_labels(
    df: pd.DataFrame, feature_names: Optional[list[str]] = None
) -> tuple[Any, Any, list[str]]:
    """
    Separa `df` en (X, y, feature_names), eliminando columnas de metadata GEE.

    Si `feature_names` viene dado (ej. `model.feature_names` de un modelo ya
    entrenado), se valida que el dataset las contenga todas y se reordenan las
    columnas para calzar exactamente con lo que el modelo espera.
    """
    columnas_eliminar = [c for c in NON_FEATURE_COLUMNS if c in df.columns and c != "clase"]
    X_df = df.drop(columns=columnas_eliminar + ["clase"])

    if feature_names:
        faltantes = [f for f in feature_names if f not in X_df.columns]
        if faltantes:
            raise ValueError(
                f"El dataset no contiene todas las features esperadas "
                f"(faltan {len(faltantes)} de {len(feature_names)}: {faltantes[:5]}...)."
            )
        X_df = X_df[feature_names]

    resolved_feature_names = list(X_df.columns)
    y = df["clase"].values
    X = X_df.values.astype("float32")
    return X, y, resolved_feature_names


def _resolve_hyperparams(
    model_type: str, config: dict, overrides: dict[str, Any]
) -> dict[str, Any]:
    """
    Combina los defaults de `config/model_config.yaml` (sección `models.<model_type>`)
    con overrides explícitos, descartando `None` (= "no especificado") y cualquier
    clave que el algoritmo no use (ver `HYPERPARAM_KEYS` de cada modelo).
    """
    model_cls = MODEL_REGISTRY.get(model_type)
    allowed_keys = getattr(model_cls, "HYPERPARAM_KEYS", None)

    resolved = dict(config.get("models", {}).get(model_type, {}))
    for key, value in overrides.items():
        if value is None:
            continue
        if allowed_keys is not None and key not in allowed_keys:
            continue
        resolved[key] = value
    return resolved


def train_model(
    model_type: str = DEFAULT_MODEL_TYPE,
    config_path: str = "config/model_config.yaml",
    dataset_path: str = DEFAULT_DATASET_PATH,
    model_output: str = DEFAULT_MODEL_OUTPUT,
    test_size: Optional[float] = None,
    **hyperparam_overrides: Any,
) -> dict:
    """
    Entrena un modelo (Random Forest, XGBoost, ...) sobre el dataset extraído de GEE.

    Args:
        model_type: algoritmo a entrenar (ver `src.models.registry.available_model_types()`).
        config_path: ruta a config/model_config.yaml (defaults por algoritmo).
        dataset_path: CSV con las 50 features + columna 'clase' (1=cerezo, 0=no-cerezo).
        model_output: ruta donde guardar el modelo entrenado.
        test_size: proporción del split de test (por defecto, `data.test_split` del config).
        **hyperparam_overrides: sobrescriben los valores de `config_path` (usado por el
            Gestor de Modelos del dashboard para experimentar sin tocar el YAML). Claves
            no aplicables al algoritmo elegido se ignoran silenciosamente.

    Returns:
        Métricas de entrenamiento + evaluación + importancia de features + hiperparámetros usados.
    """
    if model_type not in MODEL_REGISTRY:
        raise ValueError(
            f"Tipo de modelo desconocido: '{model_type}'. "
            f"Disponibles: {list(MODEL_REGISTRY)}"
        )

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    df = _load_training_dataframe(dataset_path)
    X, y, feature_names = _extract_features_labels(df)

    logger.info(f"Algoritmo: {model_type}  ·  Variables predictoras: {X.shape[1]}  ·  Muestras: {X.shape[0]}")

    hyperparams = _resolve_hyperparams(model_type, config, hyperparam_overrides)
    resolved_test_size = (
        test_size if test_size is not None else config.get("data", {}).get("test_split", 0.30)
    )
    resolved_random_state = hyperparams.get("random_state", 42)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=resolved_test_size,
        random_state=resolved_random_state,
        stratify=y,
    )
    logger.info(f"Train: {len(X_train)}  ·  Test: {len(X_test)}")

    model = create_model(model_type, **hyperparams)

    train_metrics = model.train(X_train, y_train, feature_names=feature_names)
    test_metrics = model.evaluate(X_test, y_test)

    Path(model_output).parent.mkdir(parents=True, exist_ok=True)
    model.save(model_output)
    logger.info(f"Modelo guardado en {model_output}")

    hyperparams_used = {
        **hyperparams,
        "test_size": resolved_test_size,
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
    }

    return {**train_metrics, **test_metrics, "hyperparams": hyperparams_used, "model_type": model_type}


def evaluate_model(
    model,
    test_size: float,
    random_state: int,
    dataset_path: str = DEFAULT_DATASET_PATH,
) -> dict:
    """
    Evalúa un modelo YA ENTRENADO (`BaseCherryModel`, de cualquier algoritmo)
    sobre un split fresco de `dataset_path`, usando exactamente las columnas
    de `model.feature_names` (reordenadas si hace falta).

    Usado por `scripts/model_metrics_cli.py` para obtener métricas comparables
    sin depender de que exista un sidecar `.json` con el split original de
    entrenamiento. La carga de modelos externos se realiza desde Studio y su
    worker aislado; la ruta legacy de API `/modelo/cargar` fue retirada.

    Raises:
        ValueError: si el dataset no contiene todas las features del modelo
            (típicamente porque el modelo fue entrenado con otro esquema de
            columnas, ej. otro `feature_suffix` o dataset distinto).
    """
    df = _load_training_dataframe(dataset_path)
    X, y, _ = _extract_features_labels(df, feature_names=model.feature_names)

    _X_train, X_test, _y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y,
    )
    metrics = model.evaluate(X_test, y_test)

    return {
        "metrics": metrics,
        "test_size": test_size,
        "random_state": random_state,
        "n_test_samples": len(y_test),
    }


def train_rf_gee(
    config_path: str = "config/model_config.yaml",
    dataset_path: str = DEFAULT_DATASET_PATH,
    model_output: str = DEFAULT_MODEL_OUTPUT,
    n_estimators: Optional[int] = None,
    max_depth: Optional[int] = None,
    min_samples_split: Optional[int] = None,
    min_samples_leaf: Optional[int] = None,
    random_state: Optional[int] = None,
    test_size: Optional[float] = None,
) -> dict:
    """
    Compatibilidad hacia atrás: entrena específicamente un Random Forest.
    Preferir `train_model(model_type=..., ...)` para elegir el algoritmo.
    """
    return train_model(
        model_type="random_forest",
        config_path=config_path,
        dataset_path=dataset_path,
        model_output=model_output,
        test_size=test_size,
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
    )


if __name__ == "__main__":
    import argparse

    from src.models.registry import available_model_types

    parser = argparse.ArgumentParser(description="Entrenar modelo de detección de cerezos")
    parser.add_argument(
        "--model",
        choices=available_model_types(),
        default=DEFAULT_MODEL_TYPE,
        help="Algoritmo a entrenar",
    )
    parser.add_argument("--config", type=str, default="config/model_config.yaml")
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output", type=str, default=DEFAULT_MODEL_OUTPUT)

    args = parser.parse_args()

    metrics = train_model(
        model_type=args.model,
        config_path=args.config,
        dataset_path=args.dataset,
        model_output=args.output,
    )

    print(f"\nResultados: {metrics}")
