"""
Pipeline de entrenamiento de los modelos de detección de cerezos.

Soporta cualquier algoritmo registrado en `src.models.registry`
(Random Forest, XGBoost, ...) sobre el dataset multitemporal Sentinel-2
(50 features: 7 bandas + 3 índices × 5 estaciones) extraído vía Google
Earth Engine. Adaptado de modelo_Vargas/02_train_model_v2.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
import yaml
from loguru import logger
from sklearn.model_selection import train_test_split

from src.models.registry import DEFAULT_MODEL_TYPE, MODEL_REGISTRY, create_model
from src.models.reporting import build_training_report
from src.models.tuning import (
    _json_safe,
    metrics_at_threshold,
    optimize_calibration_threshold,
    run_auto_tuning,
)
from src.models.splitting import stratified_group_holdout_indices
from src.models.feature_contracts import TESSERA_METADATA_COLUMNS, resolve_feature_names

DEFAULT_DATASET_PATH = "data/raw/dataset_cerezo_SECTOR_2_2023_a_2024.csv"
DEFAULT_MODEL_OUTPUT = "models/checkpoints/modelo_cerezo_rf.pkl"

# Columnas de metadata exportadas por Earth Engine que no son features predictoras.
GROUP_ID_COLUMN = "polygon_id"
SPATIAL_GROUP_ID_COLUMN = "spatial_group"
NON_FEATURE_COLUMNS = [
    "system:index", "especie_original", ".geo", GROUP_ID_COLUMN,
    SPATIAL_GROUP_ID_COLUMN, "sample_id", "source_polygon_id", "longitude", "latitude",
    *sorted(TESSERA_METADATA_COLUMNS),
]


def _load_training_dataframe(dataset_path: str) -> pd.DataFrame:
    df = pd.read_csv(dataset_path)
    logger.info(f"Dataset cargado: {len(df)} registros, {len(df.columns)} columnas")
    return df


def _polygon_group_ids(df: pd.DataFrame) -> np.ndarray | None:
    """Read the optional GEE source-polygon key used for leakage-safe splits."""
    if GROUP_ID_COLUMN not in df.columns:
        return None
    values = df[GROUP_ID_COLUMN]
    if values.isna().any():
        raise ValueError(f"La columna '{GROUP_ID_COLUMN}' contiene identificadores vacíos.")
    normalized = values.astype(str).str.strip()
    if normalized.eq("").any():
        raise ValueError(f"La columna '{GROUP_ID_COLUMN}' contiene identificadores vacíos.")
    return normalized.to_numpy(dtype=object)


def _training_group_info(df: pd.DataFrame) -> tuple[np.ndarray | None, str | None]:
    """Prefer spatial blocks when supplied, otherwise retain polygon grouping."""
    for column in (SPATIAL_GROUP_ID_COLUMN, GROUP_ID_COLUMN):
        if column not in df.columns:
            continue
        values = df[column]
        if values.isna().any():
            raise ValueError(f"La columna '{column}' contiene identificadores vacíos.")
        normalized = values.astype(str).str.strip()
        if normalized.eq("").any():
            raise ValueError(f"La columna '{column}' contiene identificadores vacíos.")
        return normalized.to_numpy(dtype=object), column
    return None, None


def validate_binary_target_values(target_values: Any, target_column: str) -> np.ndarray:
    """Validate the exact 0/1 target contract before creating a training job."""
    y_numeric = pd.to_numeric(target_values, errors="coerce")
    if y_numeric.isna().any():
        raise ValueError(f"El target '{target_column}' contiene valores nulos o no numéricos.")
    unique_labels = set(y_numeric.astype(float).unique().tolist())
    if unique_labels != {0.0, 1.0}:
        raise ValueError(
            f"El target '{target_column}' debe ser binario y estar codificado como 0/1; "
            f"valores encontrados: {sorted(unique_labels)[:10]}"
        )
    return y_numeric.astype("int8").to_numpy()


def _extract_features_labels(
    df: pd.DataFrame, feature_names: Optional[list[str]] = None, target_column: str = "clase"
) -> tuple[Any, Any, list[str]]:
    """
    Separa `df` en (X, y, feature_names), eliminando columnas de metadata GEE.

    Si `feature_names` viene dado (ej. `model.feature_names` de un modelo ya
    entrenado), se valida que el dataset las contenga todas y se reordenan las
    columnas para calzar exactamente con lo que el modelo espera.
    """
    if target_column not in df.columns:
        raise ValueError(f"El dataset no contiene la columna target '{target_column}'.")
    columnas_eliminar = [c for c in NON_FEATURE_COLUMNS if c in df.columns and c != target_column]
    X_df = df.drop(columns=columnas_eliminar + [target_column])

    if feature_names:
        faltantes = [f for f in feature_names if f not in X_df.columns]
        if faltantes:
            raise ValueError(
                f"El dataset no contiene todas las features esperadas "
                f"(faltan {len(faltantes)} de {len(feature_names)}: {faltantes[:5]}...)."
            )
        X_df = X_df[feature_names]

    resolved_feature_names = list(X_df.columns)
    non_numeric = [column for column in X_df.columns if not pd.api.types.is_numeric_dtype(X_df[column])]
    if non_numeric:
        raise ValueError(
            "El entrenamiento tabular requiere features numéricas; "
            f"columnas no numéricas: {non_numeric[:5]}"
        )
    if X_df.isna().any().any():
        missing = int(X_df.isna().sum().sum())
        raise ValueError(
            f"El dataset contiene {missing} valores nulos en las features. "
            "Corrige/imputa el CSV antes de entrenar para evitar resultados no reproducibles."
        )

    y = validate_binary_target_values(df[target_column], target_column)
    X = X_df.values.astype("float32")
    if not np.isfinite(X).all():
        raise ValueError("El dataset contiene valores infinitos en las features.")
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
    target_column: str = "clase",
    auto_tune: bool = True,
    cv_folds: int = 5,
    search_iterations: int = 20,
    optimize_threshold: bool = True,
    tuning_metric: str = "f1",
    progress_callback: Callable[[float, str], None] | None = None,
    feature_contract: str | None = None,
    feature_contract_metadata: dict[str, Any] | None = None,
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
        auto_tune: habilita la búsqueda RandomizedSearchCV específica del algoritmo.
        cv_folds: número de folds estratificados usados durante el tuning.
        search_iterations: máximo de configuraciones evaluadas por algoritmo.
        optimize_threshold: aprende el umbral en una partición de calibración del train.
        tuning_metric: métrica primaria del search (por defecto, F1).
        progress_callback: informa progreso y etapa sin afectar el entrenamiento
            cuando no se proporciona.
        **hyperparam_overrides: sobrescriben los valores de `config_path`. Cuando el
            tuning está activo sirven como defaults; el search puede explorar mejores
            valores sin tocar el YAML.

    Returns:
        Métricas de entrenamiento + evaluación + importancia de features + hiperparámetros usados.
    """
    if model_type not in MODEL_REGISTRY:
        raise ValueError(
            f"Tipo de modelo desconocido: '{model_type}'. "
            f"Disponibles: {list(MODEL_REGISTRY)}"
        )

    def report_progress(progress: float, stage: str) -> None:
        if progress_callback is not None:
            progress_callback(max(0.0, min(float(progress), 0.99)), stage)

    report_progress(0.03, "Leyendo y validando el dataset")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    df = _load_training_dataframe(dataset_path)
    resolved_feature_names = resolve_feature_names(
        df,
        feature_contract=feature_contract,
        target_column=target_column,
        metadata_columns=NON_FEATURE_COLUMNS,
    )
    X, y, feature_names = _extract_features_labels(
        df,
        feature_names=resolved_feature_names,
        target_column=target_column,
    )
    groups, group_column = _training_group_info(df)

    logger.info(f"Algoritmo: {model_type}  ·  Variables predictoras: {X.shape[1]}  ·  Muestras: {X.shape[0]}")
    report_progress(0.08, "Preparando variables y particiones")

    hyperparams = _resolve_hyperparams(model_type, config, hyperparam_overrides)
    resolved_test_size = (
        test_size if test_size is not None else config.get("data", {}).get("test_split", 0.30)
    )
    resolved_random_state = hyperparams.get("random_state", 42)

    if groups is not None:
        train_indexes, test_indexes, split_metadata = stratified_group_holdout_indices(
            y,
            groups,
            test_size=resolved_test_size,
            random_state=resolved_random_state,
            allow_mixed_groups=group_column == SPATIAL_GROUP_ID_COLUMN,
        )
        X_train, X_test = X[train_indexes], X[test_indexes]
        y_train, y_test = y[train_indexes], y[test_indexes]
        groups_train = groups[train_indexes]
        validation_metadata = {
            **split_metadata,
            "group_column": group_column,
            "scope": "internal_spatial_block_holdout" if group_column == SPATIAL_GROUP_ID_COLUMN else "internal_polygon_holdout",
            "warning": (
                "Todos los puntos del mismo bloque espacial se mantuvieron juntos entre train y test. "
                "La validación es interna y no sustituye una evaluación independiente en otra región o sensor."
                if group_column == SPATIAL_GROUP_ID_COLUMN
                else "Los puntos de cada polígono se mantuvieron juntos entre train y test. "
                "Esto reduce la fuga entre muestras de una parcela, pero no sustituye la validación "
                "con etiquetas de terreno independientes; parcelas cercanas aún pueden compartir señales."
            ),
        }
    else:
        train_indexes, test_indexes = train_test_split(
            np.arange(len(y)),
            test_size=resolved_test_size,
            random_state=resolved_random_state,
            stratify=y,
        )
        X_train, X_test = X[train_indexes], X[test_indexes]
        y_train, y_test = y[train_indexes], y[test_indexes]
        groups_train = None
        validation_metadata = {
            "protocol": "stratified_random_row_holdout_legacy",
            "scope": "internal_only",
            "requested_test_fraction": float(resolved_test_size),
            "actual_test_fraction": float(len(y_test) / len(y)),
            "group_column": None,
            "warning": (
                f"Este CSV no incluye '{GROUP_ID_COLUMN}' ni '{SPATIAL_GROUP_ID_COLUMN}'. La división aleatoria puede poner puntos "
                "de una misma parcela en train y test, por lo que sus métricas pueden ser optimistas. "
                "Genera un dataset nuevo con GEE o agrega un identificador de polígono fiable."
            ),
        }
    logger.info(f"Train: {len(X_train)}  ·  Test: {len(X_test)}")

    # Reserve threshold data before any model or hyperparameter selection. The
    # estimator evaluated and saved below is fitted only on the remaining data.
    fit_indexes = np.arange(len(y_train))
    calibration_indexes = None
    calibration_metadata: dict[str, Any] = {
        "enabled": False,
        "reason": "optimize_threshold=false",
    }
    if optimize_threshold:
        try:
            if groups_train is not None:
                fit_indexes, calibration_indexes, calibration_metadata = stratified_group_holdout_indices(
                    y_train, groups_train, test_size=0.20, random_state=resolved_random_state,
                    allow_mixed_groups=group_column == SPATIAL_GROUP_ID_COLUMN,
                )
            else:
                fit_indexes, calibration_indexes = train_test_split(
                    fit_indexes, test_size=0.20, random_state=resolved_random_state, stratify=y_train,
                )
                calibration_metadata = {"protocol": "stratified_random_row_calibration"}
            if (np.unique(y_train[fit_indexes]).size != 2
                    or np.unique(y_train[calibration_indexes]).size != 2):
                raise ValueError("La reserva del umbral necesita ambas clases en las dos particiones.")
        except ValueError as exc:
            calibration_metadata = {
                "enabled": False,
                "reason": f"No se pudo reservar una partición para el umbral: {exc}",
                "protocol": ("stratified_group_holdout_by_spatial_block" if group_column == SPATIAL_GROUP_ID_COLUMN else "stratified_group_holdout_by_polygon" if groups_train is not None
                             else "stratified_random_row_calibration"),
            }
            fit_indexes = np.arange(len(y_train))
            calibration_indexes = None

    X_fit, y_fit = X_train[fit_indexes], y_train[fit_indexes]
    groups_fit = groups_train[fit_indexes] if groups_train is not None else None
    calibration_metadata["fit_samples"] = int(len(y_fit))

    model = create_model(model_type, **hyperparams)
    model.feature_contract = feature_contract
    if feature_contract_metadata is not None and not isinstance(feature_contract_metadata, dict):
        raise ValueError("feature_contract_metadata debe ser un objeto JSON")
    model.feature_contract_metadata = dict(feature_contract_metadata or {})
    tuning_metadata: dict[str, Any]
    if auto_tune:
        report_progress(0.10, "Iniciando búsqueda de configuraciones")

        def report_search_progress(completed: int, total: int) -> None:
            fraction = completed / max(total, 1)
            report_progress(
                0.10 + 0.58 * fraction,
                f"Evaluando configuración {completed}/{total} · {cv_folds} pliegues",
            )

        tuning_result = run_auto_tuning(
            model_type=model_type,
            X_train=X_fit,
            y_train=y_fit,
            base_params=hyperparams,
            cv_folds=cv_folds,
            search_iterations=search_iterations,
            scoring=tuning_metric,
            random_state=resolved_random_state,
            groups=groups_fit,
            allow_mixed_groups=group_column == SPATIAL_GROUP_ID_COLUMN,
            progress_callback=report_search_progress if progress_callback is not None else None,
        )
        report_progress(0.72, "Ajustando el modelo final y comparando la referencia")
        model.model = tuning_result.estimator
        model.hyperparams = dict(tuning_result.best_params)
        tuning_metadata = tuning_result.as_dict()
        tuning_metadata["metric"] = tuning_metric
        logger.info(
            f"Tuning {model_type}: CV {tuning_metric}="
            f"{tuning_result.best_cv_score:.4f} ± {tuning_result.cv_std:.4f}"
        )
    else:
        report_progress(0.12, "Entrenando sin búsqueda automática")
        tuning_result = None
        tuning_metadata = {
            "enabled": False,
            "metric": tuning_metric,
            "cv_folds": cv_folds,
            "search_iterations": 0,
            "reason": "auto_tune=false",
        }

    train_metrics = model.train(X_fit, y_fit, feature_names=feature_names)
    model.hyperparams = _json_safe(model.model.get_params(deep=False))
    training_quantiles = np.quantile(X_fit, [0.01, 0.50, 0.99], axis=0)
    model.training_feature_quantiles = {
        feature: {
            "q01": float(training_quantiles[0, index]),
            "q50": float(training_quantiles[1, index]),
            "q99": float(training_quantiles[2, index]),
        }
        for index, feature in enumerate(feature_names)
    }
    if calibration_indexes is not None:
        report_progress(0.82, "Ajustando el umbral de detección")
        decision_threshold, calibration_metadata = optimize_calibration_threshold(
            estimator=model.model,
            X_calibration=X_train[calibration_indexes],
            y_calibration=y_train[calibration_indexes],
            optimization_metric="f1",
            calibration_metadata=calibration_metadata,
        )
    else:
        decision_threshold = 0.5
    group_decision_threshold = float(decision_threshold)
    group_threshold_metadata: dict[str, Any] = {
        "enabled": False,
        "reason": "No hay grupos o partición de calibración parcelaria",
        "selection_unit": "sample_threshold_fallback",
    }
    if groups_train is not None and calibration_indexes is not None and group_column == GROUP_ID_COLUMN:
        group_decision_threshold, group_threshold_metadata = optimize_calibration_threshold(
            estimator=model.model,
            X_calibration=X_train[calibration_indexes],
            y_calibration=y_train[calibration_indexes],
            optimization_metric="f1",
            calibration_metadata={
                "protocol": "stratified_group_holdout_by_spatial_block" if group_column == SPATIAL_GROUP_ID_COLUMN else "stratified_group_holdout_by_polygon",
                "group_column": group_column,
            },
            groups=groups_train[calibration_indexes],
        )
    report_progress(0.90, "Evaluando el modelo con datos reservados")
    metrics_threshold_050 = model.evaluate(X_test, y_test)
    test_probabilities = model.predict_proba(X_test)
    model.decision_threshold = float(decision_threshold)
    model.tuning_metadata = {
        "search": tuning_metadata,
        "calibration": calibration_metadata,
    }
    test_metrics = metrics_at_threshold(y_test, test_probabilities, decision_threshold)
    test_metrics["metrics_threshold_050"] = metrics_threshold_050
    test_metrics["calibration"] = calibration_metadata

    class_distribution = {
        str(label): int(count)
        for label, count in pd.Series(y).value_counts().sort_index().items()
    }
    source_labels = ({"source_labels": df["especie_original"].iloc[test_indexes].to_numpy()}
                     if "especie_original" in df.columns else {})
    test_metrics["report"] = build_training_report(
        y_train=y_fit,
        y_test=y_test,
        probabilities=test_probabilities,
        threshold=float(decision_threshold),
        threshold_selection=calibration_metadata,
        random_state=resolved_random_state,
        test_size=resolved_test_size,
        class_distribution=class_distribution,
        feature_importances=train_metrics.get("feature_importances", {}),
        validation_metadata=validation_metadata,
        # Spatial blocks may contain both labels. They are valid split groups,
        # but cannot be aggregated as one parcel-level truth label.
        test_group_ids=groups[test_indexes] if groups is not None and group_column == GROUP_ID_COLUMN else None,
        group_threshold=group_decision_threshold,
        group_threshold_selection=group_threshold_metadata,
        group_column=group_column or GROUP_ID_COLUMN,
        **source_labels,
    )
    test_metrics["validation_protocol"] = validation_metadata["protocol"]

    report_progress(0.96, "Guardando el modelo y sus métricas")
    Path(model_output).parent.mkdir(parents=True, exist_ok=True)
    model.save(model_output)
    logger.info(f"Modelo guardado en {model_output}")

    hyperparams_used = {
        **model.hyperparams,
        "test_size": resolved_test_size,
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "auto_tune": bool(auto_tune),
        "cv_folds": int(cv_folds),
        "search_iterations": int(search_iterations if auto_tune else 0),
        "optimize_threshold": bool(optimize_threshold),
        "tuning_metric": tuning_metric,
        "validation_protocol": validation_metadata["protocol"],
        "group_column": group_column,
        "group_count": int(len(set(groups.tolist()))) if groups is not None else None,
    }

    return {
        **train_metrics,
        **test_metrics,
        "hyperparams": hyperparams_used,
        "model_type": model_type,
        "target_column": target_column,
        "decision_threshold": float(decision_threshold),
        "tuning": tuning_metadata,
        "class_distribution": class_distribution,
    }


def evaluate_model(
    model,
    test_size: float,
    random_state: int,
    dataset_path: str = DEFAULT_DATASET_PATH,
) -> dict:
    """
    Evalúa un modelo YA ENTRENADO (`BaseCherryModel`, de cualquier algoritmo)
    sobre una muestra de `dataset_path`, usando exactamente las columnas
    de `model.feature_names` (reordenadas si hace falta).

    Usado por `scripts/model_metrics_cli.py` para obtener métricas descriptivas
    cuando no existe un sidecar con el split original. Esta función no puede
    comprobar que las muestras no se usaron para entrenar. La carga de modelos
    externos se hace desde Studio y su worker aislado; la ruta legacy
    `/modelo/cargar` fue retirada.

    Raises:
        ValueError: si el dataset no contiene todas las features del modelo
            (típicamente porque el modelo fue entrenado con otro esquema de
            columnas, ej. otro `feature_suffix` o dataset distinto).
    """
    df = _load_training_dataframe(dataset_path)
    X, y, _ = _extract_features_labels(df, feature_names=model.feature_names)
    groups, group_column = _training_group_info(df)
    if groups is not None:
        _train_indexes, test_indexes, split_metadata = stratified_group_holdout_indices(
            y, groups, test_size=test_size, random_state=random_state,
            allow_mixed_groups=group_column == SPATIAL_GROUP_ID_COLUMN,
        )
        X_test, y_test = X[test_indexes], y[test_indexes]
    else:
        _X_train, X_test, _y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y,
        )
        split_metadata = {
            "protocol": "stratified_random_row_holdout_legacy",
            "warning": f"El CSV no incluye '{GROUP_ID_COLUMN}' ni '{SPATIAL_GROUP_ID_COLUMN}'; la evaluación puede compartir parcelas entre train y test.",
        }
    metrics = model.evaluate(X_test, y_test)
    split_metadata = {
        **split_metadata,
        "scope": "descriptive_independence_unverified",
        "warning": (
            "No se pudo verificar que estas muestras fueran ajenas al entrenamiento "
            "del modelo. Las métricas son descriptivas; usa referencias independientes "
            "para evaluar su capacidad de generalización."
        ),
    }

    return {
        "metrics": metrics,
        "test_size": test_size,
        "random_state": random_state,
        "n_test_samples": len(y_test),
        "validation": split_metadata,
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
