"""Leakage-aware multiclass training independent of Studio's binary flow."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import ParameterSampler, StratifiedGroupKFold

from src.models.registry import MODEL_REGISTRY, create_model
from src.models.train import NON_FEATURE_COLUMNS, _resolve_hyperparams
from src.models.feature_contracts import resolve_feature_names


# Kept deliberately small; overrides supplied by the caller remain fixed.
_SEARCH_SPACE = {
    "random_forest": {"max_depth": [None, 10, 20], "min_samples_leaf": [1, 2, 4]},
    "xgboost": {"max_depth": [3, 5, 7], "learning_rate": [0.03, 0.1, 0.2]},
    "lightgbm": {"num_leaves": [15, 31, 63], "learning_rate": [0.03, 0.1, 0.2]},
    "catboost": {"depth": [4, 6, 8], "learning_rate": [0.03, 0.1, 0.2]},
}


def _partitions(y: np.ndarray, groups: np.ndarray, count: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Produce and validate actual grouped folds, including every class on both sides."""
    splitter = StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=seed)
    expected = set(np.unique(y).tolist())
    folds = list(splitter.split(np.zeros(len(y)), y, groups))
    for train, test in folds:
        if (set(y[train]) != expected or set(y[test]) != expected
                or set(groups[train]) & set(groups[test])):
            raise ValueError("No se pueden formar particiones por polígono con todas las clases y sin solapamiento.")
    return folds


def _holdout(y: np.ndarray, groups: np.ndarray, test_size: float, seed: int,
             cv_folds: int | None) -> tuple[np.ndarray, np.ndarray]:
    support = min(len(set(groups[y == label])) for label in np.unique(y))
    target = 1 / test_size
    candidates = []
    for n_splits in range(2, min(support, 10) + 1):
        try:
            folds = _partitions(y, groups, n_splits, seed)
        except ValueError:
            continue
        for train, test in folds:
            if cv_folds is not None:
                if min(len(set(groups[train][y[train] == label])) for label in np.unique(y)) < cv_folds:
                    continue
                try:
                    _partitions(y[train], groups[train], cv_folds, seed)
                except ValueError:
                    continue
            proportions = np.bincount(y, minlength=len(np.unique(y))) / len(y)
            test_proportions = np.bincount(y[test], minlength=len(proportions)) / len(test)
            score = abs(len(test) / len(y) - test_size) + 0.25 * np.abs(proportions - test_proportions).sum()
            candidates.append((score, abs(n_splits - target), n_splits, train, test))
    if not candidates:
        raise ValueError("No hay partición por polígono con todas las clases y soporte suficiente para los pliegues solicitados.")
    best = min(candidates, key=lambda item: item[:3])
    return best[3], best[4]


def train_multiclass_model(
    model_type: str,
    config_path: str | Path,
    dataset_path: str | Path,
    model_output: str | Path,
    target_column: str = "especie_original",
    test_size: float = 0.30,
    cv_folds: int = 3,
    search_iterations: int = 8,
    auto_tune: bool = True,
    progress_callback: Callable[[float, str], None] | None = None,
    optimize_threshold: bool = True,
    tuning_metric: str = "f1",
    feature_contract: str | None = None,
    feature_contract_metadata: dict[str, Any] | None = None,
    selected_classes: list[str] | None = None,
    **hyperparams: Any,
) -> dict[str, Any]:
    """Train, evaluate and save a classifier; no threshold is selected or applied.

    ``class_names[i]`` names estimator class ID ``i``. Model probabilities
    returned by ``predict_class_proba`` use this same order. ``f1`` means macro
    F1 in this explicitly multiclass interface. The binary training path is
    independent and retains its historical scoring and threshold behavior.
    """
    if model_type not in MODEL_REGISTRY or model_type not in _SEARCH_SPACE:
        raise ValueError(f"Algoritmo multiclase no soportado: {model_type!r}.")
    if tuning_metric not in {"f1", "f1_macro"}:
        raise ValueError("La búsqueda multiclase admite tuning_metric='f1' o 'f1_macro'.")
    if not 0.05 < float(test_size) < 0.5:
        raise ValueError("test_size debe estar entre 0.05 y 0.5.")
    if cv_folds < 3 or search_iterations < 1:
        raise ValueError("cv_folds debe ser al menos 3 y search_iterations positivo.")
    if feature_contract is not None and (not isinstance(feature_contract, str) or not feature_contract.strip() or len(feature_contract) > 160):
        raise ValueError("feature_contract debe ser una cadena no vacía de hasta 160 caracteres o None.")
    if model_type == "xgboost" and hyperparams.get("scale_pos_weight", 1) != 1:
        raise ValueError("scale_pos_weight solo es válido para el entrenamiento binario.")

    def progress(value: float, stage: str) -> None:
        if progress_callback is not None:
            progress_callback(value, stage)

    progress(0.03, "Validando dataset multiclase")
    with open(config_path, encoding="utf-8") as source:
        config = yaml.safe_load(source) or {}
    if not isinstance(config, dict):
        raise ValueError("La configuración de modelos debe ser un objeto YAML.")
    frame = pd.read_csv(dataset_path, dtype={target_column: "string", "polygon_id": "string"})
    if target_column not in frame or "polygon_id" not in frame:
        raise ValueError("El dataset requiere la columna objetivo y polygon_id.")
    labels = frame[target_column].str.strip()
    if labels.isna().any() or labels.eq("").any():
        raise ValueError("Las clases deben ser cadenas no vacías.")
    selected: list[str] | None = None
    if selected_classes is not None:
        if (not isinstance(selected_classes, list)
                or any(not isinstance(label, str) or not label.strip() for label in selected_classes)):
            raise ValueError("selected_classes debe ser una lista de etiquetas no vacías.")
        selected = [label.strip() for label in selected_classes]
        if len(selected) < 2 or len(set(selected)) != len(selected):
            raise ValueError("Selecciona al menos dos clases distintas sin duplicados.")
        missing = sorted(set(selected) - set(labels))
        if missing:
            raise ValueError(f"Clases seleccionadas ausentes en el dataset: {missing}.")
        selected = sorted(selected)
        mask = labels.isin(selected)
        frame = frame.loc[mask].copy()
        labels = labels.loc[mask]
    groups = frame["polygon_id"].str.strip()
    if groups.isna().any() or groups.eq("").any():
        raise ValueError("polygon_id debe contener cadenas no vacías.")
    class_names = sorted(labels.unique().tolist())
    if len(class_names) < 2:
        raise ValueError("El entrenamiento multiclase requiere al menos dos clases.")
    class_to_id = {label: index for index, label in enumerate(class_names)}
    y = labels.map(class_to_id).to_numpy(dtype=np.int64)
    groups_array = groups.to_numpy(dtype=str)
    pairs = pd.DataFrame({"polygon": groups_array, "class_id": y}).drop_duplicates()
    if pairs.groupby("polygon")["class_id"].nunique().gt(1).any():
        raise ValueError("Un polygon_id no puede pertenecer a más de una clase.")
    support = pairs.groupby("class_id")["polygon"].nunique()
    if (support < 3).any():
        rare = ", ".join(f"{class_names[int(class_id)]!r}: {int(count)} polígonos"
                         for class_id, count in support.items() if count < 3)
        raise ValueError(f"Cada clase necesita al menos tres polígonos distintos; {rare}.")
    class_distribution = {
        label: {"samples": int(np.count_nonzero(y == class_id)),
                "polygons": int(support[class_id])}
        for class_id, label in enumerate(class_names)
    }
    selected_feature_names = resolve_feature_names(
        frame,
        feature_contract=feature_contract,
        target_column=target_column,
        metadata_columns=NON_FEATURE_COLUMNS,
    )
    if selected_feature_names is None:
        excluded = set(NON_FEATURE_COLUMNS) | {"clase", "especie_original", target_column, "polygon_id"}
        features = frame.drop(columns=[column for column in frame.columns if column in excluded])
    else:
        features = frame[selected_feature_names]
    if features.empty or any(not pd.api.types.is_numeric_dtype(features[col]) for col in features):
        raise ValueError("El dataset requiere features numéricas no vacías.")
    X = features.to_numpy(dtype=np.float32)
    if not np.isfinite(X).all():
        raise ValueError("Las features deben contener valores finitos y no nulos.")
    params = _resolve_hyperparams(model_type, config, hyperparams)
    if model_type == "xgboost":
        if params.get("scale_pos_weight", 1) != 1:
            raise ValueError("scale_pos_weight solo es válido para el entrenamiento binario.")
        if "eval_metric" not in hyperparams:
            params["eval_metric"] = "mlogloss"
    seed = int(params.get("random_state", 42))
    train, test = _holdout(y, groups_array, float(test_size), seed, cv_folds if auto_tune else None)
    progress(0.10, "Partición por polígono validada")
    tuning: dict[str, Any] = {"enabled": False, "metric": "f1_macro"}
    if auto_tune:
        folds = _partitions(y[train], groups_array[train], cv_folds, seed)
        space = {key: values for key, values in _SEARCH_SPACE[model_type].items() if key not in hyperparams}
        candidates = list(ParameterSampler(space, n_iter=search_iterations, random_state=seed)) if space else [{}]
        best_score = -1.0
        best_params: dict[str, Any] = {}
        for candidate_index, candidate in enumerate(candidates):
            scores = []
            for fit_idx, val_idx in folds:
                estimator = create_model(model_type, **{**params, **candidate}).model
                estimator.fit(X[train][fit_idx], y[train][fit_idx])
                predicted = np.asarray(estimator.predict(X[train][val_idx])).reshape(-1)
                scores.append(float(precision_recall_fscore_support(y[train][val_idx], predicted, average="macro", zero_division=0)[2]))
            score = float(np.mean(scores))
            if score > best_score:
                best_score, best_params = score, candidate
            progress(0.10 + 0.65 * (candidate_index + 1) / len(candidates), f"Búsqueda multiclase {candidate_index + 1}/{len(candidates)}")
        params.update(best_params)
        tuning = {"enabled": True, "metric": "f1_macro", "cv_folds": cv_folds,
                  "candidates_evaluated": len(candidates), "best_cv_score": best_score,
                  "best_params": best_params}
    model = create_model(model_type, **params)
    model.class_names = class_names
    model.classification_mode = "multiclass"
    model.feature_contract = feature_contract
    if feature_contract_metadata is not None and not isinstance(feature_contract_metadata, dict):
        raise ValueError("feature_contract_metadata debe ser un objeto JSON")
    model.feature_contract_metadata = dict(feature_contract_metadata or {})
    model.selected_classes = selected
    model.class_distribution = class_distribution
    model.tuning_metadata = {"search": tuning}
    model.train(X[train], y[train], feature_names=list(features.columns))
    probabilities = model.predict_class_proba(X[test])
    predictions = np.argmax(probabilities, axis=1)
    precision, recall, f1, sample_support = precision_recall_fscore_support(
        y[test], predictions, labels=np.arange(len(class_names)), zero_division=0,
    )
    matrix = confusion_matrix(y[test], predictions, labels=np.arange(len(class_names)))
    metrics = {
        "classification_mode": "multiclass", "feature_contract": feature_contract,
        "class_names": class_names, "class_to_id": class_to_id,
        "selected_classes": selected, "class_distribution": class_distribution,
        "accuracy": float(accuracy_score(y[test], predictions)),
        "precision_macro": float(precision.mean()), "recall_macro": float(recall.mean()),
        "f1_macro": float(f1.mean()), "confusion_matrix": matrix.tolist(),
        "per_class": [{"class_id": i, "label": label, "precision": float(precision[i]),
                       "recall": float(recall[i]), "f1": float(f1[i]), "support": int(sample_support[i])}
                      for i, label in enumerate(class_names)],
        "validation": {"protocol": "stratified_group_holdout_by_polygon", "train_samples": len(train),
                       "test_samples": len(test), "train_groups": len(set(groups_array[train])),
                       "test_groups": len(set(groups_array[test])), "requested_test_fraction": float(test_size),
                       "actual_test_fraction": len(test) / len(y), "random_state": seed},
        "tuning": tuning,
        "threshold": {"enabled": False, "reason": "multiclass_argmax", "requested": bool(optimize_threshold)},
        "feature_names": list(features.columns), "model_type": model_type, "target_column": target_column,
    }
    progress(0.95, "Guardando modelo multiclase")
    model.save(model_output)
    progress(1.0, "Entrenamiento multiclase completado")
    return metrics
