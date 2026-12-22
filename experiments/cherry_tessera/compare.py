"""Grouped out-of-fold comparison of Sentinel and TESSERA feature arms.

This module is intentionally outside the operational model contracts. It uses
the same polygon-aware folds for each feature arm and reports both point and
parcel-level metrics on an identical matched cohort.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

from experiments.cherry_tessera.contract import (
    GROUP_KEY,
    TARGET_KEY,
    TESSERA_FEATURE_NAMES,
    align_embedding_samples,
)
from src.data.gee_common import season_date_ranges
from src.models.splitting import groups_per_class

DEFAULT_MODEL_PARAMS: dict[str, Any] = {
    "n_estimators": 200,
    "max_depth": 30,
    "min_samples_split": 5,
    "min_samples_leaf": 4,
    "max_features": "sqrt",
    "class_weight": "balanced_subsample",
}


def _binary_metrics(labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, Any]:
    predictions = (probabilities >= threshold).astype("uint8")
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    two_classes = np.unique(labels).size == 2
    return {
        "samples": int(labels.size),
        "positive_samples": int(np.sum(labels == 1)),
        "negative_samples": int(np.sum(labels == 0)),
        "average_precision": float(average_precision_score(labels, probabilities)) if two_classes else None,
        "roc_auc": float(roc_auc_score(labels, probabilities)) if two_classes else None,
        "threshold": float(threshold),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _group_scores(labels: np.ndarray, probabilities: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[str]]:
    order: list[str] = []
    group_labels: dict[str, int] = {}
    group_probabilities: dict[str, list[float]] = {}
    for label, probability, raw_group in zip(labels, probabilities, groups):
        group = str(raw_group).strip()
        if group not in group_labels:
            group_labels[group] = int(label)
            group_probabilities[group] = []
            order.append(group)
        elif group_labels[group] != int(label):
            raise ValueError("Cada polygon_id debe tener una sola etiqueta de referencia")
        group_probabilities[group].append(float(probability))
    return (
        np.asarray([group_labels[group] for group in order], dtype="uint8"),
        np.asarray([np.mean(group_probabilities[group]) for group in order], dtype="float64"),
        order,
    )


def _paired_group_bootstrap(
    labels: np.ndarray,
    groups: np.ndarray,
    reference_probabilities: np.ndarray,
    candidate_probabilities: np.ndarray,
    *,
    random_state: int,
    replicates: int,
) -> dict[str, Any]:
    group_labels, reference, order = _group_scores(labels, reference_probabilities, groups)
    _candidate_labels, candidate, candidate_order = _group_scores(labels, candidate_probabilities, groups)
    if order != candidate_order:
        raise RuntimeError("Las probabilidades comparadas no conservan los mismos grupos")
    if np.unique(group_labels).size != 2:
        return {"delta_average_precision": None, "confidence_interval_95": None, "valid_replicates": 0}
    observed = float(average_precision_score(group_labels, candidate) - average_precision_score(group_labels, reference))
    rng = np.random.default_rng(random_state)
    deltas: list[float] = []
    for _ in range(replicates):
        indexes = rng.integers(0, len(order), size=len(order))
        sampled_labels = group_labels[indexes]
        if np.unique(sampled_labels).size != 2:
            continue
        deltas.append(float(
            average_precision_score(sampled_labels, candidate[indexes])
            - average_precision_score(sampled_labels, reference[indexes])
        ))
    interval = np.quantile(deltas, [0.025, 0.975]).tolist() if deltas else None
    return {
        "delta_average_precision": observed,
        "confidence_interval_95": [float(interval[0]), float(interval[1])] if interval else None,
        "valid_replicates": int(len(deltas)),
        "bootstrap_unit": "polygon_id",
    }


def compare_feature_arms(
    samples: pd.DataFrame,
    embeddings: pd.DataFrame,
    *,
    manifest: dict[str, Any],
    prediction_cutoff: str,
    gee_reference_year: int,
    baseline_feature_names: list[str],
    random_state: int = 42,
    requested_folds: int = 5,
    bootstrap_replicates: int = 1000,
    model_params: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Train all three variants with identical polygon-grouped OOF partitions."""
    if requested_folds < 2:
        raise ValueError("requested_folds debe ser al menos 2")
    if bootstrap_replicates < 1:
        raise ValueError("bootstrap_replicates debe ser positivo")
    if not 2015 <= int(gee_reference_year) <= 2100:
        raise ValueError("gee_reference_year debe estar entre 2015 y 2100")
    try:
        cutoff = date.fromisoformat(prediction_cutoff)
    except (TypeError, ValueError) as exc:
        raise ValueError("prediction_cutoff debe usar fecha ISO YYYY-MM-DD") from exc
    seasonal_windows = season_date_ranges(int(gee_reference_year))
    parsed_windows = {
        season: {"start_inclusive": start, "end_filter_exclusive": end}
        for season, (start, end) in seasonal_windows.items()
    }
    sentinel_window_end = max(date.fromisoformat(end) for _start, end in seasonal_windows.values())
    if cutoff < sentinel_window_end:
        raise ValueError(
            f"El corte de predicción {cutoff.isoformat()} es anterior al fin exclusivo "
            f"de la ventana GEE declarada ({sentinel_window_end.isoformat()}) para {gee_reference_year}"
        )
    matched, baseline_features, coverage = align_embedding_samples(
        samples,
        embeddings,
        manifest=manifest,
        prediction_cutoff=prediction_cutoff,
        baseline_feature_names=baseline_feature_names,
    )
    labels = matched[TARGET_KEY].to_numpy(dtype="uint8")
    groups = matched[GROUP_KEY].astype("string").str.strip().to_numpy(dtype=object)
    tessera_features = list(TESSERA_FEATURE_NAMES)
    arms = {
        "sentinel_matched": baseline_features,
        "tessera_only": tessera_features,
        "sentinel_plus_tessera": [*baseline_features, *tessera_features],
    }
    matrices: dict[str, np.ndarray] = {}
    for arm, feature_names in arms.items():
        values = matched.loc[:, feature_names].apply(pd.to_numeric, errors="coerce").to_numpy(dtype="float32")
        if not np.isfinite(values).all():
            raise ValueError(f"El brazo '{arm}' contiene features nulas o no finitas")
        matrices[arm] = values

    group_support = groups_per_class(labels, groups)
    max_folds = min(requested_folds, min(group_support.values(), default=0))
    selected_splits: list[tuple[np.ndarray, np.ndarray]] | None = None
    selected_fold_count = 0
    for fold_count in range(max_folds, 1, -1):
        splitter = StratifiedGroupKFold(n_splits=fold_count, shuffle=True, random_state=random_state)
        candidates = list(splitter.split(np.zeros(len(labels)), labels, groups))
        valid = True
        for train_indexes, test_indexes in candidates:
            if np.unique(labels[train_indexes]).size != 2 or np.unique(labels[test_indexes]).size != 2:
                valid = False
                break
            if set(groups[train_indexes]).intersection(groups[test_indexes]):
                valid = False
                break
        if valid:
            selected_splits = candidates
            selected_fold_count = fold_count
            break
    if selected_splits is None:
        raise ValueError("No se pudieron formar al menos dos folds con ambas clases y parcelas disjuntas")

    fold_for_row = np.full(len(labels), -1, dtype="int16")
    for fold, (_train_indexes, test_indexes) in enumerate(selected_splits):
        fold_for_row[test_indexes] = fold
    if np.any(fold_for_row < 0):
        raise RuntimeError("La validación cruzada no produjo predicción fuera de fold para cada muestra")

    params = {**DEFAULT_MODEL_PARAMS, **(model_params or {})}
    params["random_state"] = int(random_state)
    params["n_jobs"] = 1
    out_of_fold: dict[str, np.ndarray] = {}
    fold_average_precision: dict[str, list[float | None]] = {name: [] for name in arms}
    fold_metrics: dict[str, list[dict[str, Any]]] = {name: [] for name in arms}
    for arm, matrix in matrices.items():
        probabilities = np.full(len(labels), np.nan, dtype="float64")
        for _fold, (train_indexes, test_indexes) in enumerate(selected_splits):
            estimator = RandomForestClassifier(**params)
            estimator.fit(matrix[train_indexes], labels[train_indexes])
            positive_index = list(estimator.classes_).index(1)
            fold_probabilities = estimator.predict_proba(matrix[test_indexes])[:, positive_index]
            probabilities[test_indexes] = fold_probabilities
            fold_labels = labels[test_indexes]
            sample_ap = (
                float(average_precision_score(fold_labels, fold_probabilities))
                if np.unique(fold_labels).size == 2 else None
            )
            parcel_labels, parcel_probabilities, _ = _group_scores(
                fold_labels, fold_probabilities, groups[test_indexes],
            )
            parcel_ap = (
                float(average_precision_score(parcel_labels, parcel_probabilities))
                if np.unique(parcel_labels).size == 2 else None
            )
            fold_average_precision[arm].append(sample_ap)
            fold_metrics[arm].append({
                "fold": int(_fold),
                "test_samples": int(len(test_indexes)),
                "test_polygons": int(len(parcel_labels)),
                "sample_average_precision": sample_ap,
                "parcel_average_precision": parcel_ap,
            })
        if not np.isfinite(probabilities).all():
            raise RuntimeError(f"El brazo '{arm}' no produjo probabilidades OOF completas")
        out_of_fold[arm] = probabilities

    threshold = 0.5
    metrics: dict[str, Any] = {}
    for arm, probabilities in out_of_fold.items():
        parcel_labels, parcel_probabilities, _parcel_order = _group_scores(labels, probabilities, groups)
        metrics[arm] = {
            "feature_count": int(len(arms[arm])),
            "sample_level": _binary_metrics(labels, probabilities, threshold),
            "parcel_level": {
                **_binary_metrics(parcel_labels, parcel_probabilities, threshold),
                "aggregation": "mean_probability",
                "decision_rule_status": "analysis_only_not_an_operational_rule",
            },
            "fold_average_precision": fold_average_precision[arm],
            "fold_metrics": fold_metrics[arm],
            "out_of_fold_sample_ids": int(len(probabilities)),
        }

    comparisons = {
        "sentinel_plus_tessera_vs_sentinel": _paired_group_bootstrap(
            labels, groups, out_of_fold["sentinel_matched"], out_of_fold["sentinel_plus_tessera"],
            random_state=random_state + 1, replicates=bootstrap_replicates,
        ),
        "tessera_vs_sentinel": _paired_group_bootstrap(
            labels, groups, out_of_fold["sentinel_matched"], out_of_fold["tessera_only"],
            random_state=random_state + 2, replicates=bootstrap_replicates,
        ),
    }
    fold_ap_deltas = {}
    for comparison_name, reference_arm, candidate_arm in (
        ("sentinel_plus_tessera_vs_sentinel", "sentinel_matched", "sentinel_plus_tessera"),
        ("tessera_vs_sentinel", "sentinel_matched", "tessera_only"),
    ):
        fold_ap_deltas[comparison_name] = [
            {
                "fold": int(reference_fold["fold"]),
                "sample_average_precision_delta": (
                    float(candidate_fold["sample_average_precision"] - reference_fold["sample_average_precision"])
                    if candidate_fold["sample_average_precision"] is not None and reference_fold["sample_average_precision"] is not None else None
                ),
                "parcel_average_precision_delta": (
                    float(candidate_fold["parcel_average_precision"] - reference_fold["parcel_average_precision"])
                    if candidate_fold["parcel_average_precision"] is not None and reference_fold["parcel_average_precision"] is not None else None
                ),
            }
            for reference_fold, candidate_fold in zip(fold_metrics[reference_arm], fold_metrics[candidate_arm])
        ]
    fold_map = pd.DataFrame({
        "sample_id": matched["sample_id"].astype(str).to_numpy(),
        "polygon_id": groups,
        "fold": fold_for_row.astype(int),
    })
    digest = hashlib.sha256(
        "\n".join(
            f"{sample_id}\t{fold}"
            for sample_id, fold in sorted(zip(fold_map["sample_id"], fold_map["fold"]))
        ).encode("utf-8")
    ).hexdigest()
    result = {
        "schema_version": 1,
        "evaluation_protocol": "stratified_group_kfold_out_of_fold",
        "scope": "internal_experiment_only",
        "threshold": threshold,
        "prediction_cutoff_provenance": "user_declared_not_verified_against_scene_or_label_dates",
        "gee_reference_year": int(gee_reference_year),
        "sentinel_season_windows": parsed_windows,
        "sentinel_window_start_inclusive": min(date.fromisoformat(start) for start, _end in seasonal_windows.values()).isoformat(),
        "sentinel_window_end_filter_exclusive": sentinel_window_end.isoformat(),
        "gee_window_validation": "checked_against_declared_profile_year_not_actual_scene_or_label_dates",
        "random_state": int(random_state),
        "requested_folds": int(requested_folds),
        "folds_used": int(selected_fold_count),
        "fold_assignment_sha256": digest,
        "coverage": coverage,
        "baseline_feature_contract": {
            "feature_count": int(len(baseline_features)),
            "feature_names": baseline_features,
            "sha256": hashlib.sha256("\n".join(baseline_features).encode("utf-8")).hexdigest(),
        },
        "group_counts_per_class": {str(key): int(value) for key, value in group_support.items()},
        "model": {"algorithm": "RandomForestClassifier", "parameters": params},
        "arms": metrics,
        "paired_parcel_bootstrap": comparisons,
        "paired_fold_average_precision_deltas": fold_ap_deltas,
        "bootstrap_interpretation": {
            "scope": "iid_polygon_resampling_conditional_on_oof_predictions",
            "includes_model_refit_uncertainty": False,
            "adjusts_spatial_autocorrelation": False,
        },
        "limitations": [
            "Los tres brazos usan los mismos sample_id, polygon_id y folds de validación.",
            "El corte se contrasta con la ventana estacional derivada del año GEE declarado, pero no con fechas reales de escena o etiqueta.",
            "La validación cruzada se limita a las zonas y temporadas incluidas en el dataset.",
            "El bootstrap por parcela no elimina autocorrelación entre parcelas cercanas.",
            "Los intervalos bootstrap son condicionales a las predicciones OOF y no incluyen incertidumbre de reajuste del modelo.",
            "La media de probabilidades por parcela es exploratoria y no fija la regla operacional.",
            "Este arnés no evalúa la compatibilidad de serving raster ni autoriza un modelo TESSERA operacional.",
        ],
    }
    return result, fold_map


def _load_manifest(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"No se pudo leer el manifiesto JSON {path}") from exc
    if not isinstance(value, dict):
        raise ValueError("El manifiesto TESSERA debe ser un objeto JSON")
    return value


def _load_baseline_feature_names(path: Path) -> list[str]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"No se pudo leer el contrato de features Sentinel JSON {path}") from exc
    names = value.get("feature_names") if isinstance(value, dict) else value
    if not isinstance(names, list) or not names or any(not isinstance(name, str) for name in names):
        raise ValueError("El archivo de features Sentinel debe ser una lista JSON o un objeto con 'feature_names'")
    return names


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compara Sentinel, TESSERA y la combinación en folds por parcela")
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--sentinel-features", type=Path, required=True, help="JSON con la lista ordenada de features del perfil GEE")
    parser.add_argument("--gee-reference-year", type=int, required=True, help="Año de referencia usado al crear el CSV GEE; se valida la ventana junio–abril")
    parser.add_argument("--prediction-cutoff", required=True, help="Fecha ISO YYYY-MM-DD")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"La salida ya existe; elige otra ruta: {args.output}")
    fold_map_path = args.output.with_name(f"{args.output.stem}_fold_map.csv")
    if fold_map_path.exists():
        raise FileExistsError(f"El mapa de folds ya existe; elige otra ruta: {fold_map_path}")
    result, fold_map = compare_feature_arms(
        pd.read_csv(args.samples),
        pd.read_csv(args.embeddings),
        manifest=_load_manifest(args.manifest),
        prediction_cutoff=args.prediction_cutoff,
        gee_reference_year=args.gee_reference_year,
        baseline_feature_names=_load_baseline_feature_names(args.sentinel_features),
        requested_folds=args.folds,
        bootstrap_replicates=args.bootstrap_replicates,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    fold_map.to_csv(fold_map_path, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
