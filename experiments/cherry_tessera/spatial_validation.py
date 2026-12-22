"""Spatially blocked OOF comparison for the isolated cherry/TESSERA study."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pyproj import Transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from experiments.cherry_tessera.compare import DEFAULT_MODEL_PARAMS, _binary_metrics, _group_scores
from experiments.cherry_tessera.contract import (
    GROUP_KEY,
    TARGET_KEY,
    TESSERA_FEATURE_NAMES,
    align_embedding_samples,
)


def _utm_crs(longitude: np.ndarray, latitude: np.ndarray) -> str:
    median_lon = float(np.median(longitude))
    median_lat = float(np.median(latitude))
    zone = min(60, max(1, int(np.floor((median_lon + 180.0) / 6.0)) + 1))
    epsg = (32700 if median_lat < 0 else 32600) + zone
    return f"EPSG:{epsg}"


def spatial_stripe_splits(
    samples: pd.DataFrame,
    *,
    folds: int = 5,
    buffer_m: float = 1000.0,
    projected_crs: str | None = None,
    bootstrap_block_m: float = 5000.0,
    allow_incomplete_folds: bool = False,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], pd.DataFrame, dict[str, Any]]:
    """Create contiguous north/south spatial holdouts with parcel-level purge.

    Parcels are assigned to an equal-height projected northing stripe by their
    sample-coordinate centroid. A parcel is removed from each training split
    when any of its points lies inside the held-out stripe plus the requested
    northing buffer. All rows from one parcel always stay in one test stripe.
    """
    required = {"sample_id", GROUP_KEY, "longitude", "latitude", TARGET_KEY}
    missing = sorted(required - set(samples.columns))
    if missing:
        raise ValueError(f"Faltan columnas para la partición espacial: {missing}")
    if folds < 2 or buffer_m < 0 or bootstrap_block_m <= 0:
        raise ValueError("folds debe ser >=2, buffer_m no negativo y bootstrap_block_m positivo")
    if samples["sample_id"].isna().any() or samples["sample_id"].astype("string").str.strip().eq("").any():
        raise ValueError("sample_id debe ser único y no vacío")
    if samples["sample_id"].astype("string").str.strip().duplicated().any():
        raise ValueError("sample_id debe ser único y no vacío")
    group_values = samples[GROUP_KEY].astype("string").str.strip()
    if group_values.isna().any() or group_values.eq("").any():
        raise ValueError("polygon_id debe ser único por parcela y no vacío")
    coordinates = samples[["longitude", "latitude"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype="float64")
    labels = pd.to_numeric(samples[TARGET_KEY], errors="coerce").to_numpy(dtype="float64")
    if not np.isfinite(coordinates).all() or not np.isfinite(labels).all():
        raise ValueError("Coordenadas y target deben ser numéricos y finitos")
    if np.any((coordinates[:, 0] < -180) | (coordinates[:, 0] > 180) | (coordinates[:, 1] < -90) | (coordinates[:, 1] > 90)):
        raise ValueError("Las coordenadas deben estar en WGS84")
    if set(np.unique(labels)) != {0.0, 1.0}:
        raise ValueError("La cohorte espacial debe contener clases 0 y 1")

    crs = projected_crs or _utm_crs(coordinates[:, 0], coordinates[:, 1])
    transformer = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    eastings, northings = transformer.transform(coordinates[:, 0], coordinates[:, 1])
    point_frame = pd.DataFrame({
        "sample_id": samples["sample_id"].astype("string").str.strip().to_numpy(),
        GROUP_KEY: group_values.to_numpy(),
        "easting": np.asarray(eastings, dtype="float64"),
        "northing": np.asarray(northings, dtype="float64"),
        "label": labels.astype("uint8"),
    })
    label_counts = point_frame.groupby(GROUP_KEY, sort=False)["label"].nunique()
    if (label_counts != 1).any():
        raise ValueError("Cada polygon_id debe tener una única etiqueta")
    parcels = point_frame.groupby(GROUP_KEY, sort=False).agg(
        label=("label", "first"),
        center_easting=("easting", "mean"),
        center_northing=("northing", "mean"),
        min_northing=("northing", "min"),
        max_northing=("northing", "max"),
        sample_count=("sample_id", "size"),
    )
    north_min = float(parcels["center_northing"].min())
    north_max = float(parcels["center_northing"].max())
    if north_max <= north_min:
        raise ValueError("La extensión norte-sur no permite crear franjas espaciales")
    edges = np.linspace(north_min, north_max, folds + 1)
    width = float((north_max - north_min) / folds)
    parcel_band = np.minimum(
        np.floor((parcels["center_northing"].to_numpy() - north_min) / width).astype("int16"),
        folds - 1,
    )
    parcels["fold"] = parcel_band
    parcels["block_x"] = np.floor(parcels["center_easting"] / bootstrap_block_m).astype("int64")
    parcels["block_y"] = np.floor(parcels["center_northing"] / bootstrap_block_m).astype("int64")
    parcels["spatial_block_id"] = parcels["block_x"].astype(str) + ":" + parcels["block_y"].astype(str)

    splits: list[tuple[np.ndarray, np.ndarray]] = []
    fold_records: list[dict[str, Any]] = []
    row_groups = point_frame[GROUP_KEY].to_numpy(dtype=str)
    parcel_bands = parcels["fold"].to_dict()
    for fold in range(folds):
        lower, upper = float(edges[fold]), float(edges[fold + 1])
        test_parcels = parcels.index[parcels["fold"] == fold].astype(str).to_numpy()
        train_mask = (parcels["fold"] != fold) & (
            (parcels["max_northing"] < lower - buffer_m)
            | (parcels["min_northing"] > upper + buffer_m)
        )
        train_parcels = parcels.index[train_mask].astype(str).to_numpy()
        test_indexes = np.flatnonzero(np.isin(row_groups, test_parcels))
        train_indexes = np.flatnonzero(np.isin(row_groups, train_parcels))
        train_labels = point_frame.iloc[train_indexes]["label"].to_numpy()
        test_labels = point_frame.iloc[test_indexes]["label"].to_numpy()
        train_has_both_classes = np.unique(train_labels).size == 2
        test_has_both_classes = np.unique(test_labels).size == 2
        fold_feasible = bool(len(train_indexes) and len(test_indexes) and train_has_both_classes and test_has_both_classes)
        if not allow_incomplete_folds and not fold_feasible:
            if not len(train_indexes) or not len(test_indexes):
                raise ValueError(f"La franja {fold} queda sin muestras de entrenamiento o prueba")
            raise ValueError(f"La franja {fold} no conserva ambas clases tras aplicar el buffer")
        if set(row_groups[train_indexes]).intersection(row_groups[test_indexes]):
            raise RuntimeError("Una parcela aparece en entrenamiento y prueba del mismo fold")
        splits.append((train_indexes, test_indexes))
        train_parcel_labels = parcels.loc[train_parcels, "label"]
        test_parcel_labels = parcels.loc[test_parcels, "label"]
        fold_records.append({
            "fold": fold,
            "stripe_lower_northing": lower,
            "stripe_upper_northing": upper,
            "train_samples_after_buffer": int(len(train_indexes)),
            "train_parcels_after_buffer": int(len(train_parcels)),
            "train_positive_parcels": int(train_parcel_labels.sum()),
            "train_negative_parcels": int(len(train_parcel_labels) - train_parcel_labels.sum()),
            "test_samples": int(len(test_indexes)),
            "test_parcels": int(len(test_parcels)),
            "test_positive_parcels": int(test_parcel_labels.sum()),
            "test_negative_parcels": int(len(test_parcel_labels) - test_parcel_labels.sum()),
            "train_has_both_classes": bool(train_has_both_classes),
            "test_has_both_classes": bool(test_has_both_classes),
            "feasible": fold_feasible,
            "buffer_m": float(buffer_m),
        })

    fold_map = point_frame[["sample_id", GROUP_KEY]].copy()
    fold_map["fold"] = [int(parcel_bands[group]) for group in row_groups]
    fold_map = fold_map.join(parcels[["center_easting", "center_northing", "spatial_block_id"]], on=GROUP_KEY)
    projection = {
        "crs": crs,
        "method": "five_equal_height_north_south_stripes_by_parcel_centroid_with_point_range_purge",
        "folds": int(folds),
        "buffer_m": float(buffer_m),
        "bootstrap_block_m": float(bootstrap_block_m),
        "northing_min": north_min,
        "northing_max": north_max,
        "stripe_height_m": width,
        "fold_details": fold_records,
    }
    return splits, fold_map, projection


def preflight_spatial_splits(
    samples: pd.DataFrame,
    *,
    folds: int = 5,
    buffer_values_m: tuple[float, ...] = (500.0, 1000.0, 2000.0),
    bootstrap_block_m: float = 5000.0,
) -> dict[str, Any]:
    """Report parcel and class counts for candidate buffers without fitting."""
    buffers = tuple(float(value) for value in buffer_values_m)
    if not buffers or any(not np.isfinite(value) or value < 0 for value in buffers):
        raise ValueError("buffer_values_m debe contener distancias finitas no negativas")
    if len(set(buffers)) != len(buffers):
        raise ValueError("buffer_values_m no puede contener distancias duplicadas")

    protocols: list[dict[str, Any]] = []
    for buffer_m in buffers:
        _, _, projection = spatial_stripe_splits(
            samples,
            folds=folds,
            buffer_m=buffer_m,
            bootstrap_block_m=bootstrap_block_m,
            allow_incomplete_folds=True,
        )
        fold_records = projection["fold_details"]
        protocols.append({
            "buffer_m": buffer_m,
            "feasible": bool(all(record["feasible"] for record in fold_records)),
            "folds": fold_records,
        })
    return {"buffers_m": list(buffers), "protocols": protocols}


def _complete_parcel_cohort(
    samples: pd.DataFrame,
    matched: pd.DataFrame,
    *,
    expected_points_per_parcel: int | None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Drop every source parcel that lacks its full expected embedding coverage."""
    if expected_points_per_parcel is not None and (
        isinstance(expected_points_per_parcel, bool)
        or not isinstance(expected_points_per_parcel, int)
        or expected_points_per_parcel < 1
    ):
        raise ValueError("expected_points_per_parcel debe ser un entero positivo o None")

    source = samples[["sample_id", GROUP_KEY, TARGET_KEY]].copy()
    source["sample_id"] = source["sample_id"].astype("string").str.strip()
    source[GROUP_KEY] = source[GROUP_KEY].astype("string").str.strip()
    source[TARGET_KEY] = pd.to_numeric(source[TARGET_KEY], errors="coerce")
    if source[GROUP_KEY].isna().any() or source[GROUP_KEY].eq("").any():
        raise ValueError("polygon_id debe ser único por parcela y no vacío")
    if not np.isfinite(source[TARGET_KEY].to_numpy(dtype="float64")).all():
        raise ValueError("Las etiquetas de origen deben ser numéricas y finitas")
    if (source.groupby(GROUP_KEY, sort=False)[TARGET_KEY].nunique() != 1).any():
        raise ValueError("Cada polygon_id debe tener una única etiqueta de origen")

    matched = matched.copy()
    matched[GROUP_KEY] = matched[GROUP_KEY].astype("string").str.strip()
    source_counts = source.groupby(GROUP_KEY, sort=False).size().astype("int64")
    matched_counts = matched.groupby(GROUP_KEY, sort=False).size().reindex(source_counts.index, fill_value=0).astype("int64")
    expected_counts = (
        source_counts
        if expected_points_per_parcel is None
        else pd.Series(expected_points_per_parcel, index=source_counts.index, dtype="int64")
    )
    complete_mask = source_counts.eq(expected_counts) & matched_counts.eq(expected_counts)
    complete_groups = set(source_counts.index[complete_mask].astype(str))
    filtered = matched.loc[matched[GROUP_KEY].astype("string").isin(complete_groups)].copy()
    labels_by_group = source.groupby(GROUP_KEY, sort=False)[TARGET_KEY].first().astype("int64")

    by_class: dict[str, dict[str, int]] = {}
    for label in (0, 1):
        class_groups = labels_by_group.index[labels_by_group == label]
        class_complete = [group for group in class_groups if group in complete_groups]
        class_excluded = [group for group in class_groups if group not in complete_groups]
        by_class[str(label)] = {
            "source_parcels": int(len(class_groups)),
            "complete_parcels": int(len(class_complete)),
            "excluded_parcels": int(len(class_excluded)),
            "source_points": int(source_counts.loc[class_groups].sum()),
            "retained_source_points": int(source_counts.loc[class_complete].sum()),
            "excluded_source_points": int(source_counts.loc[class_excluded].sum()),
            "samples_without_embeddings": int((source_counts.loc[class_groups] - matched_counts.loc[class_groups]).sum()),
        }

    summary = {
        "expected_points_per_parcel": expected_points_per_parcel if expected_points_per_parcel is not None else "source_count_per_parcel",
        "source_parcels": int(len(source_counts)),
        "complete_parcels": int(len(complete_groups)),
        "excluded_parcels": int(len(source_counts) - len(complete_groups)),
        "source_count_mismatch_parcels": int(source_counts.ne(expected_counts).sum()),
        "parcels_missing_embeddings": int(matched_counts.lt(source_counts).sum()),
        "by_class": by_class,
        "rule": "keep_parcel_only_when_all_source_points_match_expected_count_and_have_embeddings",
    }
    return filtered, summary


def parcel_balanced_sample_weights(groups: np.ndarray) -> np.ndarray:
    """Give each parcel total weight one, regardless of sampled point count."""
    group_series = pd.Series(groups, dtype="string")
    if group_series.isna().any() or group_series.str.strip().eq("").any():
        raise ValueError("polygon_id no puede estar vacío al calcular pesos")
    counts = group_series.value_counts(sort=False)
    weights = group_series.map((1.0 / counts).to_dict()).to_numpy(dtype="float64")
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Los pesos por parcela deben ser positivos y finitos")
    return weights


def _paired_block_bootstrap(
    labels: np.ndarray,
    reference: np.ndarray,
    candidate: np.ndarray,
    block_ids: np.ndarray,
    fold_ids: np.ndarray,
    *,
    random_state: int,
    replicates: int,
) -> dict[str, Any]:
    if replicates < 1:
        raise ValueError("replicates debe ser positivo")
    if not (len(labels) == len(reference) == len(candidate) == len(block_ids) == len(fold_ids)):
        raise ValueError("Las etiquetas, probabilidades, bloques y folds deben tener la misma longitud")
    unique_folds = np.asarray(pd.unique(fold_ids), dtype=object)
    fold_rows = {fold: np.flatnonzero(fold_ids == fold) for fold in unique_folds}
    blocks_by_fold = {
        fold: np.asarray(pd.unique(block_ids[rows]), dtype=object)
        for fold, rows in fold_rows.items()
    }
    fold_observed_deltas = []
    for fold, rows in fold_rows.items():
        fold_labels = labels[rows]
        if np.unique(fold_labels).size != 2:
            raise ValueError(f"El fold {fold} debe contener ambas clases para el bootstrap")
        fold_observed_deltas.append(
            average_precision_score(fold_labels, candidate[rows])
            - average_precision_score(fold_labels, reference[rows])
        )
    observed = float(np.mean(fold_observed_deltas))
    rng = np.random.default_rng(random_state)
    deltas: list[float] = []
    for _ in range(replicates):
        replicate_fold_deltas: list[float] = []
        for fold, rows in fold_rows.items():
            unique_blocks = blocks_by_fold[fold]
            sampled_blocks = rng.choice(unique_blocks, size=len(unique_blocks), replace=True)
            block_rows = {block: rows[block_ids[rows] == block] for block in unique_blocks}
            indexes = np.concatenate([block_rows[block] for block in sampled_blocks])
            if np.unique(labels[indexes]).size != 2:
                break
            replicate_fold_deltas.append(float(
                average_precision_score(labels[indexes], candidate[indexes])
                - average_precision_score(labels[indexes], reference[indexes])
            ))
        if len(replicate_fold_deltas) != len(unique_folds):
            continue
        deltas.append(float(np.mean(replicate_fold_deltas)))
    interval = np.quantile(deltas, [0.025, 0.975]).tolist() if deltas else None
    return {
        "delta_average_precision": observed,
        "confidence_interval_95": [float(interval[0]), float(interval[1])] if interval else None,
        "valid_replicates": len(deltas),
        "requested_replicates": int(replicates),
        "valid_replicate_ratio": float(len(deltas) / replicates),
        "bootstrap_unit": "5km_spatial_grid_block_resampled_within_fold",
        "blocks": int(len(pd.unique(block_ids))),
        "blocks_by_fold": {str(fold): int(len(blocks)) for fold, blocks in blocks_by_fold.items()},
        "fold_count": int(len(unique_folds)),
    }


def compare_spatial_feature_arms(
    samples: pd.DataFrame,
    embeddings: pd.DataFrame,
    *,
    manifest: dict[str, Any],
    prediction_cutoff: str,
    gee_reference_year: int,
    baseline_feature_names: list[str],
    folds: int = 5,
    buffer_m: float = 1000.0,
    bootstrap_block_m: float = 5000.0,
    random_state: int = 42,
    bootstrap_replicates: int = 1000,
    model_params: dict[str, Any] | None = None,
    expected_points_per_parcel: int | None = None,
    preflight_buffers_m: tuple[float, ...] = (500.0, 1000.0, 2000.0),
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Compare Sentinel/TESSERA arms with contiguous buffered spatial OOF folds."""
    matched, sentinel_features, coverage = align_embedding_samples(
        samples,
        embeddings,
        manifest=manifest,
        prediction_cutoff=prediction_cutoff,
        baseline_feature_names=baseline_feature_names,
    )
    matched, parcel_coverage = _complete_parcel_cohort(
        samples,
        matched,
        expected_points_per_parcel=expected_points_per_parcel,
    )
    if matched.empty or matched[TARGET_KEY].nunique() != 2:
        raise ValueError("La cobertura completa por parcela debe conservar ambas clases")
    coverage["parcel_completeness"] = parcel_coverage
    preflight = preflight_spatial_splits(
        matched,
        folds=folds,
        buffer_values_m=preflight_buffers_m,
        bootstrap_block_m=bootstrap_block_m,
    )
    splits, fold_map, projection = spatial_stripe_splits(
        matched, folds=folds, buffer_m=buffer_m, bootstrap_block_m=bootstrap_block_m,
    )
    labels = matched[TARGET_KEY].to_numpy(dtype="uint8")
    groups = matched[GROUP_KEY].astype("string").str.strip().to_numpy(dtype=object)
    tessera_features = list(TESSERA_FEATURE_NAMES)
    arms = {
        "sentinel": sentinel_features,
        "tessera": tessera_features,
        "sentinel_plus_tessera": [*sentinel_features, *tessera_features],
    }
    matrices: dict[str, np.ndarray] = {}
    for name, feature_names in arms.items():
        values = matched.loc[:, feature_names].apply(pd.to_numeric, errors="coerce").to_numpy(dtype="float32")
        if not np.isfinite(values).all():
            raise ValueError(f"El brazo '{name}' contiene valores no finitos")
        matrices[name] = values

    params = {**DEFAULT_MODEL_PARAMS, **(model_params or {})}
    params["random_state"] = int(random_state)
    params["n_jobs"] = 1
    oof = {name: np.full(len(labels), np.nan, dtype="float64") for name in arms}
    fold_metrics: dict[str, list[dict[str, Any]]] = {name: [] for name in arms}
    for fold, (train_indexes, test_indexes) in enumerate(splits):
        sample_weights = parcel_balanced_sample_weights(groups[train_indexes])
        fold_labels = labels[test_indexes]
        test_groups = groups[test_indexes]
        for arm, matrix in matrices.items():
            estimator = RandomForestClassifier(**params)
            estimator.fit(matrix[train_indexes], labels[train_indexes], sample_weight=sample_weights)
            positive_index = list(estimator.classes_).index(1)
            probabilities = estimator.predict_proba(matrix[test_indexes])[:, positive_index]
            oof[arm][test_indexes] = probabilities
            parcel_labels, parcel_probabilities, _ = _group_scores(fold_labels, probabilities, test_groups)
            fold_metrics[arm].append({
                "fold": fold,
                "test_samples": int(len(test_indexes)),
                "test_parcels": int(len(parcel_labels)),
                "sample_average_precision": float(average_precision_score(fold_labels, probabilities)),
                "parcel_average_precision": float(average_precision_score(parcel_labels, parcel_probabilities)),
                "sample_roc_auc": float(roc_auc_score(fold_labels, probabilities)),
                "parcel_roc_auc": float(roc_auc_score(parcel_labels, parcel_probabilities)),
            })
    if any(not np.isfinite(values).all() for values in oof.values()):
        raise RuntimeError("La validación espacial dejó muestras sin predicción OOF")

    parcel_ids = np.asarray(pd.unique(groups), dtype=object)
    parcel_labels: list[int] = []
    parcel_block_ids: list[str] = []
    parcel_fold_ids: list[int] = []
    parcel_probabilities = {name: [] for name in arms}
    block_for_group = fold_map.drop_duplicates(GROUP_KEY).set_index(GROUP_KEY)["spatial_block_id"].to_dict()
    fold_for_group = fold_map.drop_duplicates(GROUP_KEY).set_index(GROUP_KEY)["fold"].to_dict()
    for group in parcel_ids:
        rows = np.flatnonzero(groups == group)
        row_labels = labels[rows]
        if np.unique(row_labels).size != 1:
            raise ValueError("Cada parcela debe conservar una sola etiqueta binaria")
        parcel_labels.append(int(row_labels[0]))
        parcel_block_ids.append(str(block_for_group[group]))
        parcel_fold_ids.append(int(fold_for_group[group]))
        for arm in arms:
            parcel_probabilities[arm].append(float(np.mean(oof[arm][rows])))
    parcel_label_array = np.asarray(parcel_labels, dtype="uint8")
    parcel_block_array = np.asarray(parcel_block_ids, dtype=object)
    metrics: dict[str, Any] = {}
    for arm in arms:
        sample = _binary_metrics(labels, oof[arm], 0.5)
        parcel = _binary_metrics(parcel_label_array, np.asarray(parcel_probabilities[arm]), 0.5)
        metrics[arm] = {
            "feature_count": len(arms[arm]),
            "sample_level": sample,
            "parcel_level": {
                **parcel,
                "aggregation": "mean_probability",
                "metric_role": "secondary_global_oof_summary",
                "decision_rule_status": "analysis_only_not_an_operational_rule",
            },
            "fold_metrics": fold_metrics[arm],
            "mean_fold_parcel_average_precision": float(np.mean([
                item["parcel_average_precision"] for item in fold_metrics[arm]
            ])),
            "fold_parcel_average_precision_range": [
                float(min(item["parcel_average_precision"] for item in fold_metrics[arm])),
                float(max(item["parcel_average_precision"] for item in fold_metrics[arm])),
            ],
        }
    parcel_fold_array = np.asarray(parcel_fold_ids, dtype="int16")
    pairwise = {
        "tessera_vs_sentinel": _paired_block_bootstrap(
            parcel_label_array,
            np.asarray(parcel_probabilities["sentinel"]),
            np.asarray(parcel_probabilities["tessera"]),
            parcel_block_array,
            parcel_fold_array,
            random_state=random_state + 11,
            replicates=bootstrap_replicates,
        ),
        "sentinel_plus_tessera_vs_sentinel": _paired_block_bootstrap(
            parcel_label_array,
            np.asarray(parcel_probabilities["sentinel"]),
            np.asarray(parcel_probabilities["sentinel_plus_tessera"]),
            parcel_block_array,
            parcel_fold_array,
            random_state=random_state + 12,
            replicates=bootstrap_replicates,
        ),
    }
    oof_frame = fold_map[["sample_id", GROUP_KEY, "fold", "spatial_block_id"]].copy()
    oof_frame[TARGET_KEY] = labels
    for arm, values in oof.items():
        oof_frame[f"probability_{arm}"] = values
    baseline_folds = fold_metrics["sentinel"]
    candidate_folds = fold_metrics["sentinel_plus_tessera"]
    paired_fold_deltas = [
        {
            "fold": int(base["fold"]),
            "sentinel_parcel_ap": float(base["parcel_average_precision"]),
            "sentinel_plus_tessera_parcel_ap": float(candidate["parcel_average_precision"]),
            "delta": float(candidate["parcel_average_precision"] - base["parcel_average_precision"]),
        }
        for base, candidate in zip(baseline_folds, candidate_folds, strict=True)
    ]
    primary_metrics = {
        "metric": "mean_fold_parcel_average_precision",
        "comparison": "sentinel_plus_tessera_vs_sentinel",
        "sentinel_mean": float(np.mean([item["parcel_average_precision"] for item in baseline_folds])),
        "sentinel_plus_tessera_mean": float(np.mean([item["parcel_average_precision"] for item in candidate_folds])),
        "mean_paired_delta": float(np.mean([item["delta"] for item in paired_fold_deltas])),
        "paired_fold_deltas": paired_fold_deltas,
    }
    secondary_metrics = {
        "global_oof_parcel_average_precision": {
            arm: float(metrics[arm]["parcel_level"]["average_precision"])
            for arm in arms
        },
    }
    result = {
        "schema_version": 1,
        "scope": "internal_spatial_validation_not_external_transfer",
        "evaluation_protocol": "contiguous_north_south_stripes_with_parcel_level_spatial_purge",
        "random_state": int(random_state),
        "folds": int(folds),
        "buffer_m": float(buffer_m),
        "class_counts": {"positive_parcels": int(parcel_label_array.sum()), "negative_parcels": int(len(parcel_label_array) - parcel_label_array.sum())},
        "coverage": coverage,
        "preflight": preflight,
        "projection": projection,
        "arms": metrics,
        "primary_metrics": primary_metrics,
        "secondary_metrics": secondary_metrics,
        "paired_spatial_block_bootstrap": pairwise,
        "caveats": [
            "Solo se evalúa una zona y un periodo de referencia.",
            "La franja espacial reduce la proximidad train/test pero no acredita transferencia a otra región.",
            "El corte temporal declarado aún debe cotejarse con fechas reales de escenas y etiquetas.",
            "El umbral 0.5 es exploratorio y no define una regla de decisión operacional.",
        ],
    }
    return result, fold_map, oof_frame


def _read_feature_names(path: Path) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    names = payload.get("feature_names") if isinstance(payload, dict) else None
    if not isinstance(names, list) or not names or any(not isinstance(item, str) for item in names):
        raise ValueError("El archivo de features Sentinel debe contener una lista feature_names explícita")
    return names


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Valida Sentinel/TESSERA con franjas espaciales y buffer")
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--sentinel-features", type=Path, required=True)
    parser.add_argument("--gee-reference-year", type=int, required=True)
    parser.add_argument("--prediction-cutoff", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--buffer-m", type=float, default=1000.0)
    parser.add_argument("--bootstrap-block-m", type=float, default=5000.0)
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    parser.add_argument(
        "--expected-points-per-parcel",
        type=int,
        help="Exige exactamente este número de puntos fuente por parcela; por defecto usa el conteo observado de cada parcela.",
    )
    args = parser.parse_args(argv)
    fold_path = args.output.with_name(f"{args.output.stem}.fold_map.csv")
    oof_path = args.output.with_name(f"{args.output.stem}.oof.csv")
    existing = [path for path in (args.output, fold_path, oof_path) if path.exists()]
    if existing:
        raise FileExistsError(f"No se sobreescriben artefactos existentes: {existing}")
    samples = pd.read_csv(args.samples)
    embeddings = pd.read_csv(args.embeddings)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    result, fold_map, oof = compare_spatial_feature_arms(
        samples,
        embeddings,
        manifest=manifest,
        prediction_cutoff=args.prediction_cutoff,
        gee_reference_year=args.gee_reference_year,
        baseline_feature_names=_read_feature_names(args.sentinel_features),
        folds=args.folds,
        buffer_m=args.buffer_m,
        bootstrap_block_m=args.bootstrap_block_m,
        bootstrap_replicates=args.bootstrap_replicates,
        expected_points_per_parcel=args.expected_points_per_parcel,
    )
    result["inputs"] = {
        "samples": str(args.samples),
        "samples_sha256": hashlib.sha256(args.samples.read_bytes()).hexdigest(),
        "embeddings": str(args.embeddings),
        "manifest": str(args.manifest),
        "sentinel_features": str(args.sentinel_features),
        "gee_reference_year": args.gee_reference_year,
        "prediction_cutoff": args.prediction_cutoff,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    fold_map.to_csv(fold_path, index=False)
    oof.to_csv(oof_path, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
