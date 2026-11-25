#!/usr/bin/env python3
"""Controlled spatial comparison: 60-band, TESSERA, and combined XGBoost."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier
from pyproj import Transformer


DEFAULT_DIR = Path("/app/data/projects/17/gee/pilots/tessera-v1.1-dclimate-2024")
META_COLUMNS = {"clase", "especie_original", "polygon_id", ".geo", "geometry"}
SEED = 42
BOOTSTRAP_REPS = 500
SPATIAL_BLOCK_METERS = 5000


def metrics(y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict:
    predictions = (probabilities >= threshold).astype(np.uint8)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if tn + fp else 0.0
    try:
        roc_auc = float(roc_auc_score(y_true, probabilities))
    except ValueError:
        roc_auc = None
    return {
        "n": int(len(y_true)),
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "specificity": specificity,
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
        "average_precision": float(average_precision_score(y_true, probabilities)),
        "roc_auc": roc_auc,
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 15) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    result = 0.0
    for left, right in zip(edges[:-1], edges[1:]):
        selected = (p >= left) & ((p < right) if right < 1.0 else (p <= right))
        if selected.any():
            result += selected.mean() * abs(float(y[selected].mean()) - float(p[selected].mean()))
    return float(result)


def choose_threshold(y: np.ndarray, probabilities: np.ndarray) -> tuple[float, dict]:
    candidates = np.arange(0.05, 0.951, 0.01)
    scores = [f1_score(y, probabilities >= threshold, zero_division=0) for threshold in candidates]
    best_f1 = max(scores)
    best_index = max(i for i, score in enumerate(scores) if score == best_f1)
    threshold = float(candidates[best_index])
    return threshold, {
        "f1": float(best_f1),
        "precision": float(precision_score(y, probabilities >= threshold, zero_division=0)),
        "recall": float(recall_score(y, probabilities >= threshold, zero_division=0)),
    }


def bootstrap_intervals(y: np.ndarray, p: np.ndarray, threshold: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {key: [] for key in ("f1", "precision", "recall", "average_precision")}
    n = len(y)
    for _ in range(BOOTSTRAP_REPS):
        indices = rng.integers(0, n, n)
        y_b, p_b = y[indices], p[indices]
        current = metrics(y_b, p_b, threshold)
        for key in samples:
            value = current[key]
            if value is not None and np.isfinite(value):
                samples[key].append(float(value))
    return {
        key: [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]
        for key, values in samples.items()
    }


def spatial_block_ids(frame: pd.DataFrame, block_size_meters: int = SPATIAL_BLOCK_METERS) -> dict[str, str]:
    """Assign each parcel to a fixed UTM grid block using its sample-point centroid."""
    coordinates = frame[".geo"].map(json.loads).map(lambda geometry: geometry["coordinates"][:2])
    lon = np.asarray([point[0] for point in coordinates], dtype="float64")
    lat = np.asarray([point[1] for point in coordinates], dtype="float64")
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:32719", always_xy=True)
    east, north = transformer.transform(lon, lat)
    points = pd.DataFrame({
        "polygon_id": frame.polygon_id.astype(str).to_numpy(),
        "east": np.asarray(east),
        "north": np.asarray(north),
    }).groupby("polygon_id", sort=False)[["east", "north"]].mean()
    return {
        polygon_id: f"{int(np.floor(row.east / block_size_meters))}:{int(np.floor(row.north / block_size_meters))}"
        for polygon_id, row in points.iterrows()
    }


def spatial_block_bootstrap_intervals(
    y: np.ndarray, p: np.ndarray, threshold: float, blocks: np.ndarray, seed: int
) -> dict:
    """Cluster-bootstrap 5 km blocks to account for within-neighbourhood dependence."""
    rng = np.random.default_rng(seed)
    unique_blocks = np.unique(blocks)
    indexes_by_block = {block: np.flatnonzero(blocks == block) for block in unique_blocks}
    samples: dict[str, list[float]] = {key: [] for key in ("f1", "precision", "recall", "average_precision")}
    attempts = 1500
    for _ in range(attempts):
        selected_blocks = rng.choice(unique_blocks, size=len(unique_blocks), replace=True)
        indexes = np.concatenate([indexes_by_block[block] for block in selected_blocks])
        y_block = y[indexes]
        if np.unique(y_block).size != 2:
            continue
        current = metrics(y_block, p[indexes], threshold)
        for key in samples:
            value = current[key]
            if value is not None and np.isfinite(value):
                samples[key].append(float(value))
    return {
        "block_size_meters": SPATIAL_BLOCK_METERS,
        "blocks": int(len(unique_blocks)),
        "valid_replicates": int(min((len(values) for values in samples.values()), default=0)),
        "attempts": attempts,
        "ci95": {
            key: [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]
            for key, values in samples.items()
            if values
        },
    }


def paired_bootstrap_deltas(output_dir: Path, summary: dict) -> dict:
    """Compare models on identical resampled parcels at their frozen thresholds."""
    thresholds = {item["model"]: float(item["threshold"]) for item in summary["models"]}
    pairs = (("s2_s1_60", "tessera_128"), ("s2_s1_60", "combined_188"),
             ("tessera_128", "combined_188"))
    rng = np.random.default_rng(20241124)
    output = {}
    for left_name, right_name in pairs:
        left_path = output_dir / f"{left_name}_parcel_predictions.csv"
        right_path = output_dir / f"{right_name}_parcel_predictions.csv"
        if not left_path.exists() or not right_path.exists():
            continue
        left = pd.read_csv(left_path).set_index("polygon_id").sort_index()
        right = pd.read_csv(right_path).set_index("polygon_id").sort_index()
        if not left.index.equals(right.index):
            raise ValueError(f"Los modelos {left_name} y {right_name} no evaluaron las mismas parcelas.")
        y = left.clase.to_numpy(dtype=np.uint8)
        y_compare = right.clase.to_numpy(dtype=np.uint8)
        if not np.array_equal(y, y_compare):
            raise ValueError(f"Las etiquetas externas no coinciden entre {left_name} y {right_name}.")
        p_left = left.probability.to_numpy(dtype=np.float64)
        p_right = right.probability.to_numpy(dtype=np.float64)
        blocks = left.spatial_block_id.astype(str).to_numpy()
        if not np.array_equal(blocks, right.spatial_block_id.astype(str).to_numpy()):
            raise ValueError("La asignación espacial de parcelas difiere entre modelos.")
        threshold_left = thresholds[left_name]
        threshold_right = thresholds[right_name]
        observed_left = metrics(y, p_left, threshold_left)
        observed_right = metrics(y, p_right, threshold_right)
        keys = ("f1", "precision", "recall", "average_precision", "specificity", "false_positive_rate")
        boot = {key: [] for key in keys}
        unique_blocks = np.unique(blocks)
        indexes_by_block = {block: np.flatnonzero(blocks == block) for block in unique_blocks}
        spatial_boot = {key: [] for key in keys}
        for _ in range(1000):
            indices = rng.integers(0, len(y), len(y))
            left_metrics = metrics(y[indices], p_left[indices], threshold_left)
            right_metrics = metrics(y[indices], p_right[indices], threshold_right)
            for key in keys:
                boot[key].append(right_metrics[key] - left_metrics[key])
            sampled_blocks = rng.choice(unique_blocks, size=len(unique_blocks), replace=True)
            block_indices = np.concatenate([indexes_by_block[block] for block in sampled_blocks])
            block_y = y[block_indices]
            if np.unique(block_y).size != 2:
                continue
            left_block_metrics = metrics(block_y, p_left[block_indices], threshold_left)
            right_block_metrics = metrics(block_y, p_right[block_indices], threshold_right)
            for key in keys:
                spatial_boot[key].append(right_block_metrics[key] - left_block_metrics[key])
        output[f"{right_name}_minus_{left_name}"] = {
            key: {
                "observed_delta": float(observed_right[key] - observed_left[key]),
                "ci95": [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))],
                "spatial_block_5km_ci95": [
                    float(np.percentile(spatial_boot[key], 2.5)),
                    float(np.percentile(spatial_boot[key], 97.5)),
                ] if spatial_boot[key] else None,
            }
            for key, values in boot.items()
        }
        output[f"{right_name}_minus_{left_name}"]["spatial_block_bootstrap"] = {
            "block_size_meters": SPATIAL_BLOCK_METERS,
            "blocks": int(len(unique_blocks)),
            "valid_replicates": int(min((len(values) for values in spatial_boot.values()), default=0)),
            "attempts": 1000,
        }
    summary["paired_bootstrap_deltas_vs_60_band_baseline"] = output
    (output_dir / "tessera_pilot_metrics.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    return output


def feature_matrix(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    matrix = frame[columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError("Las variables Sentinel contienen valores ausentes o no finitos.")
    return matrix


def signatures(frame: pd.DataFrame, columns: list[str]) -> Counter:
    row_hashes = pd.util.hash_pandas_object(frame[columns], index=False).astype("uint64").astype(str)
    return Counter(zip(frame.polygon_id.astype(str), frame.clase.astype(int), row_hashes))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def unique_nonshared_pixel_mask(frame: pd.DataFrame) -> tuple[pd.Series, dict]:
    """Remove repeated points and pixels assigned to more than one parcel."""
    polygon_counts = frame.groupby(".geo", sort=False).polygon_id.transform("nunique")
    shared = polygon_counts > 1
    repeated_within_polygon = frame.duplicated(["polygon_id", ".geo"])
    keep = ~(shared | repeated_within_polygon)
    return keep, {
        "rows_removed_as_within_polygon_duplicates": int(repeated_within_polygon.sum()),
        "shared_pixel_coordinates_removed": int(frame.loc[shared, ".geo"].nunique()),
        "rows_removed_for_cross_polygon_pixel_sharing": int(shared.sum()),
        "rows_retained": int(keep.sum()),
    }


def validate_embedding_provenance(input_dir: Path, train_rows: int, external_rows: int) -> dict:
    manifest_path = input_dir / "tessera_embeddings_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("Falta tessera_embeddings_manifest.json; no se puede comprobar el orden de las muestras.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = {
        "store_url": "https://data.source.coop/tessera/tessera/zarr/v1.1-dclimate",
        "dataset_version": "1.1-dclimate",
        "year": 2024,
        "dimensions": 128,
        "geotessera_version": "0.11.1",
        "sample_order_preserved": True,
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f"El manifiesto Tessera no coincide con la configuración fijada: {key}.")
    checked = {}
    for stem, expected_rows in (("train_s2_s1_60", train_rows), ("external_s2_s1_60", external_rows)):
        details = manifest.get("outputs", {}).get(stem)
        csv_path = input_dir / f"{stem}.csv"
        array_path = input_dir / f"{stem}_tessera_v11_dclimate.npy"
        if not isinstance(details, dict) or not csv_path.is_file() or not array_path.is_file():
            raise ValueError(f"Falta el CSV, el array o la procedencia de {stem}.")
        if int(details.get("rows", -1)) != expected_rows:
            raise ValueError(f"El manifiesto Tessera registra un número de filas inesperado para {stem}.")
        if details.get("source_csv_sha256") != sha256_file(csv_path):
            raise ValueError(f"El CSV {stem} cambió desde que se extrajeron sus embeddings.")
        if details.get("sha256") != sha256_file(array_path):
            raise ValueError(f"El array Tessera {stem} no coincide con el manifiesto de extracción.")
        checked[stem] = {"rows": expected_rows, "sha256_verified": True}
    return {"manifest": manifest_path.name, "checked_arrays": checked, **{key: manifest[key] for key in expected}}


def evaluate_species(frame: pd.DataFrame, probability: np.ndarray, threshold: float) -> pd.DataFrame:
    rows = frame[["polygon_id", "clase", "especie_original"]].copy()
    rows["probability"] = probability
    parcel = rows.groupby("polygon_id", sort=False).agg(
        clase=("clase", "first"),
        especie_original=("especie_original", "first"),
        probability=("probability", "mean"),
    )
    result = []
    for species, group in parcel.groupby("especie_original", sort=True):
        is_cherry = str(species).strip().upper() == "CEREZO"
        predictions = group.probability.to_numpy() >= threshold
        if is_cherry:
            recall = float(predictions.mean()) if len(predictions) else 0.0
            fpr = None
        else:
            recall = None
            fpr = float(predictions.mean()) if len(predictions) else 0.0
        result.append({
            "species": str(species),
            "n_polygons": int(len(group)),
            "cherry_recall": recall,
            "non_cherry_false_positive_rate": fpr,
            "predicted_cherry_polygons": int(predictions.sum()),
            "interpret_with_caution": bool(len(group) < 20),
        })
    return pd.DataFrame(result)


def make_model(parameters: dict) -> XGBClassifier:
    return XGBClassifier(**parameters)


def train_one(name: str, x_train: np.ndarray, x_test: np.ndarray, y_train: np.ndarray,
              train_groups: np.ndarray, y_test: np.ndarray, test_frame: pd.DataFrame,
              feature_names: list[str], output_dir: Path) -> dict:
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    pos = int(y_train.sum())
    neg = int(len(y_train) - pos)
    parameters = {
        "n_estimators": 500,
        "max_depth": 6,
        "learning_rate": 0.07,
        "gamma": 0.2,
        "subsample": 0.9,
        "colsample_bytree": 1.0,
        "min_child_weight": 3,
        "reg_alpha": 0.1,
        "reg_lambda": 3.0,
        "scale_pos_weight": neg / pos,
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "random_state": SEED,
        "n_jobs": max(1, min(4, os.cpu_count() or 1)),
    }
    oof_probability = np.full(len(y_train), np.nan, dtype="float64")
    for fit_idx, validation_idx in folds.split(x_train, y_train, groups=train_groups):
        fold_positive = int(y_train[fit_idx].sum())
        fold_negative = int(len(fit_idx) - fold_positive)
        fold_parameters = {**parameters, "scale_pos_weight": fold_negative / fold_positive}
        threshold_model = make_model(fold_parameters)
        threshold_model.fit(x_train[fit_idx], y_train[fit_idx], verbose=False)
        oof_probability[validation_idx] = threshold_model.predict_proba(x_train[validation_idx])[:, 1]
    if not np.isfinite(oof_probability).all():
        raise RuntimeError("La validación cruzada no produjo una predicción out-of-fold para cada muestra.")
    validation_parcels = pd.DataFrame({
        "polygon_id": train_groups,
        "clase": y_train,
        "probability": oof_probability,
    }).groupby("polygon_id", sort=False).agg(
        clase=("clase", "first"), probability=("probability", "mean")
    )
    threshold, internal_metrics = choose_threshold(
        validation_parcels.clase.to_numpy(dtype=np.uint8),
        validation_parcels.probability.to_numpy(dtype=np.float64),
    )
    internal_metrics["validation_polygons"] = int(len(validation_parcels))
    internal_metrics["threshold_method"] = "5-fold out-of-fold predictions grouped by polygon"

    model = make_model(parameters)
    model.fit(x_train, y_train, verbose=False)
    pixel_probability = model.predict_proba(x_test)[:, 1]
    pixel_metrics = metrics(y_test, pixel_probability, threshold)
    pixel_metrics["expected_calibration_error_15_bins"] = expected_calibration_error(y_test, pixel_probability)

    records = test_frame[["polygon_id", "clase", "especie_original"]].copy()
    records["probability"] = pixel_probability
    parcels = records.groupby("polygon_id", sort=False).agg(
        clase=("clase", "first"),
        especie_original=("especie_original", "first"),
        probability=("probability", "mean"),
        sample_count=("probability", "size"),
    )
    parcel_y = parcels.clase.to_numpy(dtype=np.uint8)
    parcel_p = parcels.probability.to_numpy(dtype=np.float64)
    parcel_metrics = metrics(parcel_y, parcel_p, threshold)
    blocks_by_polygon = spatial_block_ids(test_frame)
    parcels["spatial_block_id"] = parcels.index.astype(str).map(blocks_by_polygon)
    if parcels.spatial_block_id.isna().any():
        raise RuntimeError("No se pudo asignar un bloque espacial a todas las parcelas externas.")
    parcel_metrics["expected_calibration_error_15_bins"] = expected_calibration_error(parcel_y, parcel_p)
    parcel_metrics["bootstrap_95_ci_by_polygon"] = bootstrap_intervals(
        parcel_y, parcel_p, threshold, SEED + len(name)
    )
    parcel_metrics["spatial_block_bootstrap_95_ci"] = spatial_block_bootstrap_intervals(
        parcel_y, parcel_p, threshold,
        parcels.spatial_block_id.astype(str).to_numpy(), SEED + len(name) + 100,
    )

    model_path = output_dir / "models" / f"{name}.json"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(model_path)
    threshold_path = output_dir / "models" / f"{name}_threshold.json"
    threshold_path.write_text(json.dumps({
        "threshold": threshold,
        "selection": "maximize F1 on one held-in spatial group fold; external holdout untouched",
        "internal_validation_metrics": internal_metrics,
        "parameters": parameters,
        "feature_count": int(x_train.shape[1]),
        "feature_names": feature_names,
    }, indent=2, sort_keys=True), encoding="utf-8")

    importance = pd.DataFrame({
        "feature": feature_names,
        "gain_importance": model.feature_importances_,
    }).sort_values("gain_importance", ascending=False)
    importance.to_csv(output_dir / f"{name}_feature_importance.csv", index=False)

    species = evaluate_species(test_frame, pixel_probability, threshold)
    species.to_csv(output_dir / f"{name}_false_positive_by_species.csv", index=False)
    parcel_predictions = parcels.reset_index()
    parcel_predictions["predicted_cherry"] = (parcel_predictions.probability >= threshold).astype(int)
    parcel_predictions.to_csv(output_dir / f"{name}_parcel_predictions.csv", index=False)
    return {
        "model": name,
        "feature_count": int(x_train.shape[1]),
        "threshold": threshold,
        "internal_validation": internal_metrics,
        "external_pixel_metrics": pixel_metrics,
        "external_parcel_metrics": parcel_metrics,
        "external_parcels": int(len(parcels)),
        "external_samples": int(len(test_frame)),
        "xgb_parameters": parameters,
        "test_probability": pixel_probability,
        "test_frame": test_frame,
        "parcel_frame": parcels.reset_index(),
        "species_metrics": species,
    }


def write_plots(results: list[dict], output_dir: Path) -> None:
    colors = {"s2_s1_60": "#167f75", "tessera_128": "#b96d2d", "combined_188": "#5459b8"}
    labels = {"s2_s1_60": "60 bandas", "tessera_128": "TESSERA 128", "combined_188": "Combinado 188"}

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    for result in results:
        frame = result["test_frame"]
        y = frame.clase.to_numpy(dtype=np.uint8)
        p = result["test_probability"]
        precision, recall, _ = precision_recall_curve(y, p)
        axes[0, 0].plot(recall, precision, color=colors[result["model"]],
                        label=f"{labels[result['model']]} (AP={result['external_pixel_metrics']['average_precision']:.3f})")
        axes[0, 1].hist(p[y == 1], bins=30, density=True, histtype="step", linewidth=1.8,
                        color=colors[result["model"]], label=f"{labels[result['model']]} · cerezo")
        axes[0, 1].hist(p[y == 0], bins=30, density=True, histtype="step", linewidth=1.3,
                        linestyle="--", color=colors[result["model"]], label=f"{labels[result['model']]} · no cerezo")

    axes[0, 0].set(title="Curva precisión–recall (muestras)", xlabel="Recall", ylabel="Precisión")
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].set(title="Probabilidad predicha (muestras)", xlabel="Probabilidad de cerezo", ylabel="Densidad")
    axes[0, 1].legend(fontsize=7, ncol=2)

    metric_names = ["f1", "precision", "recall", "average_precision"]
    metric_labels = ["F1", "Precisión", "Recall", "AP"]
    x = np.arange(len(metric_names))
    width = 0.8 / max(len(results), 1)
    for idx, result in enumerate(results):
        metrics_dict = result["external_parcel_metrics"]
        values = [metrics_dict[key] for key in metric_names]
        axes[1, 0].bar(x - 0.4 + width / 2 + idx * width, values, width,
                       color=colors[result["model"]], label=labels[result["model"]])
    axes[1, 0].set(title="Desempeño externo por parcela", ylabel="Métrica", ylim=(0, 1),
                   xticks=x, xticklabels=metric_labels)
    axes[1, 0].legend(fontsize=8)

    negative_species = None
    for result in results:
        species = result["species_metrics"]
        species = species[(species.n_polygons >= 20) & species.non_cherry_false_positive_rate.notna()]
        if negative_species is None:
            negative_species = species.sort_values("n_polygons", ascending=False).head(12).species.tolist()
        by_species = species.set_index("species").non_cherry_false_positive_rate
        axes[1, 1].plot(
            [by_species.get(species_name, np.nan) for species_name in negative_species],
            np.arange(len(negative_species)), marker="o", color=colors[result["model"]],
            label=labels[result["model"]],
        )
    axes[1, 1].set(title="Falsos positivos por especie (n ≥ 20 parcelas)", xlabel="Tasa de falsos positivos",
                   xlim=(0, 1), yticks=np.arange(len(negative_species or [])),
                   yticklabels=negative_species or [])
    axes[1, 1].invert_yaxis()
    axes[1, 1].legend(fontsize=8)
    fig.suptitle("Piloto Tessera · evaluación espacial independiente · 2024", fontsize=14)
    fig.savefig(output_dir / "tessera_pilot_comparison.png", dpi=160)
    plt.close(fig)

    pr_fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    for result in results:
        parcels = result["parcel_frame"]
        precision, recall, _ = precision_recall_curve(parcels.clase, parcels.probability)
        ap = result["external_parcel_metrics"]["average_precision"]
        ax.plot(recall, precision, color=colors[result["model"]], label=f"{labels[result['model']]} (AP={ap:.3f})")
    ax.set(title="Precisión–recall por parcela (media de 5 puntos)", xlabel="Recall", ylabel="Precisión",
           xlim=(0, 1), ylim=(0, 1.02))
    ax.legend()
    pr_fig.savefig(output_dir / "tessera_pilot_parcel_pr.png", dpi=160)
    plt.close(pr_fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--include-tessera", action="store_true")
    parser.add_argument("--postprocess-only", action="store_true",
                        help="Añade intervalos pareados a resultados ya entrenados, sin repetir el ajuste.")
    parser.add_argument("--old-training-csv", type=Path, default=Path(
        "/app/data/projects/17/gee/datasets/eb5a937b5f714097bfae6438c08d0449.csv"
    ))
    args = parser.parse_args()
    input_dir = args.data_dir
    output_dir = args.data_dir / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.postprocess_only:
        summary_path = output_dir / "tessera_pilot_metrics.json"
        if not summary_path.exists():
            raise FileNotFoundError(f"No se encontró el resumen previo: {summary_path}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        deltas = paired_bootstrap_deltas(output_dir, summary)
        print("PAIRED_BOOTSTRAP_DELTAS", json.dumps(deltas, sort_keys=True), flush=True)
        return

    train_frame = pd.read_csv(input_dir / "train_s2_s1_60.csv")
    test_frame = pd.read_csv(input_dir / "external_s2_s1_60.csv")
    raw_training_rows = int(len(train_frame))
    raw_external_rows = int(len(test_frame))
    training_unique_pixels, training_pixel_info = unique_nonshared_pixel_mask(train_frame)
    external_unique_pixels, external_pixel_info = unique_nonshared_pixel_mask(test_frame)
    train_frame = train_frame.loc[training_unique_pixels].reset_index(drop=True)
    test_frame = test_frame.loc[external_unique_pixels].reset_index(drop=True)
    if train_frame.groupby("polygon_id").size().min() < 3 or test_frame.groupby("polygon_id").size().min() < 3:
        raise ValueError("La exclusión de píxeles duplicados dejó una parcela con menos de tres píxeles únicos.")
    feature_columns = [column for column in train_frame if column not in META_COLUMNS]
    if len(feature_columns) != 60:
        raise ValueError(f"Se esperaban 60 bandas Sentinel; se encontraron {len(feature_columns)}.")
    if [column for column in test_frame if column not in META_COLUMNS] != feature_columns:
        raise ValueError("El contrato de bandas difiere entre train y validación externa.")
    if set(train_frame.clase.unique()) != {0, 1} or set(test_frame.clase.unique()) != {0, 1}:
        raise ValueError("Train y validación externa deben contener ambas clases.")

    x_train_spectral = feature_matrix(train_frame, feature_columns)
    x_test_spectral = feature_matrix(test_frame, feature_columns)
    matrices = {"s2_s1_60": (x_train_spectral, x_test_spectral)}
    embedding_info = None
    embedding_provenance = None
    if args.include_tessera:
        train_embedding_path = input_dir / "train_s2_s1_60_tessera_v11_dclimate.npy"
        test_embedding_path = input_dir / "external_s2_s1_60_tessera_v11_dclimate.npy"
        if not train_embedding_path.exists() or not test_embedding_path.exists():
            raise FileNotFoundError("Faltan los arrays Tessera v1.1/dClimate del piloto.")
        embedding_provenance = validate_embedding_provenance(
            input_dir, raw_training_rows, raw_external_rows
        )
        x_train_tessera = np.load(train_embedding_path)
        x_test_tessera = np.load(test_embedding_path)
        if x_train_tessera.shape != (raw_training_rows, 128) or x_test_tessera.shape != (raw_external_rows, 128):
            raise ValueError("Las dimensiones o el orden de los embeddings no coinciden con los CSV.")
        x_train_tessera = x_train_tessera[training_unique_pixels.to_numpy()]
        x_test_tessera = x_test_tessera[external_unique_pixels.to_numpy()]
        valid_train = np.isfinite(x_train_tessera).all(axis=1)
        valid_test = np.isfinite(x_test_tessera).all(axis=1)
        train_frame = train_frame.loc[valid_train].reset_index(drop=True)
        test_frame = test_frame.loc[valid_test].reset_index(drop=True)
        x_train_spectral = x_train_spectral[valid_train]
        x_test_spectral = x_test_spectral[valid_test]
        x_train_tessera = x_train_tessera[valid_train]
        x_test_tessera = x_test_tessera[valid_test]
        matrices = {
            "s2_s1_60": (x_train_spectral, x_test_spectral),
            "tessera_128": (x_train_tessera, x_test_tessera),
            "combined_188": (
                np.hstack((x_train_spectral, x_train_tessera)),
                np.hstack((x_test_spectral, x_test_tessera)),
            ),
        }
        embedding_info = {
            "training_rows_with_complete_embeddings": int(len(train_frame)),
            "external_rows_with_complete_embeddings": int(len(test_frame)),
            "training_rows_excluded_for_missing_embedding": int((~valid_train).sum()),
            "external_rows_excluded_for_missing_embedding": int((~valid_test).sum()),
            "training_pixel_deduplication": training_pixel_info,
            "external_pixel_deduplication": external_pixel_info,
        }

    y_train = train_frame.clase.to_numpy(dtype=np.uint8)
    y_test = test_frame.clase.to_numpy(dtype=np.uint8)
    groups = train_frame.polygon_id.astype(str).to_numpy()
    results = []
    for name, (x_train, x_test) in matrices.items():
        print(f"TRAINING {name} features={x_train.shape[1]}", flush=True)
        feature_names = (
            feature_columns
            if name == "s2_s1_60"
            else [f"TESSERA_{index + 1:03d}" for index in range(128)]
            if name == "tessera_128"
            else feature_columns + [f"TESSERA_{index + 1:03d}" for index in range(128)]
        )
        result = train_one(
            name, x_train, x_test, y_train, groups, y_test, test_frame,
            feature_names, output_dir,
        )
        results.append(result)
        print("EXTERNAL_PARCEL_METRICS", json.dumps({
            "model": name,
            "threshold": result["threshold"],
            **{key: result["external_parcel_metrics"][key] for key in (
                "precision", "recall", "f1", "average_precision", "specificity", "brier_score"
            )},
        }, sort_keys=True), flush=True)

    drift = None
    if args.old_training_csv.exists():
        old = pd.read_csv(args.old_training_csv)
        old_features = [column for column in old if column not in META_COLUMNS]
        if old_features == feature_columns and len(old) == 15695:
            old_signatures = signatures(old, old_features)
            new_signatures = signatures(pd.read_csv(input_dir / "train_s2_s1_60.csv"), feature_columns)
            drift = {
                "same_feature_schema": True,
                "previous_rows": int(len(old)),
                "pilot_rows": int(sum(new_signatures.values())),
                "previous_feature_rows_not_reproduced": int(sum((old_signatures - new_signatures).values())),
                "pilot_feature_rows_not_in_previous_csv": int(sum((new_signatures - old_signatures).values())),
                "comparison_key": "polygon_id + class + 60-band row signature; row order ignored",
            }

    write_plots(results, output_dir)
    summary = {
        "study": "GeoCrop cherry v1.1/dClimate spatial transfer pilot",
        "feature_contract": "cerezo_sentinel2_sentinel1_60_v1",
        "training_rows": int(len(train_frame)),
        "training_rows_before_pixel_deduplication": raw_training_rows,
        "training_pixel_deduplication": training_pixel_info,
        "training_polygons": int(train_frame.polygon_id.nunique()),
        "training_unique_pixels_per_polygon_distribution": {
            str(k): int(v)
            for k, v in train_frame.groupby("polygon_id").size().value_counts().sort_index().items()
        },
        "external_rows": int(len(test_frame)),
        "external_rows_before_pixel_deduplication": raw_external_rows,
        "external_pixel_deduplication": external_pixel_info,
        "external_polygons": int(test_frame.polygon_id.nunique()),
        "external_unique_pixels_per_polygon_distribution": {
            str(k): int(v)
            for k, v in test_frame.groupby("polygon_id").size().value_counts().sort_index().items()
        },
        "external_species": int(test_frame.especie_original.nunique()),
        "external_class_counts_by_polygon": {
            str(k): int(v)
            for k, v in test_frame.drop_duplicates("polygon_id").clase.value_counts().sort_index().items()
        },
        "tessera_coverage": embedding_info,
        "tessera_embedding_provenance": embedding_provenance,
        "threshold_method": "maximize F1 on out-of-fold probabilities from 5-fold StratifiedGroupKFold, aggregated by parcel",
        "external_metrics_unit": "parcel; mean probability of unique sampled pixels per polygon (up to five)",
        "pixel_metrics_unit": "sample point; supplementary only",
        "models": [
            {
                key: value
                for key, value in result.items()
                if key not in {"test_probability", "test_frame", "parcel_frame", "species_metrics"}
            }
            for result in results
        ],
        "previous_csv_reproduction_check": drift,
        "spatial_block_bootstrap": {
            "block_size_meters": SPATIAL_BLOCK_METERS,
            "resampling_unit": "fixed UTM grid blocks formed from external parcel sample-point centroids",
            "note": "Intervals are conditional on this split and fitted models; block resampling does not replace validation in other years or regions.",
        },
        "limitations": [
            "The external labels come from SECTOR_OHIGGINS and define every non-CEREZO class as negative.",
            "The split is spatially disjoint from training polygons by more than 1 km, but represents one region and one year only.",
            "Five point samples per parcel are averaged for parcel-level reporting; this does not validate full-raster boundaries.",
            "TESSERA vectors are annual pretrained embeddings; a positive result requires later validation in another year and region.",
        ],
    }
    (output_dir / "tessera_pilot_metrics.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    deltas = paired_bootstrap_deltas(output_dir, summary)
    pd.DataFrame([
        {
            "model": result["model"],
            "features": result["feature_count"],
            "threshold": result["threshold"],
            **{f"parcel_{k}": v for k, v in result["external_parcel_metrics"].items()
               if not isinstance(v, (dict, list))},
            **{f"pixel_{k}": v for k, v in result["external_pixel_metrics"].items()
               if not isinstance(v, (dict, list))},
        }
        for result in results
    ]).to_csv(output_dir / "tessera_pilot_model_comparison.csv", index=False)
    print("PILOT_COMPLETE", json.dumps({
        "models": [
            {
                "name": r["model"],
                "threshold": r["threshold"],
                "parcel_f1": r["external_parcel_metrics"]["f1"],
                "parcel_ap": r["external_parcel_metrics"]["average_precision"],
                "parcel_false_positive_rate": r["external_parcel_metrics"]["false_positive_rate"],
            }
            for r in results
        ],
        "previous_csv_reproduction_check": drift,
        "paired_bootstrap_deltas_vs_60_band_baseline": deltas,
    }, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
