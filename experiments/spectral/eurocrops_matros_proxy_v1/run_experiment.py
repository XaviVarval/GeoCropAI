"""Build upload-ready EuroCrops proxy CSVs and spatial-CV benchmark.

The script only uses the already designated development split. It never opens
the four held-out test partitions for model fitting or feature selection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Callable

import geopandas as gpd
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.spectral.eurocrops_proxy import (
    EUROCROPS_HEMP_S2_7B,
    EUROCROPS_HEMP_S2_MATROS_8B,
    MATROS_ANGLE_FEATURE,
    S2_BANDS,
    spectral_angle_degrees,
)

PACKAGE = Path(__file__).resolve().parent
INPUT_CSV = ROOT / "experiments/spectral/audit-results/eurocrops_hemp_satellite_dataset_v2.csv"
INPUT_MANIFEST = ROOT / "experiments/spectral/audit-results/eurocrops_hemp_satellite_dataset_v2_manifest.json"
GEOMETRIES = [
    ROOT / "experiments/spectral/audit-results/eurocrops_be3_2022_hemp_controls.geojson",
    ROOT / "experiments/spectral/audit-results/eurocrops_be3_2023_hemp_controls.geojson",
]
MATROS_AUDIT = ROOT / "experiments/spectral/audit-results/matros_s2_v4_exploratory.json"
EXPECTED_INPUT_SHA256 = {
    INPUT_CSV: "de409fa27211f2913d457d420404402d193a10e6ce64599f065a3ce5e83a244e",
    GEOMETRIES[0]: "494dbcb79355205a0fc24fd046564dc5b04665522f91cd813a197426a02e158e",
    GEOMETRIES[1]: "7786a5357e0ab1f85f3c8c9b37a9e1ae420ae40e757bc7c18da323e79d59ff4e",
    MATROS_AUDIT: "f9b1026c7d72d1941b1351c54852deea1eda0491f1a7df230621cc67e19fe223",
}
BLOCK_SIZE_M = 20_000
SEEDS = (20261215, 20261216, 20261217)
FOLDS = 5


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def spatial_group_ids() -> dict[str, str]:
    """Map source_id:cropfield to stable 20 km EPSG:3035 grid identifiers."""
    pieces = []
    for path in GEOMETRIES:
        frame = gpd.read_file(path)
        required = {"source_id", "cropfield", "is_hemp", "geometry"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{path.name} no contiene {sorted(missing)}")
        projected = frame.to_crs("EPSG:3035")
        centers = projected.geometry.centroid
        projected["_block_x"] = np.floor(centers.x / BLOCK_SIZE_M).astype("int64")
        projected["_block_y"] = np.floor(centers.y / BLOCK_SIZE_M).astype("int64")
        projected["sample_id"] = projected["source_id"].astype(str) + ":" + projected["cropfield"].astype(str)
        projected["spatial_group"] = [
            "euro20km_" + hashlib.sha256(f"{x}:{y}".encode("ascii")).hexdigest()[:12]
            for x, y in zip(projected["_block_x"], projected["_block_y"], strict=True)
        ]
        pieces.append(projected[["sample_id", "spatial_group", "is_hemp"]])
    geometry = pd.concat(pieces, ignore_index=True)
    if geometry["sample_id"].duplicated().any():
        raise ValueError("Los identificadores de parcela se repiten entre GeoJSON de desarrollo.")
    return dict(zip(geometry["sample_id"], geometry["spatial_group"], strict=True))


def build_training_data() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    if not INPUT_CSV.is_file() or not INPUT_MANIFEST.is_file() or not all(path.is_file() for path in GEOMETRIES):
        raise FileNotFoundError("Faltan fuentes EuroCrops versionadas necesarias para construir el paquete.")
    for path, expected_digest in EXPECTED_INPUT_SHA256.items():
        if sha256(path) != expected_digest:
            raise ValueError(f"Fuente auditada modificada desde el análisis: {path.relative_to(ROOT)}")
    frame = pd.read_csv(INPUT_CSV)
    training = frame.loc[frame["split"].eq("train")].copy()
    groups = spatial_group_ids()
    training["spatial_group"] = training["sample_id"].map(groups)
    if training["spatial_group"].isna().any():
        missing = int(training["spatial_group"].isna().sum())
        raise ValueError(f"No se encontraron geometrías para {missing} filas de entrenamiento.")
    if len(training) != 295 or int(training["is_hemp"].sum()) != 59:
        raise ValueError("El cohort de desarrollo cambió: se esperaban 295 filas y 59 parcelas de cáñamo.")
    if set(training["is_hemp"].unique()) != {0, 1}:
        raise ValueError("El target debe contener exactamente 0/1.")
    values = training[list(S2_BANDS)].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1.5).any():
        raise ValueError("Las siete variables deben ser reflectancia Sentinel-2 finita en escala aproximada 0–1.")
    training[MATROS_ANGLE_FEATURE] = spectral_angle_degrees(values)
    if not np.isfinite(training[MATROS_ANGLE_FEATURE]).all():
        raise ValueError("La transformación Matros produjo valores nulos o infinitos.")

    # The public training files contain only the target, seven predictors, an
    # opaque sample key and a spatial group. Administrative metadata and all
    # held-out partitions are deliberately excluded.
    seven = training[["sample_id", "spatial_group", *S2_BANDS, "is_hemp"]].copy()
    eight = training[["sample_id", "spatial_group", *S2_BANDS, MATROS_ANGLE_FEATURE, "is_hemp"]].copy()
    audit = {
        "row_count": len(training),
        "positive_count": int(training["is_hemp"].sum()),
        "negative_count": int((training["is_hemp"] == 0).sum()),
        "spatial_group_count": int(training["spatial_group"].nunique()),
        "groups_with_both_labels": int(training.groupby("spatial_group")["is_hemp"].nunique().eq(2).sum()),
        "source_ids": sorted(training["source_id"].unique().tolist()),
        "years": sorted(int(year) for year in training["campaign_year"].unique()),
    }
    return seven, eight, audit


def model_factories(seed: int) -> dict[str, Callable[[], object]]:
    return {
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=400, min_samples_leaf=2, max_features="sqrt",
            class_weight="balanced_subsample", n_jobs=1, random_state=seed,
        ),
        "xgboost": lambda: XGBClassifier(
            n_estimators=250, max_depth=2, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.9, reg_lambda=2, n_jobs=1, eval_metric="logloss",
            random_state=seed,
        ),
        "lightgbm": lambda: LGBMClassifier(
            n_estimators=500, num_leaves=31, learning_rate=0.05,
            class_weight="balanced", verbosity=-1, n_jobs=1, random_state=seed,
        ),
    }


def benchmark(seven: pd.DataFrame, eight: pd.DataFrame) -> dict:
    results: dict[str, dict[str, dict[str, float]]] = {}
    for variant, data, feature_names in (
        ("sentinel_7b", seven, list(S2_BANDS)),
        ("sentinel_plus_matros_angle_8b", eight, [*S2_BANDS, MATROS_ANGLE_FEATURE]),
    ):
        x = data[feature_names].astype(np.float64)
        y = data["is_hemp"].to_numpy(dtype=np.int8)
        groups = data["spatial_group"].to_numpy(dtype=object)
        results[variant] = {}
        for model_name in ("random_forest", "xgboost", "lightgbm"):
            seed_scores: list[dict[str, float]] = []
            for seed in SEEDS:
                splitter = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
                oof = np.full(y.size, np.nan, dtype=np.float64)
                fold_records = []
                for train_idx, test_idx in splitter.split(x, y, groups):
                    train_groups = set(groups[train_idx].tolist())
                    test_groups = set(groups[test_idx].tolist())
                    if train_groups & test_groups:
                        raise RuntimeError("Fuga de grupos espaciales entre train y test.")
                    if set(np.unique(y[train_idx])) != {0, 1} or set(np.unique(y[test_idx])) != {0, 1}:
                        raise ValueError(f"El fold no contiene ambas clases: {model_name}/{variant}/{seed}.")
                    model = model_factories(seed)[model_name]()
                    model.fit(x.iloc[train_idx], y[train_idx])
                    oof[test_idx] = model.predict_proba(x.iloc[test_idx])[:, 1]
                    fold_records.append({
                        "train_rows": int(len(train_idx)), "test_rows": int(len(test_idx)),
                        "train_groups": int(len(train_groups)), "test_groups": int(len(test_groups)),
                        "test_positive_rows": int(y[test_idx].sum()),
                    })
                if not np.isfinite(oof).all():
                    raise ValueError("Faltan predicciones out-of-fold.")
                seed_scores.append({
                    "average_precision": float(average_precision_score(y, oof)),
                    "roc_auc": float(roc_auc_score(y, oof)),
                    "balanced_accuracy_at_0_5": float(balanced_accuracy_score(y, oof >= 0.5)),
                    "brier_score": float(brier_score_loss(y, oof)),
                })
                results[variant].setdefault(model_name, {})[str(seed)] = {
                    **seed_scores[-1], "folds": fold_records,
                }
            per_seed = [record for record in results[variant][model_name].values()]
            for metric in ("average_precision", "roc_auc", "balanced_accuracy_at_0_5", "brier_score"):
                values = [item[metric] for item in per_seed]
                results[variant][model_name][f"{metric}_mean"] = float(np.mean(values))
                results[variant][model_name][f"{metric}_std"] = float(np.std(values, ddof=1))
    return results


def write_outputs(*, run_benchmark: bool) -> dict:
    seven, eight, data_audit = build_training_data()
    PACKAGE.mkdir(parents=True, exist_ok=True)
    seven_path = PACKAGE / "train_sentinel2_7b.csv"
    eight_path = PACKAGE / "train_sentinel2_matros_8b.csv"
    seven.to_csv(seven_path, index=False, float_format="%.10g")
    eight.to_csv(eight_path, index=False, float_format="%.10g")

    input_hashes = {path.relative_to(ROOT).as_posix(): sha256(path) for path in [INPUT_CSV, INPUT_MANIFEST, *GEOMETRIES, MATROS_AUDIT]}
    manifest = {
        "schema": "geocropai-eurocrops-industrial-hemp-proxy-v1",
        "status": "exploratory_european_hemp_proxy_not_validated_cannabis_detection",
        "dataset_contracts": {
            "7_band": {"feature_contract": EUROCROPS_HEMP_S2_7B, "features": list(S2_BANDS), "target": "is_hemp"},
            "8_band": {"feature_contract": EUROCROPS_HEMP_S2_MATROS_8B, "features": [*S2_BANDS, MATROS_ANGLE_FEATURE], "target": "is_hemp"},
        },
        "source_dataset": INPUT_CSV.relative_to(ROOT).as_posix(),
        "included_partition": "train only",
        "excluded_partitions": "All 2,105 temporal and external test rows are omitted; they were already used in prior exploratory evaluations and are not tuning data.",
        "data_audit": data_audit,
        "reflectance": "Sentinel-2 harmonized surface reflectance, scaled approximately 0–1; 10 m parcel mean, June 1 inclusive to October 1 exclusive composite, SCL mask per source pilot.",
        "spatial_group": {"column": "spatial_group", "crs": "EPSG:3035", "grid_size_m": BLOCK_SIZE_M, "id": "SHA-256-derived opaque grid cell key", "mixed_labels_allowed": True},
        "matros_angle": {
            "formula": "degrees(arccos(dot(pixel_7b, plant_median_reference)/(norm(pixel_7b)*norm(reference))))",
            "reference_order": list(S2_BANDS),
            "reference_values": [float(value) for value in __import__("src.spectral.eurocrops_proxy", fromlist=["MATROS_S2A_REFERENCE"]).MATROS_S2A_REFERENCE],
            "reference_audit": MATROS_AUDIT.relative_to(ROOT).as_posix(),
            "warning": "Matros leaf reference and EuroCrops canopy composites are different measurement domains; the angle is an exploratory feature only.",
        },
        "input_sha256": input_hashes,
        "outputs": {seven_path.name: sha256(seven_path), eight_path.name: sha256(eight_path)},
        "label_semantics": "Public EuroCrops administrative industrial-hemp crop code versus four selected agricultural controls in Belgium region be3. This does not label illicit Cannabis plantations.",
        "limitations": [
            "295 development parcels only (59 positive, 236 controls); sample count is not independent sites count.",
            "Belgian industrial hemp is a proxy, not Chilean Cannabis sativa or illegal-plantation evidence.",
            "Spatial cross-validation is internal to the development cohort and is not an independent sensor/region validation.",
            "Leaf-to-canopy Matros angle can be affected by canopy structure, phenology, soil, atmosphere, and S2A/S2B response differences.",
        ],
    }
    if run_benchmark:
        manifest["benchmark"] = {
            "primary_metric": "average_precision",
            "metrics": ["average_precision", "roc_auc", "balanced_accuracy_at_0_5", "brier_score"],
            "protocol": f"{FOLDS}-fold StratifiedGroupKFold by 20 km EPSG:3035 spatial block; repeated with three fixed seeds; out-of-fold predictions aggregated per seed.",
            "hyperparameter_search": "None. Fixed baselines, no tuning on held-out partitions.",
            "results": benchmark(seven, eight),
        }
    manifest_path = PACKAGE / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-benchmark", action="store_true", help="Build the CSVs and manifest without model comparison.")
    args = parser.parse_args()
    result = write_outputs(run_benchmark=not args.skip_benchmark)
    benchmark_result = result.get("benchmark", {}).get("results", {})
    summary = {
        variant: {
            model: {
                metric: round(values[f"{metric}_mean"], 6)
                for metric in ("average_precision", "roc_auc", "balanced_accuracy_at_0_5", "brier_score")
            }
            for model, values in models.items()
        }
        for variant, models in benchmark_result.items()
    }
    print(json.dumps({
        "data_audit": result["data_audit"],
        "outputs": result["outputs"],
        "benchmark_means": summary,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
