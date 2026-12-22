"""Spatially grouped pilot evaluation of public 2023 hemp crop labels."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parents[2]
GEOMETRY = ROOT / "experiments/spectral/audit-results/eurocrops_be3_2023_hemp_controls.geojson"
PILOT = ROOT / "experiments/spectral/audit-results/eurocrops_be3_2023_s2_pilot.json"
OUTPUT = ROOT / "experiments/spectral/audit-results/eurocrops_be3_2023_spatial_cv_v1.json"
EXPECTED = {
    GEOMETRY: "7786a5357e0ab1f85f3c8c9b37a9e1ae420ae40e757bc7c18da323e79d59ff4e",
    PILOT: "d174c424e6a3a8c9d45d21a24d233faee60708befbe5178001fbfb9789fc807e",
}
SEED = 20261215
BLOCK_SIZE_M = 20000


def evaluate_predictions(y: np.ndarray, probabilities: np.ndarray) -> dict:
    predicted = (probabilities >= .5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "average_precision": float(average_precision_score(y, probabilities)),
        "balanced_accuracy_at_0_5": float(balanced_accuracy_score(y, predicted)),
        "brier_score": float(brier_score_loss(y, probabilities)),
        "threshold_0_5": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def model_factories() -> dict:
    """Fixed research baselines; no tuning on held-out campaigns."""
    return {
        "dummy_prior": lambda: DummyClassifier(strategy="prior"),
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=400, min_samples_leaf=2, max_features="sqrt",
            class_weight="balanced_subsample", n_jobs=2, random_state=SEED),
        "xgboost": lambda: XGBClassifier(
            n_estimators=250, max_depth=2, learning_rate=.05, subsample=.8,
            colsample_bytree=.9, reg_lambda=2, n_jobs=2, eval_metric="logloss",
            random_state=SEED),
    }


def main() -> None:
    for path, digest in EXPECTED.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Audited input changed: {path}")
    pilot = json.loads(PILOT.read_text(encoding="utf-8"))
    bands = pilot["band_order"]
    if bands != ["B2", "B3", "B4", "B5", "B8", "B11", "B12"]:
        raise ValueError("Unexpected feature order")
    frame = pd.DataFrame(pilot["rows"])
    geometry = gpd.read_file(GEOMETRY).to_crs("EPSG:3035")
    centers = geometry.geometry.centroid
    geometry["spatial_block"] = (
        np.floor(centers.x / BLOCK_SIZE_M).astype(int).astype(str) + "_" +
        np.floor(centers.y / BLOCK_SIZE_M).astype(int).astype(str)
    )
    frame = frame.merge(geometry[["cropfield", "spatial_block"]], on="cropfield",
                        how="inner", validate="one_to_one")
    if len(frame) != 140 or frame.cropfield.nunique() != 140 or int(frame.is_hemp.sum()) != 28:
        raise ValueError("Parcel counts differ from provenance")
    x = frame[bands].to_numpy(dtype=float)
    y = frame.is_hemp.to_numpy(dtype=int)
    if not np.isfinite(x).all() or not set(np.unique(y)) == {0, 1}:
        raise ValueError("Nonfinite features or missing class")
    groups = frame.spatial_block.to_numpy()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits = list(splitter.split(x, y, groups))
    folds = []
    for train, test in splits:
        if set(groups[train]) & set(groups[test]):
            raise ValueError("Spatial group leakage")
        if len(np.unique(y[train])) != 2 or len(np.unique(y[test])) != 2:
            raise ValueError("Fold lacks a class")
        folds.append({"test_rows": len(test), "test_hemp": int(y[test].sum()),
                      "test_blocks": int(len(set(groups[test]))),
                      "train_blocks": int(len(set(groups[train])))})

    models = {}
    for name, factory in model_factories().items():
        probabilities = np.full(len(y), np.nan)
        for train, test in splits:
            model = factory()
            model.fit(x[train], y[train])
            probabilities[test] = model.predict_proba(x[test])[:, 1]
        if not np.isfinite(probabilities).all():
            raise ValueError(f"Incomplete out-of-fold predictions: {name}")
        metrics = evaluate_predictions(y, probabilities)
        metrics["negative_false_positives_by_crop_at_0_5"] = {
            crop: int(((probabilities[indices] >= .5) & (y[indices] == 0)).sum())
            for crop, indices in frame.groupby("crop_name").indices.items()
            if crop not in ("non_textile_hemp", "textile_hemp")
        }
        models[name] = metrics
        print(name, metrics)

    report = {
        "status": "exploratory_hemp_satellite_spatial_cv_not_operational_cannabis_detection",
        "geometry_sha256": EXPECTED[GEOMETRY],
        "pilot_sha256": EXPECTED[PILOT],
        "band_order": bands,
        "rows": len(frame),
        "hemp_parcels": int(y.sum()),
        "control_parcels": int((y == 0).sum()),
        "spatial_block_size_m": BLOCK_SIZE_M,
        "spatial_block_count": int(len(set(groups))),
        "splitter": "StratifiedGroupKFold(5, shuffle=True, random_state=20261215)",
        "folds": folds,
        "models": models,
        "limits": ["administrative hemp crop labels not independently field-verified",
                   "one Belgian region and 2023 summer composite only",
                   "matching used hemp locations to select nearby controls",
                   "no external year, region or cultivar test",
                   "single composite ignores crop phenology and exact field dates",
                   "no final model artifact or deployment created"],
    }
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if OUTPUT.exists() and OUTPUT.read_text(encoding="utf-8") != payload:
        raise ValueError(f"Existing output differs: {OUTPUT}")
    if not OUTPUT.exists():
        OUTPUT.write_text(payload, encoding="utf-8")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
