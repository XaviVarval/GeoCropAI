"""One-time cross-country test of fixed Belgian research models on Estonian hemp parcels."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from evaluate_eurocrops_s2 import evaluate_predictions


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments/spectral/audit-results"
MODELS = ROOT / "experiments/spectral/models"
PILOT = RESULTS / "eurocrops_ee_2023_s2_pilot.json"
GEOMETRY = RESULTS / "eurocrops_ee_2023_hemp_controls.geojson"
OUTPUT = RESULTS / "eurocrops_be3_models_test_ee_2023_v1.json"


def main() -> None:
    manifest = json.loads((MODELS / "manifest.json").read_text(encoding="utf-8"))
    pilot_bytes = PILOT.read_bytes()
    pilot = json.loads(pilot_bytes)
    geometry_hash = hashlib.sha256(GEOMETRY.read_bytes()).hexdigest()
    if pilot["geometry_sha256"] != geometry_hash or pilot["band_order"] != manifest["feature_order"]:
        raise ValueError("Cross-country test provenance or feature order differs")
    if pilot["window_start_inclusive"] != "2023-06-01" or pilot["window_end_exclusive"] != "2023-10-01":
        raise ValueError("Cross-country test seasonal recipe differs")
    frame = pd.DataFrame(pilot["rows"])
    if len(frame) != 1535 or frame.cropfield.nunique() != 1535 or int(frame.is_hemp.sum()) != 307:
        raise ValueError("Cross-country test counts differ")
    x = frame[manifest["feature_order"]].to_numpy(dtype=float)
    y = frame.is_hemp.to_numpy(dtype=int)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite cross-country test features")
    results = {}
    for name, artifact in manifest["artifacts"].items():
        path = MODELS / artifact["filename"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != artifact["sha256"]:
            raise ValueError(f"Model changed: {name}")
        probability = joblib.load(path).predict_proba(x)[:, 1]
        metrics = evaluate_predictions(y, probability)
        metrics["negative_false_positives_by_crop_at_0_5"] = {
            crop: int(((probability[indices] >= .5) & (y[indices] == 0)).sum())
            for crop, indices in frame.groupby("crop_name").indices.items()
            if int(frame.iloc[indices].is_hemp.iloc[0]) == 0
        }
        metrics["hemp_true_positives_by_variety_at_0_5"] = {
            crop: int(((probability[indices] >= .5) & (y[indices] == 1)).sum())
            for crop, indices in frame.groupby("crop_name").indices.items()
            if int(frame.iloc[indices].is_hemp.iloc[0]) == 1
        }
        results[name] = metrics
        print(name, metrics)
    report = {
        "status": "one_time_cross_country_hemp_proxy_test_not_operational_cannabis_detection",
        "train_region": "EuroCropsV2 be3 Belgium 2022+2023",
        "test_region": "EuroCropsV2 ee Estonia 2023",
        "test_rows": len(frame),
        "test_hemp": int(y.sum()),
        "test_controls": int((y == 0).sum()),
        "hemp_varieties": frame.loc[frame.is_hemp == 1, "crop_name"].value_counts().to_dict(),
        "pilot_sha256": hashlib.sha256(pilot_bytes).hexdigest(),
        "geometry_sha256": geometry_hash,
        "feature_order": manifest["feature_order"],
        "eligible_scenes_bbox": pilot["eligible_scene_count_bbox"],
        "models": results,
        "limits": [
            "administrative crop labels; not independently field verified",
            "hemp cultivars differ from medicinal Cannabis reference plants",
            "307 positive parcels but four selected crop control groups only",
            "country transfer test uses 2023 in both train and test",
            "fixed 0.5 threshold; no test-country tuning",
            "no Chilean imagery or operational validation",
        ],
    }
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if OUTPUT.exists() and OUTPUT.read_text(encoding="utf-8") != payload:
        raise ValueError(f"Existing output differs: {OUTPUT}")
    if not OUTPUT.exists():
        OUTPUT.write_text(payload, encoding="utf-8")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
