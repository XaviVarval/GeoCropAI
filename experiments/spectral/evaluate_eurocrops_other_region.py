"""One-time geographic test of fixed be3 research models on be2 hemp parcels."""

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
PILOT = RESULTS / "eurocrops_be2_2023_s2_pilot.json"
GEOMETRY = RESULTS / "eurocrops_be2_2023_hemp_controls.geojson"
OUTPUT = RESULTS / "eurocrops_be3_models_test_be2_2023_v1.json"


def main() -> None:
    manifest = json.loads((MODELS / "manifest.json").read_text(encoding="utf-8"))
    pilot_bytes = PILOT.read_bytes()
    pilot = json.loads(pilot_bytes)
    geometry_hash = hashlib.sha256(GEOMETRY.read_bytes()).hexdigest()
    if pilot["geometry_sha256"] != geometry_hash or pilot["band_order"] != manifest["feature_order"]:
        raise ValueError("Geographic test provenance or feature order differs")
    if pilot["window_start_inclusive"] != "2023-06-01" or pilot["window_end_exclusive"] != "2023-10-01":
        raise ValueError("Geographic test seasonal recipe differs")
    frame = pd.DataFrame(pilot["rows"])
    if len(frame) != 725 or frame.cropfield.nunique() != 725 or int(frame.is_hemp.sum()) != 145:
        raise ValueError("Geographic test counts differ")
    x = frame[manifest["feature_order"]].to_numpy(dtype=float)
    y = frame.is_hemp.to_numpy(dtype=int)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite geographic test features")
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
            if crop not in ("non_textile_hemp", "textile_hemp")
        }
        metrics["hemp_true_positives_by_crop_at_0_5"] = {
            crop: int(((probability[indices] >= .5) & (y[indices] == 1)).sum())
            for crop, indices in frame.groupby("crop_name").indices.items()
            if crop in ("non_textile_hemp", "textile_hemp")
        }
        results[name] = metrics
        print(name, metrics)
    report = {
        "status": "one_time_other_region_research_test_not_operational_detection",
        "train_region": "EuroCropsV2 be3 Belgium 2022+2023",
        "test_region": "EuroCropsV2 be2 Belgium 2023",
        "test_rows": len(frame),
        "test_hemp": int(y.sum()),
        "test_controls": int((y == 0).sum()),
        "pilot_sha256": hashlib.sha256(pilot_bytes).hexdigest(),
        "geometry_sha256": geometry_hash,
        "feature_order": manifest["feature_order"],
        "eligible_scenes_bbox": pilot["eligible_scene_count_bbox"],
        "models": results,
        "limits": ["administrative crop labels, not independent botanical verification",
                   "same broad country and year as part of development, different region",
                   "controls selected near hemp and limited to four crop types",
                   "hemp cultivars are not medicinal Cannabis reference plants",
                   "no Chilean image or operational validation",
                   "fixed 0.5 threshold and no test-region tuning"],
    }
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if OUTPUT.exists() and OUTPUT.read_text(encoding="utf-8") != payload:
        raise ValueError(f"Existing output differs: {OUTPUT}")
    if not OUTPUT.exists():
        OUTPUT.write_text(payload, encoding="utf-8")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
