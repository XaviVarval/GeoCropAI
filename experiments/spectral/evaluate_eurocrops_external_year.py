"""Train fixed 2023 hemp pilot baselines and test once on held-out 2022 data."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_eurocrops_s2 import evaluate_predictions, model_factories


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments/spectral/audit-results"
OUTPUT = RESULTS / "eurocrops_be3_2023_train_2022_test_v1.json"
BANDS = ["B2", "B3", "B4", "B5", "B8", "B11", "B12"]


def load_year(year: int, expected_hemp: int) -> tuple[pd.DataFrame, dict, str]:
    geo_path = RESULTS / f"eurocrops_be3_{year}_hemp_controls.geojson"
    pilot_path = RESULTS / f"eurocrops_be3_{year}_s2_pilot.json"
    geo_hash = hashlib.sha256(geo_path.read_bytes()).hexdigest()
    pilot_bytes = pilot_path.read_bytes()
    pilot = json.loads(pilot_bytes)
    if pilot["geometry_sha256"] != geo_hash or pilot["band_order"] != BANDS:
        raise ValueError(f"Geometry or feature contract differs: {year}")
    if pilot["window_start_inclusive"] != f"{year}-06-01" or pilot["window_end_exclusive"] != f"{year}-10-01":
        raise ValueError(f"Season differs: {year}")
    frame = pd.DataFrame(pilot["rows"])
    if len(frame) != expected_hemp * 5 or frame.cropfield.nunique() != len(frame) or int(frame.is_hemp.sum()) != expected_hemp:
        raise ValueError(f"Parcel count differs: {year}")
    if not np.isfinite(frame[BANDS].to_numpy(dtype=float)).all():
        raise ValueError(f"Nonfinite band values: {year}")
    return frame, pilot, hashlib.sha256(pilot_bytes).hexdigest()


def main() -> None:
    train, train_meta, train_hash = load_year(2023, 28)
    test, test_meta, test_hash = load_year(2022, 31)
    x_train = train[BANDS].to_numpy(dtype=float)
    y_train = train.is_hemp.to_numpy(dtype=int)
    x_test = test[BANDS].to_numpy(dtype=float)
    y_test = test.is_hemp.to_numpy(dtype=int)
    metrics = {}
    for name, factory in model_factories().items():
        model = factory()
        model.fit(x_train, y_train)
        probabilities = model.predict_proba(x_test)[:, 1]
        result = evaluate_predictions(y_test, probabilities)
        result["negative_false_positives_by_crop_at_0_5"] = {
            crop: int(((probabilities[indices] >= .5) & (y_test[indices] == 0)).sum())
            for crop, indices in test.groupby("crop_name").indices.items()
            if crop not in ("non_textile_hemp", "textile_hemp")
        }
        result["hemp_true_positives_by_crop_at_0_5"] = {
            crop: int(((probabilities[indices] >= .5) & (y_test[indices] == 1)).sum())
            for crop, indices in test.groupby("crop_name").indices.items()
            if crop in ("non_textile_hemp", "textile_hemp")
        }
        metrics[name] = result
        print(name, result)
    report = {
        "status": "exploratory_held_out_year_hemp_pilot_not_operational_cannabis_detection",
        "train_year": 2023,
        "test_year": 2022,
        "region": "EuroCropsV2 be3 Belgium",
        "train_pilot_sha256": train_hash,
        "test_pilot_sha256": test_hash,
        "band_order": BANDS,
        "train_rows": len(train),
        "train_hemp": int(y_train.sum()),
        "test_rows": len(test),
        "test_hemp": int(y_test.sum()),
        "cropfield_id_overlap": int(len(set(train.cropfield) & set(test.cropfield))),
        "train_eligible_scenes_bbox": train_meta["eligible_scene_count_bbox"],
        "test_eligible_scenes_bbox": test_meta["eligible_scene_count_bbox"],
        "models": metrics,
        "limits": ["administrative crop labels not independently field-verified",
                   "same Belgian region in both years; not spatially independent external validation",
                   "controls selected near hemp and restricted to four crop types",
                   "no medicinal Cannabis imagery or Chilean validation",
                   "fixed June-September composite may miss parcel-specific phenology",
                   "no deployed or final model artifact created"],
    }
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if OUTPUT.exists() and OUTPUT.read_text(encoding="utf-8") != payload:
        raise ValueError(f"Existing output differs: {OUTPUT}")
    if not OUTPUT.exists():
        OUTPUT.write_text(payload, encoding="utf-8")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
