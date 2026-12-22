"""Post hoc quality sensitivity: exclude parcels below 0.2 ha in the 2021 test."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from evaluate_eurocrops_external_year import BANDS, load_year
from evaluate_eurocrops_s2 import evaluate_predictions


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments/spectral/audit-results"
MODELS = ROOT / "experiments/spectral/models"
OUTPUT = RESULTS / "eurocrops_be3_2021_area_sensitivity_posthoc.json"


def main() -> None:
    data, _, pilot_hash = load_year(2021, 35)
    geo_path = RESULTS / "eurocrops_be3_2021_hemp_controls.geojson"
    geometry = json.loads(geo_path.read_text(encoding="utf-8"))
    area = pd.DataFrame([f["properties"] for f in geometry["features"]])[["cropfield", "area_ha"]]
    data = data.drop(columns="area_ha").merge(area, on="cropfield", validate="one_to_one")
    retained = data[data.area_ha >= .2]
    if len(retained) != 167 or int(retained.is_hemp.sum()) != 32:
        raise ValueError("Area-filtered test count changed")
    x = retained[BANDS].to_numpy(dtype=float)
    y = retained.is_hemp.to_numpy(dtype=int)
    manifest = json.loads((MODELS / "manifest.json").read_text(encoding="utf-8"))
    metrics = {}
    for name, artifact in manifest["artifacts"].items():
        path = MODELS / artifact["filename"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != artifact["sha256"]:
            raise ValueError(f"Model artifact changed: {name}")
        probability = joblib.load(path).predict_proba(x)[:, 1]
        metrics[name] = evaluate_predictions(y, probability)
        print(name, metrics[name])
    report = {
        "status": "post_hoc_quality_sensitivity_not_independent_test",
        "area_threshold_ha": .2,
        "reason": "Parcels smaller than 0.2 ha may have unstable 10 m pixel means",
        "test_year": 2021,
        "pilot_sha256": pilot_hash,
        "geometry_sha256": hashlib.sha256(geo_path.read_bytes()).hexdigest(),
        "retained_parcels": len(retained),
        "retained_hemp": int(y.sum()),
        "excluded_parcels": len(data) - len(retained),
        "excluded_hemp": int(data.is_hemp.sum() - y.sum()),
        "models": metrics,
    }
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if OUTPUT.exists() and OUTPUT.read_text(encoding="utf-8") != payload:
        raise ValueError(f"Existing output differs: {OUTPUT}")
    if not OUTPUT.exists():
        OUTPUT.write_text(payload, encoding="utf-8")


if __name__ == "__main__":
    main()
