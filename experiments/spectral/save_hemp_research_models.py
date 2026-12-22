"""Persist fixed research baselines trained on 2022+2023, never the 2021 test."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost

from evaluate_eurocrops_external_year import BANDS, load_year
from evaluate_eurocrops_s2 import model_factories


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "experiments/spectral/models"


def main() -> None:
    year22, _, hash22 = load_year(2022, 31)
    year23, _, hash23 = load_year(2023, 28)
    frame = pd.concat((year22, year23), ignore_index=True)
    x = frame[BANDS].to_numpy(dtype=float)
    y = frame.is_hemp.to_numpy(dtype=int)
    if x.shape != (295, 7) or int(y.sum()) != 59 or not np.isfinite(x).all():
        raise ValueError("Training data contract changed")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for name in ("random_forest", "xgboost"):
        model = model_factories()[name]()
        model.fit(x, y)
        buffer = io.BytesIO()
        joblib.dump(model, buffer)
        payload = buffer.getvalue()
        destination = OUTPUT_DIR / f"hemp_be3_s2_2022_2023_{name}.joblib"
        if destination.exists() and destination.read_bytes() != payload:
            raise ValueError(f"Existing model differs: {destination}")
        if not destination.exists():
            destination.write_bytes(payload)
        loaded = joblib.load(destination)
        if not np.allclose(loaded.predict_proba(x[:10]), model.predict_proba(x[:10])):
            raise ValueError(f"Model round-trip failed: {name}")
        artifacts[name] = {"filename": destination.name,
                           "sha256": hashlib.sha256(payload).hexdigest(),
                           "bytes": len(payload)}
    manifest = {
        "status": "research_candidates_not_operational_cannabis_detection",
        "species_proxy": "Cannabis sativa hemp crop administrative label",
        "training_region": "EuroCropsV2 be3 Belgium",
        "training_years": [2022, 2023],
        "training_rows": len(frame),
        "positive_hemp_parcels": int(y.sum()),
        "negative_crop_parcels": int((y == 0).sum()),
        "training_pilot_sha256": {"2022": hash22, "2023": hash23},
        "feature_order": BANDS,
        "feature_recipe": "COPERNICUS/S2_SR_HARMONIZED, June 1-Oct 1, cloud<30, SCL mask 0/1/3/8/9/10/11, median composite, polygon mean at 10 m, reflectance divided by 10000",
        "threshold": 0.5,
        "threshold_status": "fixed_before_evaluation_not_calibrated_for_recall",
        "evaluation_report": "../audit-results/eurocrops_be3_2022_2023_train_2021_test_v1.json",
        "python_packages": {"scikit_learn": sklearn.__version__, "xgboost": xgboost.__version__,
                            "joblib": joblib.__version__},
        "artifacts": artifacts,
        "limitations": ["Only hemp vs four crops in one Belgian region",
                        "Administrative labels, no independent field confirmation",
                        "2021 test recall is low at 0.5 threshold",
                        "No medicinal Cannabis or Chilean imagery validation",
                        "Do not load into GeoCrop Studio or use for operational decisions"],
    }
    payload = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    destination = OUTPUT_DIR / "manifest.json"
    if destination.exists() and destination.read_text(encoding="utf-8") != payload:
        raise ValueError(f"Existing manifest differs: {destination}")
    if not destination.exists():
        destination.write_text(payload, encoding="utf-8")
    print(artifacts)


if __name__ == "__main__":
    main()
