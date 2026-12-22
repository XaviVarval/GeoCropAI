"""Attach frozen research-model scores to the held-out EuroCrops be2 parcels."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments/spectral/audit-results"
MODELS = ROOT / "experiments/spectral/models"
PILOT = RESULTS / "eurocrops_be2_2023_s2_pilot.json"
GEOMETRY = RESULTS / "eurocrops_be2_2023_hemp_controls.geojson"
OUTPUT = RESULTS / "eurocrops_be2_2023_rf_candidate_scores.geojson"
MANIFEST = RESULTS / "eurocrops_be2_2023_rf_candidate_scores_manifest.json"


def main() -> None:
    model_manifest = json.loads((MODELS / "manifest.json").read_text(encoding="utf-8"))
    entry = model_manifest["artifacts"]["random_forest"]
    model_path = MODELS / entry["filename"]
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError("Frozen Random Forest checksum mismatch")
    pilot_bytes = PILOT.read_bytes()
    pilot = json.loads(pilot_bytes)
    if hashlib.sha256(GEOMETRY.read_bytes()).hexdigest() != pilot["geometry_sha256"]:
        raise ValueError("Held-out geometry checksum mismatch")
    frame = pd.DataFrame(pilot["rows"])
    bands = model_manifest["feature_order"]
    if len(frame) != 725 or frame.cropfield.nunique() != 725:
        raise ValueError("Expected the held-out 725 parcels")
    model = joblib.load(model_path)
    scores = model.predict_proba(frame[bands].to_numpy(dtype=float))[:, 1]
    geo = gpd.read_file(GEOMETRY)
    score_frame = frame[["cropfield", "crop_name", "is_hemp", *bands]].copy()
    score_frame["rf_cannabis_hemp_score"] = scores
    score_frame["rf_candidate_at_0_5"] = (scores >= .5).astype(int)
    geo = geo.merge(score_frame, on="cropfield", how="left", validate="one_to_one")
    if geo.rf_cannabis_hemp_score.isna().any() or len(geo) != 725:
        raise ValueError("Score to parcel join was incomplete")
    features = json.loads(geo.to_json(drop_id=True))
    payload = (json.dumps(features, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()
    if OUTPUT.exists() and OUTPUT.read_bytes() != payload:
        raise ValueError(f"Existing candidate map differs: {OUTPUT}")
    if not OUTPUT.exists():
        OUTPUT.write_bytes(payload)
    manifest = {
        "status": "research_candidate_scores_not_confirmed_cannabis_map",
        "model_file": entry["filename"],
        "model_sha256": entry["sha256"],
        "test_pilot_sha256": hashlib.sha256(pilot_bytes).hexdigest(),
        "geometry_input_sha256": pilot["geometry_sha256"],
        "output_sha256": hashlib.sha256(payload).hexdigest(),
        "parcel_count": len(geo),
        "threshold": .5,
        "predicted_candidates": int((scores >= .5).sum()),
        "candidate_hemp_labels": int(((scores >= .5) & (frame.is_hemp.to_numpy() == 1)).sum()),
        "candidate_control_labels": int(((scores >= .5) & (frame.is_hemp.to_numpy() == 0)).sum()),
        "limits": ["scores rank hemp crop-code similarity in this Belgian test region",
                   "not a map of verified Cannabis plants",
                   "administrative crop labels and fixed 2023 summer composite",
                   "do not interpret score as calibrated Cannabis probability"],
    }
    text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    if MANIFEST.exists() and MANIFEST.read_text(encoding="utf-8") != text:
        raise ValueError(f"Existing map manifest differs: {MANIFEST}")
    if not MANIFEST.exists():
        MANIFEST.write_text(text, encoding="utf-8")
    print(manifest)


if __name__ == "__main__":
    main()
