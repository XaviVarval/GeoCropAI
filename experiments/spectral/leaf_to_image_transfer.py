"""Evaluate a fixed Matros leaf template against actual hemp parcel composites."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments/spectral/audit-results"
LEAF = RESULTS / "matros_s2_v4_exploratory.json"
OUTPUT = RESULTS / "matros_leaf_to_eurocrops_s2_transfer_v1.json"
BANDS = ["B2", "B3", "B4", "B5", "B8", "B11", "B12"]
EXPECTED = {
    LEAF: "f9b1026c7d72d1941b1351c54852deea1eda0491f1a7df230621cc67e19fe223",
    RESULTS / "eurocrops_be3_2021_s2_pilot.json": "1168c9df74fde2d458ab5d9425ff3ddcddb2b92b3d0c7e4d0ce90b2b3cdbb5aa",
    RESULTS / "eurocrops_be3_2022_s2_pilot.json": "7644e814469e61b12df94d21aa9fb39beebe20fff0bee13ef97232c13453d94a",
    RESULTS / "eurocrops_be3_2023_s2_pilot.json": "d174c424e6a3a8c9d45d21a24d233faee60708befbe5178001fbfb9789fc807e",
}


def main() -> None:
    for path, digest in EXPECTED.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Input changed: {path}")
    leaf = json.loads(LEAF.read_text(encoding="utf-8"))
    reference = np.array([leaf["bands"][f"S2A_{band}"]["plant_mean_quantiles"]["median"]
                          for band in BANDS])
    years = {}
    for year in (2021, 2022, 2023):
        pilot = json.loads((RESULTS / f"eurocrops_be3_{year}_s2_pilot.json").read_text(encoding="utf-8"))
        if pilot["band_order"] != BANDS:
            raise ValueError(f"Feature order differs: {year}")
        frame = pd.DataFrame(pilot["rows"])
        x = frame[BANDS].to_numpy(dtype=float)
        y = frame.is_hemp.to_numpy(dtype=int)
        if not np.isfinite(x).all() or np.any(np.linalg.norm(x, axis=1) == 0):
            raise ValueError(f"Invalid satellite band vectors: {year}")
        similarity = np.clip((x @ reference) / (np.linalg.norm(x, axis=1) * np.linalg.norm(reference)), -1, 1)
        angle = np.degrees(np.arccos(similarity))
        score = -angle
        years[str(year)] = {
            "parcels": len(frame),
            "hemp_parcels": int(y.sum()),
            "auc_closer_is_hemp": float(roc_auc_score(y, score)),
            "average_precision_closer_is_hemp": float(average_precision_score(y, score)),
            "median_angle_hemp_degrees": float(np.median(angle[y == 1])),
            "median_angle_controls_degrees": float(np.median(angle[y == 0])),
        }
        print(year, years[str(year)])
    result = {
        "status": "leaf_to_image_similarity_not_validated_detector",
        "input_sha256": {path.name: digest for path, digest in EXPECTED.items()},
        "reference": "componentwise median of 240 Matros plant means, S2A v4.0 seven-band simulation",
        "bands": BANDS,
        "ranking_score": "negative spectral angle; smaller angle means closer leaf shape",
        "years": years,
        "limits": ["leaf S2A response compared to mixed S2A/S2B satellite composites",
                   "leaf probe and canopy surface reflectance are different domains",
                   "single annual summer median and administrative crop labels",
                   "ranking AUC/AP are descriptive; no threshold or operational sensitivity"],
    }
    payload = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if OUTPUT.exists() and OUTPUT.read_text(encoding="utf-8") != payload:
        raise ValueError(f"Existing output differs: {OUTPUT}")
    if not OUTPUT.exists():
        OUTPUT.write_text(payload, encoding="utf-8")


if __name__ == "__main__":
    main()
