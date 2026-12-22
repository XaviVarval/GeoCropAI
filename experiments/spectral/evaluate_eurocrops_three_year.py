"""Train fixed baselines on 2022+2023 and test once on reserved 2021 parcels."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_eurocrops_external_year import BANDS, load_year
from evaluate_eurocrops_s2 import evaluate_predictions, model_factories


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "experiments/spectral/audit-results/eurocrops_be3_2022_2023_train_2021_test_v1.json"


def main() -> None:
    dev22, meta22, hash22 = load_year(2022, 31)
    dev23, meta23, hash23 = load_year(2023, 28)
    test21, meta21, hash21 = load_year(2021, 35)
    development = pd.concat([dev22, dev23], ignore_index=True)
    if development[BANDS].isna().any().any() or test21[BANDS].isna().any().any():
        raise ValueError("Missing optical features")
    x_train = development[BANDS].to_numpy(dtype=float)
    y_train = development.is_hemp.to_numpy(dtype=int)
    x_test = test21[BANDS].to_numpy(dtype=float)
    y_test = test21.is_hemp.to_numpy(dtype=int)
    if len(development) != 295 or int(y_train.sum()) != 59 or len(test21) != 175 or int(y_test.sum()) != 35:
        raise ValueError("Development or reserved-test counts changed")
    models = {}
    for name, factory in model_factories().items():
        model = factory()
        model.fit(x_train, y_train)
        probability = model.predict_proba(x_test)[:, 1]
        metrics = evaluate_predictions(y_test, probability)
        metrics["negative_false_positives_by_crop_at_0_5"] = {
            crop: int(((probability[indices] >= .5) & (y_test[indices] == 0)).sum())
            for crop, indices in test21.groupby("crop_name").indices.items()
            if crop not in ("non_textile_hemp", "textile_hemp")
        }
        metrics["hemp_true_positives_by_crop_at_0_5"] = {
            crop: int(((probability[indices] >= .5) & (y_test[indices] == 1)).sum())
            for crop, indices in test21.groupby("crop_name").indices.items()
            if crop in ("non_textile_hemp", "textile_hemp")
        }
        models[name] = metrics
        print(name, metrics)
    report = {
        "status": "research_only_reserved_2021_hemp_test_not_operational_cannabis_detection",
        "development_years": [2022, 2023],
        "reserved_test_year": 2021,
        "region": "EuroCropsV2 be3 Belgium",
        "input_pilot_sha256": {"2022": hash22, "2023": hash23, "2021": hash21},
        "band_order": BANDS,
        "development_rows": len(development),
        "development_hemp": int(y_train.sum()),
        "test_rows": len(test21),
        "test_hemp": int(y_test.sum()),
        "cropfield_id_overlap_development_test": int(len(set(development.cropfield) & set(test21.cropfield))),
        "eligible_scenes_bbox": {"2021": meta21["eligible_scene_count_bbox"],
                                 "2022": meta22["eligible_scene_count_bbox"],
                                 "2023": meta23["eligible_scene_count_bbox"]},
        "models": models,
        "limits": ["administrative crop labels not independently field-verified",
                   "same Belgian region across years; not independent geography",
                   "controls were selected near hemp and limited to four crop types",
                   "no medicinal Cannabis or Chilean satellite validation",
                   "single June-September median can obscure phenology",
                   "fixed models and 0.5 threshold; no test-year tuning",
                   "no final model artifact or Studio integration"],
    }
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if OUTPUT.exists() and OUTPUT.read_text(encoding="utf-8") != payload:
        raise ValueError(f"Existing output differs: {OUTPUT}")
    if not OUTPUT.exists():
        OUTPUT.write_text(payload, encoding="utf-8")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
