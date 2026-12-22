"""Assemble the versioned satellite dataset without mixing training and test splits."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments/spectral/audit-results"
BANDS = ("B2", "B3", "B4", "B5", "B8", "B11", "B12")
SOURCES_V1 = (
    ("be3", 2022, "train", 155, 31),
    ("be3", 2023, "train", 140, 28),
    ("be3", 2021, "temporal_test", 175, 35),
    ("be2", 2023, "external_region_test", 725, 145),
    ("cz", 2023, "external_country_test", 160, 32),
)
SOURCES_V2 = (
    ("be3", 2022, "train", 155, 31),
    ("be3", 2023, "train", 140, 28),
    ("be3", 2021, "temporal_test", 175, 35),
    ("be2", 2023, "external_region_test", 725, 145),
    ("cz", 2023, "external_country_test_cz", 160, 32),
    ("si", 2023, "external_country_test_si", 1045, 209),
)
CSV_COLUMNS = (
    "sample_id", "source_id", "region", "campaign_year", "split",
    "cropfield", "original_code", "crop_name", "is_hemp", "area_ha",
    "matched_distance_m", *BANDS,
)


def sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    version = args.version
    sources = SOURCES_V1 if version == 1 else SOURCES_V2
    csv_path = RESULTS / f"eurocrops_hemp_satellite_dataset_v{version}.csv"
    manifest_path = RESULTS / f"eurocrops_hemp_satellite_dataset_v{version}_manifest.json"
    all_rows = []
    provenance = {}
    recipe = None
    for region, year, split, expected_rows, expected_hemp in sources:
        source_id = f"eurocrops_v2_{region}_{year}"
        pilot_path = RESULTS / f"eurocrops_{region}_{year}_s2_pilot.json"
        geometry_manifest_path = RESULTS / f"eurocrops_{region}_{year}_hemp_controls_manifest.json"
        pilot_bytes = pilot_path.read_bytes()
        pilot = json.loads(pilot_bytes)
        geometry_manifest = json.loads(geometry_manifest_path.read_text(encoding="utf-8"))
        if pilot["geometry_sha256"] != geometry_manifest["geojson_sha256"]:
            raise ValueError(f"Geometry provenance mismatch: {source_id}")
        if pilot["band_order"] != list(BANDS):
            raise ValueError(f"Feature order mismatch: {source_id}")
        current_recipe = (pilot["collection"], pilot["window_start_inclusive"][5:],
                          pilot["window_end_exclusive"][5:], pilot["max_cloud_percentage"],
                          pilot["mask"], pilot["sampling"])
        if recipe is None:
            recipe = current_recipe
        elif current_recipe != recipe:
            raise ValueError(f"Satellite recipe differs: {source_id}")
        rows = pilot["rows"]
        if len(rows) != expected_rows or sum(int(row["is_hemp"]) for row in rows) != expected_hemp:
            raise ValueError(f"Class counts differ: {source_id}")
        if len({row["cropfield"] for row in rows}) != len(rows):
            raise ValueError(f"Duplicate cropfield in {source_id}")
        for row in rows:
            if not all(row[band] is not None and np.isfinite(row[band]) for band in BANDS):
                raise ValueError(f"Incomplete/nonfinite spectrum in {source_id}")
            all_rows.append({
                "sample_id": f"{source_id}:{row['cropfield']}",
                "source_id": source_id,
                "region": region,
                "campaign_year": year,
                "split": split,
                **{key: row.get(key) for key in (
                    "cropfield", "original_code", "crop_name", "is_hemp",
                    "area_ha", "matched_distance_m", *BANDS,
                )},
            })
        provenance[source_id] = {
            "split": split,
            "rows": len(rows),
            "hemp_rows": expected_hemp,
            "control_rows": len(rows) - expected_hemp,
            "source_url": geometry_manifest["source_url"],
            "source_geoparquet_sha256": geometry_manifest.get("source_sha256"),
            "source_hash_status": "available" if geometry_manifest.get("source_sha256") else "not_recorded_in_original_manifest",
            "selected_geometry_sha256": geometry_manifest["geojson_sha256"],
            "pilot_json_sha256": sha256(pilot_bytes),
        }

    frame = pd.DataFrame(all_rows, columns=CSV_COLUMNS)
    if frame.sample_id.duplicated().any():
        raise ValueError("Duplicate sample IDs across source partitions")
    frame["is_hemp"] = frame["is_hemp"].astype(int)
    frame = frame.sort_values(["split", "source_id", "is_hemp", "cropfield"],
                              kind="stable").reset_index(drop=True)
    csv_payload = frame.to_csv(index=False, columns=CSV_COLUMNS, float_format="%.10g",
                               lineterminator="\n").encode("utf-8")
    manifest = {
        "status": "research_dataset_not_field_verified_cannabis_detection",
        "version": version,
        "row_count": len(frame),
        "hemp_proxy_count": int(frame.is_hemp.sum()),
        "control_count": int((frame.is_hemp == 0).sum()),
        "feature_order": list(BANDS),
        "feature_units": "Sentinel-2 surface reflectance, scaled to 0-1",
        "feature_recipe": {
            "collection": recipe[0],
            "window_start_month_day_inclusive": recipe[1],
            "window_end_month_day_exclusive": recipe[2],
            "max_cloud_percentage": recipe[3],
            "mask": recipe[4],
            "sampling": recipe[5],
        },
        "split_policy": (
            "be3 2022+2023 train; be3 2021 temporal test; be2 2023 external-region test; "
            + ("cz 2023 external-country test" if version == 1 else
               "cz and si 2023 external-country tests")
        ),
        "label_semantics": "EuroCrops administrative crop code mapped to hemp_cannabis vs selected crop controls; not field-confirmed plant-level labels",
        "inputs": provenance,
        "output_csv_sha256": sha256(csv_payload),
        "limits": [
            "training and evaluation labels are administrative crop parcels",
            "only 271 positive hemp parcels across all partitions",
            "external country test has only 32 positive parcels",
            "controls are selected from four crop groups and sampled at 1:4",
            "not medicinal Cannabis, not Chile, and not calibrated to landscape prevalence",
        ],
    }
    manifest_payload = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    for path, payload in ((csv_path, csv_payload), (manifest_path, manifest_payload)):
        if path.exists() and path.read_bytes() != payload:
            raise ValueError(f"Existing dataset artifact differs; refusing overwrite: {path}")
        if not path.exists():
            path.write_bytes(payload)
    print(f"{len(frame)} rows; hemp={int(frame.is_hemp.sum())}; controls={int((frame.is_hemp == 0).sum())}")
    print(f"CSV SHA256 {manifest['output_csv_sha256']}")
    for split, group in frame.groupby("split", sort=False):
        print(split, len(group), int(group.is_hemp.sum()), int((group.is_hemp == 0).sum()))


if __name__ == "__main__":
    main()
