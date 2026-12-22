"""Read-only GEE pilot: 2023 summer Sentinel-2 bands over public crop parcels.

Run inside the existing API container with its configured GEE connection. This
script does not create GEE assets or modify GeoCrop Studio datasets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import ee

from src.api.database import SessionLocal
from src.api.models_orm import StudioJob, StudioUser
from src.api.routes.studio import _gee_connection
from src.data.gee_studio import initialize


BANDS = ("B2", "B3", "B4", "B5", "B8", "B11", "B12")
EXPECTED_PARCELS = {("be3", 2021): 175, ("be3", 2022): 155,
                    ("be3", 2023): 140, ("be2", 2023): 725,
                    ("cz", 2023): 160, ("ee", 2023): 1535,
                    ("si", 2023): 1045}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geojson", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--connection-job-id", required=True)
    parser.add_argument("--region", choices=("be2", "be3", "cz", "ee", "si"), default="be3")
    parser.add_argument("--year", type=int, choices=(2021, 2022, 2023), default=2023)
    args = parser.parse_args()
    if (args.region, args.year) not in EXPECTED_PARCELS:
        raise ValueError("Unsupported audited region/year")
    start, end = f"{args.year}-06-01", f"{args.year}-10-01"
    source_bytes = args.geojson.read_bytes()
    source = json.loads(source_bytes)
    if source.get("type") != "FeatureCollection" or len(source.get("features", [])) != EXPECTED_PARCELS[(args.region, args.year)]:
        raise ValueError("Unexpected audited parcel count")
    db = SessionLocal()
    try:
        job = db.query(StudioJob).filter_by(id=args.connection_job_id).one()
        user = db.query(StudioUser).filter_by(id=job.owner_id).one()
        connection = _gee_connection(db, job.project_id, user, mode=job.parameters["credential_mode"])
        initialize(connection)
    finally:
        db.close()
    features = [ee.Feature(ee.Geometry(item["geometry"]), {
        key: value for key, value in item["properties"].items()
        if key in ("cropfield", "original_code", "crop_name", "is_hemp", "area_ha")
    }) for item in source["features"]]
    parcels = ee.FeatureCollection(features)
    collection = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
                  .filterBounds(parcels.geometry().bounds())
                  .filterDate(start, end)
                  .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 30)))

    def mask(image):
        scl = image.select("SCL")
        valid = (scl.neq(0).And(scl.neq(1)).And(scl.neq(3))
                 .And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(11)))
        return image.updateMask(valid).select(list(BANDS)).divide(10000)

    composite = collection.map(mask).median()
    sampled = composite.reduceRegions(collection=parcels, reducer=ee.Reducer.mean(), scale=10)
    info = sampled.getInfo()
    rows = []
    for item in info["features"]:
        props = item["properties"]
        rows.append({key: props.get(key) for key in
                     ("cropfield", "original_code", "crop_name", "is_hemp", "area_ha", *BANDS)})
    if len(rows) != EXPECTED_PARCELS[(args.region, args.year)] or len({row["cropfield"] for row in rows}) != len(rows):
        raise ValueError("Sampled parcels missing or duplicated")
    result = {
        "status": "exploratory_public_hemp_satellite_pilot_not_validated_detection",
        "geometry_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "collection": "COPERNICUS/S2_SR_HARMONIZED",
        "window_start_inclusive": start,
        "window_end_exclusive": end,
        "max_cloud_percentage": 30,
        "mask": "SCL excluding 0,1,3,8,9,10,11; median composite",
        "sampling": "per-parcel mean, 10 m, whole polygons",
        "band_order": list(BANDS),
        "eligible_scene_count_bbox": collection.size().getInfo(),
        "satellites_bbox": collection.aggregate_histogram("SPACECRAFT_NAME").getInfo(),
        "processing_baselines_bbox": collection.aggregate_histogram("PROCESSING_BASELINE").getInfo(),
        "rows": rows,
        "limits": ["crop labels are administrative and not field-verified",
                   "campaign year does not establish actual hemp growth dates",
                   "whole-polygon means may include edges or mixed pixels",
                   "scene counts are eligible over the bounding area, not pixel provenance"],
    }
    payload = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output.exists() and args.output.read_text(encoding="utf-8") != payload:
        raise ValueError(f"Output exists with different content: {args.output}")
    if not args.output.exists():
        args.output.write_text(payload, encoding="utf-8")
    valid = sum(all(row[band] is not None for band in BANDS) for row in rows)
    print(f"Sampled {len(rows)} parcels; complete optical rows={valid}; scenes={result['eligible_scene_count_bbox']}")


if __name__ == "__main__":
    main()
