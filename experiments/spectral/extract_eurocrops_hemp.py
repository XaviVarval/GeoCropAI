"""Extract public EuroCropsV2 hemp parcels without retaining the full regional file."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import fsspec
import geopandas as gpd
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]
SOURCE_URL = (
    "https://jeodpp.jrc.ec.europa.eu/ftp/public/JRC-OpenData/DRLL/"
    "EuroCropsV2/gpqt/be3_2023.parquet"
)
MAPPING_URL = (
    "https://raw.githubusercontent.com/Martincccc/EuroCropsV2/main/"
    "data/cropcodemapping/eurocrops.csv"
)
OUTPUT = ROOT / "experiments/spectral/audit-results/eurocrops_be3_2023_hemp.geojson"
MANIFEST = ROOT / "experiments/spectral/audit-results/eurocrops_be3_2023_hemp_manifest.json"
CODES = {"872": "non_textile_hemp", "922": "textile_hemp"}


def main() -> None:
    with fsspec.open(SOURCE_URL, "rb", block_size=1024 * 1024) as stream:
        parquet = pq.ParquetFile(stream)
        total_rows = parquet.metadata.num_rows
        table = parquet.read(columns=["cropfield", "original_code", "area_ha", "geometry"])
    raw = table.to_pandas()
    selected = raw.loc[raw.original_code.isin(CODES)].copy()
    if total_rows != 342315 or len(selected) != 28 or selected.cropfield.nunique() != 28:
        raise ValueError("EuroCrops source counts changed; inspect before exporting")
    selected["crop_use"] = selected.original_code.map(CODES)
    selected["source_id"] = "eurocrops_v2_be3_2023"
    selected["campaign_year"] = 2023
    selected["taxon_label"] = "Cannabis sativa (hemp crop code)"
    selected["geometry"] = gpd.GeoSeries.from_wkb(selected.geometry, crs="EPSG:3035")
    geo = gpd.GeoDataFrame(selected, geometry="geometry", crs="EPSG:3035")
    if geo.geometry.is_empty.any() or not geo.geometry.is_valid.all():
        raise ValueError("Empty or invalid parcel geometry")
    geo = geo.to_crs("EPSG:4326").sort_values("cropfield")
    if not geo.geometry.is_valid.all():
        raise ValueError("Geometry invalid after CRS conversion")
    features = json.loads(geo.to_json(drop_id=True))
    payload = (json.dumps(features, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    if OUTPUT.exists() and OUTPUT.read_bytes() != payload:
        raise ValueError(f"Existing output differs: {OUTPUT}")
    if not OUTPUT.exists():
        OUTPUT.write_bytes(payload)
    manifest = {
        "status": "public_hemp_parcel_candidates_not_field_verified",
        "source_url": SOURCE_URL,
        "mapping_url": MAPPING_URL,
        "license_url": "https://jeodpp.jrc.ec.europa.eu/ftp/public/JRC-OpenData/DRLL/EuroCropsV2/copyright.txt",
        "license": "CC BY 4.0; attribution required",
        "source_total_rows": total_rows,
        "crop_codes": {code: {"meaning": meaning, "parcels": int((selected.original_code == code).sum())}
                       for code, meaning in CODES.items()},
        "parcel_count": len(geo),
        "area_ha_total": float(geo.area_ha.sum()),
        "area_ha_min": float(geo.area_ha.min()),
        "area_ha_median": float(geo.area_ha.median()),
        "area_ha_max": float(geo.area_ha.max()),
        "geometry_crs": "EPSG:4326",
        "geojson_sha256": hashlib.sha256(payload).hexdigest(),
        "limits": ["campaign year is not an exact harvest or observation date",
                   "crop code is a public administrative label, not independent field confirmation",
                   "hemp cultivars differ from medicinal Cannabis libraries"],
    }
    manifest_payload = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    if MANIFEST.exists() and MANIFEST.read_text(encoding="utf-8") != manifest_payload:
        raise ValueError(f"Existing manifest differs: {MANIFEST}")
    if not MANIFEST.exists():
        MANIFEST.write_text(manifest_payload, encoding="utf-8")
    print(f"{len(geo)} parcels, {manifest['area_ha_total']:.2f} ha, SHA256 {manifest['geojson_sha256']}")


if __name__ == "__main__":
    main()
