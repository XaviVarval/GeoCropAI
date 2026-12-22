"""Match same-campaign crop controls to public EuroCrops hemp parcels."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import tempfile
from contextlib import nullcontext
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests


ROOT = Path(__file__).resolve().parents[2]
SOURCE_URL_TEMPLATE = (
    "https://jeodpp.jrc.ec.europa.eu/ftp/public/JRC-OpenData/DRLL/"
    "EuroCropsV2/gpqt/{region}_{year}.parquet"
)
EXPECTED_COUNTS = {("be3", 2021): (339536, 35), ("be3", 2022): (341968, 31),
                   ("be3", 2023): (342315, 28), ("be2", 2023): (588162, 145),
                   ("cz", 2023): (393273, 32), ("ee", 2023): (169914, 307),
                   ("si", 2023): (830822, 209)}
HEMP_CODES_BY_REGION = {
    "be2": {"872": "non_textile_hemp", "922": "textile_hemp"},
    "be3": {"872": "non_textile_hemp", "922": "textile_hemp"},
    "cz": {
        "40005": "hemp_bialobrzeskie", "40019": "hemp_fedora_17",
        "40020": "hemp_felina_32", "40026": "hemp_finola",
        "40027": "hemp_futura_75", "40040": "hemp_santhica_27",
        "40041": "hemp_santhica_70", "40045": "hemp_tiborszallasi",
        "40047": "hemp_tygra", "40049": "hemp_uso_31",
    },
    "ee": {
        "10031": "hemp_cannabis", "10057": "hemp_bialobrzeskie",
        "10058": "hemp_cfx_2", "10059": "hemp_crs_1",
        "10060": "hemp_earlina_8_fc", "10061": "hemp_estica",
        "10062": "hemp_fibror_79", "10065": "hemp_futura_75",
        "10066": "hemp_cannabis_heinola", "10067": "hemp_mara_21",
        "10068": "hemp_santhica_27", "10069": "hemp_secuieni_jubileu",
        "10070": "hemp_tiborszallasi",
        "10071": "hemp_tisza", "10072": "hemp_uso_31",
    },
    "si": {"27": "hemp_cannabis"},
}
CONTROL_CODES_BY_REGION = {
    "be2": {"silage_maize": ["201"], "winter_wheat": ["311"],
            "winter_barley": ["321"], "potato": ["901"]},
    "be3": {"silage_maize": ["201"], "winter_wheat": ["311"],
            "winter_barley": ["321"], "potato": ["901"]},
    "cz": {"maize": ["373", "374", "433", "434"],
           "winter_wheat": ["105"], "winter_barley": ["97", "98"],
           "potato": ["421", "430", "551", "552"]},
    "ee": {"maize": ["10121", "10124", "10225"],
           "winter_wheat": ["10250", "10251", "10252"],
           "winter_barley": ["10253", "10254", "10255"],
           "potato": ["10075", "10076", "10301"]},
    "si": {"maize": ["5", "6", "49"], "winter_wheat": ["801"],
           "winter_barley": ["809"], "potato": ["20", "22"]},
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", choices=tuple(HEMP_CODES_BY_REGION), default="be3")
    parser.add_argument("--year", type=int, choices=(2021, 2022, 2023), default=2023)
    parser.add_argument("--local-parquet", type=Path)
    args = parser.parse_args()
    year = args.year
    region = args.region
    if (region, year) not in EXPECTED_COUNTS:
        raise ValueError(f"Unsupported audited region/year: {region}/{year}")
    hemp_codes = HEMP_CODES_BY_REGION[region]
    control_groups = CONTROL_CODES_BY_REGION[region]
    source_url = SOURCE_URL_TEMPLATE.format(region=region, year=year)
    output = ROOT / f"experiments/spectral/audit-results/eurocrops_{region}_{year}_hemp_controls.geojson"
    manifest_path = ROOT / f"experiments/spectral/audit-results/eurocrops_{region}_{year}_hemp_controls_manifest.json"
    expected_rows, expected_hemp = EXPECTED_COUNTS[(region, year)]
    temp_context = tempfile.TemporaryDirectory(prefix="geocropai_eurocrops_") if args.local_parquet is None else nullcontext(None)
    with temp_context as temp_dir:
        source_path = args.local_parquet or (Path(temp_dir) / "regional.parquet")
        source_digest = hashlib.sha256()
        if args.local_parquet is None:
            head = requests.head(source_url, timeout=30, allow_redirects=True)
            head.raise_for_status()
            total_bytes = int(head.headers["Content-Length"])
            block_bytes = 4 * 1024 * 1024
            ranges = [(start, min(start + block_bytes, total_bytes) - 1)
                      for start in range(0, total_bytes, block_bytes)]

            def fetch_range(bounds):
                start, end = bounds
                for attempt in range(4):
                    response = requests.get(
                        source_url, headers={"Range": f"bytes={start}-{end}"},
                        timeout=(20, 90), allow_redirects=True,
                    )
                    if response.status_code == 206 and len(response.content) == end - start + 1:
                        return start, response.content
                    if attempt == 3:
                        raise RuntimeError(f"Invalid byte range response {start}-{end}: {response.status_code}")
                raise RuntimeError(f"Could not retrieve byte range {start}-{end}")

            next_range = 8
            with ThreadPoolExecutor(max_workers=8) as pool:
                with source_path.open("wb") as stream:
                    for offset in range(0, len(ranges), next_range):
                        batch = ranges[offset:offset + next_range]
                        for start, data in pool.map(fetch_range, batch):
                            stream.write(data)
                            source_digest.update(data)
        else:
            if not source_path.is_file():
                raise FileNotFoundError(source_path)
            with source_path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    source_digest.update(block)
        parquet = pq.ParquetFile(source_path)
        try:
            source_rows = parquet.metadata.num_rows
            raw = parquet.read(columns=["cropfield", "original_code", "area_ha", "geometry"]).to_pandas()
        finally:
            parquet.close()
    if source_rows != expected_rows:
        raise ValueError("EuroCrops file row count changed")
    all_control_codes = {code for codes in control_groups.values() for code in codes}
    raw = raw.loc[raw.original_code.isin(set(hemp_codes) | all_control_codes)].copy()
    if raw.cropfield.duplicated().any():
        raise ValueError("Duplicate cropfield IDs among selected classes")
    hemp = raw.loc[raw.original_code.isin(hemp_codes)].copy().reset_index(drop=True)
    if len(hemp) != expected_hemp:
        raise ValueError("Hemp count changed")
    hemp = gpd.GeoDataFrame(hemp, geometry=gpd.GeoSeries.from_wkb(hemp.geometry, crs="EPSG:3035"), crs="EPSG:3035")
    hemp = hemp.sort_values("cropfield")
    hemp_centers = hemp.geometry.centroid
    rows = [hemp.assign(crop_name=hemp.original_code.map(hemp_codes), is_hemp=1, matched_distance_m=0.0)]
    distances_by_class = {}
    for name, codes in control_groups.items():
        candidates = raw.loc[raw.original_code.isin(codes) & raw.area_ha.between(.1, 20)].copy().reset_index(drop=True)
        candidates = gpd.GeoDataFrame(
            candidates,
            geometry=gpd.GeoSeries.from_wkb(candidates.geometry, crs="EPSG:3035"),
            crs="EPSG:3035",
        ).reset_index(drop=True)
        if len(candidates) < len(hemp):
            raise ValueError(f"Too few candidate controls: {code}")
        centers = candidates.geometry.centroid
        taken = set()
        selected = []
        matched_distances = []
        for center in hemp_centers:
            distances = centers.distance(center).to_numpy()
            choice = next(index for index in np.argsort(distances) if index not in taken)
            taken.add(choice)
            selected.append(choice)
            matched_distances.append(float(distances[choice]))
        subset = candidates.iloc[selected].copy()
        subset["crop_name"] = name
        subset["is_hemp"] = 0
        subset["matched_distance_m"] = matched_distances
        rows.append(subset)
        distances_by_class[name] = {
            "median_m": float(np.median(matched_distances)),
            "max_m": float(np.max(matched_distances)),
        }
    combined = gpd.GeoDataFrame(pd.concat(rows, ignore_index=True), geometry="geometry", crs="EPSG:3035")
    expected_total = expected_hemp * (1 + len(control_groups))
    if len(combined) != expected_total or combined.cropfield.nunique() != expected_total or not combined.geometry.is_valid.all():
        raise ValueError("Selected parcel geometry/count invalid")
    combined["source_id"] = f"eurocrops_v2_{region}_{year}"
    combined["campaign_year"] = year
    combined = combined.to_crs("EPSG:4326").sort_values(["is_hemp", "cropfield"])
    payload = (json.dumps(json.loads(combined.to_json(drop_id=True)), ensure_ascii=False,
                          sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    if output.exists() and output.read_bytes() != payload:
        raise ValueError(f"Existing output differs: {output}")
    if not output.exists():
        output.write_bytes(payload)
    manifest = {
        "status": "public_crop_labels_provisional_satellite_reference",
        "source_url": source_url,
        "source_sha256": source_digest.hexdigest(),
        "mapping_url": "https://github.com/Martincccc/EuroCropsV2/blob/main/data/cropcodemapping/eurocrops.csv",
        "license": "CC BY 4.0",
        "license_url": "https://jeodpp.jrc.ec.europa.eu/ftp/public/JRC-OpenData/DRLL/EuroCropsV2/copyright.txt",
        "campaign_year": year,
        **({"region": region} if region != "be3" else {}),
        "source_rows": source_rows,
        "selection": "one nearest unique parcel per hemp parcel and control crop, area 0.1-20 ha, EPSG:3035 centroid distance",
        "codes": {"hemp": hemp_codes, "controls": control_groups},
        "hemp_count": expected_hemp,
        "control_count": expected_hemp * len(control_groups),
        "matching_distance_m": distances_by_class,
        "geojson_sha256": hashlib.sha256(payload).hexdigest(),
        "limits": ["administrative crop label, not independent field confirmation",
                   "campaign year, not field-specific sowing or harvest date",
                   "hemp cultivars differ from medicinal Cannabis spectra"],
    }
    text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    if manifest_path.exists() and manifest_path.read_text(encoding="utf-8") != text:
        raise ValueError(f"Existing manifest differs: {manifest_path}")
    if not manifest_path.exists():
        manifest_path.write_text(text, encoding="utf-8")
    print(f"{len(combined)} parcels: {expected_hemp} hemp + {expected_hemp * len(control_groups)} crop controls; SHA256 {manifest['geojson_sha256']}")
    print(distances_by_class)


if __name__ == "__main__":
    main()
