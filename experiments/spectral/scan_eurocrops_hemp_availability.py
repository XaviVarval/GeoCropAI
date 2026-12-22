"""Read-only census of hemp-coded parcels in selected EuroCrops regional files."""

from __future__ import annotations

import argparse
import collections
import csv
import io
import urllib.request

import fsspec
import pyarrow.parquet as pq


INVENTORY_URL = "https://jeodpp.jrc.ec.europa.eu/ftp/public/JRC-OpenData/DRLL/EuroCropsV2/all_gpqt_files.csv"
MAPPING_URL = "https://raw.githubusercontent.com/Martincccc/EuroCropsV2/main/data/cropcodemapping/eurocrops.csv"
PARQUET_URL = "https://jeodpp.jrc.ec.europa.eu/ftp/public/JRC-OpenData/DRLL/EuroCropsV2/gpqt/{region}_{year}.parquet"


def fetch_text(url: str) -> str:
    with urllib.request.urlopen(url, timeout=45) as response:
        return response.read().decode("utf-8-sig")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regions", nargs="+", default=("ee", "si", "sk", "de4", "dk"))
    parser.add_argument("--latest-year", type=int, default=2023)
    args = parser.parse_args()

    inventory = list(csv.DictReader(io.StringIO(fetch_text(INVENTORY_URL))))
    mapping = list(csv.DictReader(io.StringIO(fetch_text(MAPPING_URL))))
    filesystem = fsspec.filesystem("http", block_size=8 * 1024 * 1024)

    for region in args.regions:
        available = [int(row["year"]) for row in inventory
                     if row["ccode"] == region and int(row["year"]) <= args.latest_year]
        if not available:
            print(region, "NO_FILE")
            continue
        year = max(available)
        region_mapping = [row for row in mapping if row["nuts"] == region]
        codes = {row["original_code"]: row["translated_name"] for row in region_mapping
                 if row["hcat4_name"] == "hemp_cannabis"}
        control_classes = {"maize_corn_popcorn", "winter_common_soft_wheat",
                           "winter_barley", "potatoes"}
        control_codes = {name: [row["original_code"] for row in region_mapping
                                if row["hcat4_name"] == name]
                         for name in control_classes}
        stream = filesystem.open(PARQUET_URL.format(region=region, year=year), "rb")
        parquet = pq.ParquetFile(stream)
        try:
            counts = collections.Counter(str(value) for value in
                                         parquet.read(columns=["original_code"]).column(0).to_pylist())
            present = {code: {"label": label, "rows": counts[code]}
                       for code, label in codes.items() if counts[code]}
            present_controls = {name: sum(counts[code] for code in class_codes)
                                for name, class_codes in control_codes.items()}
            print(region, year, "source_rows", parquet.metadata.num_rows,
                  "hemp_code_rows", sum(item["rows"] for item in present.values()),
                  "codes", present, "controls", present_controls)
        finally:
            parquet.close()
            stream.close()


if __name__ == "__main__":
    main()
