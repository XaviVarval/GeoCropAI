#!/usr/bin/env python3
"""Sample the pinned public TESSERA v1.1/dClimate store at pilot point rows."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd
from geotessera import GeoTesseraZarr


STORE_URL = "https://data.source.coop/tessera/tessera/zarr/v1.1-dclimate"
EXPECTED_PACKAGE_VERSION = "0.11.1"
YEAR = 2024
DIMENSIONS = 128
CHUNK_ROWS = 2048


def point_coordinates(csv_path: Path) -> list[tuple[float, float]]:
    geometries = pd.read_csv(csv_path, usecols=[".geo"], dtype={".geo": str})[".geo"]
    coordinates: list[tuple[float, float]] = []
    for row_number, value in enumerate(geometries, start=1):
        geometry = json.loads(value)
        if geometry.get("type") != "Point":
            raise ValueError(f"La fila {row_number} no contiene una geometría Point.")
        lon, lat = geometry["coordinates"][:2]
        lon, lat = float(lon), float(lat)
        if not (-180 <= lon <= 180 and -90 <= lat <= 90):
            raise ValueError(f"La geometría de la fila {row_number} no está en WGS84.")
        coordinates.append((lon, lat))
    return coordinates


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def extract_one(store: GeoTesseraZarr, csv_path: Path, output_path: Path) -> dict:
    coords = point_coordinates(csv_path)
    partial_path = output_path.with_suffix(output_path.suffix + ".partial")
    partial_path.unlink(missing_ok=True)
    embeddings = np.lib.format.open_memmap(
        partial_path, mode="w+", dtype=np.float32, shape=(len(coords), DIMENSIONS)
    )
    for start in range(0, len(coords), CHUNK_ROWS):
        stop = min(len(coords), start + CHUNK_ROWS)
        embeddings[start:stop] = store.sample_points(
            coords[start:stop], year=YEAR, progress=False
        )
        embeddings.flush()
        print(f"{csv_path.stem}: {stop}/{len(coords)}", flush=True)
    del embeddings
    values = np.load(partial_path, mmap_mode="r")
    valid = np.isfinite(values).all(axis=1)
    summary = {
        "source_csv": csv_path.name,
        "source_csv_sha256": sha256(csv_path),
        "rows": len(coords),
        "dimensions": DIMENSIONS,
        "valid_rows": int(valid.sum()),
        "missing_rows": int((~valid).sum()),
        "valid_fraction": float(valid.mean()) if len(valid) else 0.0,
        "sha256": sha256(partial_path),
    }
    del values
    partial_path.replace(output_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--allow-coordinate-transfer",
        action="store_true",
        help="Confirma la consulta local de coordenadas para leer bloques públicos de TESSERA; las solicitudes HTTP pueden revelar la zona consultada.",
    )
    args = parser.parse_args()
    if not args.allow_coordinate_transfer:
        parser.error("Se requiere --allow-coordinate-transfer: GeoTessera consulta localmente los bloques públicos necesarios; las solicitudes HTTP pueden revelar la zona consultada.")
    installed_version = importlib.metadata.version("geotessera")
    if installed_version != EXPECTED_PACKAGE_VERSION:
        raise RuntimeError(
            f"Se requiere geotessera=={EXPECTED_PACKAGE_VERSION}; se encontró {installed_version}."
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.output_dir / "zarr-cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    store = GeoTesseraZarr(
        store_url=STORE_URL,
        cache_dir=cache_dir,
        cache_max_size=1024 * 1024 * 1024,
    )
    if YEAR not in store.years:
        raise RuntimeError(f"TESSERA v1.1/dClimate no contiene el año {YEAR}.")
    if store.n_bands != DIMENSIONS:
        raise RuntimeError(f"Se esperaban {DIMENSIONS} dimensiones; llegaron {store.n_bands}.")
    metadata = {
        "store_url": STORE_URL,
        "dataset_version": "1.1-dclimate",
        "model_version": store.model_version,
        "build_version": store.build_version,
        "year": YEAR,
        "dimensions": DIMENSIONS,
        "geotessera_version": installed_version,
        "chunk_rows": CHUNK_ROWS,
        "sample_order_preserved": True,
        "outputs": {},
    }
    for stem in ("train_s2_s1_60", "external_s2_s1_60"):
        csv_path = args.input_dir / f"{stem}.csv"
        output_path = args.output_dir / f"{stem}_tessera_v11_dclimate.npy"
        metadata["outputs"][stem] = extract_one(store, csv_path, output_path)
    (args.output_dir / "tessera_embeddings_manifest.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )
    print("TESSERA_READY", json.dumps({
        key: {
            "rows": value["rows"],
            "valid_rows": value["valid_rows"],
            "missing_rows": value["missing_rows"],
            "valid_fraction": value["valid_fraction"],
        }
        for key, value in metadata["outputs"].items()
    }, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
