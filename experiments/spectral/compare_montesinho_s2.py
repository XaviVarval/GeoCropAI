"""Exploratory S2A band-angle comparison: Matros vs Montesinho leaves."""

from __future__ import annotations

import hashlib
import io
import json
import csv
import sys
import warnings
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.spectral.srf import integrate_band  # noqa: E402


SOURCE = ROOT / "experiments/spectral/external_sources/montesinho_v2_spectrum.zip"
SRF = ROOT / "experiments/spectral/srf_sources/sentinel2_srf_v4_2024.xlsx"
MATROS = ROOT / "experiments/spectral/audit-results/matros_s2_v4_exploratory.json"
MATROS_CSV = ROOT / "Biblioteca Espectral/SI_Matros_et_al_Hyperspectral_Cannabis_RawData.csv"
OUTPUT = ROOT / "experiments/spectral/audit-results/montesinho_matros_s2a_exploratory_v2.json"
DATASET = ROOT / "experiments/spectral/audit-results/leaf_bands_s2a_v4_exploratory.csv"
BANDS = ("B2", "B3", "B4", "B5", "B8", "B11", "B12")
EXPECTED_ZIP_SHA256 = "f93a64c38c3ed8aba3712a22d48cbd5ca73c67bb468e61eaf4bac35eaf660bd2"
EXPECTED_SRF_SHA256 = "1a9edc27d692a570911a460d589f188da0fc3e27f0b0bd1ad322059c380519b0"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def spectral_angle_degrees(a: np.ndarray, b: np.ndarray) -> float:
    cosine = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))


def main() -> None:
    if sha256(SOURCE) != EXPECTED_ZIP_SHA256 or sha256(SRF) != EXPECTED_SRF_SHA256:
        raise ValueError("Input bytes differ from audited sources")
    matros = json.loads(MATROS.read_text(encoding="utf-8"))
    if matros["srf_sha256"] != EXPECTED_SRF_SHA256:
        raise ValueError("Matros band result uses another SRF")
    if sha256(MATROS_CSV) != matros["source_sha256"]:
        raise ValueError("Matros source bytes changed")

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unknown extension is not supported")
        book = openpyxl.load_workbook(SRF, read_only=True, data_only=True)
        rows = list(book.worksheets[1].values)
    header = list(rows[0])
    axis = np.array([float(row[0]) for row in rows[1:] if isinstance(row[0], (int, float))])
    responses = {
        band: np.array([float(row[header.index(f"S2A_SR_AV_{band}")] or 0)
                        for row in rows[1:] if isinstance(row[0], (int, float))])
        for band in BANDS
    }
    matros_frame = pd.read_csv(MATROS_CSV, sep=";")
    metadata = {"Genotype", "Plant", "Leaf", "Soil", "Gender"}
    spectral = [column for column in matros_frame if column not in metadata]
    matros_axis = np.array([float(column.removesuffix("nm")) for column in spectral])
    matros_measurements = np.stack([
        np.array([
            integrate_band(matros_axis, spectrum, axis, responses[band],
                           min_coverage=.99).reflectance
            for band in BANDS
        ])
        for spectrum in matros_frame[spectral].to_numpy(dtype=float)
    ])
    matros_grouped = pd.DataFrame(matros_measurements).groupby(
        [matros_frame[column] for column in ("Genotype", "Soil", "Plant")]
    ).mean()
    matros_plants = matros_grouped.to_numpy()
    cannabis = np.median(matros_plants, axis=0)
    cannabis_angles = np.array([spectral_angle_degrees(cannabis, plant) for plant in matros_plants])
    leaf_measurements: dict[str, list[np.ndarray]] = defaultdict(list)
    with zipfile.ZipFile(SOURCE) as archive:
        names = sorted(name for name in archive.namelist() if name.lower().endswith(".csv"))
        for name in names:
            parts = Path(name).stem.split("_")
            if len(parts) not in (4, 5) or (len(parts) == 5 and parts[4] not in ("B", "F")):
                raise ValueError(f"Unexpected leaf ID: {name}")
            leaf_id = "_".join(parts[:4])
            spectrum = np.loadtxt(io.BytesIO(archive.read(name)), skiprows=2)
            if spectrum.shape != (2151, 2) or not np.isfinite(spectrum).all():
                raise ValueError(f"Invalid spectrum: {name}")
            vector = np.array([
                integrate_band(spectrum[:, 0], spectrum[:, 1], axis, responses[band],
                               min_coverage=.99).reflectance
                for band in BANDS
            ])
            leaf_measurements[leaf_id].append(vector)

    species_leaves: dict[str, list[np.ndarray]] = defaultdict(list)
    for leaf_id, vectors in leaf_measurements.items():
        if len(vectors) not in (1, 2):
            raise ValueError(f"Unexpected number of leaf sides: {leaf_id}")
        species_leaves[leaf_id.split("_")[0]].append(np.mean(vectors, axis=0))
    if len(names) != 538 or len(leaf_measurements) != 313 or len(species_leaves) != 15:
        raise ValueError("Montesinho counts differ from published inventory")

    # One row per biological unit, with explicit provenance. Because each class
    # comes from a single source, this is a research catalog, not a valid
    # supervised Cannabis-vs-other training benchmark.
    dataset_rows = []
    for (genotype, soil, plant), vector in matros_grouped.iterrows():
        dataset_rows.append(("matros_2023", f"matros_2023:{genotype}:{soil}:{plant}",
                             "Cannabis sativa", 1, *map(float, vector.to_numpy())))
    for leaf_id, vectors in sorted(leaf_measurements.items()):
        dataset_rows.append(("montesinho_v2", f"montesinho_v2:{leaf_id}",
                             leaf_id.split("_")[0], 0, *map(float, np.mean(vectors, axis=0))))
    if len(dataset_rows) != 553 or len({row[1] for row in dataset_rows}) != 553:
        raise ValueError("Dataset group count or IDs are invalid")
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(("source_id", "plant_or_leaf_group_id", "taxon", "is_cannabis", *BANDS))
    writer.writerows(dataset_rows)
    dataset_payload = buffer.getvalue().encode("utf-8")
    if DATASET.exists() and DATASET.read_bytes() != dataset_payload:
        raise ValueError(f"Existing dataset differs: {DATASET}")
    if not DATASET.exists():
        DATASET.write_bytes(dataset_payload)

    comparisons = []
    for species, leaves in species_leaves.items():
        median = np.median(np.stack(leaves), axis=0)
        comparisons.append({
            "species_code": species,
            "leaf_count": len(leaves),
            "spectral_angle_degrees": spectral_angle_degrees(cannabis, median),
            "leaf_angle_quantiles_degrees": {
                "p05": float(np.quantile([spectral_angle_degrees(cannabis, leaf) for leaf in leaves], .05)),
                "median": float(np.quantile([spectral_angle_degrees(cannabis, leaf) for leaf in leaves], .5)),
                "p95": float(np.quantile([spectral_angle_degrees(cannabis, leaf) for leaf in leaves], .95)),
            },
            "median_band_reflectance": {band: float(value) for band, value in zip(BANDS, median, strict=True)},
        })
    comparisons.sort(key=lambda row: row["spectral_angle_degrees"])
    report = {
        "status": "exploratory_cross_study_leaf_similarity_not_satellite_detection",
        "montesinho_zip_sha256": EXPECTED_ZIP_SHA256,
        "matros_source_sha256": matros["source_sha256"],
        "srf_sha256": EXPECTED_SRF_SHA256,
        "srf_version": matros["srf_version"],
        "band_order": list(BANDS),
        "montesinho_spectra": len(names),
        "montesinho_leaves": len(leaf_measurements),
        "species_count": len(species_leaves),
        "cannabis_plant_groups": matros["plant_group_count"],
        "cannabis_plant_angle_quantiles_degrees": {
            "p05": float(np.quantile(cannabis_angles, .05)),
            "median": float(np.quantile(cannabis_angles, .5)),
            "p95": float(np.quantile(cannabis_angles, .95)),
        },
        "metric": "angle between componentwise median S2A band vectors; smaller means closer shape",
        "comparisons": comparisons,
    }
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if OUTPUT.exists() and OUTPUT.read_text(encoding="utf-8") != payload:
        raise ValueError(f"Existing output differs: {OUTPUT}")
    if not OUTPUT.exists():
        OUTPUT.write_text(payload, encoding="utf-8")
    print(f"{len(names)} spectra, {len(leaf_measurements)} leaves, {len(species_leaves)} species")
    for row in comparisons[:5]:
        print(row["species_code"], row["leaf_count"], f"{row['spectral_angle_degrees']:.2f} degrees")


if __name__ == "__main__":
    main()
