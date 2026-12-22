"""Stress-test exploratory leaf similarity across S2 units, bands and groups."""

from __future__ import annotations

import hashlib
import io
import json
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


BANDS = ("B2", "B3", "B4", "B5", "B8", "B11", "B12")
MATROS = ROOT / "Biblioteca Espectral/SI_Matros_et_al_Hyperspectral_Cannabis_RawData.csv"
MONTESINHO = ROOT / "experiments/spectral/external_sources/montesinho_v2_spectrum.zip"
SRF = ROOT / "experiments/spectral/srf_sources/sentinel2_srf_v4_2024.xlsx"
S2A_TABLE = ROOT / "experiments/spectral/audit-results/leaf_bands_s2a_v4_exploratory.csv"
OUTPUT = ROOT / "experiments/spectral/audit-results/s2_leaf_robustness_v2.json"
EXPECTED_HASHES = {
    MATROS: "f7c19c222561226442b0f9ffaecdac8a83bc3bf849349dd73dbf68b62e04e708",
    MONTESINHO: "f93a64c38c3ed8aba3712a22d48cbd5ca73c67bb468e61eaf4bac35eaf660bd2",
    SRF: "1a9edc27d692a570911a460d589f188da0fc3e27f0b0bd1ad322059c380519b0",
    S2A_TABLE: "f096fe5c58def7a3e8bd36ec1d4e4d6ec6ff595e37a8a45e4cf1a5599e7f68e4",
}


def angle(a: np.ndarray, b: np.ndarray) -> float:
    cosine = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))


def band_vector(wavelengths: np.ndarray, values: np.ndarray,
                axis: np.ndarray, responses: dict[str, np.ndarray]) -> np.ndarray:
    return np.array([integrate_band(wavelengths, values, axis, responses[band],
                                    min_coverage=.99).reflectance for band in BANDS])


def group_vectors(table: pd.DataFrame) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    positives = table[table.is_cannabis == 1][list(BANDS)].to_numpy(dtype=float)
    negatives = {
        species: group[list(BANDS)].to_numpy(dtype=float)
        for species, group in table[table.is_cannabis == 0].groupby("taxon")
    }
    return positives, negatives


def angles_to_cannabis(positives: np.ndarray, negatives: dict[str, np.ndarray],
                       columns: tuple[int, ...]) -> dict[str, float]:
    reference = np.median(positives[:, columns], axis=0)
    return {species: angle(reference, np.median(leaves[:, columns], axis=0))
            for species, leaves in negatives.items()}


def ordered(scores: dict[str, float]) -> list[str]:
    return sorted(scores, key=lambda species: (scores[species], species))


def unit_table(book, satellite: str, sheet_index: int, catalog: pd.DataFrame) -> pd.DataFrame:
    """Simulate one instrument unit and align biological IDs to the S2A catalog."""
    rows = list(book.worksheets[sheet_index].values)
    headers = list(rows[0])
    axis = np.array([float(row[0]) for row in rows[1:] if isinstance(row[0], (int, float))])
    response = {band: np.array([float(row[headers.index(f"{satellite}_SR_AV_{band}")] or 0)
                                for row in rows[1:] if isinstance(row[0], (int, float))])
                for band in BANDS}

    frame = pd.read_csv(MATROS, sep=";")
    metadata = {"Genotype", "Plant", "Leaf", "Soil", "Gender"}
    columns = [name for name in frame if name not in metadata]
    wavelengths = np.array([float(name.removesuffix("nm")) for name in columns])
    measurement_vectors = np.stack([band_vector(wavelengths, spectrum, axis, response)
                                    for spectrum in frame[columns].to_numpy(dtype=float)])
    grouped = pd.DataFrame(measurement_vectors, columns=BANDS).groupby(
        [frame[name] for name in ("Genotype", "Soil", "Plant")]).mean()
    b_rows = []
    for (genotype, soil, plant), vector in grouped.iterrows():
        b_rows.append((f"matros_2023:{genotype}:{soil}:{plant}", *vector.to_numpy()))

    leaf_sides: dict[str, list[np.ndarray]] = defaultdict(list)
    with zipfile.ZipFile(MONTESINHO) as archive:
        for name in sorted(x for x in archive.namelist() if x.lower().endswith(".csv")):
            spectrum = np.loadtxt(io.BytesIO(archive.read(name)), skiprows=2)
            if spectrum.shape != (2151, 2) or not np.isfinite(spectrum).all():
                raise ValueError(f"Invalid external spectrum: {name}")
            leaf_id = "_".join(Path(name).stem.split("_")[:4])
            leaf_sides[leaf_id].append(band_vector(spectrum[:, 0], spectrum[:, 1], axis, response))
    for leaf_id, sides in sorted(leaf_sides.items()):
        b_rows.append((f"montesinho_v2:{leaf_id}", *np.mean(sides, axis=0)))
    b = pd.DataFrame(b_rows, columns=("plant_or_leaf_group_id", *BANDS))
    merged = catalog[["source_id", "plant_or_leaf_group_id", "taxon", "is_cannabis"]].merge(
        b, on="plant_or_leaf_group_id", how="inner", validate="one_to_one")
    if len(merged) != 553 or merged[list(BANDS)].isna().any().any():
        raise ValueError(f"{satellite} groups do not match S2A catalog")
    return merged


def main() -> None:
    for path, expected in EXPECTED_HASHES.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Audited input changed: {path}")
    a = pd.read_csv(S2A_TABLE)
    if len(a) != 553 or a.plant_or_leaf_group_id.nunique() != 553:
        raise ValueError("S2A group catalog changed")

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unknown extension is not supported")
        book = openpyxl.load_workbook(SRF, read_only=True, data_only=True)
        b = unit_table(book, "S2B", 2, a)
        c = unit_table(book, "S2C", 3, a)
    pa, na = group_vectors(a)
    pb, nb = group_vectors(b)
    pc, nc = group_vectors(c)
    full = tuple(range(len(BANDS)))
    scores_a = angles_to_cannabis(pa, na, full)
    scores_b = angles_to_cannabis(pb, nb, full)
    scores_c = angles_to_cannabis(pc, nc, full)
    ranks_a, ranks_b, ranks_c = ordered(scores_a), ordered(scores_b), ordered(scores_c)
    leave_one_out = {}
    for index, band in enumerate(BANDS):
        keep = tuple(i for i in full if i != index)
        leave_one_out[band] = ordered(angles_to_cannabis(pa, na, keep))[:5]
    vnir = tuple(i for i, band in enumerate(BANDS) if band not in ("B11", "B12"))
    swir = tuple(i for i, band in enumerate(BANDS) if band in ("B11", "B12"))

    rng = np.random.default_rng(20261215)
    draws = 500
    bootstrap: dict[str, list[float]] = {species: [] for species in na}
    top_one = {species: 0 for species in na}
    top_three = {species: 0 for species in na}
    for _ in range(draws):
        p = pa[rng.integers(len(pa), size=len(pa))]
        n = {species: leaves[rng.integers(len(leaves), size=len(leaves))]
             for species, leaves in na.items()}
        scores = angles_to_cannabis(p, n, full)
        ranking = ordered(scores)
        top_one[ranking[0]] += 1
        for species in ranking[:3]:
            top_three[species] += 1
        for species, value in scores.items():
            bootstrap[species].append(value)

    report = {
        "status": "exploratory_cross_study_leaf_robustness_not_detection_accuracy",
        "input_sha256": {path.name: digest for path, digest in EXPECTED_HASHES.items()},
        "bands": list(BANDS),
        "groups": {"cannabis_plants": len(pa), "other_species_leaves": sum(len(x) for x in na.values())},
        "source_class_confounded": True,
        "s2a_rank": ranks_a,
        "s2b_rank": ranks_b,
        "s2c_rank": ranks_c,
        "top3_overlap_s2a_s2b": len(set(ranks_a[:3]) & set(ranks_b[:3])),
        "top3_overlap_all_units": len(set(ranks_a[:3]) & set(ranks_b[:3]) & set(ranks_c[:3])),
        "angles_s2a_degrees": scores_a,
        "angles_s2b_degrees": scores_b,
        "angles_s2c_degrees": scores_c,
        "leave_one_band_out_top5_s2a": leave_one_out,
        "vnir_only_top5_s2a": ordered(angles_to_cannabis(pa, na, vnir))[:5],
        "swir_only_top5_s2a": ordered(angles_to_cannabis(pa, na, swir))[:5],
        "bootstrap": {
            "resamples": draws,
            "unit": "independent plant or leaf within each source; does not capture domain shift",
            "seed": 20261215,
            "species": {
                species: {
                    "angle_p025": float(np.quantile(values, .025)),
                    "angle_p975": float(np.quantile(values, .975)),
                    "top1_fraction": top_one[species] / draws,
                    "top3_fraction": top_three[species] / draws,
                }
                for species, values in bootstrap.items()
            },
        },
    }
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if OUTPUT.exists() and OUTPUT.read_text(encoding="utf-8") != payload:
        raise ValueError(f"Existing output differs: {OUTPUT}")
    if not OUTPUT.exists():
        OUTPUT.write_text(payload, encoding="utf-8")
    print(f"Top 3 S2A: {ranks_a[:3]}; S2B: {ranks_b[:3]}; S2C: {ranks_c[:3]}")
    print("Leave-one-band-out top1:", {band: names[0] for band, names in leave_one_out.items()})


if __name__ == "__main__":
    main()
