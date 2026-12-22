"""Exploratory S2A/S2B v4 leaf-band simulation from calibrated Matros spectra."""

from __future__ import annotations

import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.spectral.srf import integrate_band  # noqa: E402


BANDS = ("B2", "B3", "B4", "B5", "B8", "B11", "B12")
SOURCE = ROOT / "Biblioteca Espectral/SI_Matros_et_al_Hyperspectral_Cannabis_RawData.csv"
SRF = ROOT / "experiments/spectral/srf_sources/sentinel2_srf_v4_2024.xlsx"
OUTPUT = ROOT / "experiments/spectral/audit-results/matros_s2_v4_exploratory.json"
EXPECTED_SOURCE_SHA256 = "f7c19c222561226442b0f9ffaecdac8a83bc3bf849349dd73dbf68b62e04e708"
EXPECTED_SRF_SHA256 = "1a9edc27d692a570911a460d589f188da0fc3e27f0b0bd1ad322059c380519b0"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def q(values: np.ndarray) -> dict[str, float]:
    return {name: float(np.quantile(values, p)) for name, p in
            (("min", 0), ("p05", .05), ("median", .5), ("p95", .95), ("max", 1))}


def main() -> None:
    if sha256(SOURCE) != EXPECTED_SOURCE_SHA256 or sha256(SRF) != EXPECTED_SRF_SHA256:
        raise ValueError("Source or SRF bytes differ from audited inputs")
    frame = pd.read_csv(SOURCE, sep=";")
    metadata = ("Genotype", "Plant", "Leaf", "Soil", "Gender")
    spectral = [c for c in frame if c not in metadata]
    wavelengths = np.array([float(c.removesuffix("nm")) for c in spectral])
    values = frame[spectral].to_numpy(dtype=float)
    if values.shape != (720, 2151) or not np.isfinite(values).all():
        raise ValueError("Matros shape or values differ from audit")
    groups = frame.groupby(["Genotype", "Soil", "Plant"], dropna=False)
    if len(groups) != 240 or not (groups.size() == 3).all():
        raise ValueError("Matros biological groups differ from audit")

    report = {
        "status": "exploratory_leaf_simulation_not_satellite_detection",
        "source_sha256": EXPECTED_SOURCE_SHA256,
        "srf_sha256": EXPECTED_SRF_SHA256,
        "srf_version": "Sentinel-2 v4.0 2024; scene-specific 2023 SRF unresolved",
        "measurement_count": len(frame),
        "plant_group_count": len(groups),
        "bands": {},
    }
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unknown extension is not supported")
        book = openpyxl.load_workbook(SRF, read_only=True, data_only=True)
        for satellite, sheet in (("S2A", book.worksheets[1]), ("S2B", book.worksheets[2])):
            rows = list(sheet.values)
            headers = list(rows[0])
            axis = np.array([float(row[0]) for row in rows[1:] if isinstance(row[0], (int, float))])
            if np.any(np.diff(axis) <= 0):
                raise ValueError(f"Invalid SRF wavelength axis: {satellite}")
            for band in BANDS:
                index = headers.index(f"{satellite}_SR_AV_{band}")
                response = np.array([float(row[index] or 0) for row in rows[1:] if isinstance(row[0], (int, float))])
                result = integrate_band(wavelengths, values[0], axis, response, min_coverage=.99)
                lo, hi = max(wavelengths[0], axis[0]), min(wavelengths[-1], axis[-1])
                support = (axis > lo) & (axis < hi)
                clipped_axis = np.concatenate(([lo], axis[support], [hi]))
                clipped_response = np.interp(clipped_axis, axis, response)
                weights = float(np.trapezoid(clipped_response, clipped_axis))
                simulated = np.array([
                    float(np.trapezoid(np.interp(clipped_axis, wavelengths, spectrum)
                                       * clipped_response, clipped_axis) / weights)
                    for spectrum in values
                ])
                group_means = pd.Series(simulated).groupby(
                    [frame[c] for c in ("Genotype", "Soil", "Plant")]
                ).mean().to_numpy()
                report["bands"][f"{satellite}_{band}"] = {
                    "response_coverage": result.response_coverage,
                    "leaf_reflectance_quantiles": q(simulated),
                    "plant_mean_quantiles": q(group_means),
                }
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if OUTPUT.exists() and OUTPUT.read_text(encoding="utf-8") != payload:
        raise ValueError(f"Existing output differs: {OUTPUT}")
    if not OUTPUT.exists():
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(payload, encoding="utf-8")
    print(f"{OUTPUT}: {len(report['bands'])} simulated band profiles")


if __name__ == "__main__":
    main()
