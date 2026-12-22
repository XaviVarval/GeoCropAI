"""Exploratory Matros leaf-signature convolution for WV-2/3 and FASat/NAOMI.

The WorldView-2 profile is a third-party estimate. FASat profiles come from
SVO and cite Mattar et al. The WV-3 workbook is third-party hosted and has
unresolved redistribution terms. Outputs are leaf-band spectra, not satellite
observations or a Cannabis detector.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SOURCE = ROOT / "Biblioteca Espectral/SI_Matros_et_al_Hyperspectral_Cannabis_RawData.csv"
CSV_OUT = ROOT / "experiments/spectral/audit-results/matros_worldview_fasat_leaf_bands_2026-12-16_v2.csv"
JSON_OUT = ROOT / "experiments/spectral/audit-results/matros_worldview_fasat_leaf_bands_2026-12-16_v2.json"

EXPECTED_SOURCE_SHA256 = "f7c19c222561226442b0f9ffaecdac8a83bc3bf849349dd73dbf68b62e04e708"
WV2_URL = (
    "https://wp-cdn.apollomapping.com/web_assets/user_uploads/2011/10/14124816/"
    "QB02_WV01_WV02_Spectral_Response_Final_Correct_Jan292013.xlsx"
)
WV2_SHA256 = "ac376e045e37e9e50eb5dd3b01c74598b130345af0c6b1be559652283f83f5f9"
WV3_URL = "https://apollomapping.com/image_downloads/WV3_VNIR_SWIR_response.xlsx"
WV3_SHA256 = "ab4b095eb8cbaa2b02436770573126cdf72cca2eec46f11b21698f42a1b29eb9"
WV3_HEADERS = (
    "nm/Band", "Pan", "Coastal (MS7)", "Blue (MS4)", "Green (MS3)",
    "Yellow (MS6)", "Red (MS2)", "Red Edge (MS5)", "NIR1 (MS1)",
    "NIR2 (MS8)", "SWIR1", "SWIR2", "SWIR3", "SWIR4", "SWIR5",
    "SWIR6", "SWIR7", "SWIR8",
)
WV3_BAND_LABELS = {
    "Pan": "Pan",
    "Coastal (MS7)": "Coastal",
    "Blue (MS4)": "Blue",
    "Green (MS3)": "Green",
    "Yellow (MS6)": "Yellow",
    "Red (MS2)": "Red",
    "Red Edge (MS5)": "RedEdge",
    "NIR1 (MS1)": "NIR1",
    "NIR2 (MS8)": "NIR2",
    **{f"SWIR{i}": f"SWIR{i}" for i in range(1, 9)},
}
WV3_MAX_NEGATIVE_FRACTION = 0.0002  # Tiny negative workbook artifacts are clipped and recorded.
SVO_BASE = "https://svo2.cab.inta-csic.es/theory/fps/getdata.php"
SVO_SHA256 = {
    "Blue": "c85b9c49940cffb53e48c188a590f703bc04f1aa96f339c5af04771d84eeb580",
    "Green": "2377b997b3ee0edc6ac33b40b273730d4cb028f9e2b456496c83cba303998bee",
    "Red": "7dd8a9f8dc410295fef6a190a9816d2606e664c77ee5cada28593080221a5d59",
    "IRC": "eb41cdb9fa526e254e336a88533360b67c20db6614fef6dee61a2856ebf397ef",
    "Pan": "aa02923dc6911c754adb1713ab80bbe555a67595c300fc546e87252807e14602",
}

# DigitalGlobe's published 5% and 50% band edges. This checks the third-party
# estimate against published summaries; it does not prove exact sensor SRF.
WV2_PUBLISHED_EDGES = {
    "Panchromatic": ((447.2, 807.6), (463.7, 800.6)),
    "Coastal": ((396.0, 458.0), (401.4, 453.2)),
    "Blue": ((441.6, 515.0), (447.5, 508.3)),
    "Green": ((505.5, 586.0), (511.3, 581.1)),
    "Yellow": ((583.6, 631.7), (588.5, 627.0)),
    "Red": ((624.1, 693.5), (629.2, 688.5)),
    "Red Edge": ((698.7, 749.4), (703.8, 743.6)),
    "NIR1": ((764.5, 901.3), (772.4, 890.2)),
    "NIR2": ((856.1, 1042.5), (861.7, 954.2)),
}

METADATA = ("Genotype", "Plant", "Leaf", "Soil", "Gender")
COLOMBIA_RANGE_NM = (410.029, 889.856)
MIN_RESPONSE_COVERAGE = 0.99  # Existing technical default; not a user-approved criterion.


def sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def fetch_verified(url: str, expected_sha256: str) -> bytes:
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    actual = sha256(response.content)
    if actual != expected_sha256:
        raise ValueError(f"Source bytes changed for {url}: {actual}")
    return response.content


def validate_profile(wavelength_nm: np.ndarray, response: np.ndarray, label: str) -> None:
    if wavelength_nm.ndim != 1 or response.ndim != 1 or len(wavelength_nm) != len(response):
        raise ValueError(f"{label}: profile arrays are not aligned one-dimensional vectors")
    if len(wavelength_nm) < 2 or not np.isfinite(wavelength_nm).all() or not np.isfinite(response).all():
        raise ValueError(f"{label}: profile contains too few or non-finite values")
    if np.any(np.diff(wavelength_nm) <= 0) or np.any(response < 0):
        raise ValueError(f"{label}: wavelength axis or response values are invalid")
    peak = float(response.max())
    if not 0.98 <= peak <= 1.02:
        raise ValueError(f"{label}: expected approximately peak-normalized response, got {peak}")


def threshold_edges(axis: np.ndarray, response: np.ndarray, fraction: float) -> tuple[float, float]:
    threshold = float(response.max()) * fraction
    crossings: list[float] = []
    for i in range(len(axis) - 1):
        left, right = float(response[i]), float(response[i + 1])
        if (left - threshold) * (right - threshold) <= 0 and left != right:
            crossings.append(
                float(axis[i] + (threshold - left) * (axis[i + 1] - axis[i]) / (right - left))
            )
    if len(crossings) < 2:
        raise ValueError(f"Could not find both {fraction:.0%} response edges")
    return crossings[0], crossings[-1]


def support_fraction(
    axis: np.ndarray, response: np.ndarray, source_range_nm: tuple[float, float]
) -> float:
    lo = max(float(axis[0]), source_range_nm[0])
    hi = min(float(axis[-1]), source_range_nm[1])
    if lo >= hi:
        return 0.0
    clipped_axis = np.concatenate(([lo], axis[(axis > lo) & (axis < hi)], [hi]))
    clipped_response = np.interp(clipped_axis, axis, response)
    return float(np.trapezoid(clipped_response, clipped_axis) / np.trapezoid(response, axis))


def load_wv2(payload: bytes) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    book = openpyxl.load_workbook(io.BytesIO(payload), read_only=True, data_only=True)
    sheet = book["WV02 Relative Radiance Response"]
    table = list(sheet.iter_rows(values_only=True))
    headers = table[4]
    band_names = [str(name) for name in headers[1:] if name]
    data_rows = [row for row in table[5:] if isinstance(row[0], (int, float))]
    if len(data_rows) != 751:
        raise ValueError(f"Unexpected WV-2 sample count: {len(data_rows)}")

    axis = np.asarray([float(row[0]) * 1000.0 for row in data_rows])
    profiles: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    edge_check: dict[str, Any] = {}
    for column, name in enumerate(band_names, start=1):
        response = np.asarray([float(row[column]) for row in data_rows])
        validate_profile(axis, response, f"WV-2 {name}")
        edges_5 = threshold_edges(axis, response, 0.05)
        edges_50 = threshold_edges(axis, response, 0.50)
        expected_5, expected_50 = WV2_PUBLISHED_EDGES[name]
        max_delta = max(
            abs(edges_5[i] - expected_5[i]) for i in (0, 1)
        ) + max(abs(edges_50[i] - expected_50[i]) for i in (0, 1))
        max_delta /= 2
        if max_delta > 0.10:
            raise ValueError(f"WV-2 {name}: estimate differs from published edges by {max_delta:.3f} nm")
        edge_check[name] = {
            "estimated_5pct_nm": [round(x, 3) for x in edges_5],
            "published_5pct_nm": list(expected_5),
            "estimated_50pct_nm": [round(x, 3) for x in edges_50],
            "published_50pct_nm": list(expected_50),
            "mean_of_5pct_and_50pct_max_edge_deltas_nm": round(max_delta, 4),
        }
        profiles[name] = (axis, response)
    book.close()
    return profiles, edge_check


def load_wv3(payload: bytes) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    book = openpyxl.load_workbook(io.BytesIO(payload), read_only=True, data_only=True)
    sheet = book["Data VNIR SWIR 20131101"]
    table = list(sheet.iter_rows(values_only=True))
    if tuple(table[0][: len(WV3_HEADERS)]) != WV3_HEADERS:
        raise ValueError("Unexpected WV-3 response workbook columns")
    data_rows = [row for row in table[1:] if isinstance(row[0], (int, float))]
    if len(data_rows) != 2101:
        raise ValueError(f"Unexpected WV-3 sample count: {len(data_rows)}")

    axis = np.asarray([float(row[0]) for row in data_rows])
    if axis[0] != 350.0 or axis[-1] != 2450.0 or not np.allclose(np.diff(axis), 1.0):
        raise ValueError("Unexpected WV-3 wavelength grid")

    profiles: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    negative_adjustments: dict[str, Any] = {}
    for column, source_name in enumerate(WV3_HEADERS[1:], start=1):
        raw_response = np.asarray([float(row[column]) for row in data_rows])
        peak = float(raw_response.max())
        negative_count = int(np.count_nonzero(raw_response < 0))
        most_negative_fraction = abs(float(raw_response.min())) / peak
        if most_negative_fraction > WV3_MAX_NEGATIVE_FRACTION:
            raise ValueError(
                f"WV-3 {source_name}: negative response exceeds clipping tolerance "
                f"({most_negative_fraction:.7f} of peak)"
            )
        # The workbook contains tiny negative SWIR artifacts (<0.016% of peak).
        # SRFs must be nonnegative; record the correction rather than silently passing it on.
        response = np.maximum(raw_response, 0.0)
        validate_profile(axis, response, f"WV-3 Apollo {source_name}")
        label = WV3_BAND_LABELS[source_name]
        profiles[label] = (axis, response)
        negative_adjustments[label] = {
            "negative_sample_count": negative_count,
            "minimum_raw_response": float(raw_response.min()),
            "maximum_negative_fraction_of_peak": most_negative_fraction,
            "clipped_to_zero": negative_count > 0,
        }
    book.close()
    return profiles, {
        "sheet": sheet.title,
        "sample_count_per_band": int(len(axis)),
        "wavelength_nm": [float(axis[0]), float(axis[-1])],
        "step_nm": 1.0,
        "band_count": len(profiles),
        "workbook_input_references": [
            "WV3_Standard_Detector+OTU Radiance Response.xlsx",
            "AUX_Normalized_Total_Spectral_Output_20130926T113452.xlsx",
        ],
        "response_adjustments": negative_adjustments,
    }


def load_svo(band: str) -> tuple[np.ndarray, np.ndarray, str, str]:
    url = f"{SVO_BASE}?format=ascii&id=SSOT%2FNAOMI.{band}"
    payload = fetch_verified(url, SVO_SHA256[band])
    table = np.loadtxt(io.StringIO(payload.decode("utf-8")))
    # The SVO ASCII wavelength column is in Angstroms; convert to nanometers.
    axis_nm = table[:, 0] / 10.0
    response = table[:, 1]
    validate_profile(axis_nm, response, f"FASat/NAOMI {band}")
    return axis_nm, response, url, sha256(payload)


def main() -> None:
    for path in (CSV_OUT, JSON_OUT):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing result: {path}")

    source_bytes = SOURCE.read_bytes()
    source_hash = sha256(source_bytes)
    if source_hash != EXPECTED_SOURCE_SHA256:
        raise ValueError(f"Matros source hash changed: {source_hash}")
    frame = pd.read_csv(SOURCE, sep=";")
    spectral_columns = [column for column in frame.columns if column not in METADATA]
    wavelengths = np.asarray([float(column.removesuffix("nm")) for column in spectral_columns])
    spectra = frame[spectral_columns].to_numpy(dtype=float)
    if spectra.shape != (720, 2151) or not np.isfinite(spectra).all():
        raise ValueError(f"Matros source shape or values differ from audit: {spectra.shape}")
    groups = frame.groupby(["Genotype", "Soil", "Plant"], dropna=False)
    if len(groups) != 240 or not (groups.size() == 3).all():
        raise ValueError("Matros biological grouping changed")

    profiles: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    wv2_bytes = fetch_verified(WV2_URL, WV2_SHA256)
    wv2_profiles, wv2_edge_check = load_wv2(wv2_bytes)
    profiles.update({f"WV2_est_{name}": value for name, value in wv2_profiles.items()})
    wv3_bytes = fetch_verified(WV3_URL, WV3_SHA256)
    wv3_profiles, wv3_metadata = load_wv3(wv3_bytes)
    profiles.update({f"WV3_Apollo_{name}": value for name, value in wv3_profiles.items()})

    svo_metadata: dict[str, Any] = {}
    for band in ("Blue", "Green", "Red", "IRC", "Pan"):
        axis, response, url, content_hash = load_svo(band)
        profiles[f"FASat_SVO_{band}"] = (axis, response)
        svo_metadata[band] = {
            "url": url,
            "sha256": content_hash,
            "sample_count": int(len(axis)),
            "wavelength_nm": [float(axis[0]), float(axis[-1])],
            "step_nm_min_max": [
                float(np.diff(axis).min()),
                float(np.diff(axis).max()),
            ],
        }

    from src.spectral.srf import integrate_band

    rows: list[dict[str, Any]] = []
    per_band_coverage: dict[str, float] = {}
    for name, (axis, response) in profiles.items():
        coverage = support_fraction(axis, response, (float(wavelengths[0]), float(wavelengths[-1])))
        per_band_coverage[name] = coverage
        if coverage + 1e-12 < MIN_RESPONSE_COVERAGE:
            raise ValueError(f"Matros support is insufficient for {name}: {coverage:.6f}")

    for index, record in frame.iterrows():
        group_id = f"{record['Genotype']}|{record['Soil']}|{record['Plant']}"
        output: dict[str, Any] = {
            "source_id": "matros_2023",
            "source_row": int(index),
            "biological_group": group_id,
            "split_status": "unassigned",
        }
        output.update({column: record[column] for column in METADATA})
        for band_name, (axis, response) in profiles.items():
            result = integrate_band(
                wavelengths,
                spectra[index],
                axis,
                response,
                min_coverage=MIN_RESPONSE_COVERAGE,
            )
            output[band_name] = result.reflectance
        rows.append(output)

    result_frame = pd.DataFrame(rows)
    band_columns = list(profiles)
    group_medians = result_frame.groupby("biological_group", dropna=False)[band_columns].median()
    summary = {
        band: {
            label: float(np.quantile(values, q))
            for label, q in (("min", 0), ("p05", 0.05), ("median", 0.5), ("p95", 0.95), ("max", 1))
        }
        for band in band_columns
        for values in [group_medians[band].to_numpy()]
    }

    result_frame.to_csv(CSV_OUT, index=False)
    csv_hash = sha256(CSV_OUT.read_bytes())
    manifest = {
        "created_date": date.today().isoformat(),
        "status": "exploratory_leaf_sensor_projection_not_detection_training",
        "interpretation": (
            "720 Matros leaf spectra convolved into WV-2 estimated, WV-3 Apollo-workbook, "
            "and FASat/NAOMI SVO bands. "
            "All source rows remain grouped by biological plant; no train/validation/test split or "
            "negative species are included."
        ),
        "matros_source": {
            "path": "Biblioteca Espectral/SI_Matros_et_al_Hyperspectral_Cannabis_RawData.csv",
            "sha256": source_hash,
            "rows": int(len(frame)),
            "spectral_bands": int(spectra.shape[1]),
            "wavelength_nm": [float(wavelengths[0]), float(wavelengths[-1])],
            "biological_groups": int(len(groups)),
            "measurements_per_group": 3,
        },
        "worldview2_profile": {
            "source_url": WV2_URL,
            "sha256": sha256(wv2_bytes),
            "sheet": "WV02 Relative Radiance Response",
            "rows": 751,
            "wavelength_nm": [350.0, 1100.0],
            "provenance": "Apollo Mapping third-party estimate, not exact/official sensor measurements",
            "source_disclaimer": "The workbook warns estimates may not match the actual sensor exactly.",
            "reuse_license": "No explicit open license verified; source workbook was not stored in the repository.",
            "official_edge_consistency_check": wv2_edge_check,
        },
        "worldview3_profile": {
            "source_url": WV3_URL,
            "sha256": sha256(wv3_bytes),
            **wv3_metadata,
            "provenance": (
                "Apollo Mapping-hosted numerical workbook; workbook references underlying "
                "DigitalGlobe detector/OTU response inputs. This is not an independently "
                "verified manufacturer delivery."
            ),
            "response_description": "Peak-normalized relative spectral response; dimensionless",
            "source_disclaimer": (
                "The manufacturer's WV-3 technical note and Attachment A are primary references; "
                "this Apollo-hosted workbook was used because the direct Attachment A request "
                "was inaccessible from this environment."
            ),
            "reuse_license": "No explicit open license verified; workbook was not stored in the repository.",
            "negative_response_policy": (
                "Negative values up to 0.0002 of peak were clipped to zero and counted per band; "
                "larger negative magnitudes abort processing."
            ),
        },
        "fasat_charlie_profiles": {
            "instrument": "FASat-C / SSOT NAOMI",
            "profiles": svo_metadata,
            "response_type": "normalized relative spectral response; dimensionless",
            "wavelength_input_unit": "Angstrom; converted to nm by dividing by 10",
            "cited_primary_reference": "Mattar et al. 2014, DOI 10.1016/j.isprsjprs.2014.02.017",
            "service_attribution": "SVO Filter Profile Service (Carlos Rodrigo)",
            "reuse_license": "No profile-specific open license verified; profiles were not stored in the repository.",
        },
        "response_support_coverage": {
            "matros_350_2500_nm": per_band_coverage,
            "colombia_410_889_856_nm": {
                name: support_fraction(axis, response, COLOMBIA_RANGE_NM)
                for name, (axis, response) in profiles.items()
            },
            "colombia_caution": (
                "Coverage is wavelength support only. Colombia's numeric scale is not suitable for "
                "absolute-reflectance simulation; this is not a convolution result for that library."
            ),
            "minimum_coverage_used": MIN_RESPONSE_COVERAGE,
            "minimum_coverage_is_provisional": True,
        },
        "group_median_band_quantiles": summary,
        "output": {
            "csv": "experiments/spectral/audit-results/" + CSV_OUT.name,
            "csv_sha256": csv_hash,
            "rows": int(len(result_frame)),
            "biological_groups": int(result_frame["biological_group"].nunique()),
            "band_columns": band_columns,
        },
        "limitations": [
            "This is synthetic leaf reflectance, not surface reflectance or a satellite pixel.",
            "No negative species are present; no Cannabis separability or detection performance is estimated.",
            "Apollo WV-2 curves are estimates with unresolved redistribution terms.",
            "FASat SVO profiles support exploratory convolution, not image radiometric calibration.",
            "Apollo WV-3 values are third-party hosted; redistribution terms are unresolved.",
            "WV-3 SWIR outputs depend on the Apollo workbook response curves and are not independently verified against the inaccessible official numeric attachment.",
        ],
    }
    JSON_OUT.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"csv={CSV_OUT.relative_to(ROOT)} rows={len(result_frame)} sha256={csv_hash}")
    print(f"json={JSON_OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
