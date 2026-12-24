"""Exploratory WV-3 VNIR leaf-library comparison and similarity utilities.

This module harmonizes Matros Cannabis and Montesinho non-Cannabis leaf
spectra to the same provisional WV-3 VNIR response curves. It is a cross-study
leaf-level experiment, not a validated satellite detector.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src.spectral.srf import integrate_band

ROOT = Path(__file__).resolve().parents[2]
MATROS_BANDS = ROOT / "experiments/spectral/audit-results/matros_worldview_fasat_leaf_bands_2026-12-16_v2.csv"
MATROS_MANIFEST = ROOT / "experiments/spectral/audit-results/matros_worldview_fasat_leaf_bands_2026-12-16_v2.json"
MATROS_SOURCE = ROOT / "Biblioteca Espectral/SI_Matros_et_al_Hyperspectral_Cannabis_RawData.csv"
MONTESINHO_ZIP = ROOT / "experiments/spectral/external_sources/montesinho_v2_spectrum.zip"
OUTPUT_DIR = ROOT / "experiments/spectral/audit-results"
DATASET_OUT = OUTPUT_DIR / "matros_montesinho_wv3_vnir8_leaf_dataset_2026-12-24.csv"
REPORT_OUT = OUTPUT_DIR / "matros_montesinho_wv3_vnir8_exploratory_2026-12-24.json"
REPORT_MD_OUT = ROOT / "docs/research/RESULTADO_EXPLORATORIO_WV3_CANNABIS_MONTESINHO_2026-12-24.md"

EXPECTED_MATROS_SHA256 = "f7c19c222561226442b0f9ffaecdac8a83bc3bf849349dd73dbf68b62e04e708"
EXPECTED_MONTESINHO_SHA256 = "f93a64c38c3ed8aba3712a22d48cbd5ca73c67bb468e61eaf4bac35eaf660bd2"
EXPECTED_WV3_SRF_SHA256 = "ab4b095eb8cbaa2b02436770573126cdf72cca2eec46f11b21698f42a1b29eb9"
WV3_SRF_URL = "https://apollomapping.com/image_downloads/WV3_VNIR_SWIR_response.xlsx"
WV3_VNIR_BANDS = (
    "WV3_Coastal",
    "WV3_Blue",
    "WV3_Green",
    "WV3_Yellow",
    "WV3_Red",
    "WV3_RedEdge",
    "WV3_NIR1",
    "WV3_NIR2",
)
TIFF_BAND_LIST = (6, 2, 3, 7, 4, 8, 5, 9)
WV3_MATROS_COLUMNS = (
    "WV3_Apollo_Coastal",
    "WV3_Apollo_Blue",
    "WV3_Apollo_Green",
    "WV3_Apollo_Yellow",
    "WV3_Apollo_Red",
    "WV3_Apollo_RedEdge",
    "WV3_Apollo_NIR1",
    "WV3_Apollo_NIR2",
)
MONTESINHO_TAXA = {
    "AcaDea": "Acacia dealbata",
    "AlnGlu": "Alnus glutinosa",
    "ArbUne": "Arbutus unedo",
    "CastSat": "Castanea sativa",
    "CistLad": "Cistus ladanifer",
    "CratMon": "Crataegus monogyna",
    "CytiMul": "Cytisus multiflorus",
    "DactGlo": "Dactylis glomerata",
    "EriArb": "Erica arborea",
    "FranAln": "Frangula alnus",
    "FraxAng": "Fraxinus angustifolia",
    "GenFal": "Genista falcata",
    "QuerPyr": "Quercus pyrenaica",
    "QuerRot": "Quercus rotundifolia",
    "TrifRep": "Trifolium repens",
}
MATROS_METADATA = {"Genotype", "Plant", "Leaf", "Soil", "Gender"}


def spectral_angle_degrees(first: np.ndarray, second: np.ndarray) -> float:
    """Return the spectral angle in degrees; reject unusable vectors."""
    a = np.asarray(first, dtype=np.float64)
    b = np.asarray(second, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape:
        raise ValueError("Spectral-angle inputs must be aligned one-dimensional vectors")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Spectral-angle inputs must be finite")
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        raise ValueError("Spectral-angle inputs cannot be zero vectors")
    cosine = float(np.dot(a, b) / (norm_a * norm_b))
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def _spectral_angles(vectors: np.ndarray, reference: np.ndarray) -> np.ndarray:
    values = np.asarray(vectors, dtype=np.float64)
    template = np.asarray(reference, dtype=np.float64)
    if values.ndim != 2 or values.shape[1:] != template.shape:
        raise ValueError("Spectra and template must have matching feature dimensions")
    if not np.isfinite(values).all() or not np.isfinite(template).all():
        raise ValueError("Spectra and template must contain finite values")
    norms = np.linalg.norm(values, axis=1)
    template_norm = float(np.linalg.norm(template))
    if np.any(norms == 0.0) or template_norm == 0.0:
        raise ValueError("Spectral-angle inputs cannot contain zero vectors")
    cosine = (values @ template) / (norms * template_norm)
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def _leave_one_group_out_angles(positive: np.ndarray) -> np.ndarray:
    values = np.asarray(positive, dtype=np.float64)
    if values.ndim != 2 or len(values) < 3:
        raise ValueError("At least three positive biological groups are required")
    if not np.isfinite(values).all() or np.any(np.linalg.norm(values, axis=1) == 0.0):
        raise ValueError("Positive spectra must be finite and non-zero")
    return np.asarray(
        [spectral_angle_degrees(row, np.median(np.delete(values, i, axis=0), axis=0))
         for i, row in enumerate(values)],
        dtype=np.float64,
    )


def similarity_summary(
    positive_spectra: np.ndarray,
    negative_spectra: np.ndarray,
    negative_taxa: Iterable[str],
) -> dict[str, Any]:
    """Describe overlap against a Cannabis template without calling it F1."""
    positive = np.asarray(positive_spectra, dtype=np.float64)
    negative = np.asarray(negative_spectra, dtype=np.float64)
    taxa = list(negative_taxa)
    if positive.ndim != 2 or negative.ndim != 2 or positive.shape[1] != len(WV3_VNIR_BANDS):
        raise ValueError("Positive and negative data must be matrices of eight WV-3 VNIR bands")
    if negative.shape[1] != positive.shape[1] or len(taxa) != len(negative):
        raise ValueError("Negative spectra, feature width, and taxon labels must align")
    if len(positive) < 3 or len(negative) < 1:
        raise ValueError("At least three positive and one negative group are required")

    loo_angles = _leave_one_group_out_angles(positive)
    template = np.median(positive, axis=0)
    negative_angles = _spectral_angles(negative, template)
    threshold = float(np.quantile(loo_angles, 0.95))
    by_taxon: dict[str, dict[str, float | int]] = {}
    for taxon in sorted(set(taxa)):
        selected = negative_angles[np.asarray(taxa, dtype=object) == taxon]
        by_taxon[taxon] = {
            "leaf_specimen_count": int(len(selected)),
            "angle_median_degrees": float(np.median(selected)),
            "angle_q05_degrees": float(np.quantile(selected, 0.05)),
            "angle_q95_degrees": float(np.quantile(selected, 0.95)),
            "fraction_within_cannabis_loo_q95": float(np.mean(selected <= threshold)),
        }
    return {
        "positive_group_count": int(len(positive)),
        "negative_group_count": int(len(negative)),
        "negative_taxon_count": int(len(by_taxon)),
        "cannabis_template": "componentwise median of Matros plant-group WV-3 VNIR vectors",
        "threshold_degrees": threshold,
        "threshold_kind": "positive leave-one-group-out p95; exploratory",
        "positive_loo_angle_median_degrees": float(np.median(loo_angles)),
        "positive_loo_angle_q95_degrees": float(np.quantile(loo_angles, 0.95)),
        "negative_angle_median_degrees": float(np.median(negative_angles)),
        "negative_fraction_within_threshold": float(np.mean(negative_angles <= threshold)),
        "negative_by_taxon": by_taxon,
        "is_classifier_metric": False,
        "interpretation": (
            "Leaf spectral-shape overlap only. This threshold is not calibrated for canopy pixels, "
            "satellite imagery, or Cannabis detection."
        ),
    }


def _read_montesinho_groups(
    archive_path: Path,
    srf_profiles: dict[str, tuple[np.ndarray, np.ndarray]],
) -> list[dict[str, Any]]:
    per_leaf: dict[str, list[np.ndarray]] = defaultdict(list)
    with zipfile.ZipFile(archive_path) as archive:
        names = sorted(name for name in archive.namelist() if name.lower().endswith(".csv"))
        for name in names:
            parts = Path(name).stem.split("_")
            if len(parts) not in (4, 5) or (len(parts) == 5 and parts[4] not in ("B", "F")):
                raise ValueError(f"Unexpected Montesinho leaf-side identifier: {name}")
            species_code = parts[0]
            if species_code not in MONTESINHO_TAXA:
                raise ValueError(f"No audited taxon mapping for Montesinho code {species_code}")
            leaf_id = "_".join(parts[:4])
            spectrum = np.loadtxt(io.BytesIO(archive.read(name)), skiprows=2)
            if spectrum.shape != (2151, 2) or not np.isfinite(spectrum).all():
                raise ValueError(f"Invalid Montesinho spectrum: {name}")
            axis_nm = spectrum[:, 0]
            reflectance = spectrum[:, 1]
            if np.any(np.diff(axis_nm) <= 0) or np.any(reflectance < 0):
                raise ValueError(f"Invalid wavelength or reflectance values: {name}")
            vector = np.asarray([
                integrate_band(
                    axis_nm,
                    reflectance,
                    srf_axis,
                    response,
                    min_coverage=0.99,
                ).reflectance
                for srf_axis, response in (srf_profiles[band] for band in (
                    "Coastal", "Blue", "Green", "Yellow", "Red", "RedEdge", "NIR1", "NIR2"
                ))
            ], dtype=np.float64)
            per_leaf[leaf_id].append(vector)
    if len(names) != 538 or len(per_leaf) != 313:
        raise ValueError(f"Montesinho inventory changed: {len(names)} spectra, {len(per_leaf)} leaf specimens")

    rows = []
    for leaf_id, sides in sorted(per_leaf.items()):
        if len(sides) not in (1, 2):
            raise ValueError(f"Unexpected number of sides for Montesinho leaf {leaf_id}")
        code = leaf_id.split("_", 1)[0]
        rows.append({
            "source_id": "montesinho_v2",
            "biological_group_id": f"montesinho_v2:{leaf_id}",
            "taxon_code": code,
            "taxon": MONTESINHO_TAXA[code],
            "is_cannabis": 0,
            **dict(zip(WV3_VNIR_BANDS, np.mean(sides, axis=0), strict=True)),
        })
    return rows


def build_leaf_dataset(
    matros_bands_path: Path = MATROS_BANDS,
    matros_manifest_path: Path = MATROS_MANIFEST,
    montesinho_zip_path: Path = MONTESINHO_ZIP,
    srf_payload: bytes | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Create one harmonized row per plant group or Montesinho leaf specimen."""
    from experiments.spectral.simulate_matros_worldview_fasat import (
        WV3_SHA256,
        WV3_URL,
        fetch_verified,
        load_wv3,
    )
    if hashlib.sha256(montesinho_zip_path.read_bytes()).hexdigest() != EXPECTED_MONTESINHO_SHA256:
        raise ValueError("Montesinho ZIP bytes differ from the audited source")
    manifest = json.loads(matros_manifest_path.read_text(encoding="utf-8"))
    if manifest["matros_source"]["sha256"] != EXPECTED_MATROS_SHA256:
        raise ValueError("Matros manifest does not identify the audited source bytes")
    if manifest["worldview3_profile"]["sha256"] != EXPECTED_WV3_SRF_SHA256:
        raise ValueError("Matros WV-3 bands were created with another response source")
    if WV3_SHA256 != EXPECTED_WV3_SRF_SHA256:
        raise ValueError("WV-3 profile pin differs from the audited Matros profile")

    matros_rows = pd.read_csv(matros_bands_path)
    required = {"source_id", "biological_group", *WV3_MATROS_COLUMNS}
    if not required.issubset(matros_rows.columns) or len(matros_rows) != 720:
        raise ValueError("Matros WV-3 table has an unexpected schema or row count")
    if set(matros_rows["source_id"].unique()) != {"matros_2023"}:
        raise ValueError("Unexpected source in Matros WV-3 table")
    matros_groups = matros_rows.groupby("biological_group", sort=True)[list(WV3_MATROS_COLUMNS)].median()
    if len(matros_groups) != 240 or not np.all(matros_rows.groupby("biological_group").size().to_numpy() == 3):
        raise ValueError("Matros plant grouping no longer matches 240 groups of three")
    positive_rows = []
    for group_id, values in matros_groups.iterrows():
        positive_rows.append({
            "source_id": "matros_2023",
            "biological_group_id": f"matros_2023:{group_id.replace('|', ':')}",
            "taxon_code": "Cannabis_sativa",
            "taxon": "Cannabis sativa",
            "is_cannabis": 1,
            **dict(zip(WV3_VNIR_BANDS, values.to_numpy(dtype=float), strict=True)),
        })

    payload = srf_payload if srf_payload is not None else fetch_verified(WV3_URL, WV3_SHA256)
    if hashlib.sha256(payload).hexdigest() != EXPECTED_WV3_SRF_SHA256:
        raise ValueError("WV-3 response workbook bytes differ from the pinned source")
    profiles, _ = load_wv3(payload)
    negative_rows = _read_montesinho_groups(montesinho_zip_path, profiles)
    frame = pd.DataFrame(positive_rows + negative_rows)
    if len(frame) != 553 or frame["biological_group_id"].nunique() != len(frame):
        raise ValueError("Harmonized leaf dataset has an invalid row count or repeated biological group")
    feature_values = frame[list(WV3_VNIR_BANDS)].to_numpy(dtype=float)
    if not np.isfinite(feature_values).all() or np.any(feature_values < 0):
        raise ValueError("Harmonized WV-3 reflectance features must be finite and nonnegative")

    report = {
        "status": "exploratory_cross_study_leaf_spectra_not_satellite_detection",
        "sensor": "WorldView-3 VNIR Multi-8",
        "band_order": list(WV3_VNIR_BANDS),
        "class_definition": {"1": "Cannabis sativa (Matros et al. 2023)", "0": "other plant taxa (Montesinho v2)"},
        "positive_plant_groups": int(len(positive_rows)),
        "negative_leaf_specimens": int(len(negative_rows)),
        "negative_taxa": int(frame.loc[frame.is_cannabis.eq(0), "taxon"].nunique()),
        "negative_counts_by_taxon": {
            str(key): int(value)
            for key, value in frame.loc[frame.is_cannabis.eq(0), "taxon"].value_counts().sort_index().items()
        },
        "source_class_confounded": True,
        "source_class_confounding_note": (
            "All positive groups come from Matros and all negative specimens come from Montesinho. "
            "Any supervised score can measure source, instrument, protocol, or ecology differences."
        ),
        "units": "leaf reflectance integrated over provisional WV-3 VNIR response curves",
        "srf": {
            "source_url": WV3_SRF_URL,
            "sha256": EXPECTED_WV3_SRF_SHA256,
            "status": "third-party provisional; not manufacturer-confirmed",
            "reuse_note": "The workbook's redistribution terms remain unresolved; this internal derived dataset omits the curves.",
        },
        "references": {
            "matros": (
                "Matros et al. (2023), Non-invasive assessment of cultivar and sex of Cannabis sativa L. "
                "by means of hyperspectral measurement, DOI 10.1002/pei3.10116; the measured cultivars "
                "are industrial-hemp cultivars and the library does not encode legal/illegal status."
            ),
            "montesinho": (
                "Pôças et al. (2024), Spectral Library of Plant Species from Montesinho Natural Park, "
                "DOI 10.5281/zenodo.10798148; CC BY 4.0."
            ),
        },
    }
    report["spectral_similarity"] = similarity_summary(
        frame.loc[frame.is_cannabis.eq(1), list(WV3_VNIR_BANDS)].to_numpy(dtype=float),
        frame.loc[frame.is_cannabis.eq(0), list(WV3_VNIR_BANDS)].to_numpy(dtype=float),
        frame.loc[frame.is_cannabis.eq(0), "taxon"].tolist(),
    )
    report["classifier_diagnostic"] = cross_study_classifier_diagnostic(frame)
    return frame, report


def cross_study_classifier_diagnostic(frame: pd.DataFrame) -> dict[str, Any]:
    """Measure whether the constructed two-source leaf table is separable.

    These grouped CV metrics are explicitly invalid as estimates of
    Cannabis-vs-species or satellite detection performance because source and
    class are perfectly confounded.
    """
    from sklearn.base import clone

    x = frame[list(WV3_VNIR_BANDS)].to_numpy(dtype=float)
    y = frame["is_cannabis"].to_numpy(dtype=np.uint8)
    groups = frame["biological_group_id"].to_numpy(dtype=str)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    models = {
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42)
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=1,
        ),
    }
    scores: dict[str, Any] = {}
    for name, estimator in models.items():
        # Keep a clone in each fold; no preprocessing is learned on validation rows.
        probabilities = cross_val_predict(
            clone(estimator), x, y, groups=groups, cv=cv, method="predict_proba", n_jobs=1
        )[:, 1]
        predicted = probabilities >= 0.5
        scores[name] = {
            "folds": 5,
            "threshold": 0.5,
            "f1": float(f1_score(y, predicted, zero_division=0)),
            "precision": float(precision_score(y, predicted, zero_division=0)),
            "recall": float(recall_score(y, predicted, zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
            "roc_auc": float(roc_auc_score(y, probabilities)),
            "average_precision": float(average_precision_score(y, probabilities)),
        }
    return {
        "purpose": "diagnostic only: can the two source libraries be distinguished after WV-3 convolution?",
        "split": "5-fold stratified CV by plant/leaf specimen group",
        "class_prevalence_positive": float(np.mean(y)),
        "valid_for_cannabis_detection": False,
        "reason": "positive class equals Matros source and negative class equals Montesinho source",
        "models": scores,
    }


def _wv3_multi8_band_order(dataset: rasterio.io.DatasetReader) -> None:
    if dataset.count != 8:
        raise ValueError(f"Expected a WV-3 VNIR Multi-8 raster, found {dataset.count} bands")
    description = dataset.tags().get("TIFFTAG_IMAGEDESCRIPTION", "")
    match = re.search(r"bandList\s*=\s*\[([^\]]+)\]", description, flags=re.IGNORECASE | re.DOTALL)
    band_list = tuple(int(value) for value in re.findall(r"\d+", match.group(1))) if match else ()
    if band_list != TIFF_BAND_LIST:
        raise ValueError("TIFF metadata does not confirm the WV-3 VNIR Multi-8 band order")


def write_similarity_rasters(
    source_path: Path,
    angle_path: Path,
    candidate_path: Path,
    cannabis_template: np.ndarray,
    threshold_degrees: float,
) -> None:
    """Write windowed angle and candidate rasters, labeled as exploratory."""
    if angle_path.exists() or candidate_path.exists():
        raise FileExistsError("Refusing to overwrite an existing WV-3 similarity output")
    template = np.asarray(cannabis_template, dtype=np.float64)
    if template.shape != (len(WV3_VNIR_BANDS),) or not np.isfinite(template).all():
        raise ValueError("Cannabis template must be a finite eight-band WV-3 VNIR vector")
    if np.linalg.norm(template) == 0.0 or not np.isfinite(threshold_degrees) or threshold_degrees < 0:
        raise ValueError("Template must be nonzero and threshold must be finite and nonnegative")

    with rasterio.open(source_path) as source:
        _wv3_multi8_band_order(source)
        angle_profile = source.profile.copy()
        angle_profile.update(count=1, dtype="float32", nodata=-9999.0, compress="deflate", predictor=3)
        candidate_profile = source.profile.copy()
        candidate_profile.update(count=1, dtype="uint8", nodata=0, compress="deflate", predictor=1)
        if not angle_profile.get("tiled", False):
            for profile in (angle_profile, candidate_profile):
                profile.pop("blockxsize", None)
                profile.pop("blockysize", None)
        with rasterio.open(angle_path, "w", **angle_profile) as angle_dst, rasterio.open(
            candidate_path, "w", **candidate_profile
        ) as candidate_dst:
            angle_dst.set_band_description(1, "matros_reference_angle_degrees")
            candidate_dst.set_band_description(1, "exploratory_similarity_candidate_mask")
            for key, value in {
                "interpretation": "spectral similarity screen; not a cannabis probability",
                "input_units": "stored input values; verify radiometric calibration before interpretation",
                "wv3_band_order": ",".join(WV3_VNIR_BANDS),
            }.items():
                angle_dst.update_tags(**{key: value})
            candidate_dst.update_tags(
                interpretation="exploratory spectral similarity candidates; not detections",
                threshold_source="Matros positive leave-one-group-out p95; exploratory",
                threshold_degrees=f"{threshold_degrees:.8f}",
                wv3_band_order=",".join(WV3_VNIR_BANDS),
            )
            for _, window in source.block_windows(1):
                cube = source.read(window=window).astype(np.float32, copy=False)
                vectors = np.moveaxis(cube, 0, -1).reshape(-1, 8).astype(np.float64, copy=False)
                valid = np.isfinite(vectors).all(axis=1) & np.any(vectors != 0, axis=1)
                angles = np.full(len(vectors), -9999.0, dtype=np.float32)
                if np.any(valid):
                    angles[valid] = _spectral_angles(vectors[valid], template).astype(np.float32)
                candidates = np.zeros(len(vectors), dtype=np.uint8)
                candidates[valid] = (angles[valid] <= threshold_degrees).astype(np.uint8)
                height = int(window.height)
                width = int(window.width)
                angle_dst.write(angles.reshape(height, width), 1, window=window)
                candidate_dst.write(candidates.reshape(height, width), 1, window=window)


def render_markdown_report(report: dict[str, Any], dataset_path: Path) -> str:
    summary = report["spectral_similarity"]
    diagnostic = report["classifier_diagnostic"]
    by_taxon = summary["negative_by_taxon"]
    lines = [
        "# Comparación foliar Cannabis–Montesinho en bandas WV-3 VNIR",
        "",
        "Actualizado: 2026-12-24. Resultado exploratorio; no es un detector satelital validado.",
        "",
        "## Qué se preparó",
        "",
        f"Dataset reproducible: `{dataset_path.as_posix()}`.",
        "Se integraron 240 grupos de plantas Cannabis de Matros y 313 especímenes foliares de 15 especies no Cannabis de Montesinho a ocho bandas WV-3 VNIR. Se promediaron las tres mediciones de cada grupo Matros y los lados disponibles de cada hoja Montesinho. Cada fila conserva grupo, taxón y fuente; la etiqueta es `is_cannabis` (1 Cannabis, 0 otra especie).",
        "",
        "Orden de bandas: Coastal, Blue, Green, Yellow, Red, Red Edge, NIR1, NIR2. Se usaron las respuestas WV-3 de Apollo Mapping ya auditadas en el proyecto; siguen siendo curvas de terceros, provisionales y no confirmadas por el fabricante.",
        "",
        "Las firmas Matros corresponden a cultivares de *Cannabis sativa* estudiados como cáñamo industrial. Sirven como referencia botánica de la especie, pero no etiquetan ni distinguen condición legal/ilegal. La futura clase objetivo debe definirse por presencia botánica confirmada y contexto autorizado, no por esta biblioteca.",
        "",
        "## Separabilidad por ángulo espectral",
        "",
        f"Ángulo leave-one-plant-out Cannabis: mediana {summary['positive_loo_angle_median_degrees']:.2f}°, q95 {summary['positive_loo_angle_q95_degrees']:.2f}°. El q95 ({summary['threshold_degrees']:.2f}°) sirve aquí como umbral descriptivo de semejanza, no como umbral de probabilidad.",
        f"Fracción de hojas negativas dentro del umbral Cannabis: {summary['negative_fraction_within_threshold']:.1%}.",
        "",
        "| Especie comparadora | Hojas | Ángulo mediano | q05–q95 | Fracción dentro del umbral Cannabis |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for taxon, values in sorted(by_taxon.items(), key=lambda item: item[1]["angle_median_degrees"]):
        lines.append(
            f"| {taxon} | {values['leaf_specimen_count']} | {values['angle_median_degrees']:.2f}° | "
            f"{values['angle_q05_degrees']:.2f}–{values['angle_q95_degrees']:.2f}° | "
            f"{values['fraction_within_cannabis_loo_q95']:.1%} |"
        )
    lines += [
        "",
        "## Diagnóstico de clasificador (no válido para detectar Cannabis)",
        "",
        "Se ejecutó CV estratificada de cinco folds agrupada por espécimen con regresión logística y Random Forest. Las métricas describen cuánto separan estos dos conjuntos de laboratorio; no estiman el rendimiento botánico ni satelital, porque todas las etiquetas positivas proceden de Matros y todas las negativas de Montesinho.",
        "",
        "| Modelo | F1 @0,5 | ROC-AUC | Average precision | Balanced accuracy |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for model, scores in diagnostic["models"].items():
        lines.append(
            f"| {model} | {scores['f1']:.3f} | {scores['roc_auc']:.3f} | "
            f"{scores['average_precision']:.3f} | {scores['balanced_accuracy']:.3f} |"
        )
    lines += [
        "",
        "**Interpretación:** aunque estas métricas fueran altas, podrían deberse al sensor de laboratorio, calibración, protocolo, geografía o ecología de cada biblioteca. No deben presentarse como F1 de un detector de Cannabis.",
        "",
        "## Qué sí demuestra y qué falta",
        "",
        "- Sí demuestra que las dos bibliotecas ya se pueden llevar a un espacio común de ocho bandas WV-3 VNIR y comparar por taxón, a nivel de hoja.",
        "- No demuestra que las firmas foliares de Cannabis se distingan de forma general de otras plantas en un dosel o en una imagen WV-3.",
        "- No se han convertido las firmas a una escala radiométrica común con una escena WV-3. El IMD aporta `absCalFactor` y `effectiveBandwidth`, pero Maxar también requiere el juego de `GAIN/OFFSET` aplicable; para reflectancia TOA se añaden irradiancia solar, fecha/distancia Tierra-Sol y elevación solar. Los coeficientes publicados deben cotejarse con el producto y su versión antes de derivar una capa.",
        "- La biblioteca Montesinho es de hojas de un parque en Portugal; sus 15 especies son comparadores, no controles locales de las escenas chilenas.",
        "- El próximo paso para un modelo demostrable es reunir etiquetas de parcelas de la misma escena WV-3, controles locales, y una partición por parcela/sitio reservada. El CSV actual queda listo como referencia y para replicar el análisis, no para cargarlo como dataset operativo de GeoCrop.",
        "",
        "## Reproducibilidad y fuentes",
        "",
        "El JSON acompañante registra hashes, SRF provisional, conteos, taxones, ángulos y diagnóstico. Montesinho: Pôças et al. (2024), [DOI 10.5281/zenodo.10798148](https://doi.org/10.5281/zenodo.10798148), licencia CC BY 4.0. Matros et al. (2023), con cultivares de cáñamo industrial: [DOI 10.1002/pei3.10116](https://doi.org/10.1002/pei3.10116). Para el paso radiométrico WV-3, véase la [nota técnica de calibración de Maxar](https://dg-cms-uploads-production.s3.amazonaws.com/uploads/document/file/207/Radiometric_Use_of_WorldView-3_v2.pdf).",
        "",
        "Para regenerar: `python -m experiments.spectral.wv3_matros_similarity`. El comando rehúsa sobrescribir resultados existentes.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    if DATASET_OUT.exists() or REPORT_OUT.exists() or REPORT_MD_OUT.exists():
        raise FileExistsError("Refusing to overwrite an existing WV-3 exploratory result")
    if hashlib.sha256(MATROS_SOURCE.read_bytes()).hexdigest() != EXPECTED_MATROS_SHA256:
        raise ValueError("Matros raw source bytes differ from the audited input")
    frame, report = build_leaf_dataset()
    dataset_payload = frame.to_csv(index=False, quoting=csv.QUOTE_MINIMAL, lineterminator="\n").encode("utf-8")
    report["dataset"] = {
        "path": DATASET_OUT.relative_to(ROOT).as_posix(),
        "sha256": hashlib.sha256(dataset_payload).hexdigest(),
        "rows": int(len(frame)),
        "features": list(WV3_VNIR_BANDS),
    }
    report_payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    markdown = render_markdown_report(report, DATASET_OUT.relative_to(ROOT))
    DATASET_OUT.write_bytes(dataset_payload)
    REPORT_OUT.write_text(report_payload, encoding="utf-8")
    REPORT_MD_OUT.write_text(markdown, encoding="utf-8")
    print(f"Dataset: {DATASET_OUT} ({len(frame)} biological/leaf groups)")
    print(f"Report: {REPORT_OUT}")
    print(f"Documentation: {REPORT_MD_OUT}")


if __name__ == "__main__":
    main()
