"""Versioned, fail-closed data contract for the isolated cherry/TESSERA study."""

from __future__ import annotations

from datetime import date
from typing import Any, Sequence

import numpy as np
import pandas as pd

TESSERA_DIMENSIONS = 128
TESSERA_FEATURE_NAMES = tuple(f"tessera_{index:03d}" for index in range(TESSERA_DIMENSIONS))
EXPERIMENT_SCHEMA_VERSION = 1
SAMPLE_KEY = "sample_id"
GROUP_KEY = "polygon_id"
TARGET_KEY = "clase"
NON_FEATURE_COLUMNS = {
    ".geo",
    "system:index",
    "especie_original",
    "polygon_id",
    "source_polygon_id",
    "sample_id",
    "longitude",
    "latitude",
}


def validate_embedding_manifest(manifest: dict[str, Any], prediction_cutoff: str | date) -> dict[str, Any]:
    """Validate product identity, representation, nodata and temporal cutoff."""
    if not isinstance(manifest, dict) or manifest.get("schema_version") != EXPERIMENT_SCHEMA_VERSION:
        raise ValueError("El manifiesto TESSERA debe declarar schema_version=1")
    required_nonempty = (
        "dataset_name",
        "dataset_version",
        "dataset_variant",
        "geotessera_version",
        "source_url",
        "value_dtype",
        "value_representation",
        "nodata_policy",
        "temporal_aggregation",
        "window_start",
        "window_end",
    )
    for field in required_nonempty:
        if not isinstance(manifest.get(field), str) or not manifest[field].strip():
            raise ValueError(f"El manifiesto TESSERA requiere '{field}'")
    if manifest.get("dimension_count") != TESSERA_DIMENSIONS:
        raise ValueError("El manifiesto debe declarar exactamente 128 dimensiones TESSERA")
    if (manifest["dataset_version"] != "1.1" or manifest["dataset_variant"] != "dclimate"
            or manifest["dataset_name"] != "1.1-dclimate"):
        raise ValueError("Este contrato experimental requiere el producto TESSERA 1.1-dclimate")
    if manifest.get("resolution_meters") != 10:
        raise ValueError("El manifiesto debe declarar resolución TESSERA de 10 m")
    if manifest["value_dtype"] != "float32" or manifest["value_representation"] != "dequantized":
        raise ValueError("El comparador requiere embeddings float32 dequantizados")
    if manifest["nodata_policy"] != "exclude_nonfinite_samples":
        raise ValueError("El manifiesto debe declarar nodata_policy='exclude_nonfinite_samples'")
    count_fields = ("sample_count", "requested_sample_count", "nodata_rejected_sample_count")
    counts: dict[str, int] = {}
    for field in count_fields:
        value = manifest.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"El manifiesto requiere un entero no negativo en '{field}'")
        counts[field] = value
    if counts["sample_count"] < 1:
        raise ValueError("El manifiesto no contiene muestras TESSERA válidas")
    if counts["requested_sample_count"] != counts["sample_count"] + counts["nodata_rejected_sample_count"]:
        raise ValueError("Los conteos de muestras solicitadas, válidas y nodata no coinciden")
    if manifest["temporal_aggregation"] != "annual":
        raise ValueError("El contrato TESSERA requiere agregación temporal anual")
    try:
        window_start = date.fromisoformat(manifest["window_start"])
        window_end = date.fromisoformat(manifest["window_end"])
        cutoff = prediction_cutoff if isinstance(prediction_cutoff, date) else date.fromisoformat(prediction_cutoff)
    except (TypeError, ValueError) as exc:
        raise ValueError("Las fechas de ventana y corte deben usar ISO YYYY-MM-DD") from exc
    try:
        embedding_year = int(manifest.get("embedding_year"))
    except (TypeError, ValueError) as exc:
        raise ValueError("El manifiesto requiere embedding_year entre 2017 y 2025") from exc
    expected_start = date(embedding_year, 1, 1) if 2017 <= embedding_year <= 2025 else None
    expected_end = date(embedding_year, 12, 31) if 2017 <= embedding_year <= 2025 else None
    if window_start != expected_start or window_end != expected_end:
        raise ValueError("La ventana declarada debe ser el año calendario completo del embedding anual TESSERA")
    if window_end > cutoff:
        raise ValueError("La ventana TESSERA termina después del corte temporal de predicción")
    result = dict(manifest)
    result["window_start"] = window_start.isoformat()
    result["window_end"] = window_end.isoformat()
    result["prediction_cutoff"] = cutoff.isoformat()
    result["embedding_year"] = embedding_year
    return result


def align_embedding_samples(
    samples: pd.DataFrame,
    embeddings: pd.DataFrame,
    *,
    manifest: dict[str, Any],
    prediction_cutoff: str | date,
    baseline_feature_names: Sequence[str],
) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    """Join point features and Tessera vectors by unique ``sample_id``.

    Returns the exact matched cohort and an explicit coverage summary. No row
    order fallback, imputation, or silent treatment of nodata is permitted.
    """
    validated_manifest = validate_embedding_manifest(manifest, prediction_cutoff)
    for name, frame in (("dataset GEE", samples), ("embeddings TESSERA", embeddings)):
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            raise ValueError(f"El {name} está vacío o no es una tabla")
        if SAMPLE_KEY not in frame.columns:
            raise ValueError(f"El {name} requiere la columna '{SAMPLE_KEY}'")

    for required in (GROUP_KEY, TARGET_KEY):
        if required not in samples.columns:
            raise ValueError(f"El dataset GEE requiere la columna '{required}'")

    def normalize_keys(frame: pd.DataFrame, label: str) -> pd.Series:
        values = frame[SAMPLE_KEY].astype("string").str.strip()
        if values.isna().any() or values.eq("").any():
            raise ValueError(f"El {label} contiene sample_id vacío")
        if values.duplicated().any():
            raise ValueError(f"El {label} contiene sample_id duplicado")
        return values

    sample_keys = normalize_keys(samples, "dataset GEE")
    embedding_keys = normalize_keys(embeddings, "dataset TESSERA")
    if validated_manifest["sample_count"] != len(embeddings):
        raise ValueError("El sample_count del manifiesto no coincide con las filas de embeddings")
    missing_embeddings = sorted(set(sample_keys) - set(embedding_keys))
    extra_embeddings = sorted(set(embedding_keys) - set(sample_keys))
    matched_keys = set(sample_keys).intersection(embedding_keys)
    if not matched_keys:
        raise ValueError("No hay sample_id compartidos entre el CSV GEE y los embeddings")

    baseline_features = [str(column).strip() for column in baseline_feature_names]
    if not baseline_features or any(not name for name in baseline_features):
        raise ValueError("Declara explícitamente las features Sentinel de la cohorte")
    if len(set(baseline_features)) != len(baseline_features):
        raise ValueError("La lista explícita de features Sentinel contiene nombres duplicados")
    forbidden = sorted(set(baseline_features) & (NON_FEATURE_COLUMNS | {TARGET_KEY}))
    if forbidden:
        raise ValueError(f"La lista Sentinel incluye columnas de metadata/etiqueta: {forbidden[:5]}")
    absent_baseline = [name for name in baseline_features if name not in samples.columns]
    if absent_baseline:
        raise ValueError(f"Faltan features Sentinel declaradas: {absent_baseline[:5]}")
    nonnumeric_baseline = [
        name for name in baseline_features if not pd.api.types.is_numeric_dtype(samples[name])
    ]
    if nonnumeric_baseline:
        raise ValueError(f"Las features Sentinel deben ser numéricas: {nonnumeric_baseline[:5]}")
    absent_features = [name for name in TESSERA_FEATURE_NAMES if name not in embeddings.columns]
    if absent_features:
        raise ValueError(f"Faltan dimensiones TESSERA ({len(absent_features)} de 128)")

    selected_samples = samples.copy()
    selected_samples[SAMPLE_KEY] = sample_keys
    sample_labels = pd.to_numeric(selected_samples[TARGET_KEY], errors="coerce").to_numpy(dtype="float64")
    if not np.isfinite(sample_labels).all() or not set(np.unique(sample_labels)).issubset({0.0, 1.0}):
        raise ValueError("La etiqueta 'clase' debe contener exclusivamente valores 0 o 1")
    selected_embeddings = embeddings[[SAMPLE_KEY, *TESSERA_FEATURE_NAMES]].copy()
    selected_embeddings[SAMPLE_KEY] = embedding_keys
    matrix = selected_embeddings.loc[:, TESSERA_FEATURE_NAMES].apply(pd.to_numeric, errors="coerce").to_numpy(dtype="float64")
    if matrix.shape[1] != TESSERA_DIMENSIONS or not np.isfinite(matrix).all():
        raise ValueError("Los embeddings TESSERA deben contener 128 valores numéricos finitos por muestra")
    selected_embeddings.loc[:, TESSERA_FEATURE_NAMES] = matrix.astype("float32")

    merged = selected_samples.loc[selected_samples[SAMPLE_KEY].isin(matched_keys)].merge(
        selected_embeddings,
        on=SAMPLE_KEY,
        how="inner",
        validate="one_to_one",
        sort=False,
    )
    labels = pd.to_numeric(merged[TARGET_KEY], errors="coerce").to_numpy(dtype="float64")
    if not np.isfinite(labels).all() or not set(np.unique(labels)).issubset({0.0, 1.0}) or set(np.unique(labels)) != {0.0, 1.0}:
        raise ValueError("La cohorte emparejada debe tener ambas clases binarias en 'clase'")
    groups = merged[GROUP_KEY].astype("string").str.strip()
    if groups.isna().any() or groups.eq("").any():
        raise ValueError("La cohorte emparejada contiene polygon_id vacío")
    merged[TARGET_KEY] = labels.astype("uint8")

    unmatched_mask = ~selected_samples[SAMPLE_KEY].isin(embedding_keys)
    sample_coverage_by_class: dict[str, dict[str, int]] = {}
    for label in (0, 1):
        label_mask = sample_labels == label
        sample_coverage_by_class[str(label)] = {
            "sample_rows": int(np.count_nonzero(label_mask)),
            "matched_rows": int(np.count_nonzero(label_mask & ~unmatched_mask.to_numpy())),
            "samples_without_embeddings": int(np.count_nonzero(label_mask & unmatched_mask.to_numpy())),
        }

    coverage = {
        "sample_rows": int(len(samples)),
        "embedding_rows": int(len(embeddings)),
        "embedding_requested_rows": int(validated_manifest["requested_sample_count"]),
        "embedding_nodata_rejected_rows": int(validated_manifest["nodata_rejected_sample_count"]),
        "matched_rows": int(len(merged)),
        "samples_without_embeddings": int(len(missing_embeddings)),
        "embeddings_without_samples": int(len(extra_embeddings)),
        "sample_coverage_by_class": sample_coverage_by_class,
        "matched_polygon_count": int(merged[GROUP_KEY].nunique()),
        "cohort_rule": "one_to_one_sample_id_intersection",
        "embedding_dataset": validated_manifest["dataset_name"],
        "embedding_window_start": validated_manifest["window_start"],
        "embedding_window_end": validated_manifest["window_end"],
        "prediction_cutoff": validated_manifest["prediction_cutoff"],
        "baseline_feature_count": int(len(baseline_features)),
        "baseline_feature_names": baseline_features,
    }
    return merged, baseline_features, coverage
