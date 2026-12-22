"""Build an immutable, provenance-bound Sentinel + TESSERA dataset package."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from experiments.cherry_tessera.contract import (
    GROUP_KEY,
    SAMPLE_KEY,
    TARGET_KEY,
    TESSERA_FEATURE_NAMES,
    align_embedding_samples,
    validate_embedding_manifest,
)
from src.models.feature_contracts import (
    CHERRY_S2_50,
    CHERRY_S2_50_TESSERA_128,
    CHERRY_S2_S1_60,
    CHERRY_S2_S1_60_TESSERA_128,
    DEFAULT_METADATA_COLUMNS,
    validate_tessera_dataset_manifest,
)


_COMBINED_CONTRACT = {
    CHERRY_S2_50: CHERRY_S2_50_TESSERA_128,
    CHERRY_S2_S1_60: CHERRY_S2_S1_60_TESSERA_128,
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def create_enriched_dataset_package(
    *,
    source_csv: str | Path,
    embeddings_csv: str | Path,
    embedding_manifest_path: str | Path,
    baseline_feature_names: Sequence[str],
    output_zip: str | Path,
    points_per_parcel: int = 25,
    target_column: str = TARGET_KEY,
    group_column: str = GROUP_KEY,
) -> dict[str, Any]:
    """Create ``dataset.csv`` and ``manifest.json`` inside a new ZIP file.

    A parcel is retained only when it has exactly ``points_per_parcel`` source
    samples, every sample has a finite TESSERA vector, all Sentinel values are
    finite, and its binary label is constant. This keeps the three experiment
    arms on a whole-parcel matched cohort.
    """
    source_csv = Path(source_csv)
    embeddings_csv = Path(embeddings_csv)
    embedding_manifest_path = Path(embedding_manifest_path)
    output_zip = Path(output_zip)
    if output_zip.exists():
        raise FileExistsError(f"La salida ya existe; se conserva sin sobrescribir: {output_zip}")
    if isinstance(points_per_parcel, bool) or not isinstance(points_per_parcel, int) or points_per_parcel < 1:
        raise ValueError("points_per_parcel debe ser un entero positivo")
    if not all(path.is_file() for path in (source_csv, embeddings_csv, embedding_manifest_path)):
        raise FileNotFoundError("Se requieren el CSV Sentinel, el CSV TESSERA y su manifiesto")

    baseline_names = [str(name).strip() for name in baseline_feature_names]
    if len(baseline_names) not in (50, 60) or any(not name for name in baseline_names):
        raise ValueError("El contrato base debe declarar exactamente 50 o 60 features Sentinel")
    if len(set(baseline_names)) != len(baseline_names):
        raise ValueError("El contrato base contiene nombres de feature duplicados")
    if set(baseline_names) & set(TESSERA_FEATURE_NAMES):
        raise ValueError("Las features Sentinel no pueden contener dimensiones TESSERA")
    base_contract = CHERRY_S2_50 if len(baseline_names) == 50 else CHERRY_S2_S1_60
    combined_contract = _COMBINED_CONTRACT[base_contract]

    samples = pd.read_csv(source_csv)
    embeddings = pd.read_csv(embeddings_csv)
    try:
        embedding_manifest = json.loads(embedding_manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("No se pudo leer el manifiesto de extracción TESSERA") from exc
    if not isinstance(embedding_manifest, dict):
        raise ValueError("El manifiesto de extracción TESSERA debe ser un objeto JSON")
    validated_embedding = validate_embedding_manifest(
        embedding_manifest,
        prediction_cutoff=embedding_manifest.get("window_end", ""),
    )

    matched, resolved_baseline, coverage = align_embedding_samples(
        samples,
        embeddings,
        manifest=validated_embedding,
        prediction_cutoff=validated_embedding["window_end"],
        baseline_feature_names=baseline_names,
    )
    if resolved_baseline != baseline_names:
        raise ValueError("El orden resuelto de features Sentinel cambió respecto al contrato declarado")
    if group_column != GROUP_KEY or target_column != TARGET_KEY:
        raise ValueError("La versión 1 del paquete requiere polygon_id y clase como columnas de grupo/target")
    if group_column not in samples or target_column not in samples:
        raise ValueError("El CSV Sentinel requiere polygon_id y clase")

    source = samples.copy()
    source[SAMPLE_KEY] = source[SAMPLE_KEY].astype("string").str.strip()
    source[group_column] = source[group_column].astype("string").str.strip()
    if source[group_column].isna().any() or source[group_column].eq("").any():
        raise ValueError("El CSV Sentinel contiene polygon_id vacío")
    if source[SAMPLE_KEY].isna().any() or source[SAMPLE_KEY].eq("").any() or source[SAMPLE_KEY].duplicated().any():
        raise ValueError("El CSV Sentinel requiere sample_id único y no vacío")
    labels = pd.to_numeric(source[target_column], errors="coerce")
    if not np.isfinite(labels.to_numpy(dtype="float64")).all() or not set(labels.unique()).issubset({0, 1}):
        raise ValueError("La columna clase debe contener exclusivamente etiquetas 0 o 1")
    source[target_column] = labels.astype("uint8")

    numeric_sentinel = source[baseline_names].apply(pd.to_numeric, errors="coerce")
    sentinel_finite_by_sample = pd.Series(
        np.isfinite(numeric_sentinel.to_numpy(dtype="float64")).all(axis=1),
        index=source.index,
    )
    source.loc[:, baseline_names] = numeric_sentinel
    matched_ids = set(matched[SAMPLE_KEY].astype(str))
    source["__has_embedding"] = source[SAMPLE_KEY].astype(str).isin(matched_ids)
    source["__finite_sentinel"] = sentinel_finite_by_sample

    complete_parcel_ids: list[str] = []
    excluded_incomplete_count = 0
    for parcel_id, parcel in source.groupby(group_column, sort=False, dropna=False):
        has_expected_points = len(parcel) == points_per_parcel
        has_complete_vectors = bool(parcel["__has_embedding"].all())
        has_complete_sentinel = bool(parcel["__finite_sentinel"].all())
        has_single_label = parcel[target_column].nunique(dropna=False) == 1
        if has_expected_points and has_complete_vectors and has_complete_sentinel and has_single_label:
            complete_parcel_ids.append(str(parcel_id))
        else:
            excluded_incomplete_count += 1
    if not complete_parcel_ids:
        raise ValueError("No queda ninguna parcela completa con Sentinel y TESSERA válidos")

    selected = source.loc[source[group_column].astype(str).isin(complete_parcel_ids)].copy()
    selected = selected.drop(columns=["__has_embedding", "__finite_sentinel"])
    selected = selected.merge(
        matched[[SAMPLE_KEY, *TESSERA_FEATURE_NAMES]],
        on=SAMPLE_KEY,
        how="inner",
        validate="one_to_one",
        sort=False,
    )
    if len(selected) != len(complete_parcel_ids) * points_per_parcel:
        raise ValueError("La unión final no conservó todos los puntos de las parcelas completas")
    if set(selected[target_column].unique()) != {0, 1}:
        raise ValueError("La cohorte completa debe conservar ambas clases para la comparación binaria")

    metadata_names = [name for name in DEFAULT_METADATA_COLUMNS if name in selected.columns]
    metadata_names = [name for name in selected.columns if name in set(metadata_names)]
    output_columns = list(dict.fromkeys([*metadata_names, *baseline_names, *TESSERA_FEATURE_NAMES, target_column]))
    dataset_csv = selected.loc[:, output_columns].to_csv(index=False, float_format="%.9g").encode("utf-8")
    embedding_manifest_for_package = {
        key: value for key, value in validated_embedding.items()
        if key not in {"prediction_cutoff"}
    }
    manifest: dict[str, Any] = {
        "format": "geocropai-cherry-tessera-dataset",
        "schema_version": 1,
        "feature_contract": combined_contract,
        "base_feature_contract": base_contract,
        "feature_names": [*baseline_names, *TESSERA_FEATURE_NAMES],
        "source_csv_sha256": _sha256_file(source_csv),
        "embedding_csv_sha256": _sha256_file(embeddings_csv),
        "combined_csv_sha256": _sha256_bytes(dataset_csv),
        "sample_count": int(len(selected)),
        "source_sample_count": int(len(samples)),
        "complete_parcel_count": int(len(complete_parcel_ids)),
        "excluded_incomplete_parcel_count": int(excluded_incomplete_count),
        "points_per_parcel": int(points_per_parcel),
        "cohort_policy": "retain_complete_parcels_only",
        "class_sample_count": {
            str(label): int(count) for label, count in selected[target_column].value_counts().sort_index().items()
        },
        "coverage_before_parcel_filter": coverage,
        "embedding_manifest": embedding_manifest_for_package,
    }
    validate_tessera_dataset_manifest(manifest, csv_sha256=manifest["combined_csv_sha256"])

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(prefix=f".{output_zip.name}.", suffix=".tmp", dir=output_zip.parent, delete=False) as temp:
            temporary_name = temp.name
        with zipfile.ZipFile(temporary_name, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("dataset.csv", dataset_csv)
            archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"))
        os.rename(temporary_name, output_zip)
        temporary_name = None
    finally:
        if temporary_name and os.path.exists(temporary_name):
            os.unlink(temporary_name)
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    """Create a ZIP package from a Sentinel CSV and its matched embeddings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", required=True, help="CSV Sentinel con sample_id y polygon_id")
    parser.add_argument("--embeddings", required=True, help="CSV de embeddings TESSERA")
    parser.add_argument("--manifest", required=True, help="Manifiesto lateral del CSV TESSERA")
    parser.add_argument("--sentinel-features", required=True, help="JSON con la lista exacta feature_names")
    parser.add_argument("--points-per-parcel", type=int, default=25)
    parser.add_argument("--output", required=True, help="ZIP de salida nuevo; nunca se sobrescribe")
    args = parser.parse_args(argv)
    feature_path = Path(args.sentinel_features)
    try:
        feature_payload = json.loads(feature_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        parser.error(f"No se pudo leer --sentinel-features como JSON: {exc}")
    feature_names = feature_payload.get("feature_names") if isinstance(feature_payload, dict) else None
    if not isinstance(feature_names, list) or not all(isinstance(name, str) for name in feature_names):
        parser.error("--sentinel-features debe contener un arreglo JSON feature_names de strings")
    manifest = create_enriched_dataset_package(
        source_csv=args.samples,
        embeddings_csv=args.embeddings,
        embedding_manifest_path=args.manifest,
        baseline_feature_names=feature_names,
        output_zip=args.output,
        points_per_parcel=args.points_per_parcel,
    )
    print(json.dumps({"output": str(Path(args.output).resolve()), **manifest}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
