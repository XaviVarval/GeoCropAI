"""Fetch point embeddings from the public GeoTessera Zarr store (optional env)."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from experiments.cherry_tessera.contract import TESSERA_DIMENSIONS, TESSERA_FEATURE_NAMES


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(f"{path.name}.tmp")
    if temporary.exists():
        raise FileExistsError(f"Existe un checkpoint temporal sin resolver: {temporary}")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _checkpoint_identity(frame: pd.DataFrame) -> str:
    rows = [
        [str(sample_id), format(float(longitude), ".12g"), format(float(latitude), ".12g")]
        for sample_id, longitude, latitude in frame[["sample_id", "longitude", "latitude"]].itertuples(index=False, name=None)
    ]
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def fetch_point_embeddings(
    sample_manifest: pd.DataFrame,
    *,
    embedding_year: int,
    cache_dir: Path | None = None,
    batch_size: int = 1000,
    checkpoint_dir: Path | None = None,
    client: Any | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Sample exact-coordinate 128-d annual vectors for the GEE sample IDs."""
    required = {"sample_id", "longitude", "latitude"}
    missing = sorted(required - set(sample_manifest.columns))
    if missing:
        raise ValueError(f"La exportación GEE no contiene columnas requeridas: {missing}")
    if batch_size < 1 or not 2017 <= int(embedding_year) <= 2025:
        raise ValueError("batch_size debe ser positivo y embedding_year debe estar entre 2017 y 2025")
    start = date(int(embedding_year), 1, 1)
    end = date(int(embedding_year), 12, 31)

    frame = sample_manifest[["sample_id", "longitude", "latitude"]].copy()
    frame["sample_id"] = frame["sample_id"].astype("string").str.strip()
    if frame["sample_id"].isna().any() or frame["sample_id"].eq("").any() or frame["sample_id"].duplicated().any():
        raise ValueError("La exportación GEE requiere sample_id único y no vacío")
    coordinates = frame[["longitude", "latitude"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype="float64")
    if not np.isfinite(coordinates).all():
        raise ValueError("Las coordenadas GEE deben ser numéricas y finitas")
    longitude, latitude = coordinates[:, 0], coordinates[:, 1]
    if np.any((longitude < -180) | (longitude > 180) | (latitude < -90) | (latitude > 90)):
        raise ValueError("Las coordenadas de la exportación deben estar en WGS84")

    if client is None:
        try:
            from geotessera import GeoTesseraZarr
        except ImportError as exc:
            raise RuntimeError(
                "Instala el extra opcional experiments/cherry_tessera/requirements-geotessera.txt "
                "en un entorno Python 3.12+ aislado."
            ) from exc
        client = GeoTesseraZarr(cache_dir=str(cache_dir) if cache_dir else None)

    checkpoint_config = {
        "schema_version": 1,
        "sample_sha256": _checkpoint_identity(frame),
        "embedding_year": int(embedding_year),
        "batch_size": int(batch_size),
        "sample_count": int(len(frame)),
        "dimension_count": TESSERA_DIMENSIONS,
    }
    checkpoint_run_path: Path | None = None
    if checkpoint_dir is not None:
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_run_path = checkpoint_dir / "run.json"
        if checkpoint_run_path.exists():
            existing_config = json.loads(checkpoint_run_path.read_text(encoding="utf-8"))
            if existing_config != checkpoint_config:
                raise ValueError("El checkpoint no corresponde a esta exportación, año o tamaño de lote")
        else:
            if any(checkpoint_dir.iterdir()):
                raise ValueError("El directorio de checkpoint contiene archivos sin un run.json válido")
            _write_json_atomic(checkpoint_run_path, checkpoint_config)

    arrays: list[np.ndarray] = []
    valid_sample_ids: list[str] = []
    nodata_rejected_count = 0
    points = list(zip(longitude.tolist(), latitude.tolist()))
    total_batches = (len(points) + batch_size - 1) // batch_size
    for start_index in range(0, len(points), batch_size):
        expected = min(batch_size, len(points) - start_index)
        batch_index = start_index // batch_size
        batch_frame = frame.iloc[start_index : start_index + expected]
        batch_ids = batch_frame["sample_id"].astype(str).tolist()
        checkpoint_csv = checkpoint_dir / f"batch_{batch_index:05d}.csv" if checkpoint_dir else None
        checkpoint_meta = checkpoint_dir / f"batch_{batch_index:05d}.json" if checkpoint_dir else None
        if checkpoint_csv is not None and checkpoint_meta is not None:
            partial_csv = checkpoint_csv.with_name(f"{checkpoint_csv.name}.tmp")
            if partial_csv.exists():
                raise ValueError(f"El lote {batch_index} tiene un CSV temporal incompleto; conserva el checkpoint y usa una carpeta nueva")
            meta = None
            if checkpoint_meta.exists():
                if not checkpoint_csv.exists():
                    raise ValueError(f"El checkpoint {checkpoint_meta.name} no tiene su CSV de datos")
                meta = json.loads(checkpoint_meta.read_text(encoding="utf-8"))
                if (
                    meta.get("batch_index") != batch_index
                    or meta.get("requested_ids_sha256") != hashlib.sha256("\n".join(batch_ids).encode("utf-8")).hexdigest()
                    or meta.get("requested_count") != expected
                    or meta.get("csv_sha256") != _sha256_file(checkpoint_csv)
                ):
                    raise ValueError(f"El checkpoint del lote {batch_index} no coincide con la exportación actual")
            elif checkpoint_csv.exists():
                # Recover a crash after the batch CSV was atomically renamed but
                # before its JSON sidecar was committed.
                meta = {
                    "batch_index": batch_index,
                    "requested_ids_sha256": hashlib.sha256("\n".join(batch_ids).encode("utf-8")).hexdigest(),
                    "requested_count": expected,
                }
            if meta is not None:
                cached = pd.read_csv(checkpoint_csv)
                if cached.columns.tolist() != ["sample_id", *TESSERA_FEATURE_NAMES]:
                    raise ValueError(f"El checkpoint del lote {batch_index} no tiene el contrato de columnas esperado")
                cached_ids = cached["sample_id"].astype("string").str.strip()
                if cached_ids.isna().any() or cached_ids.duplicated().any() or not set(cached_ids.astype(str)).issubset(set(batch_ids)):
                    raise ValueError(f"El checkpoint del lote {batch_index} contiene IDs inválidos")
                cached_values = cached.loc[:, TESSERA_FEATURE_NAMES].apply(pd.to_numeric, errors="coerce").to_numpy(dtype="float32")
                cached_nodata = expected - len(cached)
                if not np.isfinite(cached_values).all() or cached_nodata < 0:
                    raise ValueError(f"El checkpoint del lote {batch_index} contiene valores no válidos")
                if meta.get("valid_count", len(cached)) != len(cached) or meta.get("nodata_rejected_count", cached_nodata) != cached_nodata:
                    raise ValueError(f"El checkpoint del lote {batch_index} contiene conteos incoherentes")
                if "csv_sha256" not in meta:
                    meta.update({
                        "valid_count": len(cached),
                        "nodata_rejected_count": cached_nodata,
                        "csv_sha256": _sha256_file(checkpoint_csv),
                    })
                    _write_json_atomic(checkpoint_meta, meta)
                nodata_rejected_count += cached_nodata
                if len(cached):
                    arrays.append(cached_values)
                    valid_sample_ids.extend(cached_ids.astype(str).tolist())
                continue

        values = np.asarray(
            client.sample_points(
                points[start_index : start_index + batch_size],
                year=int(embedding_year),
                cross_zone=False,
                search_px=0,
            ),
            dtype="float32",
        )
        if values.shape != (expected, TESSERA_DIMENSIONS):
            raise ValueError(f"GeoTessera devolvió shape {values.shape}; se esperaba ({expected}, 128)")
        valid_rows = np.isfinite(values).all(axis=1)
        rejected_rows = int(np.count_nonzero(~valid_rows))
        nodata_rejected_count += rejected_rows
        selected_values = values[valid_rows]
        selected_ids = [sample_id for sample_id, is_valid in zip(batch_ids, valid_rows) if is_valid]
        if checkpoint_csv is not None and checkpoint_meta is not None:
            if checkpoint_csv.exists() or checkpoint_meta.exists():
                raise FileExistsError(f"El checkpoint del lote {batch_index} ya existe de forma incompleta")
            partial_csv = checkpoint_csv.with_name(f"{checkpoint_csv.name}.tmp")
            pd.DataFrame(selected_values, columns=TESSERA_FEATURE_NAMES).assign(sample_id=selected_ids)[
                ["sample_id", *TESSERA_FEATURE_NAMES]
            ].to_csv(partial_csv, index=False)
            partial_csv.replace(checkpoint_csv)
            _write_json_atomic(checkpoint_meta, {
                "batch_index": batch_index,
                "requested_ids_sha256": hashlib.sha256("\n".join(batch_ids).encode("utf-8")).hexdigest(),
                "requested_count": expected,
                "valid_count": len(selected_ids),
                "nodata_rejected_count": rejected_rows,
                "csv_sha256": _sha256_file(checkpoint_csv),
            })
        if len(selected_values):
            arrays.append(selected_values)
            valid_sample_ids.extend(selected_ids)
        if checkpoint_dir is not None:
            print(f"TESSERA: checkpoint {batch_index + 1}/{total_batches} listo", flush=True)
    matrix = np.concatenate(arrays, axis=0) if arrays else np.empty((0, TESSERA_DIMENSIONS), dtype="float32")
    output = pd.DataFrame(matrix, columns=TESSERA_FEATURE_NAMES)
    output.insert(0, "sample_id", valid_sample_ids)
    try:
        package_version = version("geotessera")
    except PackageNotFoundError:
        package_version = "injected-client-test"
    raw_dataset = getattr(client, "dataset", "1.1-dclimate")
    dataset_version = getattr(raw_dataset, "version", None)
    dataset_variant = getattr(raw_dataset, "variant", None)
    if isinstance(dataset_version, str) and dataset_version.strip() and isinstance(dataset_variant, str) and dataset_variant.strip():
        dataset_version = dataset_version.strip()
        dataset_variant = dataset_variant.strip()
    else:
        dataset_descriptor = str(raw_dataset or "1.1-dclimate").strip()
        parsed_version, separator, parsed_variant = dataset_descriptor.partition("-")
        if separator and parsed_version and parsed_variant:
            dataset_version, dataset_variant = parsed_version, parsed_variant
        else:
            dataset_version, dataset_variant = "1.1", "dclimate"
    dataset_name = f"{dataset_version}-{dataset_variant}"
    return output, {
        "schema_version": 1,
        "dataset_name": dataset_name,
        "dataset_descriptor": str(raw_dataset),
        "dataset_version": dataset_version,
        "dataset_variant": dataset_variant,
        "geotessera_version": package_version,
        "geotessera_build_version": str(getattr(client, "build_version", "")),
        "source_url": str(
            getattr(
                client,
                "store_url",
                getattr(client, "url", "https://data.source.coop/tessera/tessera/zarr/v1.1-dclimate"),
            )
        ),
        "embedding_year": int(embedding_year),
        "temporal_aggregation": "annual",
        "dimension_count": TESSERA_DIMENSIONS,
        "resolution_meters": 10,
        "value_dtype": "float32",
        "value_representation": "dequantized",
        "nodata_policy": "exclude_nonfinite_samples",
        "nodata_policy_detail": "exact-coordinate values only; no spatial neighbour repair",
        "spatial_neighbour_repair": False,
        "cross_zone_repair": False,
        "window_start": start.isoformat(),
        "window_end": end.isoformat(),
        "sample_count": int(len(output)),
        "requested_sample_count": int(len(frame)),
        "nodata_rejected_sample_count": nodata_rejected_count,
        "coordinate_crs": "EPSG:4326",
        "feature_names": list(TESSERA_FEATURE_NAMES),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extrae embeddings TESSERA para puntos de una exportación GEE")
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path, help="Directorio durable para reanudar lotes completos")
    args = parser.parse_args(argv)
    manifest_path = args.output.with_name(f"{args.output.name}.manifest.json")
    if args.output.exists() or manifest_path.exists():
        raise FileExistsError("La salida CSV o su manifiesto ya existe; elige rutas nuevas")
    embeddings, manifest = fetch_point_embeddings(
        pd.read_csv(args.samples),
        embedding_year=args.year,
        cache_dir=args.cache_dir,
        batch_size=args.batch_size,
        checkpoint_dir=args.checkpoint_dir,
    )
    if embeddings.empty:
        raise ValueError("GeoTessera no devolvió ubicaciones válidas; no se escribió un CSV de embeddings vacío")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    embeddings.to_csv(args.output, index=False)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
