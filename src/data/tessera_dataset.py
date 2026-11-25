#!/usr/bin/env python3
"""Create a clean GeoCrop training CSV from GEE point samples and TESSERA.

Coordinates are read locally by GeoTesseraZarr to request public Zarr chunks.
Labels, source CSV rows, and spectral values remain in the isolated worker.
"""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import math
import os
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np


STORE_URL = "https://data.source.coop/tessera/tessera/zarr/v1.1-dclimate"
DATASET_VERSION = "1.1-dclimate"
GEOTESSERA_VERSION = "0.11.1"
YEAR = 2024
DIMENSIONS = 128
SPECTRAL_BANDS = 60
CHUNK_ROWS = 2048
TESSERA_CONTRACT = "cerezo_tessera_v1_1_dclimate_2024_128_v1"
COMBINED_CONTRACT = "cerezo_s2s1_tessera_v1_1_dclimate_2024_188_v1"
TESSERA_NAMES = [f"TESSERA_{index:03d}" for index in range(1, DIMENSIONS + 1)]
META_COLUMNS = {"clase", "especie_original", "polygon_id", ".geo", "system:index"}


def report(progress: float, stage: str) -> None:
    print(
        "GEOCROP_PROGRESS:" + json.dumps(
            {"progress": max(0.0, min(1.0, progress)), "stage": stage},
            ensure_ascii=False,
            separators=(",", ":"),
        ),
        flush=True,
    )


def _point(value: str, row_number: int) -> tuple[float, float]:
    try:
        geometry = json.loads(value)
        if geometry.get("type") != "Point":
            raise ValueError
        lon, lat = map(float, geometry["coordinates"][:2])
    except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
        raise ValueError(f"La fila {row_number} no tiene un punto .geo válido.") from exc
    if not (math.isfinite(lon) and math.isfinite(lat) and -180 <= lon <= 180 and -90 <= lat <= 90):
        raise ValueError(f"La fila {row_number} no contiene coordenadas WGS84 válidas.")
    return lon, lat


def _point_key(point: tuple[float, float]) -> tuple[float, float]:
    # GEE serializes the same sampled pixel coordinate consistently; rounding
    # avoids treating harmless JSON float formatting differences as new pixels.
    return round(point[0], 7), round(point[1], 7)


def _read_header(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), None)
    if not header or len(header) != len(set(header)):
        raise ValueError("El CSV de muestras GEE está vacío o tiene nombres de columna duplicados.")
    missing = {"clase", "especie_original", "polygon_id", ".geo"} - set(header)
    if missing:
        raise ValueError(f"Al CSV de muestras GEE le faltan columnas requeridas: {', '.join(sorted(missing))}.")
    return header


def _coordinate_index(
    path: Path, header: list[str], classification_mode: str
) -> tuple[dict[tuple[float, float], str | set[str]], dict]:
    geo_index, polygon_index = header.index(".geo"), header.index("polygon_id")
    class_index = header.index("clase")
    target_index = class_index if classification_mode == "binary" else header.index("especie_original")
    # Most pixels belong to one polygon: allocate a set only for overlaps.
    polygons_by_point: dict[tuple[float, float], str | set[str]] = {}
    source_class_counts: dict[str, int] = defaultdict(int)
    repeated_within_polygon = 0
    row_count = 0
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        next(reader, None)
        for row_count, row in enumerate(reader, start=1):
            if len(row) != len(header):
                raise ValueError(f"La fila {row_count} del CSV GEE tiene un número inesperado de columnas.")
            point_key = _point_key(_point(row[geo_index], row_count))
            polygon_id = row[polygon_index].strip()
            if classification_mode == "binary":
                try:
                    numeric_label = float(row[class_index])
                except (ValueError, TypeError):
                    numeric_label = float("nan")
                if math.isfinite(numeric_label) and numeric_label in {0.0, 1.0}:
                    source_class_counts[str(int(numeric_label))] += 1
            else:
                label = row[target_index].strip()
                if label:
                    source_class_counts[label] += 1
            if not polygon_id:
                raise ValueError(f"La fila {row_count} no tiene polygon_id; no se puede validar el solapamiento espacial.")
            polygons = polygons_by_point.get(point_key)
            if polygons is None:
                polygons_by_point[point_key] = polygon_id
            elif isinstance(polygons, str):
                if polygons == polygon_id:
                    repeated_within_polygon += 1
                else:
                    polygons_by_point[point_key] = {polygons, polygon_id}
            elif polygon_id in polygons:
                repeated_within_polygon += 1
            else:
                polygons.add(polygon_id)
    if not row_count:
        raise ValueError("Earth Engine no devolvió muestras para construir el dataset.")
    shared_count = 0
    shared_polygon_rows = 0
    for polygons in polygons_by_point.values():
        if isinstance(polygons, set):
            shared_count += 1
            shared_polygon_rows += len(polygons)
    return polygons_by_point, {
        "source_rows": row_count,
        "source_class_counts": dict(source_class_counts),
        "rows_removed_as_within_polygon_duplicates": repeated_within_polygon,
        "shared_pixel_coordinates_removed": shared_count,
        "rows_removed_for_cross_polygon_pixel_sharing": shared_polygon_rows,
    }


def build_dataset(
    source_path: Path,
    output_path: Path,
    *,
    feature_contract: str,
    year: int,
    allow_public_lookup: bool,
    scratch_root: Path,
    classification_mode: str = "binary",
) -> dict:
    if feature_contract not in {TESSERA_CONTRACT, COMBINED_CONTRACT}:
        raise ValueError("El contrato TESSERA solicitado no está habilitado.")
    if classification_mode not in {"binary", "multiclass"}:
        raise ValueError("El modo de clasificación solicitado no es compatible.")
    if year != YEAR:
        raise ValueError(f"Este piloto está fijado al año {YEAR}; el año de los embeddings no se puede cambiar.")
    if not allow_public_lookup:
        raise ValueError("Se requiere consentimiento para consultar los bloques geográficos del catálogo público TESSERA.")
    installed_version = importlib.metadata.version("geotessera")
    if installed_version != GEOTESSERA_VERSION:
        raise RuntimeError(f"Se requiere geotessera=={GEOTESSERA_VERSION}; se encontró {installed_version}.")
    if source_path.is_symlink() or not source_path.is_file():
        raise ValueError("No está disponible el CSV temporal de muestras GEE.")
    header = _read_header(source_path)
    spectral_names = [column for column in header if column not in META_COLUMNS]
    if feature_contract == COMBINED_CONTRACT and len(spectral_names) != SPECTRAL_BANDS:
        raise ValueError(f"El perfil combinado requiere exactamente {SPECTRAL_BANDS} bandas Sentinel; recibió {len(spectral_names)}.")

    report(0.04, "Revisando puntos duplicados y polígonos solapados")
    polygons_by_point, cleaning = _coordinate_index(source_path, header, classification_mode)
    if feature_contract == TESSERA_CONTRACT:
        feature_names = TESSERA_NAMES
    else:
        feature_names = spectral_names + TESSERA_NAMES

    from geotessera import GeoTesseraZarr

    scratch_root.mkdir(parents=True, exist_ok=True)
    store = GeoTesseraZarr(
        store_url=STORE_URL,
        cache_dir=scratch_root / "zarr-cache",
        cache_max_size=1024 * 1024 * 1024,
    )
    if YEAR not in store.years or store.n_bands != DIMENSIONS:
        raise RuntimeError("La fuente pública no coincide con TESSERA v1.1/dClimate 2024 de 128 dimensiones.")

    geo_index, polygon_index = header.index(".geo"), header.index("polygon_id")
    class_index = header.index("clase")
    species_index = header.index("especie_original")
    spectral_indexes = [header.index(name) for name in spectral_names]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.partial")
    temporary.unlink(missing_ok=True)
    retained = 0
    dropped_shared = 0
    dropped_nonfinite_embedding_by_class: dict[str, int] = defaultdict(int)
    dropped_invalid_spectral_by_class: dict[str, int] = defaultdict(int)
    class_counts: dict[str, int] = defaultdict(int)
    class_polygons: dict[str, set[str]] = defaultdict(set)
    point_chunk: list[tuple[float, float]] = []
    row_chunk: list[list[str]] = []
    with temporary.open("w", encoding="utf-8", newline="") as out_stream:
        writer = csv.writer(out_stream)
        writer.writerow(feature_names + ["clase", "especie_original", "polygon_id"])

        def flush_chunk() -> None:
            nonlocal retained
            if not row_chunk:
                return
            embeddings = np.asarray(store.sample_points(point_chunk, year=YEAR, progress=False), dtype=np.float32)
            if embeddings.shape != (len(row_chunk), DIMENSIONS):
                raise RuntimeError(f"TESSERA devolvió una forma {embeddings.shape}; se esperaba ({len(row_chunk)}, {DIMENSIONS}).")
            for row, vector in zip(row_chunk, embeddings):
                if classification_mode == "binary":
                    try:
                        numeric_label = float(row[class_index])
                    except (ValueError, TypeError):
                        continue
                    if not math.isfinite(numeric_label) or numeric_label not in {0.0, 1.0}:
                        continue
                    label = str(int(numeric_label))
                    binary_label = label
                else:
                    label = row[species_index].strip()
                    if not label:
                        continue
                    try:
                        numeric_label = float(row[class_index])
                    except (ValueError, TypeError):
                        continue
                    if not math.isfinite(numeric_label) or numeric_label not in {0.0, 1.0}:
                        continue
                    binary_label = str(int(numeric_label))
                if not np.isfinite(vector).all():
                    dropped_nonfinite_embedding_by_class[label] += 1
                    continue
                if feature_contract == COMBINED_CONTRACT:
                    spectral_values = []
                    for index in spectral_indexes:
                        try:
                            value = float(row[index])
                        except (ValueError, TypeError):
                            spectral_values = []
                            break
                        if not math.isfinite(value) or math.isclose(value, -9999.0, abs_tol=0.01):
                            spectral_values = []
                            break
                        spectral_values.append(value)
                    if len(spectral_values) != SPECTRAL_BANDS:
                        dropped_invalid_spectral_by_class[label] += 1
                        continue
                else:
                    spectral_values = []
                species = row[species_index].strip()
                polygon = row[polygon_index].strip()
                if not species or not polygon or (classification_mode == "multiclass" and label != species):
                    continue
                writer.writerow(spectral_values + vector.tolist() + [binary_label, species, polygon])
                class_counts[label] += 1
                class_polygons[label].add(polygon)
                retained += 1
            point_chunk.clear()
            row_chunk.clear()

        with source_path.open("r", encoding="utf-8-sig", newline="") as source_stream:
            reader = csv.reader(source_stream)
            next(reader, None)
            for row_number, row in enumerate(reader, start=1):
                point = _point(row[geo_index], row_number)
                key = _point_key(point)
                polygons = polygons_by_point.get(key)
                if isinstance(polygons, set):
                    dropped_shared += 1
                    continue
                if polygons is None:
                    continue
                # Consume the first row before validating labels or embeddings,
                # preserving the original first-duplicate-wins behavior.
                del polygons_by_point[key]
                point_chunk.append(point)
                row_chunk.append(row)
                if len(row_chunk) >= CHUNK_ROWS:
                    flush_chunk()
                    report(0.1 + 0.8 * (row_number / max(cleaning["source_rows"], 1)), f"Consultando embeddings TESSERA · {row_number}/{cleaning['source_rows']} muestras")
            flush_chunk()
        out_stream.flush()
        os.fsync(out_stream.fileno())

    valid_class_set = len(class_counts) >= 2 if classification_mode == "multiclass" else len(class_counts) == 2 and min(class_counts.values(), default=0) >= 1
    if not valid_class_set:
        temporary.unlink(missing_ok=True)
        source_counts = cleaning["source_class_counts"]
        if classification_mode == "multiclass":
            summary = ", ".join(f"{label}: {count}" for label, count in sorted(class_counts.items())) or "ninguna"
            raise ValueError(
                "Después de consultar TESSERA quedaron menos de dos especies con muestras válidas. "
                f"Entrada por especie: {cleaning['source_class_counts']}; retenidas: {summary}; "
                f"sin embedding finito: {dict(dropped_nonfinite_embedding_by_class)}; "
                f"Sentinel inválido: {dict(dropped_invalid_spectral_by_class)}; "
                f"píxeles compartidos eliminados={cleaning['rows_removed_for_cross_polygon_pixel_sharing']}. "
                "Revisa las etiquetas y la cobertura; el entrenamiento exigirá al menos tres polígonos por especie."
            )
        raise ValueError(
            "Después de consultar TESSERA no quedaron muestras válidas de ambas clases. "
            f"Entrada GEE: clase 0={source_counts.get('0', 0)}, clase 1={source_counts.get('1', 0)}; "
            f"retenidas: clase 0={class_counts.get('0', 0)}, clase 1={class_counts.get('1', 0)}; "
            f"sin embedding finito: clase 0={dropped_nonfinite_embedding_by_class.get('0', 0)}, "
            f"clase 1={dropped_nonfinite_embedding_by_class.get('1', 0)}; "
            f"Sentinel inválido: clase 0={dropped_invalid_spectral_by_class.get('0', 0)}, "
            f"clase 1={dropped_invalid_spectral_by_class.get('1', 0)}; "
            f"píxeles compartidos eliminados={cleaning['rows_removed_for_cross_polygon_pixel_sharing']}. "
            "Revisa que la fuente incluya CEREZO y otras especies, y que ambas tengan cobertura válida."
        )
    os.replace(temporary, output_path)
    summary = {
        "source": "google-earth-engine",
        "feature_contract": feature_contract,
        "feature_names": feature_names,
        "feature_count": len(feature_names),
        "classification_mode": classification_mode,
        "target_column": "clase" if classification_mode == "binary" else "especie_original",
        "class_names": sorted(class_counts),
        "dataset_version": DATASET_VERSION,
        "store_url": STORE_URL,
        "year": YEAR,
        "geotessera_version": installed_version,
        "rows": retained,
        "class_distribution": dict(class_counts),
        "cleaning": {
            **cleaning,
            "rows_removed_as_within_polygon_duplicates": cleaning["rows_removed_as_within_polygon_duplicates"],
            "rows_removed_for_cross_polygon_pixel_sharing": dropped_shared,
            "rows_retained": retained,
        },
        "distinct_polygons_by_class": {label: len(polygons) for label, polygons in class_polygons.items()},
        "coordinate_privacy": "Coordinates remain inside the worker and are used to select public Zarr chunks. The public store may infer the accessed geographic chunks from HTTP requests; labels, spectral values, source CSV, and asset/file names are not uploaded.",
    }
    report(1.0, "Dataset TESSERA generado y validado")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-csv", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--feature-contract", required=True, choices=[TESSERA_CONTRACT, COMBINED_CONTRACT])
    parser.add_argument("--year", type=int, default=YEAR)
    parser.add_argument("--classification-mode", choices=["binary", "multiclass"], default="binary")
    parser.add_argument("--scratch-root", type=Path, required=True)
    parser.add_argument("--allow-public-lookup", action="store_true")
    args = parser.parse_args()
    summary = build_dataset(
        args.source_csv,
        args.output_csv,
        feature_contract=args.feature_contract,
        year=args.year,
        classification_mode=args.classification_mode,
        allow_public_lookup=args.allow_public_lookup,
        scratch_root=args.scratch_root,
    )
    print("GEOCROP_RESULT:" + json.dumps(summary, ensure_ascii=False, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
