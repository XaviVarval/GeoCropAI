"""Same-scene WV-3 proof of concept from Cannabis Research pixel exports.

This experimental utility is separate from GeoCrop's operational training and
prediction APIs. It requires the exact source GeoTIFF used for annotation,
evaluates with whole polygons held out, then writes an explicitly in-sample
probability map for visual demonstration. It is not a transferable or
calibrated WV-3 detector.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import rasterio
from rasterio.windows import Window
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold


SENSOR_CONTRACT = "worldview3_vnir_multi8_same_scene_v1"
EXPECTED_MAPPING = {"blue": 2, "green": 3, "red": 5, "nir": 7}
CANONICAL_BANDS = ("coastal", "blue", "green", "yellow", "red", "red_edge", "nir1", "nir2")
LABELS = {"otra_especie": 0, "cannabis": 1}
VERIFIED_STATUSES = {"field_confirmed", "reference"}
FEATURE_COLUMN = re.compile(r"^band_(\d+)_.*_stored$")
MAX_ROWS = 1_000_000
WINDOW_SIZE = 512


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fail(message: str) -> None:
    raise ValueError(message)


def _feature_columns(fieldnames: list[str]) -> list[str]:
    indexed: dict[int, str] = {}
    for name in fieldnames:
        match = FEATURE_COLUMN.fullmatch(name)
        if match:
            band = int(match.group(1))
            if band in indexed:
                _fail(f"El CSV tiene columnas duplicadas para la banda {band}.")
            indexed[band] = name
    if sorted(indexed) != list(range(1, 9)):
        _fail("El contrato WV-3 VNIR Multi-8 requiere ocho columnas espectrales, una por banda.")
    return [indexed[index] for index in range(1, 9)]


def _read_pixel_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with Path(path).open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        fieldnames = list(reader.fieldnames or [])
        if "pixel_index" not in fieldnames or "pixel_row" not in fieldnames or "pixel_column" not in fieldnames:
            _fail("El archivo no es un CSV por píxel. En el módulo Cannabis elige «Una fila por píxel» al exportar.")
        feature_columns = _feature_columns(fieldnames)
        required = {
            "sample_id", "layer_id", "source_checksum_sha256", "class_label", "verification_status",
            "sensor", "product_id", "radiometric_unit", "band_mapping_json", *feature_columns,
        }
        missing = sorted(required - set(fieldnames))
        if missing:
            _fail(f"Faltan campos del contrato de investigación: {', '.join(missing)}.")
        rows: list[dict[str, str]] = []
        for row in reader:
            rows.append(row)
            if len(rows) > MAX_ROWS:
                _fail(f"El CSV supera el máximo demostrativo de {MAX_ROWS:,} píxeles.")
    if not rows:
        _fail("El CSV por píxel no contiene muestras.")
    return rows, feature_columns


def _verified_mapping(raw: str) -> bool:
    try:
        mapping = json.loads(raw)
        return isinstance(mapping, dict) and all(
            int(mapping.get(role, -1)) == index for role, index in EXPECTED_MAPPING.items()
        )
    except (TypeError, ValueError, json.JSONDecodeError):
        return False


def _validate_rows(
    rows: list[dict[str, str]], feature_columns: list[str], raster_sha256: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    sensors = {str(row["sensor"]).strip().lower() for row in rows}
    if sensors != {"worldview3"}:
        _fail("Este demostrador acepta solo escenas registradas como WorldView-3.")
    hashes = {str(row["source_checksum_sha256"]).strip() for row in rows}
    if hashes != {raster_sha256}:
        _fail("El CSV y el GeoTIFF no tienen el mismo hash de origen; usa el mismo GeoTIFF que anotaste.")

    for column in ("layer_id", "product_id", "radiometric_unit"):
        values = {str(row[column]).strip() for row in rows}
        if len(values) != 1 or "" in values:
            _fail(f"Las muestras deben compartir un {column} definido para esta prueba de una escena.")
    if any(not _verified_mapping(row["band_mapping_json"]) for row in rows):
        _fail("El mapeo guardado no confirma WV-3 VNIR Multi-8 (azul=2, verde=3, rojo=5, NIR1=7). Revisa la ficha y el sidecar.")

    labels: list[int] = []
    groups: list[str] = []
    features = np.empty((len(rows), 8), dtype=np.float32)
    group_labels: dict[str, int] = {}
    for index, row in enumerate(rows):
        label_name = str(row["class_label"]).strip().lower()
        if label_name not in LABELS:
            _fail("Solo se admiten las etiquetas binarias cannabis y otra_especie; corrige etiquetas sin confirmar.")
        if str(row["verification_status"]).strip().lower() not in VERIFIED_STATUSES:
            _fail("Todas las muestras deben tener verificación field_confirmed o reference.")
        try:
            label = LABELS[label_name]
            values = [float(row[column]) for column in feature_columns]
        except (TypeError, ValueError) as exc:
            raise ValueError("Hay valores espectrales vacíos o no numéricos en el CSV.") from exc
        if not np.isfinite(values).all():
            _fail("Hay valores espectrales NaN o infinitos en el CSV.")
        group = f"{row['layer_id']}:{row['sample_id']}"
        prior_label = group_labels.setdefault(group, label)
        if prior_label != label:
            _fail(f"El polígono {group} mezcla etiquetas; asigna una sola clase a cada polígono.")
        labels.append(label)
        groups.append(group)
        features[index] = values

    y = np.asarray(labels, dtype=np.uint8)
    group_array = np.asarray(groups, dtype=object)
    group_class_counts = {
        name: sum(value == class_id for value in group_labels.values())
        for name, class_id in LABELS.items()
    }
    if any(count < 2 for count in group_class_counts.values()):
        _fail("Se necesitan al menos dos polígonos independientes y verificados por clase para separar la evaluación.")
    if set(group_labels.values()) != {0, 1}:
        _fail("El dataset debe contener muestras verificadas de ambas clases.")

    first = rows[0]
    provenance = {
        "sensor": "worldview3",
        "product_id": str(first["product_id"]).strip(),
        "radiometric_unit": str(first["radiometric_unit"]).strip(),
        "source_checksum_sha256": raster_sha256,
        "layer_id": str(first["layer_id"]).strip(),
        "group_count_by_class": group_class_counts,
        "pixel_rows": len(rows),
        "feature_columns": feature_columns,
    }
    return features, y, group_array, provenance


def _new_model(seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=250,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=seed,
    )


def _polygon_weight(groups: np.ndarray) -> np.ndarray:
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    weights = 1.0 / counts[inverse]
    return weights * (len(weights) / float(weights.sum()))


def _cross_validate_by_polygon(
    features: np.ndarray, labels: np.ndarray, groups: np.ndarray
) -> dict[str, Any]:
    polygon_labels: dict[str, int] = {}
    for group, label in zip(groups, labels):
        polygon_labels[str(group)] = int(label)
    group_counts = [sum(label == class_id for label in polygon_labels.values()) for class_id in (0, 1)]
    splits = min(5, min(group_counts))
    splitter = StratifiedGroupKFold(n_splits=splits, shuffle=True, random_state=42)
    out_of_fold = np.full(len(labels), np.nan, dtype=np.float64)
    weights = _polygon_weight(groups)
    for fold, (train_indexes, test_indexes) in enumerate(splitter.split(features, labels, groups), 1):
        model = _new_model(41 + fold)
        model.fit(features[train_indexes], labels[train_indexes], sample_weight=weights[train_indexes])
        out_of_fold[test_indexes] = model.predict_proba(features[test_indexes])[:, 1]
    if not np.isfinite(out_of_fold).all():
        _fail("La evaluación agrupada no produjo una puntuación para cada píxel de validación.")

    by_polygon: dict[str, list[float]] = {}
    for group, probability in zip(groups, out_of_fold):
        by_polygon.setdefault(str(group), []).append(float(probability))
    ordered_groups = sorted(by_polygon)
    polygon_y = np.asarray([polygon_labels[group] for group in ordered_groups], dtype=np.uint8)
    polygon_probability = np.asarray([np.mean(by_polygon[group]) for group in ordered_groups], dtype=np.float64)
    predicted = (polygon_probability >= 0.5).astype(np.uint8)
    return {
        "unit": "polygon",
        "split": "StratifiedGroupKFold; no polygon appears in both train and validation",
        "folds": splits,
        "held_out_polygons": len(ordered_groups),
        "f1_at_0_5": float(f1_score(polygon_y, predicted, zero_division=0)),
        "precision_at_0_5": float(precision_score(polygon_y, predicted, zero_division=0)),
        "recall_at_0_5": float(recall_score(polygon_y, predicted, zero_division=0)),
        "balanced_accuracy_at_0_5": float(balanced_accuracy_score(polygon_y, predicted)),
        "accuracy_at_0_5": float(accuracy_score(polygon_y, predicted)),
        "average_precision": float(average_precision_score(polygon_y, polygon_probability)),
        "roc_auc": float(roc_auc_score(polygon_y, polygon_probability)),
        "threshold": 0.5,
        "probabilities_calibrated": False,
    }


def _write_in_sample_probability(
    model: RandomForestClassifier, raster_path: Path, output_path: Path
) -> None:
    with rasterio.open(raster_path) as source:
        if source.count != 8:
            _fail("El GeoTIFF de predicción no tiene ocho bandas WV-3 VNIR Multi-8.")
        profile = source.profile.copy()
        profile.update(count=1, dtype="float32", nodata=-9999.0, compress="deflate", predictor=3)
        with rasterio.open(output_path, "w", **profile) as destination:
            for row_off in range(0, source.height, WINDOW_SIZE):
                height = min(WINDOW_SIZE, source.height - row_off)
                for col_off in range(0, source.width, WINDOW_SIZE):
                    width = min(WINDOW_SIZE, source.width - col_off)
                    window = Window(col_off, row_off, width, height)
                    bands = source.read(window=window, out_dtype="float32", masked=True)
                    cube = np.asarray(bands.data, dtype=np.float32)
                    valid = np.all(~np.ma.getmaskarray(bands), axis=0) & np.all(np.isfinite(cube), axis=0)
                    output = np.full((height, width), -9999.0, dtype=np.float32)
                    if valid.any():
                        output[valid] = model.predict_proba(cube[:, valid].T)[:, 1].astype(np.float32)
                    destination.write(output, 1, window=window)
            destination.set_band_description(1, "p_cannabis_in_scene")
            destination.update_tags(
                demo_scope="same_scene_only",
                model_status="experimental_unvalidated",
                sensor_contract=SENSOR_CONTRACT,
                radiometric_note="values retain the source raster's stored scale; no calibration is performed",
            )


def train_same_scene_demo(csv_path: Path, raster_path: Path, output_dir: Path) -> dict[str, Any]:
    """Train/evaluate a polygon-grouped WV-3 baseline and map the same scene."""
    csv_path = Path(csv_path)
    raster_path = Path(raster_path)
    output_dir = Path(output_dir)
    if output_dir.exists():
        _fail(f"El directorio de salida ya existe; no se sobrescribirá: {output_dir}")
    raster_digest = sha256_file(raster_path)
    with rasterio.open(raster_path) as raster:
        if raster.count != 8:
            _fail("El GeoTIFF debe tener ocho bandas WV-3 VNIR Multi-8.")
    rows, feature_columns = _read_pixel_csv(csv_path)
    features, labels, groups, provenance = _validate_rows(rows, feature_columns, raster_digest)
    evaluation = _cross_validate_by_polygon(features, labels, groups)
    model = _new_model(20261223)
    model.fit(features, labels, sample_weight=_polygon_weight(groups))

    output_dir.mkdir(parents=True, exist_ok=False)
    joblib.dump(model, output_dir / "model.joblib")
    _write_in_sample_probability(model, raster_path, output_dir / "probability_in_sample.tif")
    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "model_name": "WV-3 same-scene Cannabis research baseline",
        "model_status": "experimental_unvalidated",
        "sensor_contract": SENSOR_CONTRACT,
        "band_order": list(CANONICAL_BANDS),
        "band_positions_1_based": list(range(1, 9)),
        "label_mapping": {"otra_especie": 0, "cannabis": 1},
        "model": "RandomForestClassifier",
        "evaluation": evaluation,
        "provenance": provenance,
        "dataset_sha256": sha256_file(csv_path),
        "raster_sha256": raster_digest,
        "limitations": [
            "Training and prediction are restricted to the exact same GeoTIFF checksum.",
            "Evaluation holds out complete polygons but still comes from one scene.",
            "The probability raster is in-sample and is for visual demonstration only.",
            "Stored DN, radiance or reflectance values are not converted or harmonized.",
            "Scores are not calibrated and do not establish generalization to another scene, date or site.",
        ],
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True, help="CSV por píxel exportado desde Investigación Cannabis")
    parser.add_argument("--raster", type=Path, required=True, help="El mismo GeoTIFF WV-3 usado para dibujar las muestras")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directorio nuevo; no se sobrescriben resultados")
    args = parser.parse_args()
    result = train_same_scene_demo(args.csv, args.raster, args.output_dir)
    print(json.dumps({"evaluation": result["evaluation"], "output_dir": str(args.output_dir)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
