#!/usr/bin/env python3
"""Build spatially disjoint GeoCrop/TESSERA pilot samples using the saved GEE OAuth.

Run inside the GeoCrop API container. Outputs are kept in its app_data volume,
not in Git. The script exports no Drive tasks and never emits OAuth material.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import geopandas as gpd
import httpx
import numpy as np
import pandas as pd
from shapely.geometry import Point, shape, mapping
from shapely.ops import unary_union
from sqlalchemy import func

from src.api.database import SessionLocal
from src.api.models_orm import StudioGoogleConnection, StudioJob, StudioUser
from src.api.routes.studio import _gee_connection
from src.data import gee_studio
from src.data.gee_common import (
    SENTINEL2_SENTINEL1_FEATURE_CONTRACT,
    build_multitemporal_stack,
)


PROJECT_ID = 17
ASSET_ID = "projects/teledeteccion-497716/assets/Cerezas/SECTOR_2"
REFERENCE_PATH = Path(
    os.environ.get(
        "GEOCROPAI_TESSERA_REFERENCE_GEOJSON",
        "/app/data/projects/17/layers/16dedc42fe2e47a98a20fe73a7ba8740_SECTOR_OHIGGINS.geojson",
    )
)
OUTPUT_DIR = Path(
    os.environ.get(
        "GEOCROPAI_TESSERA_PILOT_DIR",
        "/app/data/projects/17/gee/pilots/tessera-v1.1-dclimate-2024",
    )
)
YEAR = 2024
FEATURE_SUFFIX = "23"
CLOUD_FILTER = 20.0
SCALE_METERS = 10
POINTS_PER_POLYGON = 5
POLYGONS_PER_BATCH = 500
MIN_SEPARATION_METERS = 1000.0
TARGET_PROPERTY = "ESPECIE"
POSITIVE_LABEL = "CEREZO"
PROJECTED_CRS = "EPSG:32719"
CONTRACT = SENTINEL2_SENTINEL1_FEATURE_CONTRACT


def check_no_active_jobs(db) -> None:
    active = (
        db.query(StudioJob.status, func.count(StudioJob.id))
        .filter(
            StudioJob.project_id == PROJECT_ID,
            StudioJob.status.in_(("queued", "running", "cancelling")),
        )
        .group_by(StudioJob.status)
        .all()
    )
    if active:
        raise RuntimeError(
            "Se detectó otra operación activa del proyecto; se pausa el piloto "
            "para no competir por Earth Engine."
        )


def connection_for_project(db):
    row = (
        db.query(StudioGoogleConnection)
        .filter(StudioGoogleConnection.project_id == PROJECT_ID)
        .first()
    )
    if row is None:
        raise RuntimeError("El proyecto no tiene una conexión OAuth de GEE guardada.")
    user = db.query(StudioUser).filter(StudioUser.id == row.user_id).first()
    if user is None:
        raise RuntimeError("No se encontró el usuario asociado a la conexión OAuth.")
    return _gee_connection(db, PROJECT_ID, user, mode="google")


def download_table(table, selectors: list[str], filename: str, downloaded_bytes: int = 0) -> bytes:
    with tempfile.TemporaryFile(mode="w+b") as part:
        gee_studio._download_dataset_part(
            table,
            selectors,
            filename,
            part,
            downloaded_bytes=downloaded_bytes,
            cancel_check=None,
        )
        part.seek(0)
        return part.read()


def export_training_polygons(ee, db) -> gpd.GeoDataFrame:
    check_no_active_jobs(db)
    collection = ee.FeatureCollection(ASSET_ID)
    count = int(collection.size().getInfo() or 0)
    if not count:
        raise RuntimeError("El asset de entrenamiento no contiene polígonos.")
    features = collection.toList(count)
    records: list[dict] = []
    batches = (count + POLYGONS_PER_BATCH - 1) // POLYGONS_PER_BATCH
    for batch in range(batches):
        check_no_active_jobs(db)
        start = batch * POLYGONS_PER_BATCH
        stop = min(count, start + POLYGONS_PER_BATCH) - 1

        def add_id(index):
            feature = ee.Feature(features.get(index))
            return feature.set("polygon_id", ee.Number(index))

        part = ee.FeatureCollection(ee.List.sequence(start, stop).map(add_id))
        payload = download_table(
            part, ["polygon_id", TARGET_PROPERTY, ".geo"], "tessera_train_polygons"
        )
        reader = csv.DictReader(io.StringIO(payload.decode("utf-8-sig")))
        for row in reader:
            geometry = json.loads(row.get(".geo") or "null")
            if geometry:
                records.append(
                    {
                        "polygon_id": int(float(row["polygon_id"])),
                        "label": str(row[TARGET_PROPERTY]).strip().upper(),
                        "geometry": shape(geometry),
                    }
                )
        print(f"TRAIN_GEOMETRY_BATCH {batch + 1}/{batches}", flush=True)
    if len(records) != count:
        raise RuntimeError(f"GEE devolvió {len(records)} de {count} geometrías de entrenamiento.")
    return gpd.GeoDataFrame(records, geometry="geometry", crs="EPSG:4326").to_crs(PROJECTED_CRS)


def polygonal_parts(geometry):
    if geometry.geom_type == "Polygon":
        return [geometry]
    if geometry.geom_type == "MultiPolygon":
        return list(geometry.geoms)
    if geometry.geom_type == "GeometryCollection":
        return [part for part in geometry.geoms if part.geom_type == "Polygon"]
    return []


def align_and_select_holdout(train: gpd.GeoDataFrame) -> tuple[gpd.GeoDataFrame, dict]:
    if not REFERENCE_PATH.exists():
        raise FileNotFoundError(f"No se encontró la capa independiente: {REFERENCE_PATH}")
    reference = gpd.read_file(REFERENCE_PATH)
    if TARGET_PROPERTY not in reference.columns:
        raise RuntimeError(f"La capa de referencia no contiene el campo {TARGET_PROPERTY}.")
    reference = reference.to_crs(PROJECTED_CRS).reset_index(names="reference_id")
    reference["label"] = reference[TARGET_PROPERTY].astype(str).str.strip().str.upper()
    reference = reference[reference.geometry.notna() & ~reference.geometry.is_empty].copy()
    train["label"] = train["label"].astype(str).str.strip().str.upper()

    spatial_index = reference.sindex
    matched: set[int] = set()
    label_agreement: list[bool] = []
    for row in train.itertuples(index=False):
        for candidate in spatial_index.query(row.geometry, predicate="intersects"):
            candidate = int(candidate)
            other = reference.geometry.iloc[candidate]
            overlap = row.geometry.intersection(other).area
            union = row.geometry.union(other).area
            iou = overlap / union if union else 0.0
            if iou >= 0.95:
                agrees = row.label == reference.label.iloc[candidate]
                label_agreement.append(agrees)
                if agrees:
                    matched.add(candidate)

    training_union = unary_union(train.geometry.tolist())
    candidate_indices = [i for i in range(len(reference)) if i not in matched]
    far_indices = [
        i
        for i in candidate_indices
        if reference.geometry.iloc[i].distance(training_union) > MIN_SEPARATION_METERS
    ]
    holdout = reference.iloc[far_indices].copy().reset_index(drop=True)
    if not len(holdout) or holdout.label.nunique() < 2:
        raise RuntimeError("La evaluación espacial no contiene ambas clases.")

    counts = Counter(holdout.label)
    summary = {
        "training_polygons_from_gee": int(len(train)),
        "reference_polygons": int(len(reference)),
        "matched_reference_polygons_iou_ge_0_95": int(len(matched)),
        "overlap_label_agreement": (
            float(sum(label_agreement) / len(label_agreement)) if label_agreement else None
        ),
        "unmatched_reference_polygons": int(len(candidate_indices)),
        "spatial_holdout_polygons_gt_1km": int(len(holdout)),
        "holdout_species_counts": dict(sorted(counts.items())),
        "holdout_cherry_polygons": int(counts.get(POSITIVE_LABEL, 0)),
        "holdout_non_cherry_polygons": int(len(holdout) - counts.get(POSITIVE_LABEL, 0)),
        "distance_buffer_meters": MIN_SEPARATION_METERS,
        "projected_crs": PROJECTED_CRS,
    }
    holdout["polygon_id"] = [f"external_{int(i)}" for i in holdout.reference_id]
    holdout["clase"] = (holdout.label == POSITIVE_LABEL).astype(int)
    return holdout, summary


def _sample_points_in_component(component, count: int, rng) -> list[Point]:
    min_x, min_y, max_x, max_y = component.bounds
    if component.area <= 0 or max_x <= min_x or max_y <= min_y:
        return [component.representative_point()] * count
    result: list[Point] = []
    attempts = 0
    max_attempts = max(1000, count * 10000)
    while len(result) < count and attempts < max_attempts:
        attempts += 1
        point = Point(float(rng.uniform(min_x, max_x)), float(rng.uniform(min_y, max_y)))
        if component.contains(point):
            result.append(point)
    if len(result) != count:
        result.extend([component.representative_point()] * (count - len(result)))
    return result


def points_for_holdout(holdout: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    rng = np.random.default_rng(20241124)
    records: list[dict] = []
    for polygon in holdout.itertuples(index=False):
        parts = [part for part in polygonal_parts(polygon.geometry) if part.area > 0]
        if not parts:
            continue
        areas = np.asarray([part.area for part in parts], dtype=float)
        selected = rng.choice(len(parts), size=POINTS_PER_POLYGON, p=areas / areas.sum())
        per_part = Counter(int(i) for i in selected)
        sampled = []
        for part_index, number in per_part.items():
            sampled.extend(_sample_points_in_component(parts[part_index], number, rng))
        for point in sampled:
            records.append(
                {
                    "polygon_id": polygon.polygon_id,
                    "clase": int(polygon.clase),
                    "especie_original": polygon.label,
                    "geometry": point,
                }
            )
    return gpd.GeoDataFrame(records, geometry="geometry", crs=PROJECTED_CRS).to_crs("EPSG:4326")


def ee_features_from_points(ee, points: gpd.GeoDataFrame):
    features = []
    for row in points.itertuples(index=False):
        geometry = mapping(row.geometry)
        features.append(
            {
                "type": "Feature",
                "geometry": json.loads(json.dumps(geometry)),
                "properties": {
                    "polygon_id": str(row.polygon_id),
                    "clase": int(row.clase),
                    "especie_original": str(row.especie_original),
                },
            }
        )
    return ee.FeatureCollection({"type": "FeatureCollection", "features": features})


def export_samples(ee, db, polygons: gpd.GeoDataFrame, *, is_training: bool, output: Path) -> dict:
    temp_path = output.with_suffix(output.suffix + ".partial")
    temp_path.unlink(missing_ok=True)
    feature_names: list[str] | None = None
    downloaded_bytes = 0
    rows_written = 0
    if is_training:
        source = ee.FeatureCollection(ASSET_ID)
        count = int(source.size().getInfo() or 0)
        source_features = source.toList(count)
        batches = (count + POLYGONS_PER_BATCH - 1) // POLYGONS_PER_BATCH
        for batch in range(batches):
            check_no_active_jobs(db)
            start = batch * POLYGONS_PER_BATCH
            stop = min(count, start + POLYGONS_PER_BATCH) - 1

            def set_class(index):
                feature = ee.Feature(source_features.get(index))
                label = ee.String(feature.get(TARGET_PROPERTY))
                return feature.set({
                    "clase": ee.Algorithms.If(label.compareTo(POSITIVE_LABEL).eq(0), 1, 0),
                    "especie_original": label,
                    "polygon_id": ee.Number(index),
                })

            labeled = ee.FeatureCollection(ee.List.sequence(start, stop).map(set_class))

            def random_points(feature):
                feature = ee.Feature(feature)
                points = ee.FeatureCollection.randomPoints(
                    region=feature.geometry(), points=POINTS_PER_POLYGON, seed=42
                )
                return points.map(
                    lambda point: point.copyProperties(
                        feature, ["clase", "especie_original", "polygon_id"]
                    )
                )

            sample_points = labeled.map(random_points).flatten()
            aoi = labeled.bounds(100)
            feature_names_for_batch = None
            stack, feature_names_for_batch = build_multitemporal_stack(
                aoi, YEAR, FEATURE_SUFFIX, CLOUD_FILTER, CONTRACT
            )
            feature_names = feature_names or feature_names_for_batch
            if feature_names != feature_names_for_batch or len(feature_names) != 60:
                raise RuntimeError("El contrato de 60 bandas cambió durante la extracción.")
            samples = stack.sampleRegions(
                collection=sample_points,
                properties=["clase", "especie_original", "polygon_id"],
                scale=SCALE_METERS,
                geometries=True,
                tileScale=8,
            )
            selectors = feature_names + ["clase", "especie_original", "polygon_id", ".geo"]
            with tempfile.TemporaryFile(mode="w+b") as part:
                downloaded_bytes += gee_studio._download_dataset_part(
                    samples, selectors, "tessera_pilot_train", part,
                    downloaded_bytes=downloaded_bytes, cancel_check=None,
                )
                part.seek(0)
                rows_written += append_csv_part(part, temp_path)
            print(f"TRAIN_FEATURE_BATCH {batch + 1}/{batches} rows={rows_written}", flush=True)
    else:
        point_count = len(polygons)
        batches = (point_count + POLYGONS_PER_BATCH * POINTS_PER_POLYGON - 1) // (
            POLYGONS_PER_BATCH * POINTS_PER_POLYGON
        )
        for batch in range(batches):
            check_no_active_jobs(db)
            start = batch * POLYGONS_PER_BATCH * POINTS_PER_POLYGON
            stop = min(point_count, start + POLYGONS_PER_BATCH * POINTS_PER_POLYGON)
            batch_points = polygons.iloc[start:stop]
            point_collection = ee_features_from_points(ee, batch_points)
            aoi = point_collection.geometry().bounds(100)
            stack, feature_names_for_batch = build_multitemporal_stack(
                aoi, YEAR, FEATURE_SUFFIX, CLOUD_FILTER, CONTRACT
            )
            feature_names = feature_names or feature_names_for_batch
            if feature_names != feature_names_for_batch or len(feature_names) != 60:
                raise RuntimeError("El contrato de 60 bandas cambió durante la extracción.")
            samples = stack.sampleRegions(
                collection=point_collection,
                properties=["clase", "especie_original", "polygon_id"],
                scale=SCALE_METERS,
                geometries=True,
                tileScale=8,
            )
            selectors = feature_names + ["clase", "especie_original", "polygon_id", ".geo"]
            with tempfile.TemporaryFile(mode="w+b") as part:
                downloaded_bytes += gee_studio._download_dataset_part(
                    samples, selectors, "tessera_pilot_external", part,
                    downloaded_bytes=downloaded_bytes, cancel_check=None,
                )
                part.seek(0)
                rows_written += append_csv_part(part, temp_path)
            print(f"EXTERNAL_FEATURE_BATCH {batch + 1}/{batches} rows={rows_written}", flush=True)
    if not rows_written or feature_names is None:
        raise RuntimeError("Earth Engine no devolvió muestras válidas.")
    temp_path.replace(output)
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    return {
        "path": str(output),
        "rows": rows_written,
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "size_bytes": output.stat().st_size,
        "sha256": digest,
    }


def append_csv_part(part, output: Path) -> int:
    part.seek(0)
    text = io.TextIOWrapper(part, encoding="utf-8-sig", newline="", write_through=True)
    reader = csv.reader(text)
    header = next(reader, None)
    if not header:
        return 0
    write_header = not output.exists()
    mode = "a" if output.exists() else "w"
    count = 0
    with output.open(mode, encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        if write_header:
            writer.writerow(header)
        else:
            with output.open("r", encoding="utf-8", newline="") as existing:
                existing_header = next(csv.reader(existing), None)
            if existing_header != header:
                raise RuntimeError("El encabezado de bandas cambió entre lotes.")
        for row in reader:
            writer.writerow(row)
            count += 1
    text.detach()
    return count


def validate_sample_table(path: Path, expected_polygons: int) -> dict:
    frame = pd.read_csv(
        path,
        usecols=["polygon_id", "clase", "especie_original", ".geo"],
    )
    per_polygon = frame.groupby("polygon_id", sort=False).agg(
        samples=("clase", "size"),
        classes=("clase", "nunique"),
        species=("especie_original", "nunique"),
        geometries=(".geo", "count"),
    )
    if len(per_polygon) != expected_polygons:
        raise RuntimeError(
            f"{path.name}: esperaba {expected_polygons} parcelas y se recibieron {len(per_polygon)}."
        )
    if not (per_polygon.samples == POINTS_PER_POLYGON).all():
        raise RuntimeError(f"{path.name}: no todas las parcelas tienen cinco muestras.")
    if not (per_polygon.classes == 1).all() or not (per_polygon.species == 1).all():
        raise RuntimeError(f"{path.name}: se detectaron etiquetas inconsistentes dentro de una parcela.")
    if not (per_polygon.geometries == POINTS_PER_POLYGON).all():
        raise RuntimeError(f"{path.name}: faltan geometrías de punto en algunas muestras.")
    polygons_per_pixel = frame.groupby(".geo", sort=False).polygon_id.transform("nunique")
    shared_pixels = polygons_per_pixel > 1
    conflicting_pixel_labels = frame.groupby(".geo", sort=False).clase.nunique()
    conflicting_pixel_labels = conflicting_pixel_labels[conflicting_pixel_labels > 1]
    if len(conflicting_pixel_labels):
        raise RuntimeError(
            f"{path.name}: {len(conflicting_pixel_labels)} píxeles compartidos entre parcelas tienen etiquetas distintas."
        )
    return {
        "rows": int(len(frame)),
        "polygons": int(len(per_polygon)),
        "points_per_polygon": POINTS_PER_POLYGON,
        "duplicate_rows_within_polygon": int(frame.duplicated(["polygon_id", ".geo"]).sum()),
        "pixels_shared_between_polygons": int(frame.loc[shared_pixels, ".geo"].nunique()),
        "rows_on_pixels_shared_between_polygons": int(shared_pixels.sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Exporta geometrías y crea el holdout; no calcula bandas de imagen.",
    )
    parser.add_argument(
        "--extract-samples",
        action="store_true",
        help="Después de preparar la partición, muestrea las 60 bandas para train y test.",
    )
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    db = SessionLocal()
    try:
        check_no_active_jobs(db)
        connection = connection_for_project(db)
        gee_studio.initialize(connection)
        import ee

        train_polygons = export_training_polygons(ee, db)
        holdout, split_summary = align_and_select_holdout(train_polygons)
        holdout_path = OUTPUT_DIR / "external_holdout_polygons.geojson"
        holdout.to_crs("EPSG:4326").to_file(holdout_path, driver="GeoJSON")
        manifest = {
            "project_id": PROJECT_ID,
            "gee_asset_id": ASSET_ID,
            "reference_file": REFERENCE_PATH.name,
            "feature_contract": CONTRACT,
            "reference_year": YEAR,
            "feature_suffix": FEATURE_SUFFIX,
            "cloud_filter_percent": CLOUD_FILTER,
            "sample_scale_meters": SCALE_METERS,
            "points_per_polygon": POINTS_PER_POLYGON,
            "positive_label": POSITIVE_LABEL,
            "split_method": "unmatched reference polygons with >1 km distance from any training polygon",
            **split_summary,
        }
        (OUTPUT_DIR / "split_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )
        print("SPATIAL_SPLIT", json.dumps(split_summary, sort_keys=True), flush=True)
        if args.extract_samples:
            holdout_points = points_for_holdout(holdout)
            train_result = export_samples(
                ee,
                db,
                train_polygons,
                is_training=True,
                output=OUTPUT_DIR / "train_s2_s1_60.csv",
            )
            test_result = export_samples(
                ee,
                db,
                holdout_points,
                is_training=False,
                output=OUTPUT_DIR / "external_s2_s1_60.csv",
            )
            train_result["validation"] = validate_sample_table(
                OUTPUT_DIR / "train_s2_s1_60.csv", len(train_polygons)
            )
            test_result["validation"] = validate_sample_table(
                OUTPUT_DIR / "external_s2_s1_60.csv", int(holdout.polygon_id.nunique())
            )
            manifest.update({"training_samples": train_result, "external_samples": test_result})
            (OUTPUT_DIR / "split_manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
            )
            print("SAMPLES_READY", json.dumps({
                "training_rows": train_result["rows"],
                "external_rows": test_result["rows"],
                "training_sha256": train_result["sha256"],
                "external_sha256": test_result["sha256"],
            }, sort_keys=True), flush=True)
        elif not args.prepare_only:
            parser.error("Indica --prepare-only o --extract-samples.")
    finally:
        db.close()


if __name__ == "__main__":
    main()
