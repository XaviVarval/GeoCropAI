"""Windowed multiclass raster inference, independent of the Studio API."""

from __future__ import annotations

from concurrent.futures import CancelledError
import json
import math
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from rasterio.features import shapes
from rasterio.warp import transform_bounds, transform_geom
from rasterio.windows import Window


_SIDE = 256
_CLASS_NODATA = 65535
_CONFIDENCE_NODATA = -9999.0


def _names(values, field):
    if isinstance(values, (str, bytes)) or values is None:
        raise ValueError(f"{field} must be a nonempty sequence of names")
    names = list(values)
    if not names or any(not isinstance(x, str) or not x.strip() for x in names):
        raise ValueError(f"{field} must contain nonempty strings")
    if len({x.strip().casefold() for x in names}) != len(names):
        raise ValueError(f"{field} must contain unique names")
    return names


def _band_names(source):
    names = []
    for index, description in enumerate(source.descriptions, 1):
        name = str(description or "").strip()
        if not name:
            tags = {str(k).casefold(): str(v).strip() for k, v in source.tags(index).items()}
            name = next((tags[k] for k in ("band_name", "name", "long_name", "description") if tags.get(k)), "")
        names.append(name or f"Banda {index}")
    return tuple(names)


def _check_cancel(callback):
    if callback is not None and callback():
        raise CancelledError("Multiclass raster inference cancelled")


def run_multiclass_raster(source_path, output_dir, model, *, resolve_band_indexes,
                          valid_pixel_mask, progress_callback=None, cancellation_check=None):
    """Classify a raster in bounded windows and stream a GeoJSON FeatureCollection.

    ``model`` must have ``classification_mode='multiclass'``, unique, nonempty
    ``feature_names`` and ``class_names`` and ``predict_class_proba(X)``. Column
    i of the returned (valid_pixels, K) matrix must correspond to encoded class
    i and ``class_names[i]``; probabilities must be finite, in [0, 1], and sum
    to one within an absolute tolerance of 1e-4. Ties select the lowest ID.

    ``resolve_band_indexes(feature_names, band_names)`` returns the existing
    (1-based indexes, missing, aliases) tuple. Band names use descriptions or
    the same per-band tags as Studio. ``valid_pixel_mask(masked_block)`` returns
    a boolean (height, width) array; raster masks and nonfinite values are also
    always excluded. ``cancellation_check()`` may raise, or return true to raise
    CancelledError. ``progress_callback(fraction, message)`` receives monotonic
    values in [0, 1], with 1 reported after the products have been published.

    Returns paths as Path objects, ordered ``classes`` and ``class_counts``,
    ``valid_pixels``, ``invalid_pixels``, ``total_pixels``, ``polygon_count``,
    ``bounds`` (source extent in EPSG:4326, left/bottom/right/top), and sparse
    ``pixels_by_row``: a list of dicts mapping zero-based raster row to count,
    aligned with classes. Area calculations need pixel geometry and CRS; row
    counts alone are not necessarily a precise area in projected CRSs.

    Class and confidence nodata are 65535 and -9999 respectively. Confidence
    is the maximum model probability, not a guarantee of correctness. Polygon
    boundaries are cut at window edges; all classes including 0 are included.
    Existing output files are never replaced. On failure or cancellation before
    publication temporary products are removed and the exception propagates.
    """
    if getattr(model, "classification_mode", None) != "multiclass":
        raise ValueError("model classification_mode must be multiclass")
    features = _names(getattr(model, "feature_names", None), "feature_names")
    classes = _names(getattr(model, "class_names", None), "class_names")
    if len(classes) < 2 or len(classes) > _CLASS_NODATA:
        raise ValueError("class_names must contain 2 to 65535 classes")
    output_dir = Path(output_dir)
    paths = {"classes_path": output_dir / "classes.tif",
             "confidence_path": output_dir / "confidence.tif",
             "vector_path": output_dir / "classes.geojson"}
    _check_cancel(cancellation_check)

    with rasterio.open(source_path) as source:
        if source.crs is None:
            raise ValueError("Source raster CRS is missing")
        t = source.transform
        if not all(math.isfinite(x) for x in (t.a, t.b, t.c, t.d, t.e, t.f)) or t.a * t.e - t.b * t.d == 0:
            raise ValueError("Source raster has invalid transform or resolution")
        indexes, missing, _aliases = resolve_band_indexes(features, _band_names(source))
        indexes = list(indexes)
        if missing:
            raise ValueError(f"Raster is missing model features: {missing}")
        if (len(indexes) != len(features) or
                any(not isinstance(i, (int, np.integer)) or isinstance(i, (bool, np.bool_)) or i < 1 or i > source.count for i in indexes) or
                len(set(indexes)) != len(indexes)):
            raise ValueError("Band resolver returned invalid indexes")
        bounds = tuple(float(v) for v in transform_bounds(source.crs, "EPSG:4326", *source.bounds, densify_pts=21))
        if not all(math.isfinite(v) for v in bounds):
            raise ValueError("Raster bounds cannot be transformed to EPSG:4326")
        for path in paths.values():
            if path.exists():
                raise FileExistsError(f"Output already exists: {path}")
        output_dir.mkdir(parents=True, exist_ok=True)
        counts = np.zeros(len(classes), dtype=np.int64)
        pixels_by_row = [{} for _ in classes]
        valid_pixels = polygon_count = done = 0
        timings = {"read_seconds": 0.0, "model_seconds": 0.0, "vector_seconds": 0.0, "write_seconds": 0.0}
        total_windows = math.ceil(source.width / _SIDE) * math.ceil(source.height / _SIDE)
        profile = dict(driver="GTiff", width=source.width, height=source.height, count=1,
                       crs=source.crs, transform=source.transform, tiled=True,
                       blockxsize=_SIDE, blockysize=_SIDE, compress="deflate", BIGTIFF="IF_SAFER")
        with TemporaryDirectory(prefix=".multiclass-", dir=output_dir) as stage:
            stage = Path(stage)
            with (rasterio.open(stage / "classes.tif", "w", **profile, dtype="uint16", nodata=_CLASS_NODATA) as class_dst,
                  rasterio.open(stage / "confidence.tif", "w", **profile, dtype="float32", nodata=_CONFIDENCE_NODATA) as conf_dst,
                  (stage / "classes.geojson").open("w", encoding="utf-8") as vector):
                vector.write('{"type":"FeatureCollection","features":[')
                for row in range(0, source.height, _SIDE):
                    for col in range(0, source.width, _SIDE):
                        _check_cancel(cancellation_check)
                        window = Window(col, row, min(_SIDE, source.width-col), min(_SIDE, source.height-row))
                        measured_at = time.monotonic()
                        block = source.read(indexes, window=window, masked=True)
                        timings["read_seconds"] += time.monotonic() - measured_at
                        mask = np.asarray(valid_pixel_mask(block))
                        if mask.shape != block.shape[1:] or mask.dtype != np.bool_:
                            raise ValueError("valid pixel mask must be a boolean array matching the window")
                        mask = mask & ~np.ma.getmaskarray(block).any(axis=0) & np.isfinite(block.data).all(axis=0)
                        class_array = np.full(mask.shape, _CLASS_NODATA, dtype="uint16")
                        confidence = np.full(mask.shape, _CONFIDENCE_NODATA, dtype="float32")
                        n = int(mask.sum())
                        if n:
                            matrix = np.moveaxis(block.data, 0, -1)[mask]
                            measured_at = time.monotonic()
                            probabilities = np.asarray(model.predict_class_proba(matrix), dtype=np.float64)
                            timings["model_seconds"] += time.monotonic() - measured_at
                            if (probabilities.shape != (n, len(classes)) or not np.isfinite(probabilities).all()
                                    or np.any((probabilities < 0) | (probabilities > 1))
                                    or not np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-4)):
                                raise ValueError("Invalid multiclass probabilities: expected finite normalized n x K matrix")
                            ids = np.argmax(probabilities, axis=1)
                            class_array[mask] = ids
                            confidence[mask] = probabilities[np.arange(n), ids]
                            counts += np.bincount(ids, minlength=len(classes))
                            valid_pixels += n
                            for local_row in range(mask.shape[0]):
                                row_ids = class_array[local_row, mask[local_row]]
                                if row_ids.size:
                                    unique, row_counts = np.unique(row_ids, return_counts=True)
                                    for class_id, count in zip(unique, row_counts):
                                        rows = pixels_by_row[int(class_id)]
                                        rows[row + local_row] = rows.get(row + local_row, 0) + int(count)
                            measured_at = time.monotonic()
                            for geometry, value in shapes(class_array, mask=mask, transform=source.window_transform(window)):
                                if polygon_count % 128 == 0:
                                    _check_cancel(cancellation_check)
                                class_id = int(value)
                                feature = {"type": "Feature", "geometry": transform_geom(source.crs, "EPSG:4326", geometry),
                                           "properties": {"class_id": class_id, "class_label": classes[class_id]}}
                                if polygon_count:
                                    vector.write(",")
                                json.dump(feature, vector, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                                polygon_count += 1
                            timings["vector_seconds"] += time.monotonic() - measured_at
                        measured_at = time.monotonic()
                        class_dst.write(class_array, 1, window=window)
                        conf_dst.write(confidence, 1, window=window)
                        timings["write_seconds"] += time.monotonic() - measured_at
                        done += 1
                        if progress_callback is not None and done < total_windows:
                            progress_callback(done / total_windows, "Clasificando ventanas del GeoTIFF")
                vector.write("]}")
            _check_cancel(cancellation_check)
            published = []
            try:
                for destination in paths.values():
                    os.link(stage / destination.name, destination)
                    published.append(destination)
            except BaseException:
                for destination in published:
                    destination.unlink(missing_ok=True)
                raise
        total = source.width * source.height
    result = {**paths, "classes": classes, "class_counts": counts.tolist(),
              "valid_pixels": valid_pixels, "invalid_pixels": total - valid_pixels,
              "total_pixels": total, "polygon_count": polygon_count, "bounds": bounds,
              "pixels_by_row": pixels_by_row, "performance_seconds": timings, "windows": done}
    if progress_callback is not None:
        progress_callback(1.0, "Clasificación raster completada")
    return result
