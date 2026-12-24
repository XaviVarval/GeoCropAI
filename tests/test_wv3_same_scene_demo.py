from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from experiments.spectral.wv3_same_scene_demo import train_same_scene_demo


FEATURES = [f"band_{index}_Banda_{index}_stored" for index in range(1, 9)]
BASE_COLUMNS = [
    "sample_id", "project_id", "layer_id", "source_filename", "source_checksum_sha256",
    "pixel_index", "pixel_row", "pixel_column", "class_label", "label_scope", "species_name",
    "verification_status", "available_valid_pixels", "sampled_points_count",
    "requested_points_per_polygon", "sampling_method", "sampling_seed", "sensor", "product_id",
    "processing_level", "radiometric_unit", "scale_factor", "additive_offset", "zero_is_nodata",
    "acquisition_date", "raster_crs", "raster_transform", "band_mapping_json",
]


def _write_raster(path: Path, *, count: int = 8, offset: int = 0) -> str:
    data = np.zeros((count, 12, 12), dtype=np.uint16)
    data[:, :, :] = (np.arange(1, count + 1, dtype=np.uint16) + offset)[:, None, None] * 80
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=12,
        height=12,
        count=count,
        dtype="uint16",
        crs="EPSG:32719",
        transform=from_origin(300000, 6300000, 1, 1),
    ) as dataset:
        dataset.write(data)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest


def _write_training_csv(path: Path, digest: str, *, sensor: str = "worldview3", polygons_per_class: int = 2) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*BASE_COLUMNS, *FEATURES])
        writer.writeheader()
        sample_id = 0
        for label, base in (("cannabis", 600.0), ("otra_especie", 120.0)):
            for polygon in range(polygons_per_class):
                sample_id += 1
                for pixel_index in range(8):
                    row = {
                        "sample_id": sample_id,
                        "project_id": 1,
                        "layer_id": 3,
                        "source_filename": "demo.tif",
                        "source_checksum_sha256": digest,
                        "pixel_index": pixel_index + 1,
                        "pixel_row": polygon,
                        "pixel_column": pixel_index,
                        "class_label": label,
                        "label_scope": "binary_presence",
                        "species_name": label,
                        "verification_status": "field_confirmed",
                        "available_valid_pixels": 8,
                        "sampled_points_count": 8,
                        "requested_points_per_polygon": 8,
                        "sampling_method": "all_valid_pixels",
                        "sampling_seed": 1,
                        "sensor": sensor,
                        "product_id": "200015043812_01_P001",
                        "processing_level": "LV2A",
                        "radiometric_unit": "dn",
                        "scale_factor": 1,
                        "additive_offset": 0,
                        "zero_is_nodata": False,
                        "acquisition_date": "2026-03-10",
                        "raster_crs": "EPSG:32719",
                        "raster_transform": "[]",
                        "band_mapping_json": json.dumps({"red": 5, "green": 3, "blue": 2, "nir": 7}),
                    }
                    row.update({feature: base + pixel_index + band_index for band_index, feature in enumerate(FEATURES)})
                    writer.writerow(row)


def test_same_scene_demo_trains_by_polygon_and_writes_probability_raster(tmp_path: Path) -> None:
    raster_path = tmp_path / "scene.tif"
    digest = _write_raster(raster_path)
    csv_path = tmp_path / "pixels.csv"
    _write_training_csv(csv_path, digest)
    output_dir = tmp_path / "result"

    result = train_same_scene_demo(csv_path, raster_path, output_dir)

    assert result["evaluation"]["unit"] == "polygon"
    assert result["evaluation"]["held_out_polygons"] == 4
    assert result["sensor_contract"] == "worldview3_vnir_multi8_same_scene_v1"
    assert (output_dir / "model.joblib").is_file()
    assert (output_dir / "manifest.json").is_file()
    with rasterio.open(output_dir / "probability_in_sample.tif") as prediction:
        assert prediction.count == 1
        assert prediction.descriptions[0] == "p_cannabis_in_scene"
        assert prediction.shape == (12, 12)


def test_same_scene_demo_rejects_polygon_summary_csv(tmp_path: Path) -> None:
    raster_path = tmp_path / "scene.tif"
    digest = _write_raster(raster_path)
    csv_path = tmp_path / "summary.csv"
    _write_training_csv(csv_path, digest)
    contents = csv_path.read_text(encoding="utf-8").splitlines()
    headers = next(csv.reader([contents[0]]))
    values = next(csv.reader([contents[1]]))
    del headers[headers.index("pixel_index")]
    del values[BASE_COLUMNS.index("pixel_index")]
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerow(values)

    with pytest.raises(ValueError, match="CSV por píxel"):
        train_same_scene_demo(csv_path, raster_path, tmp_path / "result")


def test_same_scene_demo_rejects_sentinel_rows(tmp_path: Path) -> None:
    raster_path = tmp_path / "scene.tif"
    digest = _write_raster(raster_path)
    csv_path = tmp_path / "pixels.csv"
    _write_training_csv(csv_path, digest, sensor="sentinel2")

    with pytest.raises(ValueError, match="WorldView-3"):
        train_same_scene_demo(csv_path, raster_path, tmp_path / "result")


def test_same_scene_demo_requires_two_independent_polygons_per_class(tmp_path: Path) -> None:
    raster_path = tmp_path / "scene.tif"
    digest = _write_raster(raster_path)
    csv_path = tmp_path / "pixels.csv"
    _write_training_csv(csv_path, digest, polygons_per_class=1)

    with pytest.raises(ValueError, match="dos polígonos independientes"):
        train_same_scene_demo(csv_path, raster_path, tmp_path / "result")


def test_same_scene_demo_rejects_a_different_raster(tmp_path: Path) -> None:
    raster_path = tmp_path / "scene.tif"
    other_raster_path = tmp_path / "other.tif"
    digest = _write_raster(raster_path)
    _write_raster(other_raster_path, offset=1)
    csv_path = tmp_path / "pixels.csv"
    _write_training_csv(csv_path, digest)

    with pytest.raises(ValueError, match="mismo GeoTIFF"):
        train_same_scene_demo(csv_path, other_raster_path, tmp_path / "result")
