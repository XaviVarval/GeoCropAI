from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import hashlib
import io
import json
import os
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import numpy as np
import pytest
import rasterio
from starlette.datastructures import UploadFile
from rasterio.transform import from_origin

from experiments.cherry_tessera.build_dataset_package import create_enriched_dataset_package
from experiments.cherry_tessera.contract import TESSERA_FEATURE_NAMES

os.environ.setdefault("DB_USER", "test")
os.environ.setdefault("DB_PASS", "test")

from src.api.routes import studio


def _embedding_manifest():
    return {
        "schema_version": 1,
        "dataset_name": "1.1-dclimate",
        "dataset_version": "1.1",
        "dataset_variant": "dclimate",
        "geotessera_version": "0.11.1",
        "source_url": "https://data.source.coop/tessera/tessera/zarr/v1.1-dclimate",
        "embedding_year": 2024,
        "temporal_aggregation": "annual",
        "dimension_count": 128,
        "resolution_meters": 10,
        "value_dtype": "float32",
        "value_representation": "dequantized",
        "nodata_policy": "exclude_nonfinite_samples",
        "window_start": "2024-01-01",
        "window_end": "2024-12-31",
        "sample_count": 2,
        "requested_sample_count": 2,
        "nodata_rejected_sample_count": 0,
        "coordinate_crs": "EPSG:4326",
    }


def _package(tmp_path: Path) -> Path:
    source = tmp_path / "source.csv"
    embedding = tmp_path / "embedding.csv"
    manifest = tmp_path / "embedding.manifest.json"
    output = tmp_path / "combined.zip"
    features = [f"base_{index:02d}" for index in range(50)]
    pd.DataFrame([
        {"sample_id": "positive-1", "polygon_id": "positive", "clase": 1, **{name: 1.0 for name in features}},
        {"sample_id": "negative-1", "polygon_id": "negative", "clase": 0, **{name: 0.0 for name in features}},
    ]).to_csv(source, index=False)
    pd.DataFrame([
        {"sample_id": sample_id, **{name: index / 100 for index, name in enumerate(TESSERA_FEATURE_NAMES)}}
        for sample_id in ("positive-1", "negative-1")
    ]).to_csv(embedding, index=False)
    manifest.write_text(json.dumps(_embedding_manifest()), encoding="utf-8")
    create_enriched_dataset_package(
        source_csv=source,
        embeddings_csv=embedding,
        embedding_manifest_path=manifest,
        baseline_feature_names=features,
        output_zip=output,
        points_per_parcel=1,
    )
    return output


class _FakeDB:
    def __init__(self):
        self.items = []

    def add(self, item):
        self.items.append(item)

    def commit(self):
        for item in self.items:
            if isinstance(item, studio.StudioDataset):
                item.id = 41
                item.created_at = datetime.now(timezone.utc)
            elif isinstance(item, studio.StudioLayer):
                item.id = 42
                item.visible = True
                item.opacity = 0.85
                item.created_at = datetime.now(timezone.utc)

    def refresh(self, _item):
        return None

    def rollback(self):
        return None


def _upload(path: Path) -> UploadFile:
    return UploadFile(filename=path.name, file=io.BytesIO(path.read_bytes()))


def test_tessera_upload_persists_only_verified_package_and_schema(tmp_path, monkeypatch):
    package = _package(tmp_path)
    monkeypatch.setattr(studio, "DATA_ROOT", tmp_path / "managed")
    monkeypatch.setattr(studio, "_project_for_user", lambda *_args: None)
    db = _FakeDB()

    dataset = asyncio.run(studio.upload_tessera_dataset_package(
        project_id=9,
        file=_upload(package),
        user=SimpleNamespace(id=7),
        db=db,
    ))

    assert dataset.id == 41
    assert dataset.dataset_schema["feature_contract"] == "cerezo_sentinel2_50_tessera_128_v1"
    assert dataset.dataset_schema["feature_count"] == 178
    assert dataset.dataset_schema["tessera_manifest"]["complete_parcel_count"] == 2
    saved = Path(db.items[1].storage_path)
    assert saved.is_file()
    assert len(pd.read_csv(saved)) == 2
    assert not list(saved.parent.glob(".*.upload.zip"))


def test_tessera_upload_rejects_checksum_mismatch_and_removes_partial_file(tmp_path, monkeypatch):
    package = _package(tmp_path)
    invalid = tmp_path / "invalid.zip"
    with zipfile.ZipFile(package, "r") as source, zipfile.ZipFile(invalid, "w") as output:
        output.writestr("dataset.csv", source.read("dataset.csv") + b"\n")
        output.writestr("manifest.json", source.read("manifest.json"))
    monkeypatch.setattr(studio, "DATA_ROOT", tmp_path / "managed")
    monkeypatch.setattr(studio, "_project_for_user", lambda *_args: None)

    with pytest.raises(Exception) as error:
        asyncio.run(studio.upload_tessera_dataset_package(
            project_id=9,
            file=_upload(invalid),
            user=SimpleNamespace(id=7),
            db=_FakeDB(),
        ))

    assert getattr(error.value, "status_code", None) == 422
    assert not list((tmp_path / "managed").rglob("*_tessera_dataset.csv"))


def _inference_stack_zip(tmp_path: Path, *, corrupt_hash: bool = False) -> Path:
    raster_path = tmp_path / "stack.tif"
    base_features = [f"sentinel_{index:02d}" for index in range(50)]
    feature_names = [*base_features, *TESSERA_FEATURE_NAMES]
    with rasterio.open(
        raster_path,
        "w",
        driver="GTiff",
        width=3,
        height=2,
        count=len(feature_names),
        dtype="float32",
        crs="EPSG:32619",
        transform=from_origin(500_000, 6_000_000, 10, 10),
    ) as destination:
        for index, name in enumerate(feature_names, start=1):
            destination.write(np.zeros((2, 3), dtype="float32"), index)
            destination.set_band_description(index, name)
    raster_digest = hashlib.sha256(raster_path.read_bytes()).hexdigest()
    sidecar = {
        "format": "geocropai-cherry-tessera-inference-stack",
        "schema_version": 1,
        "feature_contract": "cerezo_sentinel2_50_tessera_128_v1",
        "base_feature_contract": "cerezo_sentinel2_50_v1",
        "feature_names": feature_names,
        "raster_sha256": "0" * 64 if corrupt_hash else raster_digest,
        "source_sha256": {key: f"{index:064x}" for index, key in enumerate((
            "sentinel_raster", "tessera_raster", "training_manifest", "raster_metadata_manifest"), start=1)},
        "grid": {
            "crs": "EPSG:32619",
            "width": 3,
            "height": 2,
            "transform": [10, 0, 500000, 0, -10, 6000000],
        },
        "resampling": "nearest",
        "embedding_identity": {
            "dataset_name": "1.1-dclimate",
            "dataset_version": "1.1",
            "dataset_variant": "dclimate",
            "geotessera_version": "0.11.1",
            "embedding_year": 2024,
            "temporal_aggregation": "annual",
            "dimension_count": 128,
            "resolution_meters": 10,
            "value_dtype": "float32",
            "value_representation": "dequantized",
            "window_start": "2024-01-01",
            "window_end": "2024-12-31",
            "coordinate_crs": "EPSG:4326",
        },
    }
    package = tmp_path / "stack-package.zip"
    with zipfile.ZipFile(package, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(raster_path, "stack.tif")
        archive.writestr("stack.tif.tessera.json", json.dumps(sidecar))
    return package


def test_layer_upload_extracts_valid_tessera_stack_without_losing_sidecar(tmp_path):
    package = _inference_stack_zip(tmp_path)
    result = studio._extract_tessera_stack_zip(
        package,
        layer_dir=tmp_path / "managed",
        layer_id="layer-1",
    )

    assert result is not None
    raster_path, sidecar_path, sidecar, raster_digest, raster_size = result
    assert raster_path.is_file()
    assert sidecar_path == Path(f"{raster_path}.tessera.json")
    assert json.loads(sidecar_path.read_text(encoding="utf-8")) == sidecar
    assert sidecar["raster_sha256"] == raster_digest
    assert raster_size == raster_path.stat().st_size


def test_layer_upload_rejects_tessera_stack_checksum_mismatch(tmp_path):
    package = _inference_stack_zip(tmp_path, corrupt_hash=True)

    with pytest.raises(ValueError, match="checksum"):
        studio._extract_tessera_stack_zip(
            package,
            layer_dir=tmp_path / "managed",
            layer_id="layer-2",
        )

    assert not list((tmp_path / "managed").glob("layer-2_*"))


def test_studio_layer_upload_registers_tessera_stack_and_adjacent_sidecar(tmp_path, monkeypatch):
    package = _inference_stack_zip(tmp_path)
    monkeypatch.setattr(studio, "DATA_ROOT", tmp_path / "managed")
    monkeypatch.setattr(studio, "_project_for_user", lambda *_args: None)
    db = _FakeDB()

    layer = asyncio.run(studio.upload_layer(
        project_id=9,
        file=_upload(package),
        user=SimpleNamespace(id=7),
        db=db,
    ))

    assert layer.layer_type == "raster"
    assert layer.metadata["tessera_inference_stack"]["feature_contract"] == "cerezo_sentinel2_50_tessera_128_v1"
    raster_path = Path(db.items[1].storage_path)
    assert raster_path.is_file()
    assert Path(f"{raster_path}.tessera.json").is_file()
