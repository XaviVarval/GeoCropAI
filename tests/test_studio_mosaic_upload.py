"""API regression tests for importing a GEE Drive tile export as one raster."""

from __future__ import annotations

import asyncio
import hashlib
import io
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from fastapi import HTTPException
from rasterio.transform import from_origin

from src.api.routes import studio
from src.data import raster_mosaic


def _tile(path, x_origin: int, value: int, y_origin: int = 6_200_000) -> None:
    with rasterio.open(
        path, "w", driver="GTiff", width=2, height=2, count=3,
        dtype="int16", crs="EPSG:32619",
        transform=from_origin(x_origin, y_origin, 10, 10),
        nodata=-9999,
    ) as dataset:
        for index, name in enumerate(("B2_flor23", "B3_flor23", "B4_flor23"), 1):
            dataset.write(np.full((2, 2), value + index, dtype="int16"), index)
            dataset.set_band_description(index, name)


def _archive(tmp_path) -> bytes:
    paths = [tmp_path / "stack-0000-0000.tif", tmp_path / "stack-0000-0001.tif"]
    _tile(paths[0], 300_000, 1)
    _tile(paths[1], 300_020, 2)
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, arcname=path.name)
    return data.getvalue()


def _incomplete_archive(tmp_path) -> bytes:
    paths = [
        (tmp_path / "stack-00.tif", 300_000, 6_200_000),
        (tmp_path / "stack-01.tif", 300_020, 6_200_000),
        (tmp_path / "stack-10.tif", 300_000, 6_199_980),
    ]
    for index, (path, x_origin, y_origin) in enumerate(paths):
        _tile(path, x_origin, index, y_origin)
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, _, _ in paths:
            archive.write(path, arcname=path.name)
    return data.getvalue()


def test_mosaic_upload_registers_complete_raster_and_original_zip(tmp_path, monkeypatch) -> None:
    payload = _archive(tmp_path)

    class Request:
        headers = {"content-type": "application/zip"}

        async def stream(self):
            yield payload[:17]
            yield payload[17:]

    added = []
    db = SimpleNamespace(add=added.append, commit=lambda: None, refresh=lambda _: None, rollback=lambda: None)
    monkeypatch.setattr(studio, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(studio, "_project_for_user", lambda *args: None)
    monkeypatch.setattr(studio, "_layer_view", lambda layer: layer)
    layer = asyncio.run(studio.upload_raster_mosaic(
        4, Request(), file_name="exportacion-cerezo.zip", user=SimpleNamespace(id=7), db=db,
    ))

    assert len(added) == 2
    assert layer.layer_metadata["mosaic_tile_count"] == 2
    assert layer.layer_metadata["mosaic_source"] == "gee_drive_tiles"
    assert layer.layer_metadata["count"] == 3
    assert layer.layer_metadata["width"] == 4
    assert layer.layer_metadata["bands"] == ["B2_flor23", "B3_flor23", "B4_flor23"]
    assert layer.layer_metadata["bounds"][0] < -60  # WGS84, not UTM metres
    assert layer.layer_metadata["source_archive_bytes"] == len(payload)
    with rasterio.open(layer.storage_path) as dataset:
        assert dataset.driver == "VRT"
        assert dataset.read(1).tolist() == [[2, 2, 3, 3], [2, 2, 3, 3]]
    assert studio.Path(layer.storage_path).parent.parent.joinpath("source.zip").read_bytes() == payload
    assert layer.checksum_sha256 == hashlib.sha256(studio.Path(layer.storage_path).read_bytes()).hexdigest()
    assert studio.Path(layer.preview_path).is_file()
    monkeypatch.setattr(studio, "_layer_for_user", lambda *args: layer)
    response = studio.layer_content(123, user=SimpleNamespace(id=7), db=db)
    assert response.media_type == "application/zip"
    assert studio.Path(response.path).read_bytes() == payload


def test_mosaic_upload_removes_partial_archive_when_over_limit(tmp_path, monkeypatch) -> None:
    class Request:
        headers = {"content-type": "application/zip"}

        async def stream(self):
            yield b"01234567890"

    db = SimpleNamespace(rollback=lambda: None)
    monkeypatch.setattr(studio, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(studio, "MAX_MOSAIC_UPLOAD_BYTES", 10)
    monkeypatch.setattr(studio, "_project_for_user", lambda *args: None)
    with pytest.raises(HTTPException) as error:
        asyncio.run(studio.upload_raster_mosaic(
            4, Request(), file_name="tiles.zip", user=SimpleNamespace(id=7), db=db,
        ))
    assert error.value.status_code == 413
    assert list(tmp_path.rglob("source.zip")) == []


def test_mosaic_upload_rejects_non_zip_and_unsafe_members(tmp_path, monkeypatch) -> None:
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("../outside.tif", b"invalid")
    payload = data.getvalue()

    class Request:
        headers = {"content-type": "application/zip"}

        async def stream(self):
            yield payload

    db = SimpleNamespace(rollback=lambda: None)
    monkeypatch.setattr(studio, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(studio, "_project_for_user", lambda *args: None)
    with pytest.raises(HTTPException) as error:
        asyncio.run(studio.upload_raster_mosaic(
            4, Request(), file_name="tiles.zip", user=SimpleNamespace(id=7), db=db,
        ))
    assert error.value.status_code == 422
    assert not (tmp_path / "outside.tif").exists()
    assert list(tmp_path.rglob("source.zip")) == []


def test_mosaic_upload_explains_grid_gap_and_cleans_partial_bundle(tmp_path, monkeypatch) -> None:
    payload = _incomplete_archive(tmp_path)

    class Request:
        headers = {"content-type": "application/zip"}

        async def stream(self):
            yield payload

    db = SimpleNamespace(rollback=lambda: None)
    monkeypatch.setattr(studio, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(studio, "_project_for_user", lambda *args: None)
    with pytest.raises(HTTPException) as error:
        asyncio.run(studio.upload_raster_mosaic(
            4, Request(), file_name="tiles.zip", user=SimpleNamespace(id=7), db=db,
        ))

    assert error.value.status_code == 422
    assert "faltan 4 píxeles (25.00%)" in error.value.detail
    assert "incluya todas las teselas" in error.value.detail
    assert list(tmp_path.rglob("source.zip")) == []


def test_mosaic_rejects_implausible_logical_canvas(tmp_path, monkeypatch) -> None:
    archive = tmp_path / "tiles.zip"
    archive.write_bytes(_archive(tmp_path))
    monkeypatch.setattr(raster_mosaic, "MAX_MOSAIC_PIXELS", 7)
    with pytest.raises(ValueError, match="pixel count"):
        raster_mosaic.build_raster_mosaic(
            archive, tmp_path / "output", max_uncompressed_bytes=1_000_000,
        )
