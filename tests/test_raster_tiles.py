import io
import math
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from PIL import Image
from rasterio.transform import from_origin
from fastapi import HTTPException

from src.api import raster_tiles
from src.api.routes import studio


@pytest.fixture
def raster(tmp_path):
    path = tmp_path / "scene.tif"
    width = height = 256
    world_width = 2 * math.pi * raster_tiles.RasterTileService.WEB_MERCATOR_RADIUS
    resolution = world_width / width
    transform = from_origin(-world_width / 2, world_width / 2, resolution, resolution)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=3,
        dtype="uint16",
        crs="EPSG:3857",
        transform=transform,
        nodata=0,
    ) as dataset:
        for index, value in enumerate((100, 500, 900), start=1):
            dataset.write(np.full((height, width), value, dtype="uint16"), index)
    return path


def test_render_tile_returns_bounded_transparent_png(raster, tmp_path):
    service = raster_tiles.RasterTileService(tmp_path / "cache")
    body = service.render_tile(
        raster,
        layer_id=17,
        source_checksum="source-checksum",
        bands=(1, 2, 3),
        zoom=0,
        x=0,
        y=0,
    )
    image = Image.open(io.BytesIO(body))
    assert image.size == (256, 256)
    assert image.mode == "RGBA"
    assert image.getpixel((128, 128))[3] == 255
    assert service.render_tile(
        raster,
        layer_id=17,
        source_checksum="source-checksum",
        bands=(1, 2, 3),
        zoom=0,
        x=0,
        y=0,
    ) == body


@pytest.mark.parametrize("tile", [(-1, 0, 0), (0, 1, 0), (0, 0, 1), (21, 0, 0)])
def test_rejects_invalid_xyz_coordinates(raster, tmp_path, tile):
    with pytest.raises(raster_tiles.RasterTileError, match="tesela|zoom"):
        raster_tiles.RasterTileService(tmp_path / "cache").render_tile(
            raster,
            layer_id=17,
            source_checksum="source-checksum",
            bands=(1, 2, 3),
            zoom=tile[0],
            x=tile[1],
            y=tile[2],
        )


def test_rejects_band_outside_raster(raster, tmp_path):
    with pytest.raises(raster_tiles.RasterTileError, match="banda"):
        raster_tiles.RasterTileService(tmp_path / "cache").render_tile(
            raster,
            layer_id=17,
            source_checksum="source-checksum",
            bands=(1, 2, 4),
            zoom=0,
            x=0,
            y=0,
        )


def test_tile_route_scopes_layer_and_returns_private_png(raster, tmp_path, monkeypatch):
    layer = SimpleNamespace(
        id=17,
        layer_type="raster",
        storage_path=str(raster),
        checksum_sha256="source-checksum",
        layer_metadata={"preview_band_indexes": [1, 2, 3]},
    )
    calls = []
    monkeypatch.setattr(studio, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(studio, "_layer_for_user", lambda db, layer_id, user: calls.append((layer_id, user.id)) or layer)
    monkeypatch.setattr(studio, "_raster_tile_service", raster_tiles.RasterTileService(tmp_path / "cache"))
    result = studio.layer_raster_tile(17, 0, 0, 0, None, SimpleNamespace(id=8), object())
    assert calls == [(17, 8)]
    assert result.media_type == "image/png"
    assert result.headers["Cache-Control"] == "private, max-age=300"
    assert result.headers["Vary"] == "Authorization"
    assert Image.open(io.BytesIO(result.body)).size == (256, 256)


def test_tile_route_rejects_non_raster_layer(tmp_path, monkeypatch):
    monkeypatch.setattr(studio, "_layer_for_user", lambda *args: SimpleNamespace(layer_type="vector"))
    with pytest.raises(HTTPException) as error:
        studio.layer_raster_tile(17, 0, 0, 0, None, SimpleNamespace(id=8), object())
    assert error.value.status_code == 400


def test_cache_pruning_counts_profile_sidecars(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    folder = cache / "v1" / "profile"
    folder.mkdir(parents=True)
    profile = folder / "display-profile.json"
    tile = folder / "0" / "0" / "0.png"
    tile.parent.mkdir(parents=True)
    profile.write_bytes(b"p" * 60)
    tile.write_bytes(b"t" * 60)
    service = raster_tiles.RasterTileService(cache)
    monkeypatch.setattr(raster_tiles.RasterTileService, "MAX_CACHE_BYTES", 100)
    service._prune_cache()
    remaining = [path for path in cache.rglob("*") if path.is_file()]
    assert sum(path.stat().st_size for path in remaining) <= 85
