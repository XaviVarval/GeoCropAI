"""Behavior and archive-safety tests for Earth Engine tile mosaics."""

from __future__ import annotations

import stat
import os
import struct
import zipfile
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from rasterio.windows import Window

from src.data.raster_mosaic import build_raster_mosaic


def _tile(
    x: float,
    y: float,
    value: int,
    *,
    count: int = 2,
    dtype: str = "uint16",
    crs: str = "EPSG:32618",
    resolution: float = 1,
    descriptions: tuple[str, ...] | None = None,
    tags_by_band: tuple[dict[str, str], ...] | None = None,
    nodata: float | None = None,
) -> bytes:
    with MemoryFile() as memory:
        with memory.open(
            driver="GTiff",
            width=3,
            height=2,
            count=count,
            dtype=dtype,
            crs=crs,
            transform=from_origin(x, y, resolution, resolution),
            nodata=nodata,
        ) as dataset:
            dataset.write(np.full((count, 2, 3), value, dtype=dtype))
            if descriptions is None:
                dataset.descriptions = tuple(f"band_{n}" for n in range(1, count + 1))
            elif descriptions:
                dataset.descriptions = descriptions
            if tags_by_band:
                for index, tags in enumerate(tags_by_band, start=1):
                    dataset.update_tags(index, **tags)
        return memory.read()


def _archive(path: Path, entries: list[tuple[str | zipfile.ZipInfo, bytes]]) -> Path:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries:
            archive.writestr(name, data)
    return path


@pytest.fixture
def four_tiles() -> list[tuple[str, bytes]]:
    return [
        ("export/tl.tif", _tile(100, 204, 11)),
        ("export/tr.tif", _tile(103, 204, 12)),
        ("export/bl.tif", _tile(100, 202, 21)),
        ("export/br.tif", _tile(103, 202, 22)),
    ]


def test_builds_readable_vrt_with_relative_sources(tmp_path: Path, four_tiles) -> None:
    archive = _archive(tmp_path / "tiles.zip", four_tiles)
    output = tmp_path / "mosaic"

    result = build_raster_mosaic(archive, output, max_uncompressed_bytes=100_000)

    assert result.vrt_path == output / "mosaic.vrt"
    assert len(result.tile_paths) == 4
    assert all(path.is_file() for path in result.tile_paths)
    assert result.metadata["tile_count"] == 4
    assert result.metadata["source_filenames"] == [name for name, _ in four_tiles]
    assert result.metadata["bounds"] == (100.0, 200.0, 106.0, 204.0)
    assert result.metadata["rectangular_coverage"] is True
    assert "complete_coverage" not in result.metadata
    assert 'relativeToVRT="1"' in result.vrt_path.read_text()

    with rasterio.open(result.vrt_path) as dataset:
        assert (dataset.width, dataset.height, dataset.count) == (6, 4, 2)
        assert dataset.crs == rasterio.CRS.from_string("EPSG:32618")
        assert dataset.descriptions == ("band_1", "band_2")
        assert dataset.read(1, window=Window(2, 1, 2, 2)).tolist() == [
            [11, 12],
            [21, 22],
        ]


def test_preserves_nodata_in_vrt_and_accepts_empty_output_directory(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    archive = _archive(bundle / "source.zip", [("single.tiff", _tile(100, 204, 1, nodata=65535))])
    output = bundle / "raster"
    output.mkdir()

    result = build_raster_mosaic(archive, output, max_uncompressed_bytes=100_000)

    assert result.metadata["rectangular_coverage"] is True
    with rasterio.open(result.vrt_path) as dataset:
        assert dataset.descriptions == ("band_1", "band_2")
        assert dataset.nodatavals == (65535, 65535)


def test_uses_effective_band_names_from_tags_without_descriptions(tmp_path: Path) -> None:
    names = ("B11_flor23", "NDVI_inv23", "B04", "B03") + tuple(
        f"feature_{index}" for index in range(5, 51)
    )
    tags = (
        {"BAND_NAME": names[0], "name": "ignored"},
        {"name": names[1]},
        {"long_name": names[2]},
        {"description": names[3]},
    ) + tuple({"band_name": name} for name in names[4:])
    tagged = _tile(
        100,
        204,
        1,
        count=50,
        descriptions=(),
        tags_by_band=tags,
    )
    described = _tile(
        103,
        204,
        2,
        count=50,
        descriptions=names,
        tags_by_band=tuple({"band_name": "ignored"} for _ in names),
    )
    archive = _archive(tmp_path / "tiles.zip", [("tagged.tif", tagged), ("described.tif", described)])

    result = build_raster_mosaic(archive, tmp_path / "raster", max_uncompressed_bytes=100_000)

    with rasterio.open(result.tile_paths[0]) as source:
        assert source.descriptions == (None,) * 50
    with rasterio.open(result.vrt_path) as dataset:
        assert dataset.count == 50
        assert dataset.descriptions == names
        assert dataset.read(1, window=Window(2, 0, 2, 1)).tolist() == [[1, 2]]


def test_rejects_different_effective_band_names_in_tags(tmp_path: Path) -> None:
    archive = _archive(
        tmp_path / "tiles.zip",
        [
            ("left.tif", _tile(100, 204, 1, count=1, descriptions=(), tags_by_band=({"band_name": "B02"},))),
            ("right.tif", _tile(103, 204, 2, count=1, descriptions=(), tags_by_band=({"name": "B03"},))),
        ],
    )
    with pytest.raises(ValueError, match="band descriptions"):
        build_raster_mosaic(archive, tmp_path / "raster", max_uncompressed_bytes=100_000)


def test_accepts_matching_nan_nodata(tmp_path: Path) -> None:
    archive = _archive(
        tmp_path / "tiles.zip",
        [
            ("left.tif", _tile(100, 204, 1, dtype="float32", nodata=float("nan"))),
            ("right.tif", _tile(103, 204, 2, dtype="float32", nodata=float("nan"))),
        ],
    )
    result = build_raster_mosaic(archive, tmp_path / "bundle", max_uncompressed_bytes=100_000)
    with rasterio.open(result.vrt_path) as dataset:
        assert all(np.isnan(value) for value in dataset.nodatavals)


@pytest.mark.parametrize(
    ("entries", "message"),
    [
        (lambda tiles: tiles[:-1], "faltan|missing"),
        (lambda tiles: tiles + [("copy.tif", tiles[0][1])], "overlap|duplicate"),
        (lambda tiles: tiles[:-1] + [("overlap.tif", _tile(102, 202, 22))], "overlap"),
        (lambda tiles: tiles[:-1] + [("shifted.tif", _tile(103.5, 202, 22))], "align"),
        (lambda tiles: tiles[:-1] + [("bands.tif", _tile(103, 202, 22, count=1))], "band"),
        (
            lambda tiles: tiles[:-1] + [("names.tif", _tile(103, 202, 22, descriptions=("x", "y")))],
            "description",
        ),
        (lambda tiles: tiles[:-1] + [("crs.tif", _tile(103, 202, 22, crs="EPSG:4326"))], "CRS"),
        (lambda tiles: tiles[:-1] + [("dtype.tif", _tile(103, 202, 22, dtype="float32"))], "dtype"),
        (lambda tiles: tiles[:-1] + [("resolution.tif", _tile(103, 202, 22, resolution=2))], "resolution"),
    ],
)
def test_rejects_incompatible_or_incomplete_grid(tmp_path: Path, four_tiles, entries, message) -> None:
    archive = _archive(tmp_path / "bad.zip", entries(four_tiles))
    with pytest.raises(ValueError, match=message):
        build_raster_mosaic(archive, tmp_path / "output", max_uncompressed_bytes=100_000)
    assert not (tmp_path / "output" / "mosaic.vrt").exists()


def test_explains_missing_grid_coverage_with_missing_pixel_count(tmp_path: Path, four_tiles) -> None:
    archive = _archive(tmp_path / "incomplete.zip", four_tiles[:-1])

    with pytest.raises(ValueError, match=r"faltan 6 píxeles \(25\.00%\).+incluya todas las teselas"):
        build_raster_mosaic(archive, tmp_path / "output", max_uncompressed_bytes=100_000)

    assert not (tmp_path / "output" / "mosaic.vrt").exists()


@pytest.mark.parametrize("name", ["../escape.tif", "/absolute.tif", "C:/drive.tif", "a\\b.tif"])
def test_rejects_unsafe_member_paths(tmp_path: Path, name: str) -> None:
    if os.name == "nt" and "\\" in name:
        pytest.skip("zipfile normalizes backslashes to separators on Windows")
    archive = _archive(tmp_path / "unsafe.zip", [(name, _tile(100, 204, 1))])
    with pytest.raises(ValueError, match="path"):
        build_raster_mosaic(archive, tmp_path / "output", max_uncompressed_bytes=100_000)
    assert not (tmp_path / "escape.tif").exists()


def test_accepts_safe_directory_entries_without_extraction(tmp_path: Path, four_tiles) -> None:
    archive = _archive(tmp_path / "tiles.zip", [("export/", b"")] + four_tiles)
    output = tmp_path / "raster"
    result = build_raster_mosaic(archive, output, max_uncompressed_bytes=100_000)

    assert result.metadata["tile_count"] == 4
    assert result.metadata["rectangular_coverage"] is True
    assert result.tile_paths == tuple(output / "tiles" / name for name, _ in four_tiles)
    with rasterio.open(result.vrt_path) as dataset:
        assert dataset.read(1, window=Window(2, 1, 2, 2)).tolist() == [[11, 12], [21, 22]]
    with pytest.raises(ValueError, match="member"):
        build_raster_mosaic(archive, tmp_path / "too_many", max_uncompressed_bytes=100_000, max_members=4)


def test_rejects_archive_with_only_directories(tmp_path: Path) -> None:
    archive = _archive(tmp_path / "empty.zip", [("export/", b"")])
    with pytest.raises(ValueError, match="no TIFF"):
        build_raster_mosaic(archive, tmp_path / "raster", max_uncompressed_bytes=100_000)


@pytest.mark.parametrize("name", ["../escape/", "/absolute/", "a\\b/"])
def test_rejects_unsafe_directory_paths(tmp_path: Path, name: str) -> None:
    if os.name == "nt" and "\\" in name:
        pytest.skip("zipfile normalizes backslashes to separators on Windows")
    archive = _archive(tmp_path / "unsafe.zip", [(name, b""), ("tile.tif", _tile(100, 204, 1))])
    with pytest.raises(ValueError, match="path"):
        build_raster_mosaic(archive, tmp_path / "raster", max_uncompressed_bytes=100_000)


def test_rejects_symlink_member(tmp_path: Path) -> None:
    info = zipfile.ZipInfo("linked.tif")
    info.create_system = 3
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    archive = _archive(tmp_path / "symlink.zip", [(info, b"elsewhere")])
    with pytest.raises(ValueError, match="symlink|regular"):
        build_raster_mosaic(archive, tmp_path / "output", max_uncompressed_bytes=100_000)


def test_rejects_symlink_disguised_as_directory(tmp_path: Path) -> None:
    info = zipfile.ZipInfo("linked/")
    info.create_system = 3
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    archive = _archive(tmp_path / "symlink.zip", [(info, b""), ("tile.tif", _tile(100, 204, 1))])
    with pytest.raises(ValueError, match="symlink|regular"):
        build_raster_mosaic(archive, tmp_path / "output", max_uncompressed_bytes=100_000)


def test_rejects_encrypted_member_before_extraction(tmp_path: Path) -> None:
    archive = _archive(tmp_path / "encrypted.zip", [("tile.tif", _tile(100, 204, 1))])
    data = bytearray(archive.read_bytes())
    local = data.index(b"PK\x03\x04")
    central = data.index(b"PK\x01\x02")
    struct.pack_into("<H", data, local + 6, struct.unpack_from("<H", data, local + 6)[0] | 1)
    struct.pack_into("<H", data, central + 8, struct.unpack_from("<H", data, central + 8)[0] | 1)
    archive.write_bytes(data)

    with pytest.raises(ValueError, match="Encrypted"):
        build_raster_mosaic(archive, tmp_path / "output", max_uncompressed_bytes=100_000)


def test_rejects_tiff_extension_with_invalid_contents(tmp_path: Path) -> None:
    archive = _archive(tmp_path / "invalid.zip", [("fake.tif", b"not a GeoTIFF")])
    with pytest.raises(ValueError, match="Invalid GeoTIFF"):
        build_raster_mosaic(archive, tmp_path / "output", max_uncompressed_bytes=100_000)


def test_rejects_non_tiff_duplicate_name_and_archive_limits(tmp_path: Path) -> None:
    tile = _tile(100, 204, 1)
    for entries, kwargs, message in [
        ([("readme.txt", b"text")], {}, "TIFF"),
        ([("same.tif", tile), ("same.tif", tile)], {}, "duplicate"),
        ([("one.tif", tile)], {"max_uncompressed_bytes": len(tile) - 1}, "limit"),
        ([("one.tif", tile), ("two.tif", tile)], {"max_members": 1}, "member"),
    ]:
        archive = _archive(tmp_path / "bad.zip", entries)
        with pytest.raises(ValueError, match=message):
            build_raster_mosaic(
                archive,
                tmp_path / "output",
                max_uncompressed_bytes=kwargs.get("max_uncompressed_bytes", 100_000),
                max_members=kwargs.get("max_members", 256),
            )


def test_rejects_tiles_mixed_from_different_gee_exports(tmp_path: Path) -> None:
    archive = _archive(tmp_path / "mixed.zip", [
        ("stack_2022-0000000000-0000000000.tif", _tile(100, 204, 1)),
        ("stack_2023-0000000003-0000000000.tif", _tile(103, 204, 2)),
    ])
    with pytest.raises(ValueError, match="misma exportación"):
        build_raster_mosaic(archive, tmp_path / "output", max_uncompressed_bytes=100_000)
