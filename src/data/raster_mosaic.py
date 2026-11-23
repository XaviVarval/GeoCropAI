"""Safely turn a ZIP of adjacent GeoTIFF tiles into a window-readable VRT."""

from __future__ import annotations

import math
import os
import re
import stat
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path

import rasterio
from rasterio.errors import RasterioIOError


_GDAL_DTYPES = {
    "uint8": "Byte",
    "int8": "Int8",
    "uint16": "UInt16",
    "int16": "Int16",
    "uint32": "UInt32",
    "int32": "Int32",
    "uint64": "UInt64",
    "int64": "Int64",
    "float32": "Float32",
    "float64": "Float64",
    "complex64": "CFloat32",
    "complex128": "CFloat64",
}

# The 16-tile Cherry export is roughly 380 million pixels. A very small
# compressed TIFF can still declare implausibly large dimensions, so bound
# the logical VRT canvas independently from ZIP byte limits.
MAX_MOSAIC_PIXELS = 1_000_000_000


@dataclass(frozen=True, slots=True)
class MosaicBuildResult:
    vrt_path: Path
    tile_paths: tuple[Path, ...]
    metadata: dict


@dataclass(frozen=True, slots=True)
class _Tile:
    name: str
    width: int
    height: int
    column: int
    row: int


def _safe_member_name(info: zipfile.ZipInfo) -> str:
    name = info.filename
    member_path = name[:-1] if info.is_dir() else name
    parts = member_path.split("/")
    if (
        not member_path
        or name.startswith("/")
        or "\\" in name
        or "\x00" in name
        or any(part in ("", ".", "..") or ":" in part for part in parts)
        or re.match(r"^[A-Za-z]:", name)
    ):
        raise ValueError(f"Unsafe ZIP member path: {name!r}")
    kind = stat.S_IFMT(info.external_attr >> 16)
    if info.flag_bits & (0x01 | 0x40):
        raise ValueError(f"Encrypted ZIP member is not accepted: {name!r}")
    if info.is_dir():
        if kind not in (0, stat.S_IFDIR) or info.file_size:
            raise ValueError(f"ZIP directory is not safe (possibly symlink): {name!r}")
    else:
        if kind not in (0, stat.S_IFREG):
            raise ValueError(f"ZIP member is not a regular file (possibly symlink): {name!r}")
        if not name.lower().endswith((".tif", ".tiff")):
            raise ValueError(f"Only TIFF files are accepted: {name!r}")
    return member_path


def _members(archive: zipfile.ZipFile, max_members: int, byte_limit: int) -> list[zipfile.ZipInfo]:
    all_infos = archive.infolist()
    if not all_infos:
        raise ValueError("ZIP contains no TIFF tiles")
    if len(all_infos) > max_members:
        raise ValueError("ZIP member count exceeds max_members")
    names: set[str] = set()
    file_infos: list[zipfile.ZipInfo] = []
    total_size = 0
    for info in all_infos:
        name = _safe_member_name(info)
        key = name.casefold()
        if key in names:
            raise ValueError(f"ZIP contains a duplicate member name: {name!r}")
        names.add(key)
        if info.is_dir():
            continue
        file_infos.append(info)
        total_size += info.file_size
        if total_size > byte_limit:
            raise ValueError("ZIP uncompressed size exceeds limit")
    if not file_infos:
        raise ValueError("ZIP contains no TIFF tiles")
    return file_infos


def _extract(archive: zipfile.ZipFile, infos: list[zipfile.ZipInfo], root: Path, byte_limit: int) -> None:
    extracted = 0
    for info in infos:
        destination = root / info.filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        member_size = 0
        with archive.open(info) as source, destination.open("xb") as target:
            while chunk := source.read(min(1024 * 1024, byte_limit - extracted + 1)):
                member_size += len(chunk)
                extracted += len(chunk)
                if extracted > byte_limit or member_size > info.file_size:
                    raise ValueError("ZIP uncompressed size exceeds limit")
                target.write(chunk)
        if member_size != info.file_size:
            raise ValueError(f"ZIP member size differs from its header: {info.filename!r}")


def _integer_offset(value: float, label: str) -> int:
    rounded = round(value)
    if not math.isfinite(value) or abs(value - rounded) > 1e-7:
        raise ValueError(f"Tile grid alignment differs at {label}")
    return rounded


def _same_nodata(left: tuple, right: tuple) -> bool:
    for first, second in zip(left, right):
        if first is None or second is None:
            if first is not second:
                return False
        elif first != second and not (math.isnan(first) and math.isnan(second)):
            return False
    return True


def _effective_band_names(dataset) -> tuple[str, ...]:
    """Match studio.py's description/tag precedence for prediction bands."""
    names = []
    for index, description in enumerate(dataset.descriptions, start=1):
        label = str(description or "").strip()
        if not label:
            tags = {str(key).casefold(): str(value).strip() for key, value in dataset.tags(index).items()}
            label = next(
                (tags[key] for key in ("band_name", "name", "long_name", "description") if tags.get(key)),
                "",
            )
        names.append(label or f"Banda {index}")
    return tuple(names)


def _validate_tiles(root: Path, infos: list[zipfile.ZipInfo]):
    gee_prefixes = [
        match.group(1) if (match := re.fullmatch(
            r"(.+)-\d{10}-\d{10}\.(?:tif|tiff)", Path(info.filename).name, re.IGNORECASE,
        )) else None
        for info in infos
    ]
    if any(prefix is not None for prefix in gee_prefixes) and (
        any(prefix is None for prefix in gee_prefixes) or len(set(gee_prefixes)) != 1
    ):
        raise ValueError(
            "El ZIP contiene teselas de más de una exportación GEE o nombres modificados. "
            "Incluye solo todos los TIFF de una misma exportación: deben compartir el prefijo "
            "y diferir únicamente en los dos índices de tesela. No mezcles años, fechas ni "
            "exportaciones distintas. Si Drive entregó un solo GeoTIFF, súbelo como TIFF individual."
        )
    tiles: list[_Tile] = []
    reference = None
    crs = None
    dtypes = None
    descriptions = None
    nodatavals = None
    for info in infos:
        with rasterio.open(root / info.filename) as dataset:
            if dataset.driver != "GTiff" or dataset.count < 1 or dataset.crs is None:
                raise ValueError(f"Invalid georeferenced GeoTIFF: {info.filename!r}")
            transform = dataset.transform
            if (
                not all(math.isfinite(v) for v in transform[:6])
                or transform.a <= 0
                or transform.e >= 0
                or abs(transform.b) > 1e-12
                or abs(transform.d) > 1e-12
            ):
                raise ValueError(f"Tile has unsupported rotated or invalid grid: {info.filename!r}")
            if reference is None:
                reference = transform
                crs = dataset.crs
                dtypes = dataset.dtypes
                descriptions = _effective_band_names(dataset)
                nodatavals = dataset.nodatavals
                if any(dtype not in _GDAL_DTYPES for dtype in dtypes):
                    raise ValueError(f"Unsupported raster dtype: {dtypes!r}")
                column = row = 0
            else:
                if dataset.crs != crs:
                    raise ValueError(f"Tile CRS differs: {info.filename!r}")
                if dataset.count != len(dtypes):
                    raise ValueError(f"Tile band count differs: {info.filename!r}")
                if _effective_band_names(dataset) != descriptions:
                    raise ValueError(f"Tile band descriptions differ: {info.filename!r}")
                if dataset.dtypes != dtypes:
                    raise ValueError(f"Tile dtype differs: {info.filename!r}")
                if not _same_nodata(dataset.nodatavals, nodatavals):
                    raise ValueError(f"Tile nodata values differ: {info.filename!r}")
                if not math.isclose(transform.a, reference.a, rel_tol=1e-9) or not math.isclose(
                    transform.e, reference.e, rel_tol=1e-9
                ):
                    raise ValueError(f"Tile grid resolution differs: {info.filename!r}")
                column = _integer_offset((transform.c - reference.c) / reference.a, info.filename)
                row = _integer_offset((reference.f - transform.f) / -reference.e, info.filename)
                if (
                    _integer_offset(
                        (transform.c + dataset.width * transform.a - reference.c) / reference.a,
                        info.filename,
                    )
                    != column + dataset.width
                    or _integer_offset(
                        (reference.f - transform.f - dataset.height * transform.e) / -reference.e,
                        info.filename,
                    )
                    != row + dataset.height
                ):
                    raise ValueError(f"Tile grid alignment differs at {info.filename!r}")
            tiles.append(_Tile(info.filename, dataset.width, dataset.height, column, row))

    left_column = min(tile.column for tile in tiles)
    top_row = min(tile.row for tile in tiles)
    right_column = max(tile.column + tile.width for tile in tiles)
    bottom_row = max(tile.row + tile.height for tile in tiles)
    for index, tile in enumerate(tiles):
        for other in tiles[index + 1 :]:
            if (
                tile.column < other.column + other.width
                and other.column < tile.column + tile.width
                and tile.row < other.row + other.height
                and other.row < tile.row + tile.height
            ):
                raise ValueError(f"Overlapping or duplicate grid tiles: {tile.name!r}, {other.name!r}")
    width = right_column - left_column
    height = bottom_row - top_row
    if width * height > MAX_MOSAIC_PIXELS:
        raise ValueError("Mosaic pixel count exceeds the supported limit")
    canvas_pixels = width * height
    covered_pixels = sum(tile.width * tile.height for tile in tiles)
    if covered_pixels != canvas_pixels:
        missing_pixels = canvas_pixels - covered_pixels
        missing_percent = (missing_pixels / canvas_pixels * 100) if canvas_pixels else 0.0
        raise ValueError(
            f"Mosaico incompleto: faltan {missing_pixels} píxeles "
            f"({missing_percent:.2f}%) dentro de la cuadrícula. No se importó. "
            "Verifica que el ZIP corresponda a una sola exportación GEE e incluya todas las teselas GeoTIFF."
        )
    bounds = (
        reference.c + left_column * reference.a,
        reference.f + bottom_row * reference.e,
        reference.c + right_column * reference.a,
        reference.f + top_row * reference.e,
    )
    return tiles, crs, dtypes, descriptions, nodatavals, width, height, left_column, top_row, bounds


def _write_vrt(path: Path, root: Path, infos: list[zipfile.ZipInfo]) -> dict:
    (
        tiles, crs, dtypes, descriptions, nodatavals,
        width, height, left_column, top_row, bounds,
    ) = _validate_tiles(root, infos)
    with rasterio.open(root / infos[0].filename) as first:
        x_resolution = first.transform.a
        y_resolution = first.transform.e
    vrt = ET.Element("VRTDataset", rasterXSize=str(width), rasterYSize=str(height))
    ET.SubElement(vrt, "SRS").text = crs.to_wkt()
    ET.SubElement(vrt, "GeoTransform").text = ", ".join(
        format(value, ".17g") for value in (bounds[0], x_resolution, 0, bounds[3], 0, y_resolution)
    )
    for band_number, (dtype, description, nodata) in enumerate(zip(dtypes, descriptions, nodatavals), 1):
        band = ET.SubElement(vrt, "VRTRasterBand", dataType=_GDAL_DTYPES[dtype], band=str(band_number))
        ET.SubElement(band, "Description").text = description
        if nodata is not None:
            ET.SubElement(band, "NoDataValue").text = str(nodata)
        for tile in tiles:
            source = ET.SubElement(band, "SimpleSource")
            ET.SubElement(source, "SourceFilename", relativeToVRT="1").text = (
                "tiles/" + tile.name
            )
            ET.SubElement(source, "SourceBand").text = str(band_number)
            ET.SubElement(
                source,
                "SrcRect",
                xOff="0",
                yOff="0",
                xSize=str(tile.width),
                ySize=str(tile.height),
            )
            ET.SubElement(
                source,
                "DstRect",
                xOff=str(tile.column - left_column),
                yOff=str(tile.row - top_row),
                xSize=str(tile.width),
                ySize=str(tile.height),
            )
    ET.ElementTree(vrt).write(path, encoding="utf-8", xml_declaration=True)
    return {
        "tile_count": len(tiles),
        "source_filenames": [tile.name for tile in tiles],
        "bounds": bounds,
        "rectangular_coverage": True,
        "crs": crs.to_string(),
        "band_count": len(dtypes),
        "width": width,
        "height": height,
    }


def build_raster_mosaic(
    zip_path: Path,
    output_dir: Path,
    *,
    max_uncompressed_bytes: int,
    max_members: int = 256,
) -> MosaicBuildResult:
    """Validate a bounded tile archive and create a relative-source GDAL VRT.

    ``output_dir`` must be absent or empty, so existing data is never replaced.
    Rectangular coverage means the supplied tile footprints fill their envelope.
    An omitted outer row cannot be inferred without expected bounds or a manifest.
    """
    zip_path = Path(zip_path)
    output_dir = Path(output_dir)
    if max_uncompressed_bytes <= 0 or max_members <= 0:
        raise ValueError("Archive byte and member limits must be positive")
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise ValueError("Output directory must be absent or empty")

    try:
        with zipfile.ZipFile(zip_path) as archive:
            infos = _members(archive, max_members, max_uncompressed_bytes)
            output_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".raster-mosaic-", dir=output_dir) as staging_name:
                staging = Path(staging_name)
                tile_root = staging / "tiles"
                _extract(archive, infos, tile_root, max_uncompressed_bytes)
                metadata = _write_vrt(staging / "mosaic.vrt", tile_root, infos)
                os.replace(tile_root, output_dir / "tiles")
                os.replace(staging / "mosaic.vrt", output_dir / "mosaic.vrt")
    except (zipfile.BadZipFile, zipfile.LargeZipFile) as exc:
        raise ValueError(f"Invalid ZIP archive: {exc}") from exc
    except RasterioIOError as exc:
        raise ValueError(f"Invalid GeoTIFF tile: {exc}") from exc

    return MosaicBuildResult(
        vrt_path=output_dir / "mosaic.vrt",
        tile_paths=tuple(output_dir / "tiles" / info.filename for info in infos),
        metadata=metadata,
    )
