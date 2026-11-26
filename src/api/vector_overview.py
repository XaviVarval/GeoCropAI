"""Bounded, cached whole-layer image summaries for large GeoJSON layers.

The source remains the authority. The overview is a derived transparent PNG
whose footprint includes every source feature; bounded viewport GeoJSON stays
on top for precise boundaries and interaction. It is prepared in a background
worker from the private GeoPackage viewport index, never in an HTTP worker.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import tempfile
from typing import Any

from PIL import Image, ImageChops, ImageDraw

MAX_PIXELS = 4_000_000
MAX_DIMENSION = 3_072
OVERVIEW_RENDERER_VERSION = 2
MAX_CACHE_BYTES = int(os.environ.get("GEOCROPAI_VECTOR_OVERVIEW_CACHE_BYTES", str(1024**3)))
WEB_MERCATOR_RADIUS = 6_378_137.0
MAX_MERCATOR_LATITUDE = 85.0511287798066
_COLOR = re.compile(r"^#[0-9a-fA-F]{6}$")
_CATEGORY_ID = re.compile(r"^\d{1,6}$")


class VectorOverviewError(ValueError):
    """The source index cannot be rendered as a safe overview."""


def _signature(path: Path) -> tuple[int, int, int, int, int]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _number_token(value: int | float) -> str:
    if value == 0:
        return "0"
    if isinstance(value, int):
        return str(value)
    return format(value, ".15g")


def _value_token(value: Any) -> str | None:
    if isinstance(value, str):
        return f"string:{value}"
    if isinstance(value, bool):
        return f"boolean:{str(value).lower()}"
    if isinstance(value, (int, float)) and math.isfinite(value):
        return f"number:{_number_token(value)}"
    return None


def _matches_filter(feature: dict, field: str, accepted: set[str] | None) -> bool:
    if not field or accepted is None:
        return True
    properties = feature.get("properties")
    token = _value_token(properties.get(field)) if isinstance(properties, dict) else None
    return token in accepted


def _project(lon: float, lat: float) -> tuple[float, float]:
    lat = max(-MAX_MERCATOR_LATITUDE, min(MAX_MERCATOR_LATITUDE, lat))
    x = WEB_MERCATOR_RADIUS * math.radians(lon)
    y = WEB_MERCATOR_RADIUS * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))
    return x, y


def _image_dimensions(bounds: tuple[float, float, float, float]) -> tuple[int, int, tuple[float, float, float, float]]:
    west, south, east, north = bounds
    if not all(math.isfinite(value) for value in bounds) or west >= east or south >= north:
        raise VectorOverviewError("La extensión de la capa no es válida para crear la vista general.")
    min_x, min_y = _project(west, south)
    max_x, max_y = _project(east, north)
    width_m, height_m = max_x - min_x, max_y - min_y
    if width_m <= 0 or height_m <= 0:
        raise VectorOverviewError("La capa no tiene una extensión espacial visible.")
    scale = min(MAX_DIMENSION / width_m, MAX_DIMENSION / height_m, math.sqrt(MAX_PIXELS / (width_m * height_m)))
    width = max(1, min(MAX_DIMENSION, int(math.ceil(width_m * scale))))
    height = max(1, min(MAX_DIMENSION, int(math.ceil(height_m * scale))))
    while width * height > MAX_PIXELS:
        if width >= height:
            width -= 1
        else:
            height -= 1
    return width, height, (min_x, min_y, max_x, max_y)


def _coordinates(value: Any, bounds: tuple[float, float, float, float], width: int, height: int) -> list[tuple[float, float]]:
    if not isinstance(value, list):
        return []
    projected_bounds = bounds
    min_x, min_y, max_x, max_y = projected_bounds
    result = []
    for point in value:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            continue
        try:
            x, y = _project(float(point[0]), float(point[1]))
        except (TypeError, ValueError, OverflowError):
            continue
        px = (x - min_x) / (max_x - min_x) * (width - 1)
        py = (max_y - y) / (max_y - min_y) * (height - 1)
        result.append((px, py))
    return result


def _draw_geometry(fill: ImageDraw.ImageDraw, edge: ImageDraw.ImageDraw, geometry: Any,
                   projected_bounds: tuple[float, float, float, float], width: int, height: int) -> None:
    if not isinstance(geometry, dict):
        return
    kind = geometry.get("type")
    coordinates = geometry.get("coordinates")
    if kind == "Polygon" and isinstance(coordinates, list):
        for ring_index, ring in enumerate(coordinates):
            points = _coordinates(ring, projected_bounds, width, height)
            if len(points) < 3:
                continue
            if ring_index == 0:
                fill.polygon(points, fill=96)
            edge.line(points + [points[0]], fill=210, width=1, joint="curve")
    elif kind == "MultiPolygon" and isinstance(coordinates, list):
        for polygon in coordinates:
            _draw_geometry(fill, edge, {"type": "Polygon", "coordinates": polygon}, projected_bounds, width, height)
    elif kind in {"LineString", "LinearRing"}:
        points = _coordinates(coordinates, projected_bounds, width, height)
        if len(points) >= 2:
            edge.line(points, fill=210, width=1, joint="curve")
    elif kind == "MultiLineString" and isinstance(coordinates, list):
        for line in coordinates:
            _draw_geometry(fill, edge, {"type": "LineString", "coordinates": line}, projected_bounds, width, height)
    elif kind == "Point":
        points = _coordinates([coordinates], projected_bounds, width, height)
        if points:
            x, y = points[0]
            edge.ellipse((x - 1, y - 1, x + 1, y + 1), fill=210)
    elif kind == "MultiPoint" and isinstance(coordinates, list):
        for point in coordinates:
            _draw_geometry(fill, edge, {"type": "Point", "coordinates": point}, projected_bounds, width, height)
    elif kind == "GeometryCollection":
        for part in geometry.get("geometries", []):
            _draw_geometry(fill, edge, part, projected_bounds, width, height)


def _cache_key(layer_id: int, source: Path, checksum: str, field: str, values: list[str] | None,
               category_field: str, category_colors: dict[str, str] | None) -> str:
    signature = _signature(source)
    identity = json.dumps(
        [OVERVIEW_RENDERER_VERSION, layer_id, checksum, str(source), signature, field, values, category_field,
         sorted((category_colors or {}).items())],
        ensure_ascii=False, separators=(",", ":"),
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def overview_paths(cache_dir: Path, layer_id: int, source: Path, checksum: str, field: str,
                   values: list[str] | None, color: str, category_field: str = "",
                   category_colors: dict[str, str] | None = None) -> tuple[str, Path, Path]:
    if not _COLOR.fullmatch(color):
        raise VectorOverviewError("El color de la capa debe ser hexadecimal RGB.")
    normalized_colors = category_colors or None
    if category_field and not normalized_colors:
        raise VectorOverviewError("La paleta de clases de la capa no es válida.")
    if normalized_colors and (
        len(normalized_colors) > 100
        or any(not _CATEGORY_ID.fullmatch(key) or not _COLOR.fullmatch(value) for key, value in normalized_colors.items())
    ):
        raise VectorOverviewError("La paleta de clases de la capa no es válida.")
    key = _cache_key(layer_id, source, checksum, field, values, category_field, normalized_colors)
    directory = Path(cache_dir).resolve()
    return key, directory / f"{key}.mask.png", directory / f"{key}-{color[1:].lower()}.png"


def _bounds_from_gpkg(connection: sqlite3.Connection) -> tuple[float, float, float, float]:
    row = connection.execute(
        "SELECT min_x, min_y, max_x, max_y FROM gpkg_contents WHERE table_name = 'features'"
    ).fetchone()
    if not row or any(value is None for value in row):
        raise VectorOverviewError("No se pudo determinar la extensión completa de la capa.")
    bounds = tuple(float(value) for value in row)
    if bounds[0] < -180 or bounds[2] > 180 or bounds[1] < -90 or bounds[3] > 90:
        raise VectorOverviewError("La capa no está en coordenadas geográficas WGS84.")
    return (
        bounds[0],
        max(bounds[1], -MAX_MERCATOR_LATITUDE),
        bounds[2],
        min(bounds[3], MAX_MERCATOR_LATITUDE),
    )


def overview_bounds(index_path: Path) -> tuple[float, float, float, float]:
    """Return the full indexed WGS84 extent for the image overlay."""
    with sqlite3.connect(Path(index_path).resolve(strict=True).as_uri() + "?mode=ro", uri=True) as connection:
        connection.execute("PRAGMA query_only=ON")
        return _bounds_from_gpkg(connection)


def _write_mask(index_path: Path, mask_path: Path, source_path: Path, expected_signature: tuple[int, int, int, int, int],
                field: str, values: list[str] | None) -> tuple[float, float, float, float]:
    with sqlite3.connect(index_path.as_uri() + "?mode=ro", uri=True) as connection:
        connection.execute("PRAGMA query_only=ON")
        bounds = _bounds_from_gpkg(connection)
        width, height, projected_bounds = _image_dimensions(bounds)
        fill_image = Image.new("L", (width, height), 0)
        edge_image = Image.new("L", (width, height), 0)
        fill_draw, edge_draw = ImageDraw.Draw(fill_image), ImageDraw.Draw(edge_image)
        accepted = None if values is None else set(values)
        cursor = connection.execute("SELECT feature_json FROM features ORDER BY fid")
        for (raw,) in cursor:
            try:
                feature = json.loads(raw)
            except (TypeError, ValueError):
                continue
            if not isinstance(feature, dict) or not _matches_filter(feature, field, accepted):
                continue
            _draw_geometry(fill_draw, edge_draw, feature.get("geometry"), projected_bounds, width, height)
        mask = ImageChops.lighter(fill_image, edge_image)
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(prefix=".overview-mask-", suffix=".png", dir=mask_path.parent, delete=False) as stream:
                temporary = Path(stream.name)
            mask.save(temporary, format="PNG", optimize=False)
            temporary.replace(mask_path)
        finally:
            fill_image.close()
            edge_image.close()
            mask.close()
            if temporary and temporary.exists():
                temporary.unlink()
    if _signature(source_path) != expected_signature:
        mask_path.unlink(missing_ok=True)
        raise VectorOverviewError("La capa cambió mientras se preparaba la vista general.")
    return bounds


def _draw_categorical_geometry(draw: ImageDraw.ImageDraw, geometry: Any,
                               projected_bounds: tuple[float, float, float, float],
                               width: int, height: int, color: tuple[int, int, int, int]) -> None:
    if not isinstance(geometry, dict):
        return
    kind = geometry.get("type")
    coordinates = geometry.get("coordinates")
    if kind == "Polygon" and isinstance(coordinates, list):
        for ring_index, ring in enumerate(coordinates):
            points = _coordinates(ring, projected_bounds, width, height)
            if len(points) < 3:
                continue
            if ring_index == 0:
                draw.polygon(points, fill=color)
            draw.line(points + [points[0]], fill=(12, 20, 26, 238), width=1, joint="curve")
    elif kind == "MultiPolygon" and isinstance(coordinates, list):
        for polygon in coordinates:
            _draw_categorical_geometry(draw, {"type": "Polygon", "coordinates": polygon}, projected_bounds, width, height, color)
    elif kind in {"LineString", "LinearRing"}:
        points = _coordinates(coordinates, projected_bounds, width, height)
        if len(points) >= 2:
            draw.line(points, fill=color, width=2, joint="curve")
    elif kind == "MultiLineString" and isinstance(coordinates, list):
        for line in coordinates:
            _draw_categorical_geometry(draw, {"type": "LineString", "coordinates": line}, projected_bounds, width, height, color)
    elif kind == "Point":
        points = _coordinates([coordinates], projected_bounds, width, height)
        if points:
            x, y = points[0]
            draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=color)
    elif kind == "MultiPoint" and isinstance(coordinates, list):
        for point in coordinates:
            _draw_categorical_geometry(draw, {"type": "Point", "coordinates": point}, projected_bounds, width, height, color)
    elif kind == "GeometryCollection":
        for part in geometry.get("geometries", []):
            _draw_categorical_geometry(draw, part, projected_bounds, width, height, color)


def _write_categorical(index_path: Path, output_path: Path, source_path: Path,
                       expected_signature: tuple[int, int, int, int, int], field: str,
                       values: list[str] | None, category_field: str,
                       category_colors: dict[str, str]) -> tuple[float, float, float, float]:
    with sqlite3.connect(index_path.as_uri() + "?mode=ro", uri=True) as connection:
        connection.execute("PRAGMA query_only=ON")
        bounds = _bounds_from_gpkg(connection)
        width, height, projected_bounds = _image_dimensions(bounds)
        image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        accepted = None if values is None else set(values)
        cursor = connection.execute("SELECT feature_json FROM features ORDER BY fid")
        for (raw,) in cursor:
            try:
                feature = json.loads(raw)
            except (TypeError, ValueError):
                continue
            if not isinstance(feature, dict) or not _matches_filter(feature, field, accepted):
                continue
            properties = feature.get("properties")
            category = properties.get(category_field) if isinstance(properties, dict) else None
            color = category_colors.get(str(category))
            if color is None:
                continue
            rgb = tuple(int(color[index:index + 2], 16) for index in (1, 3, 5))
            _draw_categorical_geometry(draw, feature.get("geometry"), projected_bounds, width, height, rgb + (184,))
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(prefix=".overview-classes-", suffix=".png", dir=output_path.parent, delete=False) as stream:
                temporary = Path(stream.name)
            image.save(temporary, format="PNG", optimize=False)
            temporary.replace(output_path)
        finally:
            image.close()
            if temporary and temporary.exists():
                temporary.unlink()
    if _signature(source_path) != expected_signature:
        output_path.unlink(missing_ok=True)
        raise VectorOverviewError("La capa cambió mientras se preparaba la vista general.")
    return bounds


def _colorize(mask_path: Path, output_path: Path, color: str) -> None:
    rgb = tuple(int(color[index:index + 2], 16) for index in (1, 3, 5))
    with Image.open(mask_path) as mask:
        alpha = mask.convert("L")
        rgba = Image.new("RGBA", alpha.size, rgb + (0,))
        rgba.putalpha(alpha)
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(prefix=".overview-image-", suffix=".png", dir=output_path.parent, delete=False) as stream:
                temporary = Path(stream.name)
            rgba.save(temporary, format="PNG", optimize=False)
            temporary.replace(output_path)
        finally:
            alpha.close()
            rgba.close()
            if temporary and temporary.exists():
                temporary.unlink()


def _prune_cache(cache_dir: Path, protected: set[Path]) -> None:
    files = [path for path in cache_dir.glob("*.png") if path.is_file()]
    total = sum(path.stat().st_size for path in files)
    if total <= MAX_CACHE_BYTES:
        return
    for path in sorted((item for item in files if item not in protected), key=lambda item: item.stat().st_mtime_ns):
        try:
            total -= path.stat().st_size
            path.unlink()
        except FileNotFoundError:
            continue
        if total <= MAX_CACHE_BYTES * 0.85:
            break


def build_overview(index_path: Path, source_path: Path, cache_dir: Path, *, layer_id: int, checksum: str,
                   field: str, values: list[str] | None, color: str, category_field: str = "",
                   category_colors: dict[str, str] | None = None) -> tuple[Path, tuple[float, float, float, float]]:
    """Create/cache a bounded PNG from every indexed feature, retaining no full collection in memory."""
    index_path = Path(index_path).resolve(strict=True)
    source_path = Path(source_path).resolve(strict=True)
    cache_dir = Path(cache_dir).resolve()
    cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    key, mask_path, output_path = overview_paths(
        cache_dir, layer_id, source_path, checksum, field, values, color, category_field, category_colors,
    )
    expected_signature = _signature(source_path)
    lock_path = cache_dir / f"{key}.lock"
    with lock_path.open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            if output_path.is_file():
                with sqlite3.connect(index_path.as_uri() + "?mode=ro", uri=True) as connection:
                    bounds = _bounds_from_gpkg(connection)
                os.utime(output_path, None)
                return output_path, bounds
            if category_field:
                bounds = _write_categorical(
                    index_path, output_path, source_path, expected_signature, field, values,
                    category_field, category_colors or {},
                )
            else:
                if not mask_path.is_file():
                    _write_mask(index_path, mask_path, source_path, expected_signature, field, values)
                with sqlite3.connect(index_path.as_uri() + "?mode=ro", uri=True) as connection:
                    bounds = _bounds_from_gpkg(connection)
                _colorize(mask_path, output_path, color)
            _prune_cache(cache_dir, {mask_path, output_path})
            return output_path, bounds
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
