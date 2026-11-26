"""Authenticated, windowed XYZ raster tiles for optional high-resolution viewing."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

from PIL import Image


class RasterTileError(ValueError):
    """A requested raster tile cannot be produced safely."""


class RasterTileService:
    CACHE_VERSION = "v1"
    TILE_SIZE = 256
    MAX_ZOOM = 20
    CACHE_PRUNE_INTERVAL = 500
    MAX_CACHE_BYTES = int(os.environ.get("GEOCROPAI_RASTER_TILE_CACHE_BYTES", str(2 * 1024**3)))
    WEB_MERCATOR_RADIUS = 6_378_137.0
    MAX_LATITUDE = 85.0511287798066

    def __init__(self, cache_dir: Path | str) -> None:
        self.cache_dir = Path(cache_dir).resolve()
        self.cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._profile_cache: OrderedDict[str, tuple[tuple[float, float], ...]] = OrderedDict()
        self._profile_cache_lock = threading.Lock()
        self._profile_locks = tuple(threading.Lock() for _ in range(32))
        self._render_slots = threading.BoundedSemaphore(4)
        self._writes_since_prune = 0
        self._prune_lock = threading.Lock()
        self._prune_state_lock = threading.Lock()
        self._prune_pending = False

    @classmethod
    def tile_bounds(cls, zoom: int, x: int, y: int) -> tuple[float, float, float, float]:
        scale = 2**zoom
        half_world = math.pi * cls.WEB_MERCATOR_RADIUS
        left = x / scale * 2 * half_world - half_world
        right = (x + 1) / scale * 2 * half_world - half_world
        top = half_world - y / scale * 2 * half_world
        bottom = half_world - (y + 1) / scale * 2 * half_world
        return left, bottom, right, top

    @classmethod
    def _validate_tile(cls, zoom: int, x: int, y: int) -> None:
        if any(isinstance(value, bool) or not isinstance(value, int) for value in (zoom, x, y)):
            raise RasterTileError("Las coordenadas XYZ deben ser enteros.")
        if zoom < 0 or zoom > cls.MAX_ZOOM:
            raise RasterTileError("El nivel de zoom raster no es válido.")
        dimension = 2**zoom
        if x < 0 or y < 0 or x >= dimension or y >= dimension:
            raise RasterTileError("La coordenada de tesela raster está fuera del mapa.")

    def render_tile(
        self,
        source_path: Path | str,
        *,
        layer_id: int,
        source_checksum: str,
        bands: tuple[int, int, int],
        zoom: int,
        x: int,
        y: int,
    ) -> bytes:
        self._validate_tile(zoom, x, y)
        source = Path(source_path).resolve(strict=True)
        if source.suffix.lower() not in {".tif", ".tiff", ".vrt"} or not source.is_file():
            raise RasterTileError("El raster de la capa no está disponible.")
        if len(bands) != 3 or any(isinstance(band, bool) or not isinstance(band, int) or band < 1 for band in bands):
            raise RasterTileError("Se requieren tres índices de banda válidos.")

        stat = source.stat()
        identity = f"{layer_id}:{source_checksum}:{stat.st_size}:{stat.st_mtime_ns}:{bands}"
        token = hashlib.sha256(identity.encode("utf-8")).hexdigest()
        directory = self.cache_dir / self.CACHE_VERSION / token
        cache_path = directory / str(zoom) / str(x) / f"{y}.png"
        cached = self._read_cache_file(cache_path)
        if cached is not None:
            return cached

        with self._render_slots:
            cached = self._read_cache_file(cache_path)
            if cached is not None:
                return cached
            body = self._render(source, bands, zoom, x, y, token, directory)
            cache_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            temporary: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(prefix=".tile-", suffix=".png", dir=cache_path.parent, delete=False) as stream:
                    stream.write(body)
                    temporary = Path(stream.name)
                temporary.replace(cache_path)
            finally:
                if temporary and temporary.exists():
                    temporary.unlink()
            self._record_cache_write()
            return body

    @staticmethod
    def _read_cache_file(path: Path) -> bytes | None:
        try:
            return path.read_bytes()
        except FileNotFoundError:
            return None

    def _render(self, source: Path, bands: tuple[int, int, int], zoom: int, x: int, y: int, token: str, directory: Path) -> bytes:
        try:
            import numpy as np
            import rasterio
            from rasterio.errors import RasterioError
            from rasterio.enums import Resampling
            from rasterio.vrt import WarpedVRT
        except ImportError as exc:
            raise RasterTileError("La visualización raster de alta resolución no está instalada.") from exc

        try:
            with rasterio.open(source) as dataset:
                if max(bands) > dataset.count:
                    raise RasterTileError("Una banda solicitada no existe en este GeoTIFF.")
                profile = self._get_profile(dataset, bands, token, directory, np)
                with WarpedVRT(dataset, crs="EPSG:3857", resampling=Resampling.bilinear) as vrt:
                    left, bottom, right, top = self.tile_bounds(zoom, x, y)
                    values = self._read_window(vrt, bands, left, bottom, right, top, np)
                rgb = []
                valid = np.ones((self.TILE_SIZE, self.TILE_SIZE), dtype=bool)
                for index, array in enumerate(values):
                    mask = np.ma.getmaskarray(array)
                    valid &= ~mask & np.isfinite(array.filled(np.nan))
                    low, high = profile[index]
                    data = np.nan_to_num(array.filled(low), nan=low, posinf=high, neginf=low)
                    scaled = np.clip((data - low) / max(high - low, 1e-9), 0, 1)
                    rgb.append((scaled * 255).astype("uint8"))
                rgba = np.dstack((*rgb, valid.astype("uint8") * 255))
                image = Image.fromarray(rgba, mode="RGBA")
                from io import BytesIO
                stream = BytesIO()
                image.save(stream, format="PNG", optimize=False)
                return stream.getvalue()
        except RasterTileError:
            raise
        except (OSError, ValueError, IndexError, RasterioError) as exc:
            raise RasterTileError("No fue posible generar la tesela raster solicitada.") from exc

    def _get_profile(self, dataset: Any, bands: tuple[int, int, int], token: str, directory: Path, np: Any) -> tuple[tuple[float, float], ...]:
        profile_path = directory / "display-profile.json"
        profile_lock = self._profile_locks[int(token[:8], 16) % len(self._profile_locks)]
        with profile_lock:
            with self._profile_cache_lock:
                cached = self._profile_cache.get(token)
                if cached:
                    self._profile_cache.move_to_end(token)
                    return cached
            try:
                stored = json.loads(profile_path.read_text(encoding="utf-8"))
                values = tuple((float(item[0]), float(item[1])) for item in stored)
                if len(values) == 3 and all(math.isfinite(part) for item in values for part in item):
                    with self._profile_cache_lock:
                        self._profile_cache[token] = values
                        self._trim_profiles()
                    return values
            except (OSError, ValueError, TypeError, IndexError):
                pass

            out_height = max(1, min(1024, dataset.height))
            out_width = max(1, min(1024, dataset.width))
            sample = dataset.read(bands, out_shape=(3, out_height, out_width), masked=True).astype("float32")
            ranges: list[tuple[float, float]] = []
            for channel in sample:
                values = channel.compressed()
                values = values[np.isfinite(values)]
                if values.size:
                    low, high = np.percentile(values, [2, 98])
                    if high <= low:
                        high = low + 1.0
                    ranges.append((float(low), float(high)))
                else:
                    ranges.append((0.0, 1.0))
            profile = tuple(ranges)
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            temporary: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(prefix=".profile-", suffix=".json", dir=directory, mode="w", encoding="utf-8", delete=False) as stream:
                    json.dump(profile, stream)
                    temporary = Path(stream.name)
                temporary.replace(profile_path)
            finally:
                if temporary and temporary.exists():
                    temporary.unlink()
            with self._profile_cache_lock:
                self._profile_cache[token] = profile
                self._trim_profiles()
            return profile

    def _trim_profiles(self) -> None:
        while len(self._profile_cache) > 32:
            self._profile_cache.popitem(last=False)

    def _record_cache_write(self) -> None:
        should_schedule = False
        with self._prune_state_lock:
            self._writes_since_prune += 1
            if self._writes_since_prune >= self.CACHE_PRUNE_INTERVAL and not self._prune_pending:
                self._writes_since_prune = 0
                self._prune_pending = True
                should_schedule = True
        if should_schedule:
            self._start_cache_prune()

    def _start_cache_prune(self) -> None:
        try:
            threading.Thread(target=self._run_cache_prune, name="raster-cache-prune", daemon=True).start()
        except RuntimeError:
            with self._prune_state_lock:
                self._prune_pending = False

    def _run_cache_prune(self) -> None:
        try:
            self._prune_cache()
        finally:
            should_schedule = False
            with self._prune_state_lock:
                self._prune_pending = False
                if self._writes_since_prune >= self.CACHE_PRUNE_INTERVAL:
                    self._writes_since_prune = 0
                    self._prune_pending = True
                    should_schedule = True
            if should_schedule:
                self._start_cache_prune()

    def _read_window(self, vrt: Any, bands: tuple[int, int, int], left: float, bottom: float, right: float, top: float, np: Any) -> Any:
        source_left, source_bottom, source_right, source_top = vrt.bounds
        clip_left, clip_bottom = max(left, source_left), max(bottom, source_bottom)
        clip_right, clip_top = min(right, source_right), min(top, source_top)
        values = np.ma.masked_all((3, self.TILE_SIZE, self.TILE_SIZE), dtype="float32")
        if clip_left >= clip_right or clip_bottom >= clip_top:
            return values
        col_start = max(0, min(self.TILE_SIZE - 1, math.floor((clip_left - left) / (right - left) * self.TILE_SIZE)))
        col_end = max(col_start + 1, min(self.TILE_SIZE, math.ceil((clip_right - left) / (right - left) * self.TILE_SIZE)))
        row_start = max(0, min(self.TILE_SIZE - 1, math.floor((top - clip_top) / (top - bottom) * self.TILE_SIZE)))
        row_end = max(row_start + 1, min(self.TILE_SIZE, math.ceil((top - clip_bottom) / (top - bottom) * self.TILE_SIZE)))
        window = vrt.window(clip_left, clip_bottom, clip_right, clip_top)
        sample = vrt.read(bands, window=window, out_shape=(3, row_end - row_start, col_end - col_start), masked=True)
        values[:, row_start:row_end, col_start:col_end] = sample
        return values

    def _prune_cache(self) -> None:
        if not self._prune_lock.acquire(blocking=False):
            return
        try:
            with self._prune_state_lock:
                self._writes_since_prune = 0
            files: list[tuple[int, int, Path]] = []
            for path in self.cache_dir.rglob("*"):
                if path.is_symlink() or not path.is_file():
                    continue
                try:
                    stat = path.stat()
                    files.append((stat.st_mtime_ns, stat.st_size, path))
                except FileNotFoundError:
                    continue
            total = sum(size for _, size, _ in files)
            if total <= self.MAX_CACHE_BYTES:
                return
            for _, _, path in sorted(files, key=lambda item: item[0]):
                try:
                    size = path.stat().st_size
                    path.unlink()
                    total -= size
                    if total <= int(self.MAX_CACHE_BYTES * 0.85):
                        break
                except FileNotFoundError:
                    continue
        finally:
            self._prune_lock.release()
