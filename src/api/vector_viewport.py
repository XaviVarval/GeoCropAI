"""Disk-backed WGS84 GeoJSON viewport index, prepared outside HTTP workers.

Integration contract (cache_dir must be private, trusted and shared by workers):
* Authorize the layer and resolve its trusted path on EVERY request.
* Call ``cache_status(path, cache_dir)``. For ``missing``, enqueue
  ``prepare_cache(path, cache_dir)`` in a separate worker/process. A competing
  preparer raises CacheBusyError. Poll while ``building``; failures propagate
  from the worker. No expensive preparation happens in ``query_viewport``.
* Once ``ready``, call ``query_viewport(path, bbox, limit, cache_dir=...)``.
  Return both ``result.geojson`` and ``result.exceeded``. True means partial;
  the map may draw this bounded preview and must tell the user that more data
  is available by narrowing or moving the extent.
* Stale/missing caches raise CacheNotReadyError. Invalid input raises ValueError,
  configured resource bounds raise ResourceLimitError, and a source changed
  during preparation/query raises SourceChangedError. Map these explicitly.

Bbox is (west, south, east, north), longitude/latitude WGS84; antimeridian
crossings must be split by the caller. Intersections use exact source geometry.
The default query returns original features in source order; callers may request
a display-only geometry simplification. IDs, properties, Z coordinates and
foreign members are retained. Null/empty geometry never intersects.

Preparation streams one feature at a time into a private temporary GeoPackage
with an R-tree, then publishes atomically after checking source identity, size,
mtime and ctime. The metadata fingerprint is not a cryptographic content hash:
publish source files atomically and restrict write access. Each query opens its
own read-only GDAL handle. The lock is per source across processes; queries and
status never wait for a build. Caller must provide disk quota and garbage
collection for old caches, temporary files and lock files; limits below bound a
single build, not aggregate storage, concurrent workers or filesystem usage.
Do not put caches on a filesystem with untrusted writers or unreliable flock /
atomic rename. GeoPackage indexes are derived data, never trusted input.
"""

from dataclasses import dataclass
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sqlite3
import tempfile

import fiona
from shapely.geometry import box, mapping, shape

MAX_SOURCE_BYTES = 1024 * 1024 * 1024
MAX_FEATURES = 1_000_000
MAX_FEATURE_BYTES = 8 * 1024 * 1024
MAX_CACHE_BYTES = 4 * 1024 * 1024 * 1024
# Thousands of detailed polygons are still expensive to parse and paint in a
# browser, even with Leaflet's canvas renderer. Keep each response small; zooming
# in requests the next, spatially narrower viewport from the source index.
MAX_RESULTS = 2_000
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
MAX_CANDIDATES = 500_000
_BATCH = 1000


class ResourceLimitError(ValueError):
    pass


class SourceChangedError(RuntimeError):
    pass


class CacheNotReadyError(RuntimeError):
    pass


class CacheBusyError(RuntimeError):
    pass


@dataclass(frozen=True)
class ViewportResult:
    geojson: dict
    exceeded: bool


@dataclass(frozen=True)
class CacheStatus:
    state: str
    features_processed: int = 0


def _coordinate_count(geometry) -> int:
    """Count vertices cheaply before spending time simplifying a display shape."""
    if geometry.geom_type == 'Polygon':
        return len(geometry.exterior.coords) + sum(len(ring.coords) for ring in geometry.interiors)
    if hasattr(geometry, 'geoms'):
        return sum(_coordinate_count(part) for part in geometry.geoms)
    try:
        return len(geometry.coords)
    except (NotImplementedError, AttributeError):
        return 0


def _signature(path):
    s = path.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def _paths(path, cache_dir):
    directory = Path(cache_dir).resolve(strict=True)
    key = hashlib.sha256(os.fsencode(str(path))).hexdigest()
    return directory / (key + '.gpkg'), directory / (key + '.lock'), directory / (key + '.progress')


def _write_progress(path, signature, count):
    # Unique temp names avoid collisions across independent processes.
    fd, tmp = tempfile.mkstemp(prefix='.progress-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf8') as out:
            json.dump({'signature': signature, 'count': count}, out)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _cache_signature(cache):
    if not cache.is_file():
        return None
    import sqlite3
    try:
        with sqlite3.connect(cache.as_uri() + '?mode=ro', uri=True) as db:
            row = db.execute('SELECT signature FROM viewport_metadata').fetchone()
        return json.loads(row[0]) if row else None
    except (sqlite3.Error, ValueError, OSError):
        return None


def cache_status(path: Path, cache_dir: Path) -> CacheStatus:
    path = Path(path).resolve(strict=True)
    sig = _signature(path)
    cache, lock_path, progress = _paths(path, cache_dir)
    if _cache_signature(cache) == sig:
        return CacheStatus('ready')
    # Check lock without blocking. Creating an empty lock file is intentional.
    with lock_path.open('a+b') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            try:
                info = json.loads(progress.read_text(encoding='utf8'))
                return CacheStatus('building', info['count'] if info['signature'] == sig else 0)
            except (OSError, ValueError, KeyError, TypeError):
                return CacheStatus('building')
        finally:
            pass
    return CacheStatus('missing')


class _JSONStream:
    """Small bounded incremental JSON reader; buffers at most one JSON value."""
    def __init__(self, stream):
        self.stream = stream
        self.buffer = ''
        self.pos = 0
        self.eof = False
        self.decoder = json.JSONDecoder(parse_constant=self._nonfinite)

    @staticmethod
    def _nonfinite(_):
        raise ValueError('non-finite JSON number')

    def fill(self):
        self.buffer = self.buffer[self.pos:]
        self.pos = 0
        chunk = self.stream.read(65536)
        self.buffer += chunk
        self.eof = not chunk
        if len(self.buffer.encode('utf8')) > MAX_FEATURE_BYTES + 65536:
            raise ResourceLimitError('JSON value exceeds MAX_FEATURE_BYTES')

    def whitespace(self):
        while True:
            while self.pos < len(self.buffer) and self.buffer[self.pos] in ' \r\n\t':
                self.pos += 1
            if self.pos < len(self.buffer) or self.eof:
                return
            self.fill()

    def peek(self):
        self.whitespace()
        return self.buffer[self.pos:self.pos + 1]

    def expect(self, char):
        if self.peek() != char:
            raise ValueError(f'Invalid GeoJSON: expected {char!r}')
        self.pos += 1

    def value(self):
        self.whitespace()
        while True:
            try:
                value, end = self.decoder.raw_decode(self.buffer, self.pos)
                # Number literals may continue in the next chunk.
                if end == len(self.buffer) and not self.eof:
                    self.fill()
                    continue
                if len(self.buffer[self.pos:end].encode('utf8')) > MAX_FEATURE_BYTES:
                    raise ResourceLimitError('JSON value exceeds MAX_FEATURE_BYTES')
                self.pos = end
                return value
            except json.JSONDecodeError as exc:
                if self.eof:
                    raise ValueError('Invalid GeoJSON JSON') from exc
                self.fill()


def _features(stream):
    reader = _JSONStream(stream)
    reader.expect('{')
    keys = set()
    kind = None
    seen_features = False
    while reader.peek() != '}':
        if keys:
            reader.expect(',')
        key = reader.value()
        if not isinstance(key, str) or key in keys:
            raise ValueError('Invalid or duplicate GeoJSON root key')
        keys.add(key)
        reader.expect(':')
        if key == 'features':
            seen_features = True
            reader.expect('[')
            first = True
            while reader.peek() != ']':
                if not first:
                    reader.expect(',')
                first = False
                yield reader.value()
            reader.expect(']')
        else:
            value = reader.value()
            if key == 'type':
                kind = value
            if key == 'crs' and value is not None:
                raise ValueError('GeoJSON CRS declarations are not supported; use WGS84')
    reader.expect('}')
    if reader.peek() or kind != 'FeatureCollection' or not seen_features:
        raise ValueError('Expected a GeoJSON FeatureCollection')


def prepare_cache(path: Path, cache_dir: Path) -> CacheStatus:
    """Build a GeoPackage in a worker; never invoke this in an HTTP handler."""
    path = Path(path).resolve(strict=True)
    sig = _signature(path)
    if sig[2] > MAX_SOURCE_BYTES:
        raise ResourceLimitError('GeoJSON source exceeds MAX_SOURCE_BYTES')
    cache, lock_path, progress = _paths(path, cache_dir)
    with lock_path.open('a+b') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise CacheBusyError('cache build already running') from exc
        if _cache_signature(cache) == sig:
            return CacheStatus('ready')
        fd, tmp = tempfile.mkstemp(prefix='.viewport-', suffix='.gpkg', dir=cache.parent)
        os.close(fd)
        os.unlink(tmp)  # GDAL creates the GeoPackage itself
        count = 0
        try:
            _write_progress(progress, sig, 0)
            schema = {'geometry': 'Unknown', 'properties': {'feature_json': 'str'}}
            with path.open(encoding='utf8') as source, fiona.open(tmp, 'w', driver='GPKG', layer='features', schema=schema, crs='EPSG:4326', SPATIAL_INDEX='YES') as sink:
                batch = []
                batch_bytes = 0
                for item in _features(source):
                    count += 1
                    if count > MAX_FEATURES:
                        raise ResourceLimitError('GeoJSON source exceeds MAX_FEATURES')
                    if not isinstance(item, dict) or item.get('type') != 'Feature' or 'geometry' not in item or 'properties' not in item or (item['properties'] is not None and not isinstance(item['properties'], dict)):
                        raise ValueError(f'Invalid GeoJSON feature at index {count - 1}')
                    if item['geometry'] is not None:
                        try:
                            geom = shape(item['geometry'])
                            if not geom.is_empty:
                                bounds = geom.bounds
                                if not all(math.isfinite(v) for v in bounds) or not (-180 <= bounds[0] <= bounds[2] <= 180 and -90 <= bounds[1] <= bounds[3] <= 90):
                                    raise ValueError('geometry outside WGS84 bounds')
                                raw = json.dumps(item, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
                                batch_bytes += len(raw.encode('utf8'))
                                batch.append({'geometry': item['geometry'], 'properties': {'feature_json': raw}})
                        except Exception as exc:
                            raise ValueError(f'Invalid GeoJSON geometry at index {count - 1}') from exc
                    if count % _BATCH == 0 or batch_bytes >= MAX_FEATURE_BYTES:
                        sink.writerecords(batch)
                        batch.clear()
                        batch_bytes = 0
                        if os.path.getsize(tmp) > MAX_CACHE_BYTES:
                            raise ResourceLimitError('GeoPackage exceeds MAX_CACHE_BYTES')
                        if _signature(path) != sig:
                            raise SourceChangedError('GeoJSON source changed while indexing')
                        _write_progress(progress, sig, count)
                sink.writerecords(batch)
            if _signature(path) != sig:
                raise SourceChangedError('GeoJSON source changed while indexing')
            import sqlite3
            with sqlite3.connect(tmp) as db:
                db.execute('CREATE TABLE viewport_metadata (signature TEXT NOT NULL)')
                db.execute('INSERT INTO viewport_metadata VALUES (?)', (json.dumps(sig),))
            if os.path.getsize(tmp) > MAX_CACHE_BYTES:
                raise ResourceLimitError('GeoPackage exceeds MAX_CACHE_BYTES')
            os.replace(tmp, cache)
            return CacheStatus('ready', count)
        finally:
            for name in (tmp, tmp + '-wal', tmp + '-shm', progress):
                try:
                    os.unlink(name)
                except FileNotFoundError:
                    pass


def query_viewport(
    path: Path,
    bbox,
    limit: int,
    *,
    cache_dir: Path,
    response_byte_limit: int | None = None,
    simplify_tolerance: float = 0.0,
) -> ViewportResult:
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_RESULTS:
        raise ValueError(f'limit must be an integer between 1 and {MAX_RESULTS}')
    if response_byte_limit is None:
        response_byte_limit = MAX_RESPONSE_BYTES
    if (isinstance(response_byte_limit, bool) or not isinstance(response_byte_limit, int)
            or not 1 <= response_byte_limit <= MAX_RESPONSE_BYTES):
        raise ValueError(f'response_byte_limit must be an integer between 1 and {MAX_RESPONSE_BYTES}')
    if (isinstance(simplify_tolerance, bool) or not isinstance(simplify_tolerance, (int, float))
            or not math.isfinite(simplify_tolerance) or simplify_tolerance < 0):
        raise ValueError('simplify_tolerance must be a finite non-negative number')
    try:
        if len(bbox) != 4 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in bbox):
            raise ValueError
        west, south, east, north = bbox
        if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
            raise ValueError
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('bbox must be (west, south, east, north) in WGS84') from exc
    path = Path(path).resolve(strict=True)
    sig = _signature(path)
    cache, _, _ = _paths(path, cache_dir)
    if _cache_signature(cache) != sig:
        raise CacheNotReadyError('cache missing or stale; enqueue preparation')
    features, response_bytes, candidates = [], 0, 0
    selected_ids: set[int] = set()
    oversized_ids: set[int] = set()
    oversized_feature_seen = False
    exceeded = False
    # Small requests retain source/FID order for compatibility. Large partial
    # responses otherwise cluster at the first source records, so allocate a
    # quota per viewport cell and sample candidate FIDs within each cell.
    spatial_sampling = limit >= 256
    grid_size = 12 if spatial_sampling else 1
    cell_total = grid_size * grid_size
    base_quota, extra_quota = divmod(limit, cell_total)
    cell_specs = []
    for cell_index in range(cell_total):
        row_index, column_index = divmod(cell_index, grid_size)
        cell_west = west + (east - west) * column_index / grid_size
        cell_east = east if column_index == grid_size - 1 else west + (east - west) * (column_index + 1) / grid_size
        cell_south = south + (north - south) * row_index / grid_size
        cell_north = north if row_index == grid_size - 1 else south + (north - south) * (row_index + 1) / grid_size
        cell_specs.append((cell_index, (cell_west, cell_south, cell_east, cell_north), base_quota + (1 if cell_index < extra_quota else 0)))

    seed_source = f'{sig!r}:{west:.6f}:{south:.6f}:{east:.6f}:{north:.6f}'
    seed = int.from_bytes(hashlib.sha256(seed_source.encode('ascii')).digest()[:4], 'big')
    if spatial_sampling:
        random.Random(seed).shuffle(cell_specs)
    connection = sqlite3.connect(cache.as_uri() + '?mode=ro', uri=True)
    try:
        connection.execute('PRAGMA query_only=ON')
        for cell_index, cell_bounds, cell_quota in cell_specs:
            cell_west, cell_south, cell_east, cell_north = cell_bounds
            cell_area = box(*cell_bounds)
            cell_features = 0
            candidate_limit = min(MAX_CANDIDATES, max(64, cell_quota * 16))
            order_by = (
                '((f.fid * 1103515245 + ?) % 2147483647)'
                if spatial_sampling else 'f.fid'
            )
            order_parameters = (seed + cell_index * 2654435761,) if spatial_sampling else ()
            rows = connection.execute(
                'SELECT f.fid, f.feature_json '
                'FROM rtree_features_geom AS r '
                'JOIN features AS f ON f.fid = r.id '
                'WHERE r.minx <= ? AND r.maxx >= ? AND r.miny <= ? AND r.maxy >= ? '
                f'ORDER BY {order_by} LIMIT ?',
                (cell_east, cell_west, cell_north, cell_south, *order_parameters, candidate_limit + 1),
            ).fetchall()
            if len(rows) > candidate_limit:
                exceeded = True
                rows = rows[:candidate_limit]
            remaining_candidates = MAX_CANDIDATES - candidates
            if len(rows) > remaining_candidates:
                exceeded = True
                rows = rows[:max(0, remaining_candidates)]
            candidates += len(rows)

            for feature_id, raw in rows:
                if feature_id in selected_ids or feature_id in oversized_ids:
                    continue
                feature = json.loads(raw)
                geometry = shape(feature['geometry'])
                if not geometry.intersects(cell_area):
                    continue
                if cell_features >= cell_quota or len(features) >= limit:
                    exceeded = True
                    break

                if simplify_tolerance > 0 and _coordinate_count(geometry) > 64:
                    simplified = geometry.simplify(float(simplify_tolerance), preserve_topology=True)
                    # Keep sub-pixel features visible instead of dropping them when
                    # simplification collapses their geometry.
                    if not simplified.is_empty:
                        feature['geometry'] = mapping(simplified)
                encoded = json.dumps(feature, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
                encoded_size = len(encoded.encode('utf8'))
                if response_bytes + encoded_size > response_byte_limit:
                    exceeded = True
                    oversized_ids.add(feature_id)
                    oversized_feature_seen = True
                    continue
                response_bytes += encoded_size
                features.append(feature)
                selected_ids.add(feature_id)
                cell_features += 1
            if candidates >= MAX_CANDIDATES:
                break
    finally:
        connection.close()
    if oversized_feature_seen and not features:
        raise ResourceLimitError('a single viewport feature exceeds response_byte_limit')
    if _signature(path) != sig:
        raise SourceChangedError('GeoJSON source changed while querying')
    return ViewportResult({'type': 'FeatureCollection', 'features': features}, exceeded)
