import fcntl
import json
import os
from concurrent.futures import ThreadPoolExecutor

import pytest

from src.api import vector_viewport as viewport


def feature(x, y, **extra):
    return {'type': 'Feature', 'geometry': {'type': 'Point', 'coordinates': [x, y, 12]},
            'properties': {'nested': {'value': x}, 'list': [None, True, 'ñ']}, **extra}


def write_layer(path, features):
    path.write_text(json.dumps({'type': 'FeatureCollection', 'features': features}), encoding='utf8')


@pytest.fixture
def layer(tmp_path):
    path = tmp_path / 'layer.geojson'
    write_layer(path, [feature(0, 0, id='one', extra={'a': 1}), feature(1, 1), feature(40, 40)])
    return path


def query(path, bbox=(-1, -1, 2, 2), limit=10):
    return viewport.query_viewport(path, bbox, limit, cache_dir=path.parent)


def test_preparation_query_preservation_and_overflow(layer):
    original = json.loads(layer.read_text())['features']
    assert viewport.cache_status(layer, layer.parent).state == 'missing'
    with pytest.raises(viewport.CacheNotReadyError):
        query(layer)
    assert viewport.prepare_cache(layer, layer.parent).features_processed == 3
    assert viewport.cache_status(layer, layer.parent).state == 'ready'
    result = query(layer, limit=1)
    assert result.geojson == {'type': 'FeatureCollection', 'features': original[:1]}
    assert result.exceeded is True
    result.geojson['features'][0]['properties']['nested']['value'] = 'changed'
    assert query(layer, limit=2).geojson['features'] == original[:2]
    assert not query(layer, limit=2).exceeded
    assert query(layer, (2, 2, 3, 3)).geojson['features'] == []


def test_exact_intersection_null_and_empty(tmp_path):
    path = tmp_path / 'layer.geojson'
    polygon = {'type': 'Feature', 'properties': {}, 'geometry': {'type': 'Polygon', 'coordinates': [[[0, 0], [4, 0], [0, 4], [0, 0]]]}}
    write_layer(path, [polygon, {'type': 'Feature', 'properties': None, 'geometry': None}])
    viewport.prepare_cache(path, tmp_path)
    assert query(path, (3, 3, 4, 4)).geojson['features'] == []
    assert query(path, (0, 0, 1, 1)).geojson['features'] == [polygon]


def test_browser_response_budgets_are_conservative():
    assert viewport.MAX_RESULTS == 2_000
    assert viewport.MAX_RESPONSE_BYTES == 2 * 1024 * 1024


def test_partial_large_viewport_is_spatially_distributed(tmp_path):
    path = tmp_path / 'ordered-points.geojson'
    points = [feature((column + 0.25) / 20, (row + 0.25) / 20)
              for row in range(20) for column in range(20)]
    write_layer(path, points)
    viewport.prepare_cache(path, tmp_path)

    result = viewport.query_viewport(path, (0, 0, 1, 1), 288, cache_dir=tmp_path)
    coordinates = [item['geometry']['coordinates'] for item in result.geojson['features']]

    assert result.exceeded
    assert 100 < len(coordinates) <= 288
    assert min(point[0] for point in coordinates) < 0.1
    assert max(point[0] for point in coordinates) > 0.9
    assert min(point[1] for point in coordinates) < 0.1
    assert max(point[1] for point in coordinates) > 0.9
    repeated = viewport.query_viewport(path, (0, 0, 1, 1), 288, cache_dir=tmp_path)
    assert repeated.geojson == result.geojson


def test_invalidation_after_replacement_and_in_place_write(layer):
    viewport.prepare_cache(layer, layer.parent)
    replacement = layer.parent / 'replacement'
    write_layer(replacement, [feature(10, 10)])
    os.replace(replacement, layer)
    assert viewport.cache_status(layer, layer.parent).state == 'missing'
    with pytest.raises(viewport.CacheNotReadyError):
        query(layer)
    viewport.prepare_cache(layer, layer.parent)
    assert query(layer).geojson['features'] == []
    write_layer(layer, [feature(0, 0), feature(0.5, 0.5)])
    with pytest.raises(viewport.CacheNotReadyError):
        query(layer)
    viewport.prepare_cache(layer, layer.parent)
    assert query(layer, limit=1).exceeded


def test_concurrent_build_lock_and_progress(layer):
    path = layer.resolve()
    _, lock_path, progress = viewport._paths(path, layer.parent)
    with lock_path.open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        viewport._write_progress(progress, viewport._signature(path), 42)
        assert viewport.cache_status(layer, layer.parent) == viewport.CacheStatus('building', 42)
        with pytest.raises(viewport.CacheBusyError):
            viewport.prepare_cache(layer, layer.parent)
        with pytest.raises(viewport.CacheNotReadyError):
            query(layer)
    assert viewport.cache_status(layer, layer.parent).state == 'missing'


def test_parallel_queries(layer):
    viewport.prepare_cache(layer, layer.parent)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: query(layer, limit=1), range(16)))
    assert all(result.exceeded and len(result.geojson['features']) == 1 for result in results)


@pytest.mark.parametrize('bbox', [(1, 0, 0, 1), (-181, 0, 1, 1), (0, 0, 1, 91), (0, 0, float('nan'), 1), (0, 0, 1), None])
def test_invalid_bbox(tmp_path, bbox):
    with pytest.raises(ValueError, match='bbox'):
        query(tmp_path / 'missing', bbox)


@pytest.mark.parametrize('limit', [0, -1, True, 1.5, viewport.MAX_RESULTS + 1])
def test_invalid_limit(tmp_path, limit):
    with pytest.raises(ValueError, match='limit'):
        query(tmp_path / 'missing', limit=limit)


def test_resource_limits_and_recovery(layer, monkeypatch):
    monkeypatch.setattr(viewport, 'MAX_SOURCE_BYTES', 10)
    with pytest.raises(viewport.ResourceLimitError):
        viewport.prepare_cache(layer, layer.parent)
    monkeypatch.setattr(viewport, 'MAX_SOURCE_BYTES', 100000)
    monkeypatch.setattr(viewport, 'MAX_FEATURES', 1)
    with pytest.raises(viewport.ResourceLimitError):
        viewport.prepare_cache(layer, layer.parent)
    assert viewport.cache_status(layer, layer.parent).state == 'missing'
    monkeypatch.setattr(viewport, 'MAX_FEATURES', 100)
    viewport.prepare_cache(layer, layer.parent)
    monkeypatch.setattr(viewport, 'MAX_RESPONSE_BYTES', 1)
    with pytest.raises(viewport.ResourceLimitError):
        query(layer)
    monkeypatch.setattr(viewport, 'MAX_RESPONSE_BYTES', 100000)
    monkeypatch.setattr(viewport, 'MAX_CANDIDATES', 1)
    result = query(layer)
    assert result.exceeded
    assert result.geojson['features']


def test_display_simplification_preserves_attributes_and_source(tmp_path):
    path = tmp_path / 'layer.geojson'
    dense_ring = [[index / 200, 0.001 if index % 2 else 0] for index in range(81)]
    dense_ring.extend([[.4, .2], [0, .2], [0, 0]])
    original = {
        'type': 'Feature',
        'id': 'orchard-1',
        'properties': {'species': 'CEREZO', 'nested': {'keep': True}},
        'geometry': {'type': 'Polygon', 'coordinates': [dense_ring]},
    }
    write_layer(path, [original])
    viewport.prepare_cache(path, path.parent)
    result = viewport.query_viewport(path, (-1, -1, 1, 1), 10, cache_dir=path.parent, simplify_tolerance=.01)
    rendered = result.geojson['features'][0]
    assert rendered['id'] == 'orchard-1'
    assert rendered['properties'] == original['properties']
    assert len(rendered['geometry']['coordinates'][0]) < len(original['geometry']['coordinates'][0])
    assert json.loads(path.read_text(encoding='utf8'))['features'] == [original]


@pytest.mark.parametrize('content', [
    '{broken',
    '{"type":"FeatureCollection","features":[],"features":[]}',
    '{"type":"FeatureCollection","features":[]} trailing',
    '{"type":"FeatureCollection","features":[],"crs":{"type":"name"}}',
    '{"type":"FeatureCollection","features":[{"type":"Feature","geometry":null,"properties":{"x":NaN}}]}',
])
def test_invalid_geojson_rejected_without_publishing(tmp_path, content):
    path = tmp_path / 'invalid.json'
    path.write_text(content)
    with pytest.raises(ValueError):
        viewport.prepare_cache(path, tmp_path)
    assert viewport.cache_status(path, tmp_path).state == 'missing'


def test_rejects_source_replaced_during_build(layer, monkeypatch):
    replacement = layer.parent / 'next.geojson'
    write_layer(replacement, [feature(1, 1)])
    original = viewport.shape
    def replace_during_build(geometry):
        if replacement.exists():
            os.replace(replacement, layer)
        return original(geometry)
    monkeypatch.setattr(viewport, 'shape', replace_during_build)
    with pytest.raises(viewport.SourceChangedError):
        viewport.prepare_cache(layer, layer.parent)
    assert viewport.cache_status(layer, layer.parent).state == 'missing'
    viewport.prepare_cache(layer, layer.parent)
    assert query(layer).geojson['features'] == [feature(1, 1)]


def test_large_feature_crosses_stream_chunks_and_spatial_index_exists(tmp_path):
    import sqlite3
    path = tmp_path / 'layer.geojson'
    original = feature(0, 0, id=9)
    original['properties']['long'] = 'á' * 100000
    write_layer(path, [original])
    viewport.prepare_cache(path, tmp_path)
    assert query(path).geojson['features'] == [original]
    cache, _, _ = viewport._paths(path.resolve(), tmp_path)
    with sqlite3.connect(cache) as db:
        assert db.execute("SELECT count(*) FROM rtree_features_geom").fetchone()[0] == 1


def test_rejects_oversized_single_feature(tmp_path, monkeypatch):
    path = tmp_path / 'layer.geojson'
    original = feature(0, 0)
    original['properties']['long'] = 'x' * 10000
    write_layer(path, [original])
    monkeypatch.setattr(viewport, 'MAX_FEATURE_BYTES', 1000)
    with pytest.raises(viewport.ResourceLimitError):
        viewport.prepare_cache(path, tmp_path)
    assert viewport.cache_status(path, tmp_path).state == 'missing'
