"""Viewport access remains scoped and never returns a partial result as complete."""
from types import SimpleNamespace
import json

import pytest
from fastapi import HTTPException

from src.api.routes import studio
from src.api import vector_viewport


def test_viewport_scope_and_complete_result(tmp_path, monkeypatch):
    source = tmp_path / 'source.geojson'
    source.write_text(json.dumps({'type': 'FeatureCollection', 'features': [
        {'type': 'Feature', 'properties': {'class_label': 'CEREZO'}, 'geometry': {'type': 'Point', 'coordinates': [-71, -34]}}
    ]}))
    cache_dir = tmp_path / 'viewport_cache'
    cache_dir.mkdir()
    vector_viewport.prepare_cache(source, cache_dir)
    seen = []
    layer = SimpleNamespace(layer_type='vector', storage_path=str(source))
    monkeypatch.setattr(studio, 'DATA_ROOT', tmp_path)
    monkeypatch.setattr(studio, '_layer_for_user', lambda db, layer_id, user: (seen.append((layer_id, user.id)) or layer))
    result = studio.layer_viewport(4, '-71.1,-34.1,-70.9,-33.9', SimpleNamespace(id=8), object())
    assert seen == [(4, 8)]
    assert json.loads(result.body)['features'][0]['properties']['class_label'] == 'CEREZO'
    assert studio.layer_viewport(4, '0,0,1,1', SimpleNamespace(id=8), object()).body == b'{"type":"FeatureCollection","features":[]}'
    assert result.headers['X-GeoCrop-Partial'] == 'false'
    with pytest.raises(HTTPException) as error:
        studio.layer_viewport(4, 'nan,0,1,1', SimpleNamespace(id=8), object())
    assert error.value.status_code == 422


def test_viewport_returns_bounded_partial_results(tmp_path, monkeypatch):
    source = tmp_path / 'source.geojson'
    source.write_text('{}')
    cache_dir = tmp_path / 'viewport_cache'
    cache_dir.mkdir()
    monkeypatch.setattr(studio, 'DATA_ROOT', tmp_path)
    monkeypatch.setattr(studio, '_layer_for_user', lambda *args: SimpleNamespace(layer_type='vector', storage_path=str(source)))
    monkeypatch.setattr(vector_viewport, 'cache_status', lambda *args: SimpleNamespace(state='ready'))
    requested = {}
    def bounded_query(*args, **kwargs):
        requested['limit'] = args[2]
        requested['response_byte_limit'] = kwargs['response_byte_limit']
        return SimpleNamespace(exceeded=True, geojson={'type': 'FeatureCollection', 'features': []})
    monkeypatch.setattr(vector_viewport, 'query_viewport', bounded_query)
    result = studio.layer_viewport(4, '-71.1,-34.1,-70.9,-33.9', SimpleNamespace(id=8), object())
    assert result.status_code == 200
    assert result.headers['X-GeoCrop-Partial'] == 'true'
    assert json.loads(result.body)['features'] == []
    assert requested == {'limit': 2_000, 'response_byte_limit': 2 * 1024 * 1024}
    with pytest.raises(HTTPException) as error:
        studio.layer_viewport(4, '-71.1,-34.1,-70.9,-33.9', SimpleNamespace(id=8), object(), limit=2_001)
    assert error.value.status_code == 422


def test_viewport_http_denies_layers_without_project_membership():
    from fastapi.testclient import TestClient
    from src.api.main import app
    from src.api.database import get_db
    from src.api.studio_auth import current_user

    class EmptyQuery:
        def join(self, *args):
            return self
        def filter(self, *args):
            return self
        def first(self):
            return None

    app.dependency_overrides[current_user] = lambda: SimpleNamespace(id=23)
    app.dependency_overrides[get_db] = lambda: SimpleNamespace(query=lambda *args: EmptyQuery())
    try:
        response = TestClient(app).get('/api/v1/layers/99/viewport?bbox=-71,-34,-70,-33')
        assert response.status_code == 404
    finally:
        app.dependency_overrides.pop(current_user, None)
        app.dependency_overrides.pop(get_db, None)
