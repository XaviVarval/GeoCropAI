"""A polygon drawn in the map is a valid Drive-export source, not CSV labels."""

from __future__ import annotations

import asyncio
import io
import json
from types import SimpleNamespace

from fastapi import UploadFile

from src.api.routes import studio


def test_drawn_aoi_geojson_can_be_saved_and_read_as_gee_source(tmp_path, monkeypatch):
    payload = {
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature", "properties": {},
            "geometry": {"type": "Polygon", "coordinates": [[
                [-70.8, -34.1], [-70.7, -34.1], [-70.7, -34.0], [-70.8, -34.1],
            ]]},
        }],
    }
    file = UploadFile(filename="gee-aoi-example.geojson", file=io.BytesIO(json.dumps(payload).encode()))
    added = []
    db = SimpleNamespace(add=added.append, commit=lambda: None, refresh=lambda _: None)
    monkeypatch.setattr(studio, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(studio, "_project_for_user", lambda *args: None)
    monkeypatch.setattr(studio, "_layer_view", lambda layer: layer)

    layer = asyncio.run(studio.upload_layer(4, file, user=SimpleNamespace(id=7), db=db))

    assert layer.layer_type == "vector"
    assert layer.layer_metadata["geometry_types"] == ["Polygon"]
    assert layer.layer_metadata["properties"] == []
    assert layer.layer_metadata["bounds"] == [-70.8, -34.1, -70.7, -34.0]
    assert studio._gee_geojson_from_layer(layer) == payload
