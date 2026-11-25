"""End-to-end contracts for grouped multiclass training and raster output."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import rasterio
from PIL import Image
from rasterio.transform import from_origin

from src.api.routes.studio import (
    _prediction_view, _resolve_raster_band_indexes, _valid_prediction_pixel_mask,
    _write_class_preview,
)
from src.api.v1_schemas import GeeDriveExportRequest, TrainingRequest
from src.models.multiclass import train_multiclass_model
from src.models.multiclass_raster import run_multiclass_raster
from src.models.registry import load_model


def test_grouped_model_predicts_categorical_raster_and_transparent_nodata(tmp_path):
    rng = np.random.default_rng(42)
    rows = []
    for class_id, label in enumerate(("CEREZO", "NOGAL", "VID")):
        for group in range(9):
            for _ in range(4):
                rows.append({"band_a": class_id + rng.normal(0, .01),
                             "band_b": class_id + rng.normal(0, .01),
                             "clase": int(label == "CEREZO"), "especie_original": label,
                             "polygon_id": f"{class_id}-{group}"})
    dataset = tmp_path / "train.csv"
    pd.DataFrame(rows).to_csv(dataset, index=False)
    checkpoint = tmp_path / "model.pkl"
    metrics = train_multiclass_model("random_forest", "config/model_config.yaml", str(dataset),
                                    str(checkpoint), auto_tune=False, n_estimators=10)
    assert metrics["classification_mode"] == "multiclass"
    assert metrics["class_names"] == ["CEREZO", "NOGAL", "VID"]
    model = load_model(checkpoint)
    assert model.feature_names == ["band_a", "band_b"]
    source = tmp_path / "input.tif"
    values = np.array([[0.0, 1.0, 2.0], [2.0, -9999.0, 0.0]], dtype="float32")
    with rasterio.open(source, "w", driver="GTiff", height=2, width=3, count=2,
                       dtype="float32", crs="EPSG:32619", transform=from_origin(0, 60, 10, 10)) as raster:
        raster.write(np.stack([values, values]))
        raster.set_band_description(1, "band_a")
        raster.set_band_description(2, "band_b")
    result = run_multiclass_raster(source, tmp_path / "out", model,
                                   resolve_band_indexes=_resolve_raster_band_indexes,
                                   valid_pixel_mask=_valid_prediction_pixel_mask)
    with rasterio.open(result["classes_path"]) as raster:
        predicted = raster.read(1)
        assert predicted[1, 1] == 65535
        assert set(np.unique(predicted)) == {0, 1, 2, 65535}
    assert result["classes"] == metrics["class_names"]
    assert result["valid_pixels"] == 5
    assert result["windows"] == 1
    assert set(result["performance_seconds"]) == {"read_seconds", "model_seconds", "vector_seconds", "write_seconds"}
    assert all(value >= 0 for value in result["performance_seconds"].values())
    preview = _write_class_preview(result["classes_path"], result["classes"])
    rgba = np.asarray(Image.open(preview).convert("RGBA"))
    assert rgba[1, 1, 3] == 0
    assert rgba[0, 0, 3] == 255
    assert not np.array_equal(rgba[0, 0, :3], rgba[0, 1, :3])


def test_legacy_requests_and_multiclass_prediction_alias():
    from datetime import datetime, timezone
    assert TrainingRequest(dataset_id=1).classification_mode == "binary"
    assert GeeDriveExportRequest(reference_year=2024).feature_contract == "cerezo_sentinel2_50_v1"
    now = datetime.now(timezone.utc)
    prediction = SimpleNamespace(id="p", project_id=1, job_id="j", input_layer_id=1,
                                 model_artifact_id="m", threshold=.5, status="succeeded",
                                 summary={"classification_mode": "multiclass"}, probability_layer_id=2,
                                 binary_layer_id=3, vector_layer_id=4, created_at=now, updated_at=now)
    result = _prediction_view(prediction)
    assert result.class_layer_id == 3
    assert result.binary_layer_id is None


def test_multiclass_job_registers_outputs_and_class_areas(tmp_path, monkeypatch):
    import src.api.routes.studio as studio
    import src.models.multiclass_raster as multiclass_raster

    raster_path = tmp_path / "classes.tif"
    with rasterio.open(raster_path, "w", driver="GTiff", height=1, width=2, count=1,
                       dtype="uint16", crs="EPSG:32619", transform=from_origin(0, 10, 10, 10)) as raster:
        raster.write(np.array([[0, 1]], dtype="uint16"), 1)
    monkeypatch.setattr(multiclass_raster, "run_multiclass_raster", lambda *args, **kwargs: {
        "classes_path": raster_path, "confidence_path": tmp_path / "confidence.tif",
        "vector_path": tmp_path / "classes.geojson", "classes": ["CEREZO", "VID"],
        "class_counts": [1, 1], "pixels_by_row": [{0: 1}, {0: 1}],
        "valid_pixels": 2, "invalid_pixels": 0, "total_pixels": 2,
        "polygon_count": 2, "bounds": [0, 0, 20, 10],
    })
    registered = []
    def register(db, **kwargs):
        registered.append(kwargs)
        return SimpleNamespace(id=len(registered))
    monkeypatch.setattr(studio, "_register_prediction_layer", register)
    job = SimpleNamespace(status="running", parameters={}, progress=0)
    prediction = SimpleNamespace(status="running")
    class Query:
        def __init__(self, result): self.result = result
        def filter(self, *args): return self
        def populate_existing(self): return self
        def with_for_update(self): return self
        def first(self): return self.result
    commits = []
    db = SimpleNamespace(query=lambda table: Query(job if table is studio.StudioJob else prediction),
                         commit=lambda: commits.append(True))
    model = SimpleNamespace(feature_names=["b1"], feature_contract="test")
    studio._run_multiclass_prediction(db, project_id=1, owner_id=1, prediction_id="pred-1", job_id="job-1",
                                     input_path="unused", model=model, output_root=tmp_path,
                                     report_progress=lambda *args, **kwargs: None,
                                     check_cancellation=lambda **kwargs: None)
    assert job.status == prediction.status == "succeeded"
    assert commits and (prediction.probability_layer_id, prediction.binary_layer_id, prediction.vector_layer_id) == (1, 2, 3)
    assert [item["metadata"]["kind"] for item in registered] == ["confidence", "classes", "polygons"]
    assert [area["area_m2"] for area in prediction.summary["class_areas"]] == pytest.approx([100, 100])
