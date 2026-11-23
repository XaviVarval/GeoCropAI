"""An imported tile mosaic must predict every pixel just like one full GeoTIFF."""

from __future__ import annotations

import zipfile
from types import SimpleNamespace

import numpy as np
import rasterio
from rasterio.transform import from_origin

from src.api.routes import studio
from src.data import gee_common
from src.data.raster_mosaic import build_raster_mosaic


def _write_raster(path, data, x_origin):
    with rasterio.open(
        path, "w", driver="GTiff", width=data.shape[2], height=data.shape[1],
        count=data.shape[0], dtype="float32", crs="EPSG:32619",
        transform=from_origin(x_origin, 6_200_000, 10, 10), nodata=-9999,
    ) as dataset:
        dataset.write(data)
        dataset.descriptions = ("B2_flor23", "B3_flor23")


def _predict(monkeypatch, input_path, output_dir):
    import src.models.registry as registry

    class Model:
        feature_names = ("B2_flor23", "B3_flor23")

        def predict_proba(self, matrix):
            return np.where(matrix[:, 0] > 5, 0.9, 0.1)

    job = SimpleNamespace(status="queued", progress=0.0, parameters={})
    prediction = SimpleNamespace(status="queued", summary={}, input_layer_id=None, model_artifact_id=None)
    progress_updates = []
    prediction_status_updates = []
    sessions = []

    class Query:
        def __init__(self, model):
            self.model = model

        def filter(self, *_args):
            return self

        def with_for_update(self):
            return self

        def populate_existing(self):
            return self

        def first(self):
            if self.model is studio.StudioJob:
                return job
            if self.model is studio.StudioPrediction:
                return prediction
            return None

    class Database:
        def __init__(self):
            self.commit_count = 0

        def query(self, model):
            return Query(model)

        def commit(self):
            self.commit_count += 1
            progress_updates.append((job.progress, job.parameters.get("stage")))
            prediction_status_updates.append(prediction.status)

        def rollback(self):
            pass

        def close(self):
            pass

    def create_session():
        session = Database()
        sessions.append(session)
        return session

    monkeypatch.setattr(studio, "SessionLocal", create_session)
    monkeypatch.setattr(registry, "load_model", lambda _: Model())
    created = []

    def register_layer(*_args, **_kwargs):
        created.append(True)
        return SimpleNamespace(id=len(created))

    monkeypatch.setattr(studio, "_register_prediction_layer", register_layer)
    studio._run_prediction_job(
        project_id=1, prediction_id="pred", job_id="job", owner_id=1,
        input_path=str(input_path), model_path="unused", threshold=0.5,
        output_dir=str(output_dir),
    )
    assert job.status == "succeeded", getattr(job, "error_message", "")
    assert prediction.status == "succeeded"
    assert job.progress == 1.0
    assert job.parameters["stage"] == "Predicción completada"
    assert any(stage and "ventana" in stage.casefold() for _, stage in progress_updates)
    assert "running" in prediction_status_updates
    assert prediction_status_updates[-1] == "succeeded"
    assert all(
        current <= following
        for (current, _), (following, _) in zip(progress_updates, progress_updates[1:])
    )
    assert sessions[0].commit_count >= 2  # progress checkpoints plus terminal output commit
    assert len(created) == 3
    with rasterio.open(output_dir / "probability.tif") as probability, rasterio.open(output_dir / "binary.tif") as binary:
        assert probability.driver == "GTiff"
        assert binary.driver == "GTiff"
        return probability.read(1), binary.read(1), prediction.summary


def test_prediction_on_mosaic_matches_full_raster_including_edges_and_nodata(tmp_path, monkeypatch):
    full = np.zeros((2, 2, 4), dtype="float32")
    full[0] = [[1, 2, 6, 7], [8, -9999, 3, 9]]
    full[1] = 4
    full[1, 1, 1] = -9999
    monolithic = tmp_path / "full.tif"
    _write_raster(monolithic, full, 300_000)
    left = tmp_path / "left.tif"
    right = tmp_path / "right.tif"
    _write_raster(left, full[:, :, :2], 300_000)
    _write_raster(right, full[:, :, 2:], 300_020)
    archive = tmp_path / "tiles.zip"
    with zipfile.ZipFile(archive, "w") as zip_file:
        zip_file.write(left, arcname="left.tif")
        zip_file.write(right, arcname="right.tif")
    mosaic = build_raster_mosaic(archive, tmp_path / "mosaic", max_uncompressed_bytes=1_000_000)

    full_probability, full_binary, full_summary = _predict(monkeypatch, monolithic, tmp_path / "prediction-full")
    mosaic_probability, mosaic_binary, mosaic_summary = _predict(monkeypatch, mosaic.vrt_path, tmp_path / "prediction-mosaic")

    np.testing.assert_array_equal(mosaic_probability, full_probability)
    np.testing.assert_array_equal(mosaic_binary, full_binary)
    assert mosaic_summary["total_pixels"] == full_summary["total_pixels"] == 8
    assert mosaic_summary["valid_pixels"] == full_summary["valid_pixels"] == 7
    assert mosaic_summary["positive_pixels"] == full_summary["positive_pixels"] == 4
    assert mosaic_binary[1, 1] == 255  # nodata remains nodata
    assert mosaic_binary[1, 3] == 1  # far edge is included


def test_failed_prediction_keeps_last_real_progress_below_complete(tmp_path, monkeypatch):
    import src.models.registry as registry

    class FailingModel:
        feature_names = ("B2_flor23", "B3_flor23")

        def __init__(self):
            self.calls = 0

        def predict_proba(self, matrix):
            self.calls += 1
            if self.calls > 1:
                raise RuntimeError("fallo simulado durante la segunda ventana")
            return np.full(len(matrix), 0.9, dtype="float32")

    image = np.ones((2, 256, 257), dtype="float32")
    input_path = tmp_path / "two-windows.tif"
    _write_raster(input_path, image, 300_000)
    job = SimpleNamespace(status="queued", progress=0.0, parameters={})
    prediction = SimpleNamespace(status="queued", summary={}, input_layer_id=None, model_artifact_id=None)
    sessions = []
    prediction_status_updates = []

    class Query:
        def __init__(self, model):
            self.model = model

        def filter(self, *_args):
            return self

        def with_for_update(self):
            return self

        def populate_existing(self):
            return self

        def first(self):
            if self.model is studio.StudioJob:
                return job
            if self.model is studio.StudioPrediction:
                return prediction
            return None

    class Database:
        def __init__(self):
            self.commit_count = 0

        def query(self, model):
            return Query(model)

        def commit(self):
            self.commit_count += 1
            prediction_status_updates.append(prediction.status)

        def rollback(self):
            pass

        def close(self):
            pass

    def create_session():
        session = Database()
        sessions.append(session)
        return session

    monkeypatch.setattr(studio, "SessionLocal", create_session)
    monkeypatch.setattr(registry, "load_model", lambda _: FailingModel())
    studio._run_prediction_job(
        project_id=1, prediction_id="pred-failed", job_id="job-failed", owner_id=1,
        input_path=str(input_path), model_path="unused", threshold=0.5,
        output_dir=str(tmp_path / "prediction-failed"),
    )

    assert job.status == "failed"
    assert prediction.status == "failed"
    assert "running" in prediction_status_updates
    assert 0 < job.progress < 1
    assert "fallid" in job.parameters["stage"].casefold()
    assert sessions[0].commit_count >= 2  # progress checkpoint plus terminal failure commit


def test_cerezo_fifty_band_contract_is_preserved_by_mosaic(tmp_path):
    expected = tuple(
        f"{band}_{season}23"
        for season in gee_common.SEASON_WINDOWS
        for band in (*gee_common.BANDS, *gee_common.INDICES)
    )
    assert len(expected) == 50
    tiles = []
    for index, x_origin in enumerate((300_000, 300_020)):
        tile = tmp_path / f"stack-{index}.tif"
        with rasterio.open(
            tile, "w", driver="GTiff", width=2, height=2, count=50,
            dtype="float32", crs="EPSG:32619",
            transform=from_origin(x_origin, 6_200_000, 10, 10), nodata=-9999,
        ) as dataset:
            dataset.write(np.ones((50, 2, 2), dtype="float32"))
            dataset.descriptions = expected
        tiles.append(tile)
    archive = tmp_path / "fifty-bands.zip"
    with zipfile.ZipFile(archive, "w") as zip_file:
        for tile in tiles:
            zip_file.write(tile, arcname=tile.name)
    mosaic = build_raster_mosaic(archive, tmp_path / "fifty-band-mosaic", max_uncompressed_bytes=1_000_000)

    with rasterio.open(mosaic.vrt_path) as dataset:
        assert dataset.count == 50
        assert dataset.descriptions == expected
        indexes, missing, _ = studio._resolve_raster_band_indexes(expected, tuple(studio._raster_band_names(dataset)))
        assert indexes == list(range(1, 51))
        assert missing == []
