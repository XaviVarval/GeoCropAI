"""Regression tests for operational raster inference."""

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from src.inference_engine import BINARY_NODATA, PROBABILITY_NODATA, InferenceEngine


def _write_stack(path, data, names, nodata=None):
    with rasterio.open(
        path, "w", driver="GTiff", width=data.shape[2], height=data.shape[1],
        count=data.shape[0], dtype=data.dtype, crs="EPSG:32719",
        transform=from_origin(300000, 6200000, 10, 10), nodata=nodata,
    ) as raster:
        raster.write(data)
        raster.descriptions = tuple(names)


class _RecordingModel:
    def __init__(self):
        self.matrices = []

    def predict_proba(self, features):
        self.matrices.append(features.copy())
        positive = np.where(features.iloc[:, 0].to_numpy() > 0.5, 0.9, 0.1)
        return np.column_stack((1 - positive, positive))


def _engine(tmp_path, names, data, nodata=None, variables=None):
    stack = tmp_path / "stack.tif"
    _write_stack(stack, data, names, nodata)
    engine = InferenceEngine(
        stack_file=stack, probability_output=tmp_path / "probability.tif",
        binary_output=tmp_path / "binary.tif", chunk_size=4,
    )
    engine.variables = variables if variables is not None else list(names)
    engine.threshold = 0.5
    engine.model = _RecordingModel()
    engine.inspect_stack()
    return engine


def test_invalid_values_without_nodata_metadata_never_reach_model(tmp_path):
    data = np.array([
        [[0.2, -9999, np.nan, np.inf], [0.8, 0.1, 0.4, 0.9]],
        [[0.3, 0.3, 0.3, 0.3], [0.7, -np.inf, -9999, 0.2]],
    ], dtype="float32")
    engine = _engine(tmp_path, ["first", "second"], data)
    engine.validate_bands()
    engine.predict()

    np.testing.assert_allclose(
        np.concatenate([frame.to_numpy() for frame in engine.model.matrices]),
        [[0.2, 0.3], [0.8, 0.7], [0.9, 0.2]],
    )
    with rasterio.open(engine.binary_output) as binary, rasterio.open(engine.probability_output) as probability:
        np.testing.assert_array_equal(binary.read(1), [[0, 255, 255, 255], [1, 255, 255, 1]])
        assert binary.nodata == BINARY_NODATA
        assert probability.nodata == PROBABILITY_NODATA
        np.testing.assert_array_equal(probability.read(1) == PROBABILITY_NODATA,
                                      [[False, True, True, True], [False, True, True, False]])
    assert engine.statistics["pixels_valid"] == 3
    assert engine.statistics["pixels_nodata"] == 5


def test_integer_raster_with_masked_pixel_is_supported(tmp_path):
    data = np.array([[[0, 2, -32768]], [[3, -32768, 4]]], dtype="int16")
    engine = _engine(tmp_path, ["first", "second"], data, nodata=-32768)
    engine.validate_bands()
    engine.predict()

    np.testing.assert_array_equal(engine.model.matrices[0].to_numpy(), [[0, 3]])
    with rasterio.open(engine.binary_output) as binary:
        np.testing.assert_array_equal(binary.read(1), [[0, 255, 255]])


def test_entirely_invalid_window_does_not_call_model(tmp_path):
    data = np.array([[[np.nan, -9999, np.inf]]], dtype="float32")
    engine = _engine(tmp_path, ["first"], data)
    engine.validate_bands()
    engine.predict()

    assert engine.model.matrices == []
    with rasterio.open(engine.binary_output) as binary, rasterio.open(engine.probability_output) as probability:
        np.testing.assert_array_equal(binary.read(1), [[255, 255, 255]])
        np.testing.assert_array_equal(probability.read(1), [[-9999, -9999, -9999]])
    assert engine.statistics["pixels_valid"] == 0
    assert engine.statistics["pixels_nodata"] == 3


@pytest.mark.parametrize("names", [["first", "first"], ["first", " FIRST "]])
def test_required_duplicate_band_names_are_rejected(tmp_path, names):
    engine = _engine(tmp_path, names, np.ones((2, 1, 1), dtype="float32"), variables=["first"])

    with pytest.raises(ValueError, match="(?i)(duplicad|ambigu)"):
        engine.validate_bands()


def test_unused_duplicate_bands_do_not_change_feature_order(tmp_path):
    data = np.array([[[1]], [[8]], [[9]], [[2]]], dtype="float32")
    engine = _engine(tmp_path, ["first", "extra", "extra", "second"], data, variables=["second", "first"])
    engine.validate_bands()
    engine.predict()

    assert list(engine.model.matrices[0].columns) == ["second", "first"]
    np.testing.assert_array_equal(engine.model.matrices[0].to_numpy(), [[2, 1]])
