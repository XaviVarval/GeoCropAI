import json

import numpy as np
import pytest
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import transform_geom

from src.models.multiclass_raster import run_multiclass_raster


class Model:
    classification_mode = "multiclass"
    feature_names = ["second", "first"]
    class_names = ["cero", "cerezó", "otros"]

    def predict_class_proba(self, x):
        assert np.all(x[:, 0] == 10)
        ids = x[:, 1].astype(int)
        result = np.full((len(x), 3), 0.1)
        result[np.arange(len(x)), ids] = 0.8
        return result


def resolve(features, names):
    return [names.index(name) + 1 for name in features], [], {}


def valid_mask(block):
    return ~np.ma.getmaskarray(block).any(axis=0) & np.isfinite(block.data).all(axis=0)


def make_source(path, width=4, height=2, crs="EPSG:3857"):
    first = np.resize(np.array([0, 1, 2, -9999], dtype="float32"), (height, width))
    with rasterio.open(path, "w", driver="GTiff", width=width, height=height,
                       count=2, dtype="float32", crs=crs, nodata=-9999,
                       transform=from_origin(1000000, 1000000, 10, 10)) as dst:
        dst.write(first, 1)
        dst.write(np.full((height, width), 10, dtype="float32"), 2)
        dst.set_band_description(1, "first")
        dst.update_tags(2, band_name="second")
    return first


def run(source, output, model=None, **kwargs):
    return run_multiclass_raster(source, output, model or Model(),
                                 resolve_band_indexes=resolve, valid_pixel_mask=valid_mask, **kwargs)


def test_outputs_order_nodata_names_and_reprojection(tmp_path):
    source = tmp_path / "source.tif"
    data = make_source(source, width=260, height=3)
    progress = []
    result = run(source, tmp_path / "out", progress_callback=lambda p, m: progress.append(p))
    assert result["classes"] == ["cero", "cerezó", "otros"]
    assert result["class_counts"] == [int((data == i).sum()) for i in range(3)]
    assert result["valid_pixels"] == int((data != -9999).sum())
    assert result["invalid_pixels"] == int((data == -9999).sum())
    assert result["total_pixels"] == data.size
    assert result["pixels_by_row"] == [
        {row: int((data[row] == class_id).sum()) for row in range(data.shape[0]) if (data[row] == class_id).any()}
        for class_id in range(3)
    ]
    assert progress[-1] == 1 and progress == sorted(progress)
    with rasterio.open(result["classes_path"]) as classes, rasterio.open(result["confidence_path"]) as conf:
        expected = np.where(data == -9999, 65535, data).astype("uint16")
        np.testing.assert_array_equal(classes.read(1), expected)
        np.testing.assert_allclose(conf.read(1), np.where(data == -9999, -9999, 0.8))
        assert classes.nodata == 65535 and classes.dtypes == ("uint16",)
        assert conf.nodata == -9999 and conf.dtypes == ("float32",)
        geojson = json.loads(result["vector_path"].read_text(encoding="utf-8"))
        features = geojson["features"]
        assert result["polygon_count"] == len(features)
        assert {f["properties"]["class_label"] for f in features} == set(result["classes"])
        assert all(result["classes"][f["properties"]["class_id"]] == f["properties"]["class_label"] for f in features)
        shapes = [(transform_geom("EPSG:4326", classes.crs, f["geometry"]), f["properties"]["class_id"]) for f in features]
        np.testing.assert_array_equal(rasterize(shapes, out_shape=data.shape, transform=classes.transform, fill=65535, dtype="uint16"), expected)
        assert 8 < result["bounds"][0] < 10


@pytest.mark.parametrize("probabilities", [
    [[1, 0]], [[1, 0, 0], [1, 0, 0]], [[float('nan'), 0, 1]],
    [[1.1, -0.1, 0]], [[0.1, 0.2, 0.3]],
])
def test_invalid_probabilities_leave_no_products(tmp_path, probabilities):
    source = tmp_path / "source.tif"
    make_source(source, 1, 1)
    model = Model()
    model.predict_class_proba = lambda x: probabilities
    with pytest.raises(ValueError):
        run(source, tmp_path / "out", model)
    assert not (tmp_path / "out" / "classes.tif").exists()


def test_cancel_preserves_existing_files(tmp_path):
    source = tmp_path / "source.tif"
    make_source(source, 257, 1)
    out = tmp_path / "out"
    calls = []
    def cancel():
        calls.append(1)
        if len(calls) > 2:
            raise RuntimeError("cancelled")
    with pytest.raises(RuntimeError, match="cancelled"):
        run(source, out, cancellation_check=cancel)
    assert not list(out.glob("*.tif"))
    assert not list(out.glob("*.geojson"))


def test_resolver_and_mask_validation(tmp_path):
    source = tmp_path / "source.tif"
    make_source(source)
    for resolved in [([1], ["second"], {}), ([1], [], {}), ([1, 1], [], {}), ([1, 3], [], {})]:
        with pytest.raises(ValueError):
            run_multiclass_raster(source, tmp_path / "out", Model(), resolve_band_indexes=lambda *_: resolved, valid_pixel_mask=valid_mask)
    with pytest.raises(ValueError, match="mask|máscara"):
        run_multiclass_raster(source, tmp_path / "out", Model(), resolve_band_indexes=resolve, valid_pixel_mask=lambda _: np.ones((1, 1)))


def test_missing_crs_and_existing_products_are_rejected(tmp_path):
    source = tmp_path / "source.tif"
    make_source(source, crs=None)
    with pytest.raises(ValueError, match="CRS"):
        run(source, tmp_path / "out")
    make_source(source)
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    (out / "classes.tif").write_text("keep")
    with pytest.raises(FileExistsError):
        run(source, out)
    assert (out / "classes.tif").read_text() == "keep"


def test_all_nodata_never_predicts_and_has_empty_vector(tmp_path):
    source = tmp_path / "source.tif"
    make_source(source, 4, 1)
    model = Model()
    model.predict_class_proba = lambda _: pytest.fail("NoData must not be predicted")
    result = run_multiclass_raster(source, tmp_path / "out", model, resolve_band_indexes=resolve,
                                  valid_pixel_mask=lambda block: np.zeros(block.shape[1:], dtype=bool))
    assert result["class_counts"] == [0, 0, 0]
    assert result["pixels_by_row"] == [{}, {}, {}]
    assert result["valid_pixels"] == result["polygon_count"] == 0
    assert result["invalid_pixels"] == 4
    assert json.loads(result["vector_path"].read_text(encoding="utf-8"))["features"] == []


def test_more_than_254_classes_and_ties(tmp_path):
    source = tmp_path / "source.tif"
    make_source(source, 1, 1)
    model = Model()
    model.class_names = [f"clase {i}" for i in range(300)]
    def probabilities(_):
        scores = np.zeros((1, 300))
        scores[0, [256, 299]] = 0.5
        return scores
    model.predict_class_proba = probabilities
    result = run(source, tmp_path / "out", model)
    assert result["class_counts"][256] == 1
    with rasterio.open(result["classes_path"]) as raster:
        assert raster.read(1)[0, 0] == 256
    feature = json.loads(result["vector_path"].read_text(encoding="utf-8"))["features"][0]
    assert feature["properties"] == {"class_id": 256, "class_label": "clase 256"}


def test_cancellation_boolean_and_model_metadata_validation(tmp_path):
    source = tmp_path / "source.tif"
    make_source(source, 1, 1)
    from concurrent.futures import CancelledError
    with pytest.raises(CancelledError):
        run(source, tmp_path / "out", cancellation_check=lambda: True)
    for field, value in [("classification_mode", "binary"), ("class_names", ["same", "same"]),
                         ("feature_names", []), ("class_names", ["only one"])]:
        model = Model()
        setattr(model, field, value)
        with pytest.raises(ValueError):
            run(source, tmp_path / "out", model)
