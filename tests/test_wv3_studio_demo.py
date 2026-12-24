from __future__ import annotations

import json

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

from experiments.spectral.wv3_matros_similarity import DATASET_OUT, WV3_VNIR_BANDS
from experiments.spectral.wv3_scene_similarity import create_scene_similarity_map
from experiments.spectral.wv3_studio_demo.workflow import (
    build_studio_training_csv,
    train_studio_demo_model,
)


def _make_imd(path):
    groups = []
    for suffix in ("C", "B", "G", "Y", "R", "RE", "N", "N2"):
        groups.append(
            f"BEGIN_GROUP = BAND_{suffix}\n absCalFactor = 1.0e-02;\n"
            f" effectiveBandwidth = 5.0e-02;\nEND_GROUP = BAND_{suffix}\n"
        )
    path.write_text(
        'satId = "WV03";\nbandId = "Multi";\nradiometricLevel = "Corrected";\n'
        "firstLineTime = 2020-01-27T15:19:18.0Z;\nmeanSunEl = 64.1;\n" + "".join(groups),
        encoding="utf-8",
    )


def test_wv3_training_and_scene_stack_follow_geocrop_contract(tmp_path, monkeypatch):
    studio_csv = tmp_path / "wv3_training.csv"
    dataset_info = build_studio_training_csv(DATASET_OUT, studio_csv)
    frame = pd.read_csv(studio_csv)
    assert frame.columns.tolist() == [*WV3_VNIR_BANDS, "target", "polygon_id"]
    assert dataset_info["rows"] == 553
    assert dataset_info["class_counts"] == {"0": 313, "1": 240}
    assert frame["polygon_id"].is_unique

    model_path = tmp_path / "wv3_model.pkl"
    training = train_studio_demo_model(studio_csv, model_path)
    assert model_path.is_file()
    assert training["feature_names"] == list(WV3_VNIR_BANDS)
    assert training["metrics"]["validation_protocol"] == "stratified_group_holdout_by_polygon"
    assert training["class_names"] == ["Otras especies (Montesinho)", "Cannabis sativa (Matros)"]
    from src.models.registry import load_model

    trained_model = load_model(model_path)
    assert trained_model.class_names == training["class_names"]
    assert trained_model.positive_class_label == 1
    assert trained_model.feature_contract == "worldview3_vnir_multi8_v1"

    raster_path = tmp_path / "20JAN-demo-200014444782_01_P001.TIF"
    rng = np.random.default_rng(42)
    cube = rng.integers(250, 1_900, size=(8, 32, 24), dtype=np.uint16)
    cube[:, 0, :4] = 0
    with rasterio.open(
        raster_path,
        "w",
        driver="GTiff",
        width=24,
        height=32,
        count=8,
        dtype="uint16",
        crs="EPSG:32619",
        transform=from_origin(300_000, 6_200_000, 2, 2),
    ) as destination:
        destination.write(cube)
        destination.update_tags(TIFFTAG_IMAGEDESCRIPTION="bandList = [6;2;3;7;4;8;5;9]")
    imd_path = tmp_path / "20JAN-demo-200014444782_01_P001.IMD"
    _make_imd(imd_path)

    output_dir = tmp_path / "scene_output"
    scene = create_scene_similarity_map(
        raster_path,
        imd_path,
        output_dir,
        dataset_path=DATASET_OUT,
        model_path=model_path,
    )
    toa_path = output_dir / scene["outputs"]["toa_reflectance_stack"]["path"]
    score_path = output_dir / scene["outputs"]["cross_study_score"]["path"]
    with rasterio.open(toa_path) as toa:
        assert list(toa.descriptions) == list(WV3_VNIR_BANDS)
        assert toa.count == 8
        assert toa.nodata == -9999.0
        assert toa.read(1)[1, 1] != -9999.0
    with rasterio.open(score_path) as score:
        assert score.count == 1
        assert np.isfinite(score.read(1)[score.read(1) != score.nodata]).all()

    monkeypatch.setenv("DATABASE_URL", "sqlite://")
    from src.api.routes.studio import _validate_prediction_raster

    contract = _validate_prediction_raster(toa_path, model_path)
    assert contract["band_indexes"] == list(range(1, 9))
    assert scene["model"]["origin"] == "GeoCrop train_model"
    assert scene["model"]["class_id_to_name"]["1"] == "Cannabis sativa (Matros)"
    assert scene["classifier_diagnostic"]["valid_for_operational_cannabis_detection"] is False
    assert json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))["model"]["class_source_confounded"] is True
