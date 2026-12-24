from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import gee_common
from src.api.v1_schemas import GeeDatasetRequest, GeeDriveExportRequest
from src.models.splitting import stratified_group_holdout_indices
from src.models.registry import load_model
from src.models.train import train_model
from src.spectral.eurocrops_proxy import (
    EUROCROPS_HEMP_S2_7B,
    EUROCROPS_HEMP_S2_MATROS_8B,
    MATROS_ANGLE_FEATURE,
    MATROS_S2A_REFERENCE,
    S2_BANDS,
    spectral_angle_degrees,
)


class _FakeImage:
    def __init__(self, names=()):
        self.names = list(names)

    def select(self, names):
        return _FakeImage([names] if isinstance(names, str) else names)

    def rename(self, names):
        return _FakeImage([names] if isinstance(names, str) else names)

    def multiply(self, _value):
        return _FakeImage(self.names)

    def pow(self, _value):
        return _FakeImage(self.names)

    def add(self, other):
        return _FakeImage(self.names or other.names)

    def sqrt(self):
        return _FakeImage(self.names)

    def divide(self, _value):
        return _FakeImage(self.names)

    def max(self, _value):
        return _FakeImage(self.names)

    def min(self, _value):
        return _FakeImage(self.names)

    def acos(self):
        return _FakeImage(self.names)

    def gt(self, _value):
        return _FakeImage(self.names)

    def updateMask(self, _mask):
        return _FakeImage(self.names)

    def addBands(self, other):
        return _FakeImage([*self.names, *other.names])


def test_matros_angle_is_zero_for_reference_and_nan_for_zero_vector():
    result = spectral_angle_degrees(np.vstack([MATROS_S2A_REFERENCE, np.zeros(7)]))
    assert result[0] == pytest.approx(0.0, abs=1e-7)
    assert np.isnan(result[1])


def test_matros_angle_rejects_wrong_band_count():
    with pytest.raises(ValueError, match="7 bandas"):
        spectral_angle_degrees(np.zeros((3, 6)))


@pytest.mark.parametrize(
    ("contract", "expected_names"),
    [
        (EUROCROPS_HEMP_S2_7B, list(S2_BANDS)),
        (EUROCROPS_HEMP_S2_MATROS_8B, [*S2_BANDS, MATROS_ANGLE_FEATURE]),
    ],
)
def test_gee_proxy_stack_has_exact_feature_order(monkeypatch, contract, expected_names):
    requested_dates = []

    def fake_composite(_aoi, start, end, *, max_cloud_pct):
        requested_dates.append((start, end, max_cloud_pct))
        return _FakeImage(S2_BANDS)

    monkeypatch.setattr(gee_common, "get_composite", fake_composite)
    stack, names = gee_common.build_multitemporal_stack(
        object(), date_reference_year=2024, max_cloud_pct=25, feature_contract=contract,
    )
    assert requested_dates == [("2024-06-01", "2024-10-01", 25)]
    assert names == expected_names
    assert stack.names == expected_names


def test_spatial_group_holdout_keeps_mixed_label_blocks_together():
    groups = np.repeat(["north", "south", "east", "west", "central", "coast"], 4)
    labels = np.tile([0, 1, 0, 1], 6)
    train, test, metadata = stratified_group_holdout_indices(
        labels, groups, test_size=0.33, random_state=27, allow_mixed_groups=True,
    )
    assert set(groups[train]).isdisjoint(set(groups[test]))
    assert set(np.unique(labels[train])) == {0, 1}
    assert set(np.unique(labels[test])) == {0, 1}
    assert metadata["protocol"] == "stratified_group_holdout_by_spatial_block"


def test_polygon_group_split_still_rejects_mixed_labels():
    with pytest.raises(ValueError, match="identificador representa una zona espacial"):
        stratified_group_holdout_indices(
            np.array([0, 1, 0, 1]), np.array(["parcel-1", "parcel-1", "parcel-2", "parcel-2"]),
            test_size=0.5, random_state=1,
        )


def test_final_proxy_csvs_are_upload_ready_and_exclude_prior_tests():
    package = Path(__file__).resolve().parents[1] / "experiments/spectral/eurocrops_matros_proxy_v1"
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    seven = pd.read_csv(package / "train_sentinel2_7b.csv")
    eight = pd.read_csv(package / "train_sentinel2_matros_8b.csv")
    assert manifest["data_audit"]["row_count"] == len(seven) == len(eight) == 295
    assert manifest["data_audit"]["positive_count"] == 59
    assert seven.columns.tolist() == ["sample_id", "spatial_group", *S2_BANDS, "is_hemp"]
    assert eight.columns.tolist() == ["sample_id", "spatial_group", *S2_BANDS, MATROS_ANGLE_FEATURE, "is_hemp"]
    assert seven["spatial_group"].notna().all() and eight["spatial_group"].notna().all()
    assert set(seven["is_hemp"].unique()) == {0, 1}
    assert manifest["included_partition"] == "train only"
    assert "2,105" in manifest["excluded_partitions"]


def test_gee_requests_accept_both_matching_proxy_profiles():
    for contract in (EUROCROPS_HEMP_S2_7B, EUROCROPS_HEMP_S2_MATROS_8B):
        assert GeeDatasetRequest(reference_year=2024, feature_contract=contract).feature_contract == contract
        assert GeeDriveExportRequest(reference_year=2024, feature_contract=contract).feature_contract == contract


@pytest.mark.parametrize(
    ("filename", "expected_features"),
    [
        ("train_sentinel2_7b.csv", list(S2_BANDS)),
        ("train_sentinel2_matros_8b.csv", [*S2_BANDS, MATROS_ANGLE_FEATURE]),
    ],
)
def test_geocrop_training_pipeline_accepts_proxy_csv_and_spatial_groups(tmp_path, monkeypatch, filename, expected_features):
    package = Path(__file__).resolve().parents[1] / "experiments/spectral/eurocrops_matros_proxy_v1"
    repository = Path(__file__).resolve().parents[1]
    output = tmp_path / "proxy_xgboost.pkl"
    result = train_model(
        model_type="xgboost",
        config_path=str(repository / "config/model_config.yaml"),
        dataset_path=str(package / filename),
        model_output=str(output),
        test_size=0.25,
        target_column="is_hemp",
        auto_tune=False,
        optimize_threshold=False,
        random_state=20261215,
        n_estimators=250,
        max_depth=2,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.9,
        reg_lambda=2,
    )
    assert output.is_file()
    assert result["validation_protocol"] == "stratified_group_holdout_by_spatial_block"
    assert result["report"]["validation"]["group_column"] == "spatial_group"
    assert result["report"]["validation"]["test_groups"] > 0
    assert "group_metrics" not in result["report"]
    assert result["hyperparams"]["group_column"] == "spatial_group"
    loaded = load_model(output)
    assert loaded.feature_names == expected_features
    import rasterio
    from rasterio.transform import from_origin

    sample = pd.read_csv(package / filename)[expected_features].iloc[0].to_numpy(dtype=np.float32)
    raster_path = tmp_path / "proxy_stack.tif"
    with rasterio.open(
        raster_path, "w", driver="GTiff", width=4, height=4, count=len(expected_features),
        dtype="float32", crs="EPSG:3035", transform=from_origin(500_000, 5_800_000, 10, 10),
    ) as destination:
        for index, (name, value) in enumerate(zip(expected_features, sample, strict=True), start=1):
            destination.write(np.full((4, 4), value, dtype=np.float32), index)
            destination.set_band_description(index, name)
    monkeypatch.setenv("DATABASE_URL", "sqlite://")
    from src.api.routes.studio import _validate_prediction_raster

    raster_contract = _validate_prediction_raster(raster_path, output)
    assert raster_contract["band_indexes"] == list(range(1, len(expected_features) + 1))
    probabilities = loaded.predict_proba(sample.reshape(1, -1))
    assert probabilities.shape == (1,)
    assert 0.0 <= float(probabilities[0]) <= 1.0


def test_proxy_training_with_automatic_search_accepts_mixed_spatial_blocks(tmp_path):
    package = Path(__file__).resolve().parents[1] / "experiments/spectral/eurocrops_matros_proxy_v1"
    repository = Path(__file__).resolve().parents[1]
    output = tmp_path / "proxy_lightgbm_auto_tuned.pkl"
    result = train_model(
        model_type="lightgbm",
        config_path=str(repository / "config/model_config.yaml"),
        dataset_path=str(package / "train_sentinel2_7b.csv"),
        model_output=str(output),
        test_size=0.25,
        target_column="is_hemp",
        auto_tune=True,
        cv_folds=3,
        search_iterations=1,
        optimize_threshold=True,
        tuning_metric="average_precision",
        random_state=20261215,
    )
    assert output.is_file()
    assert result["hyperparams"]["group_column"] == "spatial_group"
    assert result["validation_protocol"] == "stratified_group_holdout_by_spatial_block"
    assert result["tuning"]["enabled"] is True
    assert result["tuning"]["cv_folds"] == 3
