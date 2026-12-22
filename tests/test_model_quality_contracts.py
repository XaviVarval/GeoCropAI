"""Focused regression tests for model and raster prediction contracts."""

from __future__ import annotations

import numpy as np
import pickle
import zipfile
import json
from pathlib import Path

import pytest
from sklearn.ensemble import RandomForestClassifier
import rasterio
from rasterio.transform import from_origin

from src.api.routes.studio import _valid_prediction_pixel_mask
from src.models.base import BaseCherryModel
from src.models.reporting import build_training_report
from src.models.train import _extract_features_labels
from src.models.portable import load_portable_model
from src.models.spatial_evaluation import evaluate_probability_raster
from scripts.export_portable_model import export_bundle


def test_nonfinite_values_in_any_band_make_pixel_invalid() -> None:
    block = np.ma.array(
        [
            [[1.0, 2.0], [3.0, np.nan]],
            [[4.0, np.inf], [6.0, 7.0]],
        ],
        mask=[
            [[False, False], [False, False]],
            [[False, False], [True, False]],
        ],
    )

    assert _valid_prediction_pixel_mask(block).tolist() == [[True, False], [False, False]]


class _ReorderedClassEstimator:
    classes_ = np.asarray([1, 0])

    def predict_proba(self, values: np.ndarray) -> np.ndarray:
        del values
        return np.asarray([[0.8, 0.2], [0.1, 0.9]], dtype=float)


class _ReorderedClassModel(BaseCherryModel):
    model_type = "test"

    def _build_estimator(self, hyperparams):
        del hyperparams
        return _ReorderedClassEstimator()


def test_predict_proba_selects_positive_label_from_estimator_classes() -> None:
    model = _ReorderedClassModel()
    model.is_fitted = True

    probabilities = model.predict_proba(np.zeros((2, 1), dtype=np.float32))

    assert probabilities.tolist() == [0.8, 0.1]


def test_training_report_separates_random_split_metrics_and_bounds_chart_size() -> None:
    report = build_training_report(
        y_train=np.asarray([0, 1, 0, 1]),
        y_test=np.asarray([0, 0, 1, 1]),
        probabilities=np.asarray([0.1, 0.8, 0.6, 0.9]),
        threshold=0.5,
        threshold_selection={"enabled": True, "calibration_samples": 2},
        random_state=17,
        test_size=0.3,
        class_distribution={"0": 2, "1": 2},
        feature_importances={"B2_inv": 0.7},
    )

    assert report["validation"]["protocol"] == "stratified_random_holdout"
    assert report["validation"]["scope"] == "internal_only"
    assert report["threshold"]["adjusted"]["confusion"] == {"tn": 1, "fp": 1, "fn": 0, "tp": 2}
    assert report["threshold"]["adjusted"]["specificity"] == 0.5
    assert len(report["charts"]["thresholds"]) == 21
    assert report["top_features"] == [{"feature": "B2_inv", "importance": 0.7}]


def test_training_report_handles_single_class_without_claiming_auc() -> None:
    report = build_training_report(
        y_train=np.asarray([0, 1]),
        y_test=np.asarray([0, 0]),
        probabilities=np.asarray([0.1, 0.2]),
        threshold=0.5,
        threshold_selection={"enabled": False},
        random_state=17,
        test_size=0.3,
        class_distribution={"0": 3, "1": 1},
    )

    assert report["threshold"]["adjusted"]["roc_auc"] is None
    assert report["charts"]["roc"]["points"] == []
    assert report["validation"]["test_class_support"] == {"0": 2}


def test_training_report_adds_parcel_metrics_from_grouped_test_samples() -> None:
    report = build_training_report(
        y_train=np.asarray([0, 1, 0, 1]),
        y_test=np.asarray([1, 1, 0, 0, 1, 1, 0, 0]),
        probabilities=np.asarray([0.8, 0.9, 0.2, 0.4, 0.6, 0.7, 0.1, 0.2]),
        threshold=0.5,
        threshold_selection={"enabled": True},
        random_state=9,
        test_size=0.3,
        class_distribution={"0": 4, "1": 4},
        test_group_ids=np.asarray(["a", "a", "b", "b", "c", "c", "d", "d"]),
        group_threshold=0.35,
        group_threshold_selection={"enabled": True, "selection_unit": "group_mean_probability"},
        group_column="polygon_id",
    )

    parcels = report["group_metrics"]
    assert parcels["group_column"] == "polygon_id"
    assert parcels["aggregation"] == "mean_probability"
    assert parcels["groups"] == 4
    assert parcels["average_precision"] == pytest.approx(1.0)
    assert parcels["metrics_at_threshold"]["threshold"] == pytest.approx(0.35)
    assert parcels["threshold_selection"]["selection_unit"] == "group_mean_probability"
    assert parcels["metrics_at_threshold"]["confusion"] == {"tn": 2, "fp": 0, "fn": 0, "tp": 2}


def test_training_report_rejects_groups_with_mixed_reference_labels() -> None:
    with pytest.raises(ValueError, match="una sola etiqueta"):
        build_training_report(
            y_train=np.asarray([0, 1]),
            y_test=np.asarray([0, 1]),
            probabilities=np.asarray([0.2, 0.8]),
            threshold=0.5,
            threshold_selection={"enabled": False},
            random_state=9,
            test_size=0.3,
            class_distribution={"0": 1, "1": 1},
            test_group_ids=np.asarray(["same", "same"]),
        )


def test_spatial_research_metadata_is_not_used_as_model_features() -> None:
    import pandas as pd

    frame = pd.DataFrame({
        "spectral_band": [0.2, 0.8],
        "clase": [0, 1],
        "polygon_id": [10, 11],
        "sample_id": ["p10|a", "p11|b"],
        "source_polygon_id": ["p10", "p11"],
        "longitude": [-72.0, -72.1],
        "latitude": [-34.0, -34.1],
    })

    matrix, labels, feature_names = _extract_features_labels(frame)

    assert feature_names == ["spectral_band"]
    assert matrix.shape == (2, 1)
    assert labels.tolist() == [0, 1]


def test_legacy_random_forest_bundle_round_trips_without_pickle_on_api_path(tmp_path: Path) -> None:
    rng = np.random.default_rng(23)
    features = [f"S2_band_{index}" for index in range(50)]
    X = rng.random((24, 50), dtype=np.float32)
    y = (X[:, 0] > 0.5).astype("uint8")
    estimator = RandomForestClassifier(n_estimators=4, max_depth=4, random_state=12).fit(X, y)
    checkpoint = tmp_path / "legacy_model.pkl"
    variables = tmp_path / "legacy_variables.pkl"
    threshold = tmp_path / "legacy_threshold.pkl"
    bundle = tmp_path / "portable_model.zip"
    for path, value in ((checkpoint, estimator), (variables, features), (threshold, 0.37)):
        with path.open("wb") as file:
            pickle.dump(value, file)

    export_bundle(checkpoint, bundle, variables_path=variables, threshold_path=threshold)
    loaded = load_portable_model(bundle)

    assert loaded.feature_names == features
    assert loaded.decision_threshold == 0.37
    np.testing.assert_allclose(loaded.predict_proba(X), estimator.predict_proba(X)[:, 1], atol=1e-7)


def test_portable_bundle_rejects_a_model_checksum_mismatch(tmp_path: Path) -> None:
    rng = np.random.default_rng(9)
    features = [f"S2_band_{index}" for index in range(50)]
    X = rng.random((12, 50), dtype=np.float32)
    y = (X[:, 1] > 0.5).astype("uint8")
    estimator = RandomForestClassifier(n_estimators=2, random_state=4).fit(X, y)
    checkpoint, variables, bundle = (tmp_path / name for name in ("model.pkl", "variables.pkl", "model.zip"))
    with checkpoint.open("wb") as file:
        pickle.dump(estimator, file)
    with variables.open("wb") as file:
        pickle.dump(features, file)
    export_bundle(checkpoint, bundle, variables_path=variables)
    with zipfile.ZipFile(bundle) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        model_content = archive.read("model.rf.json")
    manifest["model_sha256"] = "0" * 64
    corrupt_bundle = tmp_path / "corrupt.zip"
    with zipfile.ZipFile(corrupt_bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        archive.writestr("model.rf.json", model_content)

    with pytest.raises(ValueError, match="checksum"):
        load_portable_model(corrupt_bundle)


def test_trusted_converter_rejects_case_insensitive_duplicate_features(tmp_path: Path) -> None:
    X = np.random.default_rng(2).random((16, 50), dtype=np.float32)
    y = (X[:, 0] > 0.5).astype("uint8")
    estimator = RandomForestClassifier(n_estimators=2, random_state=4).fit(X, y)
    checkpoint, variables, bundle = (tmp_path / name for name in ("model.pkl", "variables.pkl", "model.zip"))
    features = [f"S2_band_{index}" for index in range(50)]
    features[1] = features[0].swapcase()
    with checkpoint.open("wb") as file:
        pickle.dump(estimator, file)
    with variables.open("wb") as file:
        pickle.dump(features, file)

    with pytest.raises(ValueError, match="ignorar mayúsculas"):
        export_bundle(checkpoint, bundle, variables_path=variables)


@pytest.mark.parametrize("algorithm", ["xgboost", "catboost", "lightgbm"])
def test_native_model_bundles_preserve_positive_class_probability(tmp_path: Path, algorithm: str) -> None:
    rng = np.random.default_rng(36)
    features = [f"S2_band_{index}" for index in range(50)]
    X = rng.random((48, 50), dtype=np.float32)
    y = (X[:, 0] > 0.5).astype("uint8")
    if algorithm == "xgboost":
        xgb = pytest.importorskip("xgboost")
        estimator = xgb.XGBClassifier(n_estimators=3, max_depth=2, learning_rate=0.3, n_jobs=1, eval_metric="logloss", random_state=3, verbosity=0)
    elif algorithm == "catboost":
        catboost = pytest.importorskip("catboost")
        estimator = catboost.CatBoostClassifier(iterations=3, depth=2, learning_rate=0.3, verbose=False, thread_count=1, allow_writing_files=False, random_seed=3)
    else:
        lightgbm = pytest.importorskip("lightgbm")
        estimator = lightgbm.LGBMClassifier(n_estimators=3, num_leaves=4, verbosity=-1, n_jobs=1, random_state=3)
    estimator.fit(X, y)
    checkpoint = tmp_path / f"{algorithm}.pkl"
    variables = tmp_path / f"{algorithm}_variables.pkl"
    bundle = tmp_path / f"{algorithm}.zip"
    for path, value in ((checkpoint, estimator), (variables, features)):
        with path.open("wb") as file:
            pickle.dump(value, file)

    export_bundle(checkpoint, bundle, variables_path=variables)
    loaded = load_portable_model(bundle)

    expected = estimator.predict_proba(X)[:, list(estimator.classes_).index(1)]
    np.testing.assert_allclose(loaded.predict_proba(X), expected, atol=1e-6)


def _write_geojson(path: Path, features: list[dict]) -> None:
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}), encoding="utf-8")


def _polygon_feature(label: str | None, coordinates: list[list[list[float]]]) -> dict:
    return {
        "type": "Feature",
        "properties": {"clase": label},
        "geometry": {"type": "Polygon", "coordinates": coordinates},
    }


def test_spatial_evaluation_uses_only_labeled_valid_pixels(tmp_path: Path) -> None:
    raster_path = tmp_path / "probability.tif"
    transform = from_origin(0, 4, 1, 1)
    data = np.asarray([[0.9, 0.8, 0.2, 0.1], [0.9, 0.8, 0.2, 0.1], [0.5] * 4, [0.5] * 4], dtype="float32")
    data[0, 0] = -9999
    with rasterio.open(raster_path, "w", driver="GTiff", width=4, height=4, count=1, dtype="float32", crs="EPSG:4326", transform=transform, nodata=-9999) as dst:
        dst.write(data, 1)
    reference_path = tmp_path / "reference.geojson"
    _write_geojson(reference_path, [
        _polygon_feature("CEREZO", [[[0, 2], [2, 2], [2, 4], [0, 4], [0, 2]]]),
        _polygon_feature("NO_CEREZO", [[[2, 2], [4, 2], [4, 4], [2, 4], [2, 2]]]),
        _polygon_feature("DESCONOCIDO", [[[0, 0], [4, 0], [4, 2], [0, 2], [0, 0]]]),
        _polygon_feature(None, [[[0, 0], [2, 0], [2, 2], [0, 2], [0, 0]]]),
        _polygon_feature("   ", [[[2, 0], [4, 0], [4, 2], [2, 2], [2, 0]]]),
    ])

    report = evaluate_probability_raster(
        raster_path,
        reference_path,
        label_field="clase",
        positive_label="CEREZO",
        negative_label="NO_CEREZO",
        threshold=0.5,
        window_size=2,
    )

    assert report["status"] == "evaluable"
    assert report["pixels"]["evaluated"] == 7
    assert report["pixels"]["positive_reference"] == 3
    assert report["pixels"]["negative_reference"] == 4
    assert report["pixels"]["invalid_probability_in_labeled_area"] == 1
    assert report["pixels"]["unlabeled_area_excluded"] is True
    assert report["labelled_features"]["unlabeled_excluded"] == 2
    assert report["labelled_features"]["other_labels_excluded"] == 1
    assert report["confusion"] == {"tp": 3, "fp": 0, "fn": 0, "tn": 4}
    assert report["curves"]["roc_auc"] == 1.0


def test_spatial_evaluation_can_treat_every_other_nonblank_species_as_negative(tmp_path: Path) -> None:
    raster_path = tmp_path / "probability-other-species.tif"
    with rasterio.open(raster_path, "w", driver="GTiff", width=4, height=2, count=1, dtype="float32", crs="EPSG:4326", transform=from_origin(0, 2, 1, 1), nodata=-9999) as dst:
        dst.write(np.asarray([[0.9, 0.8, 0.2, 0.1], [0.9, 0.8, 0.2, 0.1]], dtype="float32"), 1)
    reference_path = tmp_path / "reference-species.geojson"
    _write_geojson(reference_path, [
        _polygon_feature("CEREZO", [[[0, 0], [2, 0], [2, 2], [0, 2], [0, 0]]]),
        _polygon_feature("NECTARINO", [[[2, 0], [3, 0], [3, 2], [2, 2], [2, 0]]]),
        _polygon_feature("VID DE MESA", [[[3, 0], [4, 0], [4, 2], [3, 2], [3, 0]]]),
        _polygon_feature(None, [[[4, 0], [5, 0], [5, 2], [4, 2], [4, 0]]]),
    ])

    report = evaluate_probability_raster(
        raster_path,
        reference_path,
        label_field="clase",
        positive_label="CEREZO",
        negative_label=None,
        all_other_labels_negative=True,
        threshold=0.5,
        window_size=2,
    )

    assert report["status"] == "evaluable"
    assert report["labels"]["negative"] == "Todas las clases distintas de CEREZO"
    assert report["labelled_features"]["positive"] == 1
    assert report["labelled_features"]["negative"] == 2
    assert report["labelled_features"]["unlabeled_excluded"] == 1
    assert report["labelled_features"]["other_labels_excluded"] == 0
    assert report["confusion"] == {"tp": 4, "fp": 0, "fn": 0, "tn": 4}


def test_spatial_evaluation_explains_available_labels_when_explicit_class_is_missing(tmp_path: Path) -> None:
    reference_path = tmp_path / "reference-species.geojson"
    _write_geojson(reference_path, [
        _polygon_feature("CEREZO", [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]),
        _polygon_feature("NECTARINO", [[[1, 0], [2, 0], [2, 1], [1, 1], [1, 0]]]),
    ])
    with pytest.raises(ValueError, match="NECTARINO"):
        evaluate_probability_raster(
            tmp_path / "unused.tif",
            reference_path,
            label_field="clase",
            positive_label="CEREZO",
            negative_label="NO_CEREZO",
            threshold=0.5,
        )


def test_spatial_evaluation_reports_not_evaluable_without_both_raster_classes(tmp_path: Path) -> None:
    raster_path = tmp_path / "probability.tif"
    with rasterio.open(raster_path, "w", driver="GTiff", width=2, height=2, count=1, dtype="float32", crs="EPSG:4326", transform=from_origin(0, 2, 1, 1), nodata=-9999) as dst:
        dst.write(np.full((2, 2), 0.8, dtype="float32"), 1)
    reference_path = tmp_path / "reference.geojson"
    _write_geojson(reference_path, [
        _polygon_feature("CEREZO", [[[0, 0], [1, 0], [1, 2], [0, 2], [0, 0]]]),
        _polygon_feature("NO_CEREZO", [[[5, 0], [6, 0], [6, 2], [5, 2], [5, 0]]]),
    ])

    report = evaluate_probability_raster(
        raster_path,
        reference_path,
        label_field="clase",
        positive_label="CEREZO",
        negative_label="NO_CEREZO",
        threshold=0.5,
    )

    assert report["status"] == "not_evaluable"
    assert report["metrics"] is None
    assert report["curves"]["roc_auc"] is None


def test_spatial_evaluation_rejects_blank_class_labels(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no pueden quedar vacías"):
        evaluate_probability_raster(
            tmp_path / "unused.tif",
            tmp_path / "unused.geojson",
            label_field=" clase ",
            positive_label="  ",
            negative_label="NO_CEREZO",
            threshold=0.5,
        )
