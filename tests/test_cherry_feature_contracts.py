from __future__ import annotations

import pandas as pd
import pytest

from experiments.cherry_tessera.contract import TESSERA_FEATURE_NAMES
from src.models.feature_contracts import (
    CHERRY_S2_50_TESSERA_128,
    CHERRY_S2_S1_60_TESSERA_128,
    CHERRY_S2_50,
    CHERRY_S2_S1_60,
    resolve_dataset_training_feature_mode,
    resolve_feature_names,
    resolve_training_feature_contract,
    validate_tessera_dataset_manifest,
    validate_tessera_inference_sidecar,
)


def _frame(base_count: int, tessera_count: int = 128) -> pd.DataFrame:
    columns = [f"sentinel_{index:02d}" for index in range(base_count)]
    columns.extend(TESSERA_FEATURE_NAMES[:tessera_count])
    columns.extend(["polygon_id", "clase", "tessera_year"])
    return pd.DataFrame(columns=columns)


@pytest.mark.parametrize(
    ("base_count", "contract"),
    [(50, CHERRY_S2_50), (60, CHERRY_S2_S1_60)],
)
def test_sentinel_only_contract_excludes_tessera_from_combined_csv(base_count, contract):
    names = resolve_feature_names(
        _frame(base_count), feature_contract=contract, target_column="clase",
    )

    assert names == [f"sentinel_{index:02d}" for index in range(base_count)]


@pytest.mark.parametrize(
    ("base_count", "contract"),
    [(50, CHERRY_S2_50_TESSERA_128), (60, CHERRY_S2_S1_60_TESSERA_128)],
)
def test_combined_contract_appends_the_exact_128_tessera_names(base_count, contract):
    names = resolve_feature_names(
        _frame(base_count), feature_contract=contract, target_column="clase",
    )

    assert len(names) == base_count + 128
    assert names[:base_count] == [f"sentinel_{index:02d}" for index in range(base_count)]
    assert tuple(names[base_count:]) == TESSERA_FEATURE_NAMES


def test_combined_contract_rejects_missing_tessera_dimension():
    with pytest.raises(ValueError, match="exactamente las 128"):
        resolve_feature_names(
            _frame(50, tessera_count=127),
            feature_contract=CHERRY_S2_50_TESSERA_128,
            target_column="clase",
        )


def test_contract_rejects_incorrect_sentinel_feature_count():
    with pytest.raises(ValueError, match="50 features Sentinel"):
        resolve_feature_names(
            _frame(49), feature_contract=CHERRY_S2_50_TESSERA_128, target_column="clase",
        )


def test_tessera_columns_require_explicit_training_contract():
    with pytest.raises(ValueError, match="selecciona explícitamente"):
        resolve_feature_names(_frame(50), feature_contract=None, target_column="clase")


def test_contract_feature_names_match_isolated_experiment_contract():
    names = resolve_feature_names(
        _frame(50), feature_contract=CHERRY_S2_50_TESSERA_128, target_column="clase",
    )
    assert tuple(names[50:]) == TESSERA_FEATURE_NAMES


def _combined_manifest() -> dict:
    base = [f"B{index}_inv23" for index in range(50)]
    return {
        "format": "geocropai-cherry-tessera-dataset",
        "schema_version": 1,
        "feature_contract": CHERRY_S2_50_TESSERA_128,
        "base_feature_contract": CHERRY_S2_50,
        "feature_names": [*base, *TESSERA_FEATURE_NAMES],
        "source_csv_sha256": "a" * 64,
        "embedding_csv_sha256": "b" * 64,
        "combined_csv_sha256": "c" * 64,
        "sample_count": 50,
        "source_sample_count": 50,
        "complete_parcel_count": 2,
        "excluded_incomplete_parcel_count": 0,
        "points_per_parcel": 25,
        "cohort_policy": "retain_complete_parcels_only",
        "embedding_manifest": {
            "dataset_name": "1.1-dclimate",
            "dataset_version": "1.1",
            "dataset_variant": "dclimate",
            "geotessera_version": "0.11.1",
            "embedding_year": 2024,
            "temporal_aggregation": "annual",
            "dimension_count": 128,
            "resolution_meters": 10,
            "value_dtype": "float32",
            "value_representation": "dequantized",
            "nodata_policy": "exclude_nonfinite_samples",
            "window_start": "2024-01-01",
            "window_end": "2024-12-31",
            "coordinate_crs": "EPSG:4326",
        },
    }


def test_tessera_manifest_is_bound_to_the_combined_csv_checksum():
    manifest = _combined_manifest()

    assert validate_tessera_dataset_manifest(manifest, csv_sha256="c" * 64)["feature_contract"] == CHERRY_S2_50_TESSERA_128
    with pytest.raises(ValueError, match="checksum"):
        validate_tessera_dataset_manifest(manifest, csv_sha256="d" * 64)


def test_tessera_manifest_rejects_a_future_or_wrong_product_profile():
    manifest = _combined_manifest()
    manifest["embedding_manifest"]["window_end"] = "2025-12-31"

    with pytest.raises(ValueError, match="año calendario"):
        validate_tessera_dataset_manifest(manifest)


def test_training_mode_requires_a_verified_manifest_and_keeps_sentinel_default():
    with pytest.raises(ValueError, match="manifiesto verificado"):
        resolve_training_feature_contract(
            feature_mode="sentinel_plus_tessera",
            base_feature_contract=CHERRY_S2_50,
            dataset_schema={},
        )

    contract, _manifest = resolve_training_feature_contract(
        feature_mode="sentinel_only",
        base_feature_contract=None,
        dataset_schema={"feature_contract": CHERRY_S2_50},
    )
    assert contract == CHERRY_S2_50


def test_training_mode_resolves_combined_profile_only_from_matching_manifest():
    contract, manifest = resolve_training_feature_contract(
        feature_mode="sentinel_plus_tessera",
        base_feature_contract=CHERRY_S2_50,
        dataset_schema={"tessera_manifest": _combined_manifest()},
    )

    assert contract == CHERRY_S2_50_TESSERA_128
    assert manifest is not None and manifest["embedding_manifest"]["embedding_year"] == 2024


def test_dataset_with_valid_tessera_manifest_selects_combined_training_automatically():
    dataset_schema = {"tessera_manifest": _combined_manifest()}
    feature_mode = resolve_dataset_training_feature_mode(
        dataset_schema,
        requested_feature_mode="sentinel_only",  # Legacy/default API request must not drop dataset embeddings.
    )
    contract, _manifest = resolve_training_feature_contract(
        feature_mode=feature_mode,
        base_feature_contract=None,
        dataset_schema=dataset_schema,
    )
    feature_names = resolve_feature_names(_frame(50), feature_contract=contract, target_column="clase")

    assert feature_mode == "sentinel_plus_tessera"
    assert contract == CHERRY_S2_50_TESSERA_128
    assert feature_names is not None and len(feature_names) == 178
    assert tuple(feature_names[-128:]) == TESSERA_FEATURE_NAMES


def test_dataset_without_tessera_manifest_keeps_sentinel_training():
    assert resolve_dataset_training_feature_mode({"feature_contract": CHERRY_S2_50}) == "sentinel_only"


def test_requested_tessera_mode_rejects_a_dataset_with_only_sentinel_data():
    with pytest.raises(ValueError, match="manifiesto verificado"):
        resolve_dataset_training_feature_mode(
            {"feature_contract": CHERRY_S2_50},
            requested_feature_mode="sentinel_plus_tessera",
        )


@pytest.mark.parametrize("labels", [[1, 1, 1], [0, 0], [0, 1, 2], [0, None, 1]])
def test_binary_training_preflight_rejects_targets_without_exactly_two_numeric_classes(labels):
    from src.models.train import validate_binary_target_values

    with pytest.raises(ValueError, match="debe ser binario|contiene valores nulos"):
        validate_binary_target_values(pd.Series(labels), "clase")


def test_binary_training_preflight_accepts_both_zero_and_one():
    from src.models.train import validate_binary_target_values

    assert validate_binary_target_values(pd.Series([0, 1, 0, 1]), "clase").tolist() == [0, 1, 0, 1]


def test_model_checkpoint_roundtrips_tessera_feature_contract_metadata(tmp_path):
    from src.models.registry import create_model, load_model

    model = create_model("random_forest", n_estimators=2, random_state=42)
    model.feature_names = ["base_00", *TESSERA_FEATURE_NAMES]
    model.feature_contract = CHERRY_S2_50_TESSERA_128
    model.feature_contract_metadata = {
        "dataset_manifest": _combined_manifest(),
        "inference_status": "experimental_stack_required",
    }
    path = tmp_path / "model.pkl"
    model.save(path)

    loaded = load_model(path)

    assert loaded.feature_contract == CHERRY_S2_50_TESSERA_128
    assert loaded.feature_contract_metadata["inference_status"] == "experimental_stack_required"
    assert loaded.feature_contract_metadata["dataset_manifest"]["feature_contract"] == CHERRY_S2_50_TESSERA_128


def test_training_fits_and_saves_combined_sentinel_tessera_contract(tmp_path):
    import numpy as np

    from src.models.registry import load_model
    from src.models.train import train_model

    sentinel_names = [f"sentinel_{index:02d}" for index in range(50)]
    feature_names = [*sentinel_names, *TESSERA_FEATURE_NAMES]
    rows = []
    rng = np.random.default_rng(42)
    for label in (0, 1):
        for parcel_index in range(12):
            parcel_id = f"class-{label}-parcel-{parcel_index:02d}"
            for point_index in range(2):
                values = rng.normal(0, 0.2, len(feature_names))
                values[0] += label * 2
                values[50] += label * 2
                row = dict(zip(feature_names, values.tolist(), strict=True))
                row.update({
                    "polygon_id": parcel_id,
                    "sample_id": f"{parcel_id}-point-{point_index}",
                    "clase": label,
                    "tessera_year": 2024,
                })
                rows.append(row)
    dataset_path = tmp_path / "cherry_tessera.csv"
    pd.DataFrame(rows).to_csv(dataset_path, index=False)
    manifest = _combined_manifest()
    model_path = tmp_path / "cherry_tessera.pkl"

    result = train_model(
        model_type="random_forest",
        dataset_path=str(dataset_path),
        model_output=str(model_path),
        target_column="clase",
        auto_tune=False,
        optimize_threshold=False,
        test_size=0.25,
        feature_contract=CHERRY_S2_50_TESSERA_128,
        feature_contract_metadata={
            "dataset_manifest": manifest,
            "inference_status": "experimental_stack_required",
        },
        n_estimators=3,
        max_depth=3,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        random_state=42,
    )

    loaded = load_model(model_path)

    assert result["hyperparams"]["n_features"] == 178
    assert loaded.feature_contract == CHERRY_S2_50_TESSERA_128
    assert loaded.feature_names == feature_names
    assert loaded.feature_contract_metadata["dataset_manifest"] == manifest
    assert loaded.feature_contract_metadata["inference_status"] == "experimental_stack_required"


def test_tessera_inference_sidecar_binds_model_identity_checksum_and_exact_grid():
    training = _combined_manifest()
    grid = {"crs": "EPSG:32619", "width": 9, "height": 7, "transform": [10, 0, 400000, 0, -10, 6300000]}
    sidecar = {
        "format": "geocropai-cherry-tessera-inference-stack",
        "schema_version": 1,
        "feature_contract": CHERRY_S2_50_TESSERA_128,
        "base_feature_contract": CHERRY_S2_50,
        "feature_names": training["feature_names"],
        "raster_sha256": "d" * 64,
        "source_sha256": {
            "sentinel_raster": "a" * 64,
            "tessera_raster": "b" * 64,
            "training_manifest": "c" * 64,
            "raster_metadata_manifest": "e" * 64,
        },
        "grid": grid,
        "resampling": "nearest",
        "embedding_identity": training["embedding_manifest"],
    }
    info = {**grid, "count": 178}

    assert validate_tessera_inference_sidecar(
        sidecar, training_manifest=training, raster_info=info, raster_sha256="d" * 64,
    )["feature_contract"] == CHERRY_S2_50_TESSERA_128

    sidecar["grid"] = {**grid, "width": 10}
    with pytest.raises(ValueError, match="dimensión width"):
        validate_tessera_inference_sidecar(
            sidecar, training_manifest=training, raster_info=info, raster_sha256="d" * 64,
        )
