import numpy as np
import pandas as pd

from experiments.cherry_tessera.spatial_validation import (
    parcel_balanced_sample_weights,
    compare_spatial_feature_arms,
    preflight_spatial_splits,
    spatial_stripe_splits,
)
from experiments.cherry_tessera.contract import TESSERA_FEATURE_NAMES


def _spatial_samples() -> pd.DataFrame:
    rows = []
    for band, center_y in enumerate((0.0, 10_000.0, 20_000.0, 30_000.0, 40_000.0)):
        for parcel_index in range(4):
            parcel = f"parcel-{band}-{parcel_index}"
            label = parcel_index % 2
            for point_index, offset in enumerate((-0.5, 0.5)):
                rows.append({
                    "sample_id": f"{parcel}:{point_index}",
                    "polygon_id": parcel,
                    "longitude": -70.0 + parcel_index * 0.0001,
                    "latitude": -34.0 + (center_y + offset) / 111_000.0,
                    "clase": label,
                })
    return pd.DataFrame(rows)


def test_spatial_stripes_keep_parcels_intact_and_apply_buffer() -> None:
    samples = _spatial_samples()
    splits, fold_map, projection = spatial_stripe_splits(samples, folds=5, buffer_m=5.0)

    assert projection["crs"] == "EPSG:32719"
    assert fold_map.groupby("polygon_id")["fold"].nunique().max() == 1
    assert len(splits) == 5
    for fold, (train_indexes, test_indexes) in enumerate(splits):
        train_groups = set(samples.iloc[train_indexes]["polygon_id"])
        test_groups = set(samples.iloc[test_indexes]["polygon_id"])
        assert train_groups.isdisjoint(test_groups)
        assert samples.iloc[test_indexes]["clase"].nunique() == 2
        assert samples.iloc[train_indexes]["clase"].nunique() == 2
        assert fold_map.loc[fold_map["fold"] == fold, "polygon_id"].nunique() == 4


def test_parcel_balanced_weights_give_each_parcel_equal_total_weight() -> None:
    groups = np.array(["a", "a", "a", "b", "b", "c"], dtype=object)

    weights = parcel_balanced_sample_weights(groups)
    totals = pd.Series(weights).groupby(groups).sum()

    assert np.allclose(totals.to_numpy(), np.ones(3))


def test_split_preflight_reports_class_counts_for_all_required_buffers() -> None:
    preflight = preflight_spatial_splits(_spatial_samples())

    assert preflight["buffers_m"] == [500.0, 1000.0, 2000.0]
    assert {item["buffer_m"] for item in preflight["protocols"]} == {500.0, 1000.0, 2000.0}
    for protocol in preflight["protocols"]:
        assert len(protocol["folds"]) == 5
        assert all("train_positive_parcels" in fold for fold in protocol["folds"])
        assert all("test_negative_parcels" in fold for fold in protocol["folds"])
        assert protocol["feasible"] is True


def _experiment_frames(samples: pd.DataFrame, missing_sample_ids: set[str] | None = None):
    missing_sample_ids = missing_sample_ids or set()
    source = samples.copy()
    source["source_polygon_id"] = source["polygon_id"]
    source["s2_red"] = source["clase"].astype(float)
    source["s2_nir"] = source["clase"].astype(float) + 0.25
    embeddings = []
    for sample in source.itertuples(index=False):
        if sample.sample_id in missing_sample_ids:
            continue
        embeddings.append({
            "sample_id": sample.sample_id,
            **{name: float(sample.clase) + index * 0.0001 for index, name in enumerate(TESSERA_FEATURE_NAMES)},
        })
    return source, pd.DataFrame(embeddings)


def _manifest(sample_count: int, requested_count: int | None = None) -> dict[str, object]:
    requested_count = sample_count if requested_count is None else requested_count
    return {
        "schema_version": 1,
        "dataset_name": "1.1-dclimate",
        "dataset_version": "1.1",
        "dataset_variant": "dclimate",
        "geotessera_version": "0.11.1",
        "source_url": "https://data.source.coop/tessera/tessera/zarr/v1.1-dclimate",
        "embedding_year": 2024,
        "dimension_count": 128,
        "resolution_meters": 10,
        "value_dtype": "float32",
        "value_representation": "dequantized",
        "nodata_policy": "exclude_nonfinite_samples",
        "temporal_aggregation": "annual",
        "window_start": "2024-01-01",
        "window_end": "2024-12-31",
        "sample_count": sample_count,
        "requested_sample_count": requested_count,
        "nodata_rejected_sample_count": requested_count - sample_count,
    }


def _compare(samples: pd.DataFrame, *, missing_sample_ids: set[str] | None = None, expected_points_per_parcel=None):
    source, embeddings = _experiment_frames(samples, missing_sample_ids)
    result, fold_map, oof = compare_spatial_feature_arms(
        source,
        embeddings,
        manifest=_manifest(len(embeddings), len(source)),
        prediction_cutoff="2025-04-30",
        gee_reference_year=2024,
        baseline_feature_names=["s2_red", "s2_nir"],
        folds=5,
        buffer_m=1.0,
        bootstrap_replicates=20,
        expected_points_per_parcel=expected_points_per_parcel,
        model_params={"n_estimators": 5, "max_depth": 3, "min_samples_leaf": 1},
    )
    return result, fold_map, oof


def test_spatial_comparison_runs_all_feature_arms_on_identical_folds() -> None:
    samples = _spatial_samples()
    result, fold_map, oof = _compare(samples)

    assert set(result["arms"]) == {"sentinel", "tessera", "sentinel_plus_tessera"}
    assert len(fold_map) == len(samples)
    assert len(oof) == len(samples)
    assert oof[["probability_sentinel", "probability_tessera", "probability_sentinel_plus_tessera"]].notna().all().all()
    assert result["preflight"]["buffers_m"] == [500.0, 1000.0, 2000.0]
    assert result["primary_metrics"]["metric"] == "mean_fold_parcel_average_precision"
    assert result["primary_metrics"]["comparison"] == "sentinel_plus_tessera_vs_sentinel"
    assert len(result["primary_metrics"]["paired_fold_deltas"]) == 5
    assert "global_oof_parcel_average_precision" in result["secondary_metrics"]
    assert result["arms"]["sentinel"]["parcel_level"]["metric_role"] == "secondary_global_oof_summary"
    bootstrap = result["paired_spatial_block_bootstrap"]["sentinel_plus_tessera_vs_sentinel"]
    assert bootstrap["valid_replicate_ratio"] == bootstrap["valid_replicates"] / bootstrap["requested_replicates"]
    assert bootstrap["fold_count"] == 5
    assert len(bootstrap["blocks_by_fold"]) == 5
    assert bootstrap["blocks"] == 5
    assert set(bootstrap["blocks_by_fold"].values()) == {1}


def test_comparison_drops_entire_incomplete_parcel_and_reports_classwise_loss() -> None:
    samples = _spatial_samples()
    incomplete_parcel = "parcel-2-1"
    missing_id = f"{incomplete_parcel}:0"

    result, fold_map, oof = _compare(samples, missing_sample_ids={missing_id})

    assert incomplete_parcel not in set(fold_map["polygon_id"])
    assert incomplete_parcel not in set(oof["polygon_id"])
    coverage = result["coverage"]["parcel_completeness"]
    assert coverage["expected_points_per_parcel"] == "source_count_per_parcel"
    assert coverage["excluded_parcels"] == 1
    assert coverage["by_class"]["1"]["excluded_parcels"] == 1
    assert coverage["by_class"]["1"]["excluded_source_points"] == 2
    assert coverage["by_class"]["1"]["samples_without_embeddings"] == 1
    assert coverage["by_class"]["0"]["excluded_parcels"] == 0


def test_explicit_expected_points_excludes_source_parcels_with_wrong_count() -> None:
    samples = _spatial_samples()
    extra = samples.loc[samples["sample_id"] == "parcel-2-1:0"].copy()
    extra.loc[:, "sample_id"] = "parcel-2-1:extra"
    samples = pd.concat([samples, extra], ignore_index=True)

    result, fold_map, _ = _compare(samples, expected_points_per_parcel=2)

    coverage = result["coverage"]["parcel_completeness"]
    assert "parcel-2-1" not in set(fold_map["polygon_id"])
    assert coverage["expected_points_per_parcel"] == 2
    assert coverage["source_count_mismatch_parcels"] == 1
    assert coverage["by_class"]["1"]["excluded_parcels"] == 1
