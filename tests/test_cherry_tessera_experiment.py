from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from experiments.cherry_tessera.compare import compare_feature_arms
from experiments.cherry_tessera.contract import (
    TESSERA_FEATURE_NAMES,
    align_embedding_samples,
    validate_embedding_manifest,
)
from experiments.cherry_tessera.fetch_embeddings import fetch_point_embeddings


def _manifest(**overrides):
    value = {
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
        "sample_count": 40,
        "requested_sample_count": 40,
        "nodata_rejected_sample_count": 0,
    }
    value.update(overrides)
    return value


def _sample_frames(sample_count: int = 40):
    rows = []
    vectors = []
    for polygon_index in range(sample_count // 2):
        label = polygon_index % 2
        for point_index in range(2):
            sample_id = f"parcel-{polygon_index}:point-{point_index}"
            rows.append({
                "sample_id": sample_id,
                "polygon_id": f"parcel-{polygon_index}",
                "source_polygon_id": f"parcel-{polygon_index}",
                "longitude": -72.0 + polygon_index * 0.001,
                "latitude": -34.0 + point_index * 0.001,
                "clase": label,
                "s2_red": float(label) + point_index * 0.05,
                "s2_nir": float(label) + 0.3,
            })
            vectors.append({
                "sample_id": sample_id,
                **{name: float(label) + (index % 3) * 0.001 for index, name in enumerate(TESSERA_FEATURE_NAMES)},
            })
    return pd.DataFrame(rows), pd.DataFrame(vectors)


def test_alignment_joins_by_sample_id_and_reports_incomplete_coverage() -> None:
    samples, embeddings = _sample_frames()
    embeddings = embeddings.iloc[::-1].reset_index(drop=True)
    embeddings = embeddings.iloc[:-1].copy()
    embeddings.loc[len(embeddings)] = {
        "sample_id": "external-sample",
        **{name: 0.0 for name in TESSERA_FEATURE_NAMES},
    }

    merged, baseline_features, coverage = align_embedding_samples(
        samples,
        embeddings,
        manifest=_manifest(),
        prediction_cutoff="2025-02-01",
        baseline_feature_names=["s2_red", "s2_nir"],
    )

    assert baseline_features == ["s2_red", "s2_nir"]
    assert len(merged) == len(samples) - 1
    first_sample_id = merged.loc[0, "sample_id"]
    expected_value = samples.loc[samples["sample_id"] == first_sample_id, "s2_red"].iloc[0]
    assert merged.loc[0, "s2_red"] == expected_value
    assert coverage["samples_without_embeddings"] == 1
    assert coverage["embeddings_without_samples"] == 1
    assert coverage["matched_rows"] == len(samples) - 1
    assert coverage["sample_coverage_by_class"]["0"]["samples_without_embeddings"] == 1
    assert coverage["sample_coverage_by_class"]["1"]["samples_without_embeddings"] == 0


@pytest.mark.parametrize("bad_manifest, cutoff, message", [
    ({}, "2024-11-30", "ventana TESSERA"),
    ({"dimension_count": 127}, "2024-12-31", "exactamente 128"),
    ({"nodata_policy": "impute"}, "2024-12-31", "exclude_nonfinite_samples"),
    ({"window_start": "2024-01-02"}, "2024-12-31", "año calendario completo"),
    ({}, "2024-11-30", "termina después"),
])
def test_manifest_rejects_temporal_dimension_or_nodata_mismatch(bad_manifest, cutoff, message) -> None:
    with pytest.raises(ValueError, match=message):
        validate_embedding_manifest(_manifest(**bad_manifest), date.fromisoformat(cutoff))


def test_alignment_rejects_duplicate_keys_and_nonfinite_vectors() -> None:
    samples, embeddings = _sample_frames()
    duplicate = pd.concat([embeddings, embeddings.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicado"):
        align_embedding_samples(samples, duplicate, manifest=_manifest(), prediction_cutoff="2024-12-31", baseline_feature_names=["s2_red", "s2_nir"])

    embeddings.loc[0, TESSERA_FEATURE_NAMES[0]] = np.inf
    with pytest.raises(ValueError, match="128 valores numéricos finitos"):
        align_embedding_samples(samples, embeddings, manifest=_manifest(), prediction_cutoff="2024-12-31", baseline_feature_names=["s2_red", "s2_nir"])


def test_alignment_requires_explicit_sentinel_features_and_binary_labels() -> None:
    samples, embeddings = _sample_frames()
    with pytest.raises(ValueError, match="explícitamente"):
        align_embedding_samples(samples, embeddings, manifest=_manifest(), prediction_cutoff="2024-12-31", baseline_feature_names=[])

    samples["clase"] = samples["clase"].astype("float64")
    samples.loc[0, "clase"] = 0.25
    with pytest.raises(ValueError, match="exclusivamente valores 0 o 1"):
        align_embedding_samples(samples, embeddings, manifest=_manifest(), prediction_cutoff="2024-12-31", baseline_feature_names=["s2_red", "s2_nir"])


class _FakeGeoTessera:
    dataset = "1.1-dclimate"

    def sample_points(self, points, *, year, cross_zone=True, search_px=4):
        assert year == 2024
        assert cross_zone is False
        assert search_px == 0
        return np.ones((len(points), 128), dtype="float32")


def test_fetch_embeddings_emits_one_vector_per_spatial_sample() -> None:
    points = pd.DataFrame({
        "sample_id": ["a", "b"],
        "longitude": [-70.1, -70.2],
        "latitude": [-33.1, -33.2],
    })
    embeddings, manifest = fetch_point_embeddings(
        points,
        embedding_year=2024,
        client=_FakeGeoTessera(),
        batch_size=1,
    )

    assert embeddings.columns.tolist() == ["sample_id", *TESSERA_FEATURE_NAMES]
    assert embeddings["sample_id"].tolist() == ["a", "b"]
    assert manifest["dimension_count"] == 128
    assert manifest["dataset_name"] == "1.1-dclimate"
    assert manifest["dataset_version"] == "1.1"
    assert manifest["dataset_variant"] == "dclimate"
    assert manifest["temporal_aggregation"] == "annual"
    assert manifest["spatial_neighbour_repair"] is False
    assert manifest["cross_zone_repair"] is False
    assert manifest["window_start"] == "2024-01-01"
    assert manifest["window_end"] == "2024-12-31"
    assert manifest["sample_count"] == manifest["requested_sample_count"] == 2
    assert manifest["nodata_rejected_sample_count"] == 0


def test_fetch_embeddings_resumes_completed_batches_from_checkpoints(tmp_path) -> None:
    class CountingClient(_FakeGeoTessera):
        def __init__(self):
            self.calls = 0

        def sample_points(self, points, *, year, cross_zone=True, search_px=4):
            self.calls += 1
            return super().sample_points(points, year=year, cross_zone=cross_zone, search_px=search_px)

    points = pd.DataFrame({
        "sample_id": ["a", "b", "c"],
        "longitude": [-70.1, -70.2, -70.3],
        "latitude": [-33.1, -33.2, -33.3],
    })
    client = CountingClient()
    first, first_manifest = fetch_point_embeddings(
        points,
        embedding_year=2024,
        client=client,
        batch_size=2,
        checkpoint_dir=tmp_path / "checkpoint",
    )
    assert client.calls == 2

    resumed, resumed_manifest = fetch_point_embeddings(
        points,
        embedding_year=2024,
        client=client,
        batch_size=2,
        checkpoint_dir=tmp_path / "checkpoint",
    )

    assert client.calls == 2
    pd.testing.assert_frame_equal(first, resumed)
    assert first_manifest == resumed_manifest


def test_fetch_embeddings_rejects_checkpoint_for_different_samples(tmp_path) -> None:
    points = pd.DataFrame({
        "sample_id": ["a", "b"],
        "longitude": [-70.1, -70.2],
        "latitude": [-33.1, -33.2],
    })
    checkpoint_dir = tmp_path / "checkpoint"
    fetch_point_embeddings(
        points,
        embedding_year=2024,
        client=_FakeGeoTessera(),
        checkpoint_dir=checkpoint_dir,
    )

    points.loc[1, "longitude"] = -70.25
    with pytest.raises(ValueError, match="checkpoint.*exportación"):
        fetch_point_embeddings(
            points,
            embedding_year=2024,
            client=_FakeGeoTessera(),
            checkpoint_dir=checkpoint_dir,
        )


class _FakeGeoTesseraWithNodata(_FakeGeoTessera):
    def sample_points(self, points, *, year, cross_zone=True, search_px=4):
        values = super().sample_points(points, year=year, cross_zone=cross_zone, search_px=search_px)
        for index, (longitude, _latitude) in enumerate(points):
            if longitude == -70.2:
                values[index, :] = np.nan
        return values


class _StructuredDataset:
    version = "1.1"
    variant = "dclimate"

    def __str__(self) -> str:
        return "Dataset(version='1.1', variant='dclimate', description='Complete global run')"


class _FakeGeoTesseraStructuredDataset(_FakeGeoTessera):
    dataset = _StructuredDataset()
    url = "https://data.source.coop/tessera/tessera/zarr/v1.1-dclimate"
    build_version = "0.10.3"


def test_fetch_embeddings_normalizes_structured_dataset_identity() -> None:
    points = pd.DataFrame({
        "sample_id": ["a"],
        "longitude": [-70.1],
        "latitude": [-33.1],
    })
    _embeddings, manifest = fetch_point_embeddings(
        points,
        embedding_year=2024,
        client=_FakeGeoTesseraStructuredDataset(),
    )

    assert manifest["dataset_name"] == "1.1-dclimate"
    assert manifest["dataset_descriptor"].startswith("Dataset(version='1.1'")
    assert manifest["geotessera_build_version"] == "0.10.3"
    assert manifest["source_url"].startswith("https://data.source.coop/")


def test_fetch_embeddings_excludes_nodata_rows_and_records_coverage_counts() -> None:
    points = pd.DataFrame({
        "sample_id": ["a", "b"],
        "longitude": [-70.1, -70.2],
        "latitude": [-33.1, -33.2],
    })
    embeddings, manifest = fetch_point_embeddings(
        points,
        embedding_year=2024,
        client=_FakeGeoTesseraWithNodata(),
        batch_size=2,
    )

    assert embeddings["sample_id"].tolist() == ["a"]
    assert manifest["sample_count"] == 1
    assert manifest["requested_sample_count"] == 2
    assert manifest["nodata_rejected_sample_count"] == 1


def test_alignment_reports_nodata_coverage_by_class() -> None:
    samples, embeddings = _sample_frames(sample_count=8)
    embeddings = embeddings.loc[embeddings["sample_id"] != "parcel-0:point-0"].copy()
    manifest = _manifest(sample_count=7, requested_sample_count=8, nodata_rejected_sample_count=1)

    _matched, _features, coverage = align_embedding_samples(
        samples,
        embeddings,
        manifest=manifest,
        prediction_cutoff="2024-12-31",
        baseline_feature_names=["s2_red", "s2_nir"],
    )

    assert coverage["embedding_nodata_rejected_rows"] == 1
    assert coverage["sample_coverage_by_class"]["0"]["samples_without_embeddings"] == 1


def test_comparison_uses_identical_polygon_grouped_oof_folds_for_all_arms() -> None:
    samples, embeddings = _sample_frames(sample_count=80)
    result, fold_map = compare_feature_arms(
        samples,
        embeddings,
        manifest=_manifest(sample_count=80, requested_sample_count=80),
        prediction_cutoff="2024-12-31",
        gee_reference_year=2023,
        baseline_feature_names=["s2_red", "s2_nir"],
        requested_folds=5,
        bootstrap_replicates=30,
        model_params={"n_estimators": 4, "min_samples_leaf": 1},
    )

    assert result["folds_used"] == 5
    assert result["prediction_cutoff_provenance"] == "user_declared_not_verified_against_scene_or_label_dates"
    assert result["gee_reference_year"] == 2023
    assert result["sentinel_window_start_inclusive"] == "2023-06-01"
    assert result["sentinel_window_end_filter_exclusive"] == "2024-04-30"
    assert result["coverage"]["matched_rows"] == len(samples)
    assert set(result["arms"]) == {"sentinel_matched", "tessera_only", "sentinel_plus_tessera"}
    assert fold_map.groupby("polygon_id")["fold"].nunique().max() == 1
    assert fold_map["fold"].nunique() == 5
    assert len(result["paired_fold_average_precision_deltas"]["sentinel_plus_tessera_vs_sentinel"]) == 5
    assert result["bootstrap_interpretation"]["adjusts_spatial_autocorrelation"] is False
    assert result["paired_parcel_bootstrap"]["sentinel_plus_tessera_vs_sentinel"]["bootstrap_unit"] == "polygon_id"
    assert result["arms"]["sentinel_plus_tessera"]["parcel_level"]["decision_rule_status"] == "analysis_only_not_an_operational_rule"


def test_comparison_rejects_cutoff_before_declared_gee_window() -> None:
    with pytest.raises(ValueError, match="anterior al fin exclusivo de la ventana GEE"):
        compare_feature_arms(
            pd.DataFrame(),
            pd.DataFrame(),
            manifest=_manifest(),
            prediction_cutoff="2024-12-31",
            gee_reference_year=2024,
            baseline_feature_names=["s2_red"],
        )
