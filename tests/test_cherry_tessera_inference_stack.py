from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from experiments.cherry_tessera.build_inference_stack import build_inference_stack
from src.models.feature_contracts import TESSERA_FEATURE_NAMES


BASE_FEATURES = [f"S2_Band_{index:02d}" for index in range(50)]
BASE_FEATURES_60 = [f"S2_S1_Band_{index:02d}" for index in range(60)]
IDENTITY = {
    "dataset_name": "1.1-dclimate",
    "dataset_version": "1.1",
    "dataset_variant": "dclimate",
    "embedding_year": 2024,
    "geotessera_version": "0.11.1",
    "temporal_aggregation": "annual",
    "dimension_count": 128,
    "resolution_meters": 10,
    "value_dtype": "float32",
    "value_representation": "dequantized",
    "window_start": "2024-01-01",
    "window_end": "2024-12-31",
    "coordinate_crs": "EPSG:4326",
}


def _training_manifest(base_features: list[str] | None = None) -> dict:
    names = base_features or BASE_FEATURES
    base_contract = "cerezo_sentinel2_50_v1" if len(names) == 50 else "cerezo_sentinel2_sentinel1_60_v1"
    combined_contract = (
        "cerezo_sentinel2_50_tessera_128_v1"
        if len(names) == 50
        else "cerezo_sentinel2_sentinel1_60_tessera_128_v1"
    )
    return {
        "format": "geocropai-cherry-tessera-dataset",
        "schema_version": 1,
        "feature_contract": combined_contract,
        "base_feature_contract": base_contract,
        "feature_names": [*names, *TESSERA_FEATURE_NAMES],
        "source_csv_sha256": "a" * 64,
        "embedding_csv_sha256": "b" * 64,
        "combined_csv_sha256": "c" * 64,
        "sample_count": 4,
        "source_sample_count": 5,
        "complete_parcel_count": 2,
        "excluded_incomplete_parcel_count": 1,
        "points_per_parcel": 2,
        "cohort_policy": "retain_complete_parcels_only",
        "embedding_manifest": {
            **IDENTITY,
            "nodata_policy": "exclude_nonfinite_samples",
        },
    }


def _source_tags() -> dict[str, str]:
    return {
        "TESSERA_DATASET_VERSION": "1.1",
        "TESSERA_DATASET_VERSION_PATH": "v1.1",
        "TESSERA_DATASET_VARIANT": "dclimate",
        "TESSERA_YEAR": "2024",
        "TESSERA_SOURCE": "https://data.source.coop/tessera/tessera/zarr/v1.1-dclimate",
        "TESSERA_MODEL": "dclimate",
        "TESSERA_BUILD_VERSION": "0.11.1",
        "TESSERA_BANDS": json.dumps(list(range(128))),
    }


def _raster_metadata_manifest() -> dict:
    return {
        "dataset_version": "1.1",
        "dataset_version_path": "v1.1",
        "dataset_variant": "dclimate",
        "format": "tiff",
        "year": 2024,
        "source": "https://data.source.coop/tessera/tessera/zarr/v1.1-dclimate",
        "feature_names": list(TESSERA_FEATURE_NAMES),
        "source_tags": _source_tags(),
    }


def _write_sources(
    folder: Path,
    *,
    sentinel_descriptions: list[str] | None = None,
    tessera_count: int = 128,
    sentinel_count: int = 50,
    tessera_descriptions: list[str] | None = None,
    shifted_tessera: bool = True,
    tessera_tags: dict[str, str] | None = None,
) -> tuple[Path, Path]:
    sentinel_path = folder / "sentinel.tif"
    tessera_path = folder / "tessera.tif"
    crs = "EPSG:32619"
    sentinel_transform = from_origin(500_000, 6_000_000, 10, 10)
    sentinel_data = np.stack(
        [np.full((4, 5), index + 1, dtype="float32") for index in range(sentinel_count)]
    )
    with rasterio.open(
        sentinel_path,
        "w",
        driver="GTiff",
        width=5,
        height=4,
        count=sentinel_count,
        dtype="float32",
        crs=crs,
        transform=sentinel_transform,
    ) as dst:
        dst.write(sentinel_data)
        source_descriptions = sentinel_descriptions or (
            BASE_FEATURES if sentinel_count == 50 else BASE_FEATURES_60
        )[:sentinel_count]
        for index, name in enumerate(source_descriptions, start=1):
            dst.set_band_description(index, name)

    left = 499_990 if shifted_tessera else 500_000
    top = 6_000_010 if shifted_tessera else 6_000_000
    tessera_transform = from_origin(left, top, 10, 10)
    tessera_height = 6 if shifted_tessera else 4
    tessera_width = 7 if shifted_tessera else 5
    pixels = np.arange(tessera_height * tessera_width, dtype="float32").reshape(tessera_height, tessera_width)
    tessera_data = np.stack([index * 1000 + pixels for index in range(tessera_count)])
    with rasterio.open(
        tessera_path,
        "w",
        driver="GTiff",
        width=tessera_data.shape[2],
        height=tessera_data.shape[1],
        count=tessera_count,
        dtype="float32",
        crs=crs,
        transform=tessera_transform,
    ) as dst:
        dst.write(tessera_data)
        descriptions = (
            [f"Tessera_Band_{index}" for index in range(tessera_count)]
            if tessera_descriptions is None
            else tessera_descriptions
        )
        for index, name in enumerate(descriptions, start=1):
            dst.set_band_description(index, name)
        if tessera_tags is not None:
            dst.update_tags(**tessera_tags)
    return sentinel_path, tessera_path


def _write_manifests(folder: Path, training: dict | None = None, raster: dict | None = None) -> tuple[Path, Path]:
    training_path = folder / "training.manifest.json"
    raster_path = folder / "trusted-raster.manifest.json"
    training_path.write_text(json.dumps(training or _training_manifest()), encoding="utf-8")
    raster_path.write_text(json.dumps(raster or _raster_metadata_manifest()), encoding="utf-8")
    return training_path, raster_path


def _run(folder: Path, *, training: dict | None = None, raster: dict | None = None,
         sentinel_descriptions: list[str] | None = None, tessera_count: int = 128,
         sentinel_count: int = 50, shifted_tessera: bool = True,
         tessera_descriptions: list[str] | None = None, tessera_tags: dict[str, str] | None = None,
         output_name: str = "combined.tif") -> tuple[dict, Path, Path, Path]:
    sentinel, tessera = _write_sources(
        folder,
        sentinel_descriptions=sentinel_descriptions,
        sentinel_count=sentinel_count,
        tessera_count=tessera_count,
        shifted_tessera=shifted_tessera,
        tessera_descriptions=tessera_descriptions,
        tessera_tags=tessera_tags if tessera_tags is not None else _source_tags(),
    )
    training_path, metadata_path = _write_manifests(folder, training, raster)
    output = folder / output_name
    result = build_inference_stack(
        sentinel_raster=sentinel,
        tessera_raster=tessera,
        training_manifest=training_path,
        raster_metadata_manifest=metadata_path,
        output_raster=output,
        window_size=2,
    )
    return result, output, sentinel, tessera


def test_builds_exact_ordered_float32_stack_and_adjacent_sidecar(tmp_path):
    result, output, sentinel, tessera = _run(tmp_path)

    sidecar_path = Path(f"{output}.tessera.json")
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    with rasterio.open(output) as combined, rasterio.open(sentinel) as source_sentinel:
        assert combined.count == 178
        assert combined.dtypes == ("float32",) * 178
        assert combined.crs == source_sentinel.crs
        assert combined.transform == source_sentinel.transform
        assert (combined.width, combined.height) == (source_sentinel.width, source_sentinel.height)
        assert combined.descriptions == tuple([*BASE_FEATURES, *TESSERA_FEATURE_NAMES])
        assert np.all(combined.read(1) == 1)
        shifted_pattern = np.array(
            [[8, 9, 10, 11, 12], [15, 16, 17, 18, 19], [22, 23, 24, 25, 26], [29, 30, 31, 32, 33]],
            dtype="float32",
        )
        assert np.array_equal(combined.read(51), shifted_pattern)
        assert np.array_equal(combined.read(178), shifted_pattern + 127_000)
    assert sidecar["format"] == "geocropai-cherry-tessera-inference-stack"
    assert sidecar["schema_version"] == 1
    assert sidecar["feature_contract"] == "cerezo_sentinel2_50_tessera_128_v1"
    assert sidecar["base_feature_contract"] == "cerezo_sentinel2_50_v1"
    assert sidecar["feature_names"] == [*BASE_FEATURES, *TESSERA_FEATURE_NAMES]
    assert sidecar["raster_sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
    assert sidecar["source_sha256"] == {
        "sentinel_raster": hashlib.sha256(sentinel.read_bytes()).hexdigest(),
        "tessera_raster": hashlib.sha256(tessera.read_bytes()).hexdigest(),
        "training_manifest": hashlib.sha256(Path(f"{tmp_path / 'training.manifest.json'}").read_bytes()).hexdigest(),
        "raster_metadata_manifest": hashlib.sha256(Path(f"{tmp_path / 'trusted-raster.manifest.json'}").read_bytes()).hexdigest(),
    }
    assert sidecar["grid"]["crs"] == "EPSG:32619"
    assert sidecar["grid"]["width"] == 5
    assert sidecar["grid"]["height"] == 4
    assert sidecar["resampling"] == "nearest"
    assert sidecar["embedding_identity"] == IDENTITY
    assert set(sidecar["grid"]) == {"crs", "width", "height", "transform"}
    assert sidecar["grid"]["transform"] == list(from_origin(500_000, 6_000_000, 10, 10))[:6]
    assert result["output_raster"] == str(output)


def test_builds_supported_sentinel1_60_plus_tessera_contract(tmp_path):
    training = _training_manifest(BASE_FEATURES_60)
    _, output, _, _ = _run(
        tmp_path,
        training=training,
        sentinel_count=60,
        sentinel_descriptions=BASE_FEATURES_60,
    )
    with rasterio.open(output) as combined:
        assert combined.count == 188
        assert combined.descriptions == tuple([*BASE_FEATURES_60, *TESSERA_FEATURE_NAMES])


def test_accepts_only_unique_season_year_suffix_canonicalization(tmp_path):
    training_names = [f"S2_Band_{index:02d}_inv23" for index in range(50)]
    raster_names = [f"S2_Band_{index:02d}_inv24" for index in range(50)]
    _run(tmp_path, training=_training_manifest(training_names), sentinel_descriptions=raster_names)


def test_rejects_ambiguous_season_year_canonicalization(tmp_path):
    training_names = list(BASE_FEATURES)
    training_names[1] = "S2_Band_00_inv23"
    training_names[2] = "S2_Band_00_inv24"
    with pytest.raises(ValueError, match="duplicados"):
        _run(tmp_path, training=_training_manifest(training_names))


@pytest.mark.parametrize("shifted", [False, True])
def test_source_rasters_are_synthesized_on_matching_or_shifted_grids(tmp_path, shifted):
    _, output, _, _ = _run(tmp_path, shifted_tessera=shifted)
    with rasterio.open(output) as combined:
        expected_first_tessera = 8 if shifted else 0
        assert combined.read(51)[0, 0] == expected_first_tessera


@pytest.mark.parametrize("field,value", [
    ("dataset_name", "2.0-dclimate"),
    ("dataset_version", "2.0"),
    ("dataset_variant", "other"),
    ("year", 2023),
])
def test_rejects_raster_identity_that_does_not_match_training(tmp_path, field, value):
    raster = _raster_metadata_manifest()
    raster[field] = value
    with pytest.raises(ValueError, match="coincide|coinciden|identidad|producto|tag"):
        _run(tmp_path, raster=raster)


def test_rejects_corrupt_or_unverified_source_tags(tmp_path):
    tags = dict(_source_tags())
    tags["TESSERA_YEAR"] = "2023"
    with pytest.raises(ValueError, match="tag|metadata|metadato|año"):
        _run(tmp_path, tessera_tags=tags)


def test_rejects_bad_tessera_feature_order_in_trusted_manifest(tmp_path):
    raster = _raster_metadata_manifest()
    raster["feature_names"][0], raster["feature_names"][1] = raster["feature_names"][1], raster["feature_names"][0]
    with pytest.raises(ValueError, match="orden|feature|dimensión"):
        _run(tmp_path, raster=raster)


def test_rejects_noncanonical_band_descriptions_conflicting_with_trusted_order(tmp_path):
    descriptions = [f"Tessera_Band_{index}" for index in range(128)]
    descriptions[0], descriptions[1] = descriptions[1], descriptions[0]
    with pytest.raises(ValueError, match="orden|descripción|descriptions|banda"):
        _run(tmp_path, tessera_descriptions=descriptions)


def test_accepts_missing_tessera_descriptions_when_trusted_manifest_lists_order(tmp_path):
    _run(tmp_path, tessera_descriptions=[])


def test_accepts_native_geotessera_sidecar_without_redundant_feature_or_tag_lists(tmp_path):
    metadata = _raster_metadata_manifest()
    metadata.pop("feature_names")
    metadata.pop("source_tags")
    _run(tmp_path, raster=metadata)


def test_rejects_wrong_tessera_band_count(tmp_path):
    with pytest.raises(ValueError, match="128|banda|band" ):
        _run(tmp_path, tessera_count=127)


def test_rejects_missing_sentinel_bands(tmp_path):
    with pytest.raises(ValueError, match="conteo|bandas|bands"):
        _run(tmp_path, sentinel_count=49)


def test_rejects_missing_sentinel_band_descriptions(tmp_path):
    descriptions = list(BASE_FEATURES)
    descriptions[12] = ""
    with pytest.raises(ValueError, match="descripción|description|feature"):
        _run(tmp_path, sentinel_descriptions=descriptions)


def test_refuses_existing_raster_or_sidecar_without_overwriting(tmp_path):
    sentinel, tessera = _write_sources(tmp_path, tessera_tags=_source_tags())
    training, metadata = _write_manifests(tmp_path)
    output = tmp_path / "combined.tif"
    output.write_bytes(b"preserve raster")
    with pytest.raises(FileExistsError):
        build_inference_stack(
            sentinel_raster=sentinel,
            tessera_raster=tessera,
            training_manifest=training,
            raster_metadata_manifest=metadata,
            output_raster=output,
        )
    assert output.read_bytes() == b"preserve raster"

    output.unlink()
    sidecar = Path(f"{output}.tessera.json")
    sidecar.write_text("preserve sidecar", encoding="utf-8")
    with pytest.raises(FileExistsError):
        build_inference_stack(
            sentinel_raster=sentinel,
            tessera_raster=tessera,
            training_manifest=training,
            raster_metadata_manifest=metadata,
            output_raster=output,
        )
    assert sidecar.read_text(encoding="utf-8") == "preserve sidecar"
    assert not output.exists()
