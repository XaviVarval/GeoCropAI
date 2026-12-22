from __future__ import annotations

import hashlib
import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from experiments.cherry_tessera.contract import TESSERA_FEATURE_NAMES
from experiments.cherry_tessera.build_dataset_package import create_enriched_dataset_package
from src.models.feature_contracts import validate_tessera_dataset_manifest


def _embedding_manifest(sample_count: int) -> dict:
    return {
        "schema_version": 1,
        "dataset_name": "1.1-dclimate",
        "dataset_version": "1.1",
        "dataset_variant": "dclimate",
        "geotessera_version": "0.11.1",
        "source_url": "https://data.source.coop/tessera/tessera/zarr/v1.1-dclimate",
        "embedding_year": 2024,
        "temporal_aggregation": "annual",
        "dimension_count": 128,
        "resolution_meters": 10,
        "value_dtype": "float32",
        "value_representation": "dequantized",
        "nodata_policy": "exclude_nonfinite_samples",
        "window_start": "2024-01-01",
        "window_end": "2024-12-31",
        "sample_count": sample_count,
        "requested_sample_count": 6,
        "nodata_rejected_sample_count": 1,
        "coordinate_crs": "EPSG:4326",
    }


def test_enriched_package_excludes_whole_incomplete_parcels_and_binds_hashes(tmp_path):
    baseline = [f"s2_{index:02d}" for index in range(50)]
    rows = []
    embedding_rows = []
    for parcel, label in (("a", 1), ("b", 0), ("c", 0)):
        for point in range(2):
            sample_id = f"{parcel}-{point}"
            rows.append({"sample_id": sample_id, "polygon_id": parcel, "clase": label, **{name: float(point + label) for name in baseline}})
            if sample_id != "c-1":
                embedding_rows.append({"sample_id": sample_id, **{name: 0.01 * index for index, name in enumerate(TESSERA_FEATURE_NAMES)}})
    source_path = tmp_path / "source.csv"
    embedding_path = tmp_path / "embeddings.csv"
    embedding_manifest_path = tmp_path / "embeddings.manifest.json"
    package_path = tmp_path / "combined.zip"
    pd.DataFrame(rows).to_csv(source_path, index=False)
    pd.DataFrame(embedding_rows).to_csv(embedding_path, index=False)
    embedding_manifest_path.write_text(json.dumps(_embedding_manifest(len(embedding_rows))), encoding="utf-8")

    result = create_enriched_dataset_package(
        source_csv=source_path,
        embeddings_csv=embedding_path,
        embedding_manifest_path=embedding_manifest_path,
        baseline_feature_names=baseline,
        output_zip=package_path,
        points_per_parcel=2,
    )

    assert package_path.exists()
    assert result["sample_count"] == 4
    assert result["complete_parcel_count"] == 2
    assert result["excluded_incomplete_parcel_count"] == 1
    with zipfile.ZipFile(package_path) as archive:
        assert set(archive.namelist()) == {"dataset.csv", "manifest.json"}
        csv_bytes = archive.read("dataset.csv")
        manifest = json.loads(archive.read("manifest.json"))
    assert hashlib.sha256(csv_bytes).hexdigest() == manifest["combined_csv_sha256"]
    assert validate_tessera_dataset_manifest(manifest, csv_sha256=manifest["combined_csv_sha256"])
    assert len(pd.read_csv(io.BytesIO(csv_bytes))) == 4


def test_package_refuses_overwriting_existing_output(tmp_path):
    output = tmp_path / "already-there.zip"
    output.write_bytes(b"keep")

    with pytest.raises(FileExistsError):
        create_enriched_dataset_package(
            source_csv=tmp_path / "missing.csv",
            embeddings_csv=tmp_path / "missing-embeddings.csv",
            embedding_manifest_path=tmp_path / "missing-manifest.json",
            baseline_feature_names=[f"b{index}" for index in range(50)],
            output_zip=output,
            points_per_parcel=25,
        )

    assert output.read_bytes() == b"keep"
