from __future__ import annotations

import numpy as np
import rasterio
from rasterio.transform import from_origin

from experiments.spectral.wv3_matros_similarity import (
    similarity_summary,
    spectral_angle_degrees,
    write_similarity_rasters,
)


def _write_wv3_raster(path) -> None:
    data = np.zeros((8, 4, 5), dtype=np.uint16)
    data[:, 0:2, :] = np.array([30, 60, 80, 100, 120, 180, 220, 200], dtype=np.uint16)[:, None, None]
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=5,
        height=4,
        count=8,
        dtype="uint16",
        crs="EPSG:32719",
        transform=from_origin(300000, 6300000, 1, 1),
    ) as dataset:
        dataset.write(data)
        dataset.update_tags(TIFFTAG_IMAGEDESCRIPTION="bandList =\n [\n 6;\n 2;\n 3;\n 7;\n 4;\n 8;\n 5;\n 9;\n ]")


def test_spectral_angle_is_scale_invariant_for_positive_vectors() -> None:
    first = np.array([1.0, 2.0, 3.0, 4.0, 2.0, 7.0, 9.0, 8.0])

    assert spectral_angle_degrees(first, first * 3.5) < 1e-6


def test_similarity_summary_preserves_positive_negative_sample_support() -> None:
    positive = np.array(
        [
            [1, 2, 3, 4, 5, 6, 7, 8],
            [1.01, 2.02, 3.03, 3.98, 5.01, 5.97, 7.05, 8.02],
            [0.99, 2.01, 2.98, 4.02, 5.04, 6.01, 6.97, 7.98],
        ],
        dtype=float,
    )
    negative = np.array(
        [
            [8, 1, 2, 3, 1, 2, 3, 1],
            [7, 2, 2, 4, 1, 3, 2, 2],
        ],
        dtype=float,
    )

    result = similarity_summary(positive, negative, ["species_a", "species_b"])

    assert result["positive_group_count"] == 3
    assert result["negative_group_count"] == 2
    assert result["threshold_kind"] == "positive leave-one-group-out p95; exploratory"
    assert set(result["negative_by_taxon"]) == {"species_a", "species_b"}
    assert result["is_classifier_metric"] is False


def test_similarity_rasters_mark_zero_vectors_as_nodata_and_write_exploratory_tags(tmp_path) -> None:
    source = tmp_path / "wv3.tif"
    angle_path = tmp_path / "angle.tif"
    candidate_path = tmp_path / "candidate.tif"
    _write_wv3_raster(source)
    template = np.array([30, 60, 80, 100, 120, 180, 220, 200], dtype=np.float32)

    write_similarity_rasters(source, angle_path, candidate_path, template, threshold_degrees=5.0)

    with rasterio.open(angle_path) as angle:
        values = angle.read(1)
        assert angle.count == 1
        assert angle.descriptions[0] == "matros_reference_angle_degrees"
        assert angle.nodata == -9999.0
        assert np.all(values[0, :] == 0)
        assert np.all(values[1, :] == 0)
        assert np.all(values[2, :] == -9999.0)
        assert angle.tags()["interpretation"] == "spectral similarity screen; not a cannabis probability"
    with rasterio.open(candidate_path) as candidate:
        assert candidate.dtypes == ("uint8",)
        assert candidate.tags()["threshold_source"].startswith("Matros")
