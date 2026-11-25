import csv
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from src.data import tessera_dataset as dataset


def point(x):
    return json.dumps({"type": "Point", "coordinates": [x, 0]})


@pytest.mark.parametrize("mode", ["binary", "multiclass"])
@pytest.mark.parametrize("combined", [False, True])
def test_duplicates_shared_pixels_and_first_row_semantics(tmp_path, monkeypatch, mode, combined):
    bands = [f"band_{i}" for i in range(dataset.SPECTRAL_BANDS)] if combined else []
    header = ["clase", "especie_original", "polygon_id", ".geo", *bands]
    rows = [
        ["0", "apple", "a", point(1)],
        ["1", "pear", "a", point(1.00000001)],  # same rounded pixel
        ["0", "apple", "a", point(2)],
        ["0", "apple", "a", point(2)],
        ["1", "pear", "b", point(2)],
        ["1", "pear", "b", point(2)],
        ["1", "pear", "c", point(2)],
        ["bad", "apple", "a", point(3)],
        ["0", "apple", "a", point(3)],  # first invalid row still wins
        ["1", "pear", "b", point(4)],
        ["1", "", "b", point(5)],
        ["1", "pear", "b", point(5)],
    ]
    source, output = tmp_path / "source.csv", tmp_path / "out.csv"
    with source.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(row + ["1"] * len(bands) for row in rows)

    calls = []
    class Store:
        years = [dataset.YEAR]
        n_bands = dataset.DIMENSIONS
        def __init__(self, **kwargs):
            pass
        def sample_points(self, points, **kwargs):
            calls.extend(points)
            return np.ones((len(points), dataset.DIMENSIONS), dtype=np.float32)

    monkeypatch.setitem(sys.modules, "geotessera", SimpleNamespace(GeoTesseraZarr=Store))
    monkeypatch.setattr(dataset.importlib.metadata, "version", lambda name: dataset.GEOTESSERA_VERSION)
    result = dataset.build_dataset(
        source, output,
        feature_contract=dataset.COMBINED_CONTRACT if combined else dataset.TESSERA_CONTRACT,
        year=dataset.YEAR, allow_public_lookup=True, scratch_root=tmp_path / "scratch",
        classification_mode=mode,
    )
    with output.open(newline="") as f:
        output_rows = list(csv.reader(f))
    assert [row[-3:] for row in output_rows[1:]] == [["0", "apple", "a"], ["1", "pear", "b"]]
    assert calls == [(1.0, 0.0), (3.0, 0.0), (4.0, 0.0), (5.0, 0.0)]
    assert result["class_distribution"] == ({"0": 1, "1": 1} if mode == "binary" else {"apple": 1, "pear": 1})
    assert result["cleaning"] == {
        "source_rows": 12,
        "source_class_counts": {"0": 4, "1": 7} if mode == "binary" else {"apple": 5, "pear": 6},
        "rows_removed_as_within_polygon_duplicates": 5,
        "shared_pixel_coordinates_removed": 1,
        "rows_removed_for_cross_polygon_pixel_sharing": 5,
        "rows_retained": 2,
    }


def test_coordinate_index_counts_shared_distinct_polygon_rows(tmp_path):
    path = tmp_path / "source.csv"
    header = ["clase", "especie_original", "polygon_id", ".geo"]
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows([["0", "a", polygon, point(1)] for polygon in ["a", "a", "b", "b", "c"]])
    _, cleaning = dataset._coordinate_index(path, header, "binary")
    assert cleaning["rows_removed_as_within_polygon_duplicates"] == 2
    assert cleaning["shared_pixel_coordinates_removed"] == 1
    assert cleaning["rows_removed_for_cross_polygon_pixel_sharing"] == 3
