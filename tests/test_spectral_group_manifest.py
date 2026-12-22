"""Scientific invariants for the isolated spectral group manifest."""

import csv
import hashlib
import sys
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "spectral"))
from build_group_manifest import build_group_manifest  # noqa: E402


def _source(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter=";")
        writer.writerow([*fields, "500nm"])
        writer.writerows([*row, "0.2"] for row in rows)
    return {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "columns": len(fields) + 1,
        "rows": len(rows),
        "groups": {"unique_groups": len(set(tuple(row[: len(fields)]) for row in rows))},
    }


def test_same_plant_label_in_different_soil_cohorts_is_independent(tmp_path):
    path = tmp_path / "matros.csv"
    audit = _source(path, ("Genotype", "Plant", "Leaf", "Soil", "Gender"), [
        ("A", "1", "top", "Control", "Female"),
        ("A", "1", "bottom", "Control", "Female"),
        ("A", "1", "top", "Fertilised", "Female"),
    ])
    audit["groups"]["unique_groups"] = 2
    result = build_group_manifest({"matros_2023": path}, {"sources": {"matros_2023": audit}})
    groups = result["sources"]["matros_2023"]["groups"]
    assert result["split_status"] == "unassigned"
    assert len({group["plant_group_id"] for group in groups}) == 2
    assert sorted(group["measurement_count"] for group in groups) == [1, 2]
    assert sorted(row for group in groups for row in group["source_row_numbers"]) == [1, 2, 3]


def test_changed_source_is_rejected_before_grouping(tmp_path):
    path = tmp_path / "colombia.csv"
    audit = _source(path, ("date", "variety", "plant_id", "leaf_location"), [
        ("2021-12-01", "A", "1", "top"),
    ])
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Source bytes changed"):
        build_group_manifest({"colombia": path}, {"sources": {"colombia": audit}})


def test_empty_biological_identifier_is_rejected(tmp_path):
    path = tmp_path / "colombia.csv"
    audit = _source(path, ("date", "variety", "plant_id", "leaf_location"), [
        ("2021-12-01", "A", "", "top"),
    ])
    with pytest.raises(ValueError, match="Empty group key"):
        build_group_manifest({"colombia": path}, {"sources": {"colombia": audit}})
