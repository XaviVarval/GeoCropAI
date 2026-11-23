"""Tests for the deterministic DatasetLoader component."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_loader import DatasetLoader, DatasetSplit


def _write_dataset(tmp_path: Path, dataframe: pd.DataFrame) -> Path:
    """Persist a temporary CSV dataset for a test case."""

    dataset_path = tmp_path / "dataset.csv"
    dataframe.to_csv(dataset_path, index=False)
    return dataset_path


def test_excluded_columns_and_geometry_are_removed(tmp_path: Path) -> None:
    """Configured excluded columns and geometry must not reach predictors."""

    dataset_path = _write_dataset(
        tmp_path,
        pd.DataFrame(
            {
                "especie_original": ["cerezo"] * 8,
                "system:index": list(range(8)),
                ".geo": ["g"] * 8,
                "geometry": ["POINT"] * 8,
                "b_feature": [1, 2, 3, 4, 5, 6, 7, 8],
                "a_feature": [11, 12, 13, 14, 15, 16, 17, 18],
                "clase": [0, 0, 0, 0, 1, 1, 1, 1],
            }
        ),
    )

    result = DatasetLoader(dataset_file=dataset_path).run()

    assert isinstance(result, DatasetSplit)
    assert result.variables == ["b_feature", "a_feature"]
    assert "geometry" not in result.X_train.columns
    assert "especie_original" not in result.dataframe.columns
    assert "system:index" not in result.dataframe.columns
    assert ".geo" not in result.dataframe.columns


def test_variable_order_is_preserved(tmp_path: Path) -> None:
    """Predictor order should match the column order from the prepared dataset."""

    dataset_path = _write_dataset(
        tmp_path,
        pd.DataFrame(
            {
                "f3": [1, 2, 3, 4, 5, 6],
                "f1": [10, 11, 12, 13, 14, 15],
                "f2": [20, 21, 22, 23, 24, 25],
                "clase": [0, 0, 0, 1, 1, 1],
            }
        ),
    )

    result = DatasetLoader(dataset_file=dataset_path).run()

    assert result.variables == ["f3", "f1", "f2"]
    assert list(result.X_train.columns) == ["f3", "f1", "f2"]
    assert list(result.X_test.columns) == ["f3", "f1", "f2"]


def test_drop_nulls_removes_rows_and_records_summary(tmp_path: Path) -> None:
    """drop_nulls=True should remove rows with nulls and track the removal."""

    dataset_path = _write_dataset(
        tmp_path,
        pd.DataFrame(
            {
                "f1": [1.0, 2.0, None, 4.0, 5.0, 6.0, 7.0, 8.0],
                "f2": [10, 11, 12, 13, 14, 15, 16, 17],
                "clase": [0, 0, 0, 0, 1, 1, 1, 1],
            }
        ),
    )

    result = DatasetLoader(dataset_file=dataset_path, drop_nulls=True).run()

    assert len(result.dataframe) == 7
    assert result.summary["initial_samples"] == 8
    assert result.summary["final_samples"] == 7
    assert result.summary["dropped_null_rows"] == 1


def test_drop_nulls_false_raises_when_nulls_exist(tmp_path: Path) -> None:
    """drop_nulls=False should reject datasets that still contain null values."""

    dataset_path = _write_dataset(
        tmp_path,
        pd.DataFrame(
            {
                "f1": [1.0, None, 3.0, 4.0],
                "clase": [0, 0, 1, 1],
            }
        ),
    )

    loader = DatasetLoader(dataset_file=dataset_path, drop_nulls=False, test_size=0.5)

    with pytest.raises(ValueError, match="null"):
        loader.run()


def test_non_numeric_columns_raise_clear_error(tmp_path: Path) -> None:
    """Any remaining non-numeric predictor should fail explicitly."""

    dataset_path = _write_dataset(
        tmp_path,
        pd.DataFrame(
            {
                "numeric_feature": [1, 2, 3, 4],
                "text_feature": ["a", "b", "c", "d"],
                "clase": [0, 0, 1, 1],
            }
        ),
    )

    loader = DatasetLoader(dataset_file=dataset_path, test_size=0.5)

    with pytest.raises(ValueError, match="text_feature"):
        loader.run()


def test_split_is_stratified(tmp_path: Path) -> None:
    """The hold-out split should preserve class balance through stratify=y."""

    dataset_path = _write_dataset(
        tmp_path,
        pd.DataFrame(
            {
                "f1": list(range(20)),
                "f2": list(range(100, 120)),
                "clase": [0] * 10 + [1] * 10,
            }
        ),
    )

    result = DatasetLoader(dataset_file=dataset_path, test_size=0.3, random_state=42).run()

    assert result.y_train.value_counts().to_dict() == {0: 7, 1: 7}
    assert result.y_test.value_counts().to_dict() == {0: 3, 1: 3}


def test_split_is_reproducible(tmp_path: Path) -> None:
    """The same random_state should produce the same split twice."""

    dataset_path = _write_dataset(
        tmp_path,
        pd.DataFrame(
            {
                "f1": list(range(20)),
                "f2": list(range(50, 70)),
                "clase": [0] * 10 + [1] * 10,
            }
        ),
    )

    first = DatasetLoader(dataset_file=dataset_path, test_size=0.25, random_state=7).run()
    second = DatasetLoader(dataset_file=dataset_path, test_size=0.25, random_state=7).run()

    assert first.X_train.index.tolist() == second.X_train.index.tolist()
    assert first.X_test.index.tolist() == second.X_test.index.tolist()
    assert first.y_train.index.tolist() == second.y_train.index.tolist()
    assert first.y_test.index.tolist() == second.y_test.index.tolist()


def test_missing_target_column_raises_value_error(tmp_path: Path) -> None:
    """Datasets without the target column should fail validation."""

    dataset_path = _write_dataset(
        tmp_path,
        pd.DataFrame(
            {
                "f1": [1, 2, 3, 4],
                "f2": [5, 6, 7, 8],
            }
        ),
    )

    loader = DatasetLoader(dataset_file=dataset_path, test_size=0.5)

    with pytest.raises(ValueError, match="clase"):
        loader.run()
