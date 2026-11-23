"""Deterministic and reusable dataset preparation component for training."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.model_selection import train_test_split

try:
    import config as config_module
except ImportError:  # pragma: no cover - compatibility for package execution
    from .. import config as config_module

try:
    from .utils import (
        load_csv,
        print_header,
        print_info,
        print_success,
        print_warning,
        validate_file_exists,
        validate_required_columns,
    )
except ImportError:  # pragma: no cover - compatibility for script-style execution
    from utils import (
        load_csv,
        print_header,
        print_info,
        print_success,
        print_warning,
        validate_file_exists,
        validate_required_columns,
    )


DEFAULT_EXCLUDED_COLUMNS = [
    "especie_original",
    "system:index",
    ".geo",
    "geometry",
]


@dataclass(slots=True)
class DatasetSplit:
    """Prepared dataset partitions and deterministic metadata."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    variables: list[str]
    dataframe: pd.DataFrame
    summary: dict[str, Any]


class DatasetLoader:
    """Load, validate, prepare, and split a tabular training dataset."""

    def __init__(
        self,
        dataset_file: str | Path | None = None,
        target_column: str = "clase",
        excluded_columns: list[str] | None = None,
        test_size: float | None = None,
        random_state: int | None = None,
        drop_nulls: bool = True,
    ) -> None:
        """Initialize dataset loading parameters."""

        configured_excluded = (
            list(DEFAULT_EXCLUDED_COLUMNS)
            if excluded_columns is None
            else list(excluded_columns)
        )

        self.dataset_file = Path(
            config_module.DATASET if dataset_file is None else dataset_file
        )
        self.target_column = target_column
        self.excluded_columns = self._normalize_excluded_columns(configured_excluded)
        self.test_size = config_module.TEST_SIZE if test_size is None else test_size
        self.random_state = (
            config_module.RANDOM_STATE if random_state is None else random_state
        )
        self.drop_nulls = drop_nulls

        self._raw_dataframe: pd.DataFrame | None = None
        self._prepared_dataframe: pd.DataFrame | None = None
        self._variables: list[str] = []
        self._summary: dict[str, Any] = {}

    def load(self) -> pd.DataFrame:
        """Load the source CSV file after validating its existence."""

        dataset_path = validate_file_exists(self.dataset_file)
        dataframe = load_csv(dataset_path)

        if dataframe.empty:
            raise ValueError(f"Dataset is empty: {dataset_path}")

        self._raw_dataframe = dataframe.copy()
        return dataframe

    def validate(self, dataframe: pd.DataFrame | None = None) -> pd.DataFrame:
        """Validate that the dataset is non-empty and contains the target column."""

        resolved_dataframe = self._resolve_dataframe(dataframe, prepared=False)

        if resolved_dataframe.empty:
            raise ValueError("Dataset is empty.")

        validate_required_columns(resolved_dataframe, [self.target_column])
        return resolved_dataframe

    def prepare_features(self, dataframe: pd.DataFrame | None = None) -> pd.DataFrame:
        """Apply exclusion, null policy, and feature validation."""

        resolved_dataframe = self.validate(dataframe).copy()
        initial_samples = len(resolved_dataframe)
        removed_columns = [
            column for column in self.excluded_columns if column in resolved_dataframe.columns
        ]

        if removed_columns:
            resolved_dataframe = resolved_dataframe.drop(columns=removed_columns)

        validate_required_columns(resolved_dataframe, [self.target_column])

        null_rows = int(resolved_dataframe.isnull().any(axis=1).sum())
        if null_rows > 0:
            if self.drop_nulls:
                print_warning(f"Filas con nulos detectadas: {null_rows}. Se eliminarán.")
                resolved_dataframe = resolved_dataframe.dropna().reset_index(drop=True)
            else:
                raise ValueError(
                    "Dataset contains null values and drop_nulls=False was requested."
                )
        else:
            resolved_dataframe = resolved_dataframe.reset_index(drop=True)

        variables = [
            column
            for column in resolved_dataframe.columns
            if column != self.target_column
        ]

        if "geometry" in variables:
            raise ValueError("geometry must never be included as a predictor.")

        if not variables:
            raise ValueError("No predictor variables remain after dataset preparation.")

        non_numeric_columns = [
            column
            for column in variables
            if not is_numeric_dtype(resolved_dataframe[column])
        ]
        if non_numeric_columns:
            columns_text = ", ".join(non_numeric_columns)
            raise ValueError(
                "Non-numeric predictor columns detected: "
                f"{columns_text}. Encode or remove them explicitly."
            )

        self._prepared_dataframe = resolved_dataframe
        self._variables = variables
        self._summary = {
            "dataset_file": str(self.dataset_file),
            "target_column": self.target_column,
            "excluded_columns": list(self.excluded_columns),
            "removed_columns": removed_columns,
            "initial_samples": initial_samples,
            "final_samples": len(resolved_dataframe),
            "dropped_null_rows": null_rows if self.drop_nulls else 0,
            "features_count": len(variables),
            "variables": list(variables),
            "drop_nulls": self.drop_nulls,
            "test_size": self.test_size,
            "random_state": self.random_state,
        }
        return resolved_dataframe

    def split(
        self,
        dataframe: pd.DataFrame | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Split the prepared dataset using a stratified hold-out."""

        resolved_dataframe = self._resolve_dataframe(dataframe, prepared=True)
        variables = self._variables or [
            column for column in resolved_dataframe.columns if column != self.target_column
        ]
        X = resolved_dataframe.loc[:, variables]
        y = resolved_dataframe.loc[:, self.target_column]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y,
        )
        return X_train, X_test, y_train, y_test

    def class_distribution(self, y: pd.Series | None = None) -> dict[str, Any]:
        """Return count and ratio summaries for the target distribution."""

        if y is None:
            resolved_dataframe = self._resolve_dataframe(None, prepared=True)
            y_series = resolved_dataframe.loc[:, self.target_column]
        else:
            y_series = pd.Series(y).reset_index(drop=True)

        counts = y_series.value_counts().sort_index()
        ratios = y_series.value_counts(normalize=True).sort_index()

        return {
            "counts": {str(index): int(value) for index, value in counts.items()},
            "ratios": {str(index): float(value) for index, value in ratios.items()},
        }

    def summary(self) -> dict[str, Any]:
        """Return the latest deterministic dataset preparation summary."""

        return dict(self._summary)

    def run(self) -> DatasetSplit:
        """Run the complete deterministic dataset loading workflow."""

        print_header("CARGANDO DATASET")
        dataframe = self.load()
        self.validate(dataframe)
        prepared_dataframe = self.prepare_features(dataframe)
        X_train, X_test, y_train, y_test = self.split(prepared_dataframe)
        class_summary = self.class_distribution(prepared_dataframe[self.target_column])

        self._summary.update(
            {
                "class_distribution": class_summary,
                "training_samples": len(X_train),
                "test_samples": len(X_test),
            }
        )

        print_info(f"Dataset: {self.dataset_file.name}")
        print_info(f"Registros iniciales: {self._summary['initial_samples']}")
        print_info(f"Registros finales: {self._summary['final_samples']}")
        print_info(f"Filas eliminadas: {self._summary['dropped_null_rows']}")
        print_info(f"Variables ({len(self._variables)}): {self._variables}")
        print_info(f"Distribución de clases: {class_summary['counts']}")
        print_info(f"Train: {len(X_train)}")
        print_info(f"Test: {len(X_test)}")
        print_success("Dataset preparado correctamente.")

        return DatasetSplit(
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            variables=list(self._variables),
            dataframe=prepared_dataframe,
            summary=self.summary(),
        )

    def _resolve_dataframe(
        self,
        dataframe: pd.DataFrame | None,
        *,
        prepared: bool,
    ) -> pd.DataFrame:
        """Resolve an explicit DataFrame or the latest stored state."""

        if dataframe is not None:
            return dataframe

        stored_dataframe = self._prepared_dataframe if prepared else self._raw_dataframe
        if stored_dataframe is None:
            if prepared:
                raise ValueError("No prepared dataset is available. Call prepare_features() first.")
            raise ValueError("No dataset is loaded. Call load() first.")

        return stored_dataframe

    @staticmethod
    def _normalize_excluded_columns(columns: list[str]) -> list[str]:
        """Return unique excluded columns preserving order and forcing geometry."""

        normalized_columns: list[str] = []
        for column in columns + ["geometry"]:
            if column not in normalized_columns:
                normalized_columns.append(column)
        return normalized_columns
