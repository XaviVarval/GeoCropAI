"""Neutral shared state container for training pipeline executions."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class TrainingContext:
    """Represents the complete shared state of a training pipeline run."""

    algorithm: str | None = None
    parameters: dict[str, Any] = field(default_factory=dict)
    dataset_file: Path | None = None
    target_column: str = ""
    excluded_columns: list[str] = field(default_factory=list)
    test_size: float | None = None
    random_state: int | None = None

    dataframe: Any | None = None
    X_train: Any | None = None
    X_test: Any | None = None
    y_train: Any | None = None
    y_test: Any | None = None
    variables: list[str] = field(default_factory=list)
    initial_samples: int = 0
    final_samples: int = 0
    dropped_null_rows: int = 0
    training_samples: int = 0
    test_samples: int = 0
    features_count: int = 0
    class_distribution: dict[str, Any] = field(default_factory=dict)
    dataset_summary: dict[str, Any] = field(default_factory=dict)

    model: Any | None = None
    feature_importance: Any | None = None
    training_time_seconds: float | None = None

    probabilities: Any | None = None
    predictions_default: Any | None = None
    predictions_optimal: Any | None = None
    default_threshold: float | None = None
    optimal_threshold: float | None = None
    metrics_default: dict[str, Any] = field(default_factory=dict)
    metrics_optimal: dict[str, Any] = field(default_factory=dict)
    confusion_matrix_default: Any | None = None
    confusion_matrix_optimal: Any | None = None
    threshold_table: Any | None = None

    model_file: Path | None = None
    variables_file: Path | None = None
    threshold_file: Path | None = None
    importance_file: Path | None = None
    threshold_table_file: Path | None = None
    report_txt_file: Path | None = None
    report_json_file: Path | None = None
    plot_files: dict[str, Path] = field(default_factory=dict)
    artifact_paths: dict[str, Path] = field(default_factory=dict)

    experiment_id: str | None = None
    model_id: str | None = None
    experiment_record: dict[str, Any] = field(default_factory=dict)
    model_record: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    stage_durations: dict[str, float] = field(default_factory=dict)
    total_time_seconds: float | None = None
    started_at: str | None = None
    finished_at: str | None = None

    def add_warning(self, message: str) -> None:
        """Append a warning message to the context trace."""

        self.warnings.append(message)

    def add_error(self, message: str) -> None:
        """Append an error message to the context trace."""

        self.errors.append(message)

    def register_artifact(self, name: str, path: str | Path) -> Path:
        """Register an artifact path and return it as a normalized Path."""

        artifact_path = Path(path)
        self.artifact_paths[name] = artifact_path
        return artifact_path

    def register_stage_duration(self, stage: str, seconds: float) -> None:
        """Store the elapsed seconds for a named pipeline stage."""

        self.stage_durations[stage] = seconds

    def to_summary_dict(self) -> dict[str, Any]:
        """Return a serializable summary without heavy in-memory objects."""

        return {
            "algorithm": self.algorithm,
            "parameters": self.parameters,
            "dataset_file": self._path_to_str(self.dataset_file),
            "target_column": self.target_column,
            "excluded_columns": list(self.excluded_columns),
            "test_size": self.test_size,
            "random_state": self.random_state,
            "variables": list(self.variables),
            "initial_samples": self.initial_samples,
            "final_samples": self.final_samples,
            "dropped_null_rows": self.dropped_null_rows,
            "training_samples": self.training_samples,
            "test_samples": self.test_samples,
            "features_count": self.features_count,
            "class_distribution": self.class_distribution,
            "dataset_summary": self.dataset_summary,
            "training_time_seconds": self.training_time_seconds,
            "default_threshold": self.default_threshold,
            "optimal_threshold": self.optimal_threshold,
            "metrics_default": self.metrics_default,
            "metrics_optimal": self.metrics_optimal,
            "model_file": self._path_to_str(self.model_file),
            "variables_file": self._path_to_str(self.variables_file),
            "threshold_file": self._path_to_str(self.threshold_file),
            "importance_file": self._path_to_str(self.importance_file),
            "threshold_table_file": self._path_to_str(self.threshold_table_file),
            "report_txt_file": self._path_to_str(self.report_txt_file),
            "report_json_file": self._path_to_str(self.report_json_file),
            "plot_files": self._paths_dict_to_str(self.plot_files),
            "artifact_paths": self._paths_dict_to_str(self.artifact_paths),
            "experiment_id": self.experiment_id,
            "model_id": self.model_id,
            "experiment_record": self.experiment_record,
            "model_record": self.model_record,
            "warnings": list(self.warnings),
            "errors": list(self.errors),
            "stage_durations": self.stage_durations,
            "total_time_seconds": self.total_time_seconds,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }

    @staticmethod
    def _path_to_str(path: Path | None) -> str | None:
        """Convert an optional Path to its string representation."""

        if path is None:
            return None
        return str(path)

    @staticmethod
    def _paths_dict_to_str(paths: dict[str, Path]) -> dict[str, str]:
        """Convert a dictionary of Path values into string values."""

        return {name: str(path) for name, path in paths.items()}
