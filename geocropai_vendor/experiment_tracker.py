"""Experiment tracking engine for the GeoCropAI framework."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

try:
    from .utils import (
        create_directory,
        file_exists,
        load_csv,
        save_csv,
        save_json,
        timestamp,
    )
except ImportError:  # pragma: no cover - compatibility for script-style execution
    from utils import (
        create_directory,
        file_exists,
        load_csv,
        save_csv,
        save_json,
        timestamp,
    )

try:
    from ..config import (
        DATASET,
        DATASET_VERSION,
        FRAMEWORK_VERSION,
        TRAINING_ALGORITHM,
        MODEL_STATUS,
        MODEL_VERSION,
        RESULTS_DIR,
        ROOT,
        TRAINING_MODEL_FILE,
        TRAINING_VARIABLES_FILE,
    )
except ImportError:  # pragma: no cover - compatibility for script-style execution
    try:
        from config import (
            DATASET,
            DATASET_VERSION,
            FRAMEWORK_VERSION,
            TRAINING_ALGORITHM,
            MODEL_STATUS,
            MODEL_VERSION,
            RESULTS_DIR,
            ROOT,
            TRAINING_MODEL_FILE,
            TRAINING_VARIABLES_FILE,
        )
    except ImportError:  # pragma: no cover - optional config support
        ROOT = Path(__file__).resolve().parents[1]
        RESULTS_DIR = ROOT / "resultados"
        FRAMEWORK_VERSION = ""
        DATASET_VERSION = ""
        MODEL_VERSION = ""
        MODEL_STATUS = ""
        TRAINING_ALGORITHM = ""
        DATASET = Path()
        TRAINING_MODEL_FILE = Path()
        TRAINING_VARIABLES_FILE = Path()


HISTORY_COLUMNS = [
    "experiment_id",
    "timestamp",
    "framework_version",
    "dataset_version",
    "algorithm",
    "model_version",
    "model_status",
    "dataset_file",
    "model_file",
    "variables_file",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
    "threshold",
    "training_samples",
    "features",
    "training_time_seconds",
    "observations",
]


class ExperimentTracker:
    """Register and export training experiment metadata."""

    def __init__(self, base_dir: str | Path | None = None) -> None:
        """Initialize the experiment tracker and ensure storage exists."""

        results_dir = Path(base_dir) if base_dir is not None else Path(RESULTS_DIR)
        self.history_dir = create_directory(results_dir / "experiments")
        self.history_csv_path = self.history_dir / "experiment_history.csv"
        self.history_json_path = self.history_dir / "experiment_history.json"

    def _empty_history(self) -> pd.DataFrame:
        """Create an empty experiment history with the expected schema."""

        return pd.DataFrame(columns=HISTORY_COLUMNS)

    def _normalize_path_value(self, value: str | Path | None) -> str:
        """Normalize path-like values for persistence."""

        if value in (None, ""):
            return ""

        return str(value)

    def _normalize_record(self, record: dict[str, Any]) -> dict[str, Any]:
        """Normalize a record so it matches the storage schema."""

        normalized = {column: record.get(column) for column in HISTORY_COLUMNS}
        normalized["dataset_file"] = self._normalize_path_value(
            normalized["dataset_file"]
        )
        normalized["model_file"] = self._normalize_path_value(normalized["model_file"])
        normalized["variables_file"] = self._normalize_path_value(
            normalized["variables_file"]
        )
        normalized["observations"] = normalized["observations"] or ""
        return normalized

    def _next_experiment_id(self, history_df: pd.DataFrame) -> str:
        """Generate the next experiment identifier for the current date."""

        date_token = timestamp()[:10].replace("-", "")
        prefix = f"EXP-{date_token}-"

        if history_df.empty or "experiment_id" not in history_df.columns:
            next_number = 1
        else:
            matches = history_df["experiment_id"].fillna("").astype(str)
            daily_matches = matches[matches.str.startswith(prefix)]
            next_number = len(daily_matches) + 1

        return f"{prefix}{next_number:03d}"

    def _save_history(self, history_df: pd.DataFrame) -> None:
        """Persist the complete experiment history in CSV and JSON formats."""

        ordered_history = history_df.reindex(columns=HISTORY_COLUMNS)
        save_csv(ordered_history, self.history_csv_path, index=False)
        save_json(ordered_history.to_dict(orient="records"), self.history_json_path)

    def archive_active_history(self, timestamp_token: str | None = None) -> dict[str, Path]:
        """Archive active experiment history files into ``archive/``."""

        archive_dir = create_directory(self.history_dir / "archive")
        token = timestamp_token or timestamp().replace(":", "").replace(" ", "_")
        archived_paths: dict[str, Path] = {}

        for source_path in [self.history_csv_path, self.history_json_path]:
            if not file_exists(source_path):
                continue

            archived_path = archive_dir / f"{source_path.stem}_{token}{source_path.suffix}"
            source_path.replace(archived_path)
            archived_paths[source_path.name] = archived_path

        return archived_paths

    def reset_active_history(self) -> dict[str, Path]:
        """Reset active history files to an empty schema-preserving state."""

        self._save_history(self._empty_history())
        return {
            "history_csv": self.history_csv_path,
            "history_json": self.history_json_path,
        }

    def prepare_clean_active_history(self, timestamp_token: str | None = None) -> dict[str, Path]:
        """Archive current history files and recreate empty active files."""

        archived_paths = self.archive_active_history(timestamp_token=timestamp_token)
        reset_paths = self.reset_active_history()
        return {**archived_paths, **reset_paths}

    def load_history(self) -> pd.DataFrame:
        """Load the persisted experiment history."""

        if file_exists(self.history_csv_path):
            history_df = load_csv(self.history_csv_path)
            return history_df.reindex(columns=HISTORY_COLUMNS)

        return self._empty_history()

    def last_experiment(self) -> dict[str, Any] | None:
        """Return the most recently registered experiment."""

        history_df = self.load_history()

        if history_df.empty:
            return None

        return history_df.iloc[-1].to_dict()

    def find_experiment(self, experiment_id: str) -> dict[str, Any] | None:
        """Find an experiment by its identifier."""

        history_df = self.load_history()

        if history_df.empty:
            return None

        matches = history_df.loc[history_df["experiment_id"] == experiment_id]

        if matches.empty:
            return None

        return matches.iloc[0].to_dict()

    def register_experiment(
        self,
        *,
        framework_version: str = FRAMEWORK_VERSION,
        dataset_version: str = DATASET_VERSION,
        algorithm: str = TRAINING_ALGORITHM,
        model_version: str = MODEL_VERSION,
        model_status: str = MODEL_STATUS,
        dataset_file: str | Path | None = DATASET,
        model_file: str | Path | None = TRAINING_MODEL_FILE,
        variables_file: str | Path | None = TRAINING_VARIABLES_FILE,
        accuracy: float | None = None,
        precision: float | None = None,
        recall: float | None = None,
        f1: float | None = None,
        roc_auc: float | None = None,
        pr_auc: float | None = None,
        threshold: float | None = None,
        training_samples: int | None = None,
        features: int | None = None,
        training_time_seconds: float | None = None,
        observations: str = "",
    ) -> dict[str, Any]:
        """Register a new experiment and persist the updated history."""

        history_df = self.load_history()
        record = self._normalize_record(
            {
                "experiment_id": self._next_experiment_id(history_df),
                "timestamp": timestamp(),
                "framework_version": framework_version,
                "dataset_version": dataset_version,
                "algorithm": algorithm,
                "model_version": model_version,
                "model_status": model_status,
                "dataset_file": dataset_file,
                "model_file": model_file,
                "variables_file": variables_file,
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
                "threshold": threshold,
                "training_samples": training_samples,
                "features": features,
                "training_time_seconds": training_time_seconds,
                "observations": observations,
            }
        )

        updated_history = pd.concat(
            [history_df, pd.DataFrame([record])],
            ignore_index=True,
        )
        self._save_history(updated_history)
        return record

    def export_history_csv(self) -> Path:
        """Export the current experiment history to CSV."""

        history_df = self.load_history()
        save_csv(history_df, self.history_csv_path, index=False)
        return self.history_csv_path

    def export_history_json(self) -> Path:
        """Export the current experiment history to JSON."""

        history_df = self.load_history()
        save_json(history_df.to_dict(orient="records"), self.history_json_path)
        return self.history_json_path
