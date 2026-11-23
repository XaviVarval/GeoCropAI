"""Model registry engine for the GeoCropAI framework."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

try:
    from .utils import (
        create_directory,
        file_exists,
        load_csv,
        print_info,
        print_success,
        save_csv,
        save_json,
        timestamp,
    )
    from .experiment_tracker import ExperimentTracker
    from .benchmark_engine import BenchmarkEngine
except ImportError:  # pragma: no cover - compatibility for script-style execution
    from utils import (
        create_directory,
        file_exists,
        load_csv,
        print_info,
        print_success,
        save_csv,
        save_json,
        timestamp,
    )
    from experiment_tracker import ExperimentTracker
    from benchmark_engine import BenchmarkEngine

try:
    from ..config import RESULTS_DIR
except ImportError:  # pragma: no cover - compatibility for script-style execution
    try:
        from config import RESULTS_DIR
    except ImportError:  # pragma: no cover - optional config support
        RESULTS_DIR = Path(__file__).resolve().parents[1] / "resultados"


REGISTRY_COLUMNS = [
    "model_id",
    "experiment_id",
    "registered_at",
    "framework_version",
    "model_version",
    "algorithm",
    "dataset_version",
    "dataset_file",
    "model_file",
    "variables_file",
    "threshold",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
    "training_samples",
    "features",
    "status",
    "active",
    "observations",
]

MODEL_STATUSES = {"Registered", "Production", "Archived", "Deprecated"}
RANKING_METRICS = {"f1", "accuracy", "precision", "recall", "roc_auc", "pr_auc"}


class ModelRegistry:
    """Manage registered models and their lifecycle states."""

    def __init__(
        self,
        tracker: ExperimentTracker | None = None,
        benchmark_engine: BenchmarkEngine | None = None,
        output_dir: str | Path | None = None,
    ) -> None:
        """Initialize the model registry and persistence paths."""

        self.tracker = tracker or ExperimentTracker()
        self.benchmark_engine = benchmark_engine or BenchmarkEngine(
            tracker=self.tracker
        )
        base_dir = Path(output_dir) if output_dir is not None else Path(RESULTS_DIR)
        self.registry_dir = create_directory(base_dir / "model_registry")
        self.registry_csv_path = self.registry_dir / "model_registry.csv"
        self.registry_json_path = self.registry_dir / "model_registry.json"

    def _empty_registry(self) -> pd.DataFrame:
        """Return an empty registry with the expected schema."""

        return pd.DataFrame(columns=REGISTRY_COLUMNS)

    def _normalize_path_value(self, value: str | Path | None) -> str:
        """Normalize path-like values for persistence."""

        if value in (None, ""):
            return ""

        return str(value)

    def _normalize_bool(self, value: Any) -> bool:
        """Convert persisted values to boolean."""

        if isinstance(value, bool):
            return value

        if pd.isna(value):
            return False

        return str(value).strip().lower() in {"true", "1", "yes", "y"}

    def _normalize_record(self, record: dict[str, Any]) -> dict[str, Any]:
        """Normalize a registry record to match the storage schema."""

        normalized = {column: record.get(column) for column in REGISTRY_COLUMNS}
        normalized["dataset_file"] = self._normalize_path_value(
            normalized["dataset_file"]
        )
        normalized["model_file"] = self._normalize_path_value(normalized["model_file"])
        normalized["variables_file"] = self._normalize_path_value(
            normalized["variables_file"]
        )
        normalized["status"] = normalized["status"] or "Registered"
        normalized["active"] = self._normalize_bool(normalized["active"])
        normalized["observations"] = normalized["observations"] or ""
        return normalized

    def _validate_status(self, status: str) -> None:
        """Validate that the requested model status is supported."""

        if status not in MODEL_STATUSES:
            supported = ", ".join(sorted(MODEL_STATUSES))
            raise ValueError(
                f"Unsupported model status '{status}'. Supported: {supported}."
            )

    def _validate_metric(self, metric: str) -> None:
        """Validate that the requested ranking metric is supported."""

        if metric not in RANKING_METRICS:
            supported = ", ".join(sorted(RANKING_METRICS))
            raise ValueError(
                f"Unsupported metric '{metric}'. Supported: {supported}."
            )

    def _next_model_id(self, registry_df: pd.DataFrame) -> str:
        """Generate the next model identifier for the current date."""

        date_token = timestamp()[:10].replace("-", "")
        prefix = f"MODEL-{date_token}-"

        if registry_df.empty or "model_id" not in registry_df.columns:
            next_number = 1
        else:
            matches = registry_df["model_id"].fillna("").astype(str)
            daily_matches = matches[matches.str.startswith(prefix)]
            next_number = len(daily_matches) + 1

        return f"{prefix}{next_number:03d}"

    def _save_registry(self, registry_df: pd.DataFrame) -> None:
        """Persist the registry to CSV and JSON."""

        ordered_registry = registry_df.reindex(columns=REGISTRY_COLUMNS)
        save_csv(ordered_registry, self.registry_csv_path, index=False)
        save_json(ordered_registry.to_dict(orient="records"), self.registry_json_path)

    def archive_active_registry(self, timestamp_token: str | None = None) -> dict[str, Path]:
        """Archive active registry files into ``archive/``."""

        archive_dir = create_directory(self.registry_dir / "archive")
        token = timestamp_token or timestamp().replace(":", "").replace(" ", "_")
        archived_paths: dict[str, Path] = {}

        for source_path in [self.registry_csv_path, self.registry_json_path]:
            if not file_exists(source_path):
                continue

            archived_path = archive_dir / f"{source_path.stem}_{token}{source_path.suffix}"
            source_path.replace(archived_path)
            archived_paths[source_path.name] = archived_path

        return archived_paths

    def reset_active_registry(self) -> dict[str, Path]:
        """Reset active registry files to an empty schema-preserving state."""

        self._save_registry(self._empty_registry())
        return {
            "registry_csv": self.registry_csv_path,
            "registry_json": self.registry_json_path,
        }

    def prepare_clean_active_registry(self, timestamp_token: str | None = None) -> dict[str, Path]:
        """Archive current registry files and recreate empty active files."""

        archived_paths = self.archive_active_registry(timestamp_token=timestamp_token)
        reset_paths = self.reset_active_registry()
        return {**archived_paths, **reset_paths}

    def _update_status(
        self,
        model_id: str,
        *,
        status: str,
        active: bool,
    ) -> dict[str, Any] | None:
        """Update status and activation flags for a registered model."""

        self._validate_status(status)
        registry_df = self.load_registry()

        if registry_df.empty:
            return None

        matches = registry_df["model_id"] == model_id

        if not matches.any():
            return None

        if active:
            registry_df.loc[:, "active"] = False

        registry_df.loc[matches, "status"] = status
        registry_df.loc[matches, "active"] = active

        self._save_registry(registry_df)
        return registry_df.loc[matches].iloc[0].to_dict()

    def _best_from_registry(
        self,
        registry_df: pd.DataFrame,
        metric: str,
    ) -> dict[str, Any] | None:
        """Select the best registered model directly from registry values."""

        if registry_df.empty or metric not in registry_df.columns:
            return None

        ranked_df = registry_df.copy()
        ranked_df[metric] = pd.to_numeric(ranked_df[metric], errors="coerce")
        ranked_df = ranked_df.dropna(subset=[metric])

        if ranked_df.empty:
            return None

        ranked_df = ranked_df.sort_values(
            by=metric,
            ascending=False,
            na_position="last",
        )
        return ranked_df.iloc[0].to_dict()

    def load_registry(self) -> pd.DataFrame:
        """Load the persisted model registry."""

        if file_exists(self.registry_csv_path):
            registry_df = load_csv(self.registry_csv_path)
            registry_df = registry_df.reindex(columns=REGISTRY_COLUMNS)
            if "active" in registry_df.columns:
                registry_df["active"] = registry_df["active"].apply(self._normalize_bool)
            return registry_df

        return self._empty_registry()

    def register_model(
        self,
        *,
        experiment_id: str | None = None,
        framework_version: str | None = None,
        model_version: str | None = None,
        algorithm: str | None = None,
        dataset_version: str | None = None,
        dataset_file: str | Path | None = None,
        model_file: str | Path | None = None,
        variables_file: str | Path | None = None,
        threshold: float | None = None,
        accuracy: float | None = None,
        precision: float | None = None,
        recall: float | None = None,
        f1: float | None = None,
        roc_auc: float | None = None,
        pr_auc: float | None = None,
        training_samples: int | None = None,
        features: int | None = None,
        status: str = "Registered",
        active: bool = False,
        observations: str = "",
    ) -> dict[str, Any]:
        """Register a model using explicit values and optional experiment history."""

        self._validate_status(status)
        registry_df = self.load_registry()

        experiment_data: dict[str, Any] = {}
        if experiment_id:
            experiment_data = self.tracker.find_experiment(experiment_id) or {}

        record = self._normalize_record(
            {
                "model_id": self._next_model_id(registry_df),
                "experiment_id": experiment_id or experiment_data.get("experiment_id"),
                "registered_at": timestamp(),
                "framework_version": (
                    framework_version or experiment_data.get("framework_version")
                ),
                "model_version": model_version or experiment_data.get("model_version"),
                "algorithm": algorithm or experiment_data.get("algorithm"),
                "dataset_version": (
                    dataset_version or experiment_data.get("dataset_version")
                ),
                "dataset_file": dataset_file or experiment_data.get("dataset_file"),
                "model_file": model_file or experiment_data.get("model_file"),
                "variables_file": (
                    variables_file or experiment_data.get("variables_file")
                ),
                "threshold": (
                    threshold
                    if threshold is not None
                    else experiment_data.get("threshold")
                ),
                "accuracy": (
                    accuracy if accuracy is not None else experiment_data.get("accuracy")
                ),
                "precision": (
                    precision
                    if precision is not None
                    else experiment_data.get("precision")
                ),
                "recall": recall if recall is not None else experiment_data.get("recall"),
                "f1": f1 if f1 is not None else experiment_data.get("f1"),
                "roc_auc": (
                    roc_auc if roc_auc is not None else experiment_data.get("roc_auc")
                ),
                "pr_auc": pr_auc if pr_auc is not None else experiment_data.get("pr_auc"),
                "training_samples": (
                    training_samples
                    if training_samples is not None
                    else experiment_data.get("training_samples")
                ),
                "features": (
                    features if features is not None else experiment_data.get("features")
                ),
                "status": status,
                "active": active or status == "Production",
                "observations": observations,
            }
        )

        updated_registry = registry_df.copy()
        if record["active"]:
            updated_registry.loc[:, "active"] = False

        updated_registry = pd.concat(
            [updated_registry, pd.DataFrame([record])],
            ignore_index=True,
        )
        self._save_registry(updated_registry)

        print_info(f"Modelo registrado: {record['model_id']}")
        print_success(f"Registro actualizado en: {self.registry_csv_path}")

        return record

    def find_model(self, model_id: str) -> dict[str, Any] | None:
        """Find a registered model by its identifier."""

        registry_df = self.load_registry()

        if registry_df.empty:
            return None

        matches = registry_df.loc[registry_df["model_id"] == model_id]

        if matches.empty:
            return None

        return matches.iloc[0].to_dict()

    def find_by_experiment(self, experiment_id: str) -> list[dict[str, Any]]:
        """Find registered models linked to a specific experiment."""

        registry_df = self.load_registry()

        if registry_df.empty:
            return []

        matches = registry_df.loc[registry_df["experiment_id"] == experiment_id]
        return matches.to_dict(orient="records")

    def active_model(self) -> dict[str, Any] | None:
        """Return the currently active model, if any."""

        registry_df = self.load_registry()

        if registry_df.empty:
            return None

        active_df = registry_df.loc[registry_df["active"]]

        if active_df.empty:
            return None

        return active_df.iloc[0].to_dict()

    def set_active(self, model_id: str) -> dict[str, Any] | None:
        """Set a model as the active production model."""

        updated = self._update_status(model_id, status="Production", active=True)

        if updated is not None:
            print_success(f"Modelo activo actualizado: {model_id}")

        return updated

    def archive_model(self, model_id: str) -> dict[str, Any] | None:
        """Archive a registered model without deleting its history."""

        updated = self._update_status(model_id, status="Archived", active=False)

        if updated is not None:
            print_success(f"Modelo archivado: {model_id}")

        return updated

    def deprecate_model(self, model_id: str) -> dict[str, Any] | None:
        """Deprecate a registered model without deleting its history."""

        updated = self._update_status(model_id, status="Deprecated", active=False)

        if updated is not None:
            print_success(f"Modelo marcado como deprecated: {model_id}")

        return updated

    def production_models(self) -> list[dict[str, Any]]:
        """Return models currently marked as production."""

        registry_df = self.load_registry()

        if registry_df.empty:
            return []

        production_df = registry_df.loc[registry_df["status"] == "Production"]
        return production_df.to_dict(orient="records")

    def best_registered_model(self, metric: str = "f1") -> dict[str, Any] | None:
        """Return the best registered model using benchmark data when available."""

        self._validate_metric(metric)
        registry_df = self.load_registry()

        if registry_df.empty:
            return None

        try:
            best_experiment = self.benchmark_engine.best_experiment(metric=metric)
        except Exception:  # pragma: no cover - defensive fallback
            best_experiment = None

        if best_experiment is not None:
            experiment_id = best_experiment.get("experiment_id")
            if experiment_id:
                matches = registry_df.loc[registry_df["experiment_id"] == experiment_id]
                if not matches.empty:
                    return matches.iloc[0].to_dict()

        return self._best_from_registry(registry_df, metric)

    def export_registry_csv(self) -> Path:
        """Export the current registry to CSV."""

        registry_df = self.load_registry()
        save_csv(registry_df, self.registry_csv_path, index=False)
        print_success(f"Model registry CSV exportado en: {self.registry_csv_path}")
        return self.registry_csv_path

    def export_registry_json(self) -> Path:
        """Export the current registry to JSON."""

        registry_df = self.load_registry()
        save_json(registry_df.to_dict(orient="records"), self.registry_json_path)
        print_success(f"Model registry JSON exportado en: {self.registry_json_path}")
        return self.registry_json_path
