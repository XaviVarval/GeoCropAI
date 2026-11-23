"""Modern training report engine with TXT and JSON outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

try:
    import config as config_module
except ImportError:  # pragma: no cover - compatibility for package execution
    from .. import config as config_module

try:
    from .utils import (
        save_json as utils_save_json,
        save_txt as utils_save_txt,
        timestamp,
        print_header,
        print_info,
        print_success,
    )
except ImportError:  # pragma: no cover - compatibility for script-style execution
    from utils import (
        save_json as utils_save_json,
        save_txt as utils_save_txt,
        timestamp,
        print_header,
        print_info,
        print_success,
    )


class TrainingReportEngine:
    """Build and persist serializable training reports."""

    def __init__(
        self,
        report_txt_file: str | Path | None = None,
        report_json_file: str | Path | None = None,
    ) -> None:
        """Initialize default output paths with legacy-compatible TXT naming."""

        self.report_txt_file = Path(
            config_module.REPORT_FILE if report_txt_file is None else report_txt_file
        )
        self.report_json_file = Path(
            self.report_txt_file.with_suffix(".json")
            if report_json_file is None
            else report_json_file
        )

    def build_summary(
        self,
        *,
        pipeline_version: str = "v2",
        algorithm: str,
        parameters: dict[str, Any],
        dataset: str | Path | None,
        train_samples: int,
        test_samples: int,
        variables: list[str],
        null_policy: str | None = None,
        training_time_seconds: float | None,
        default_threshold: float | None = None,
        optimal_threshold: float | None = None,
        metrics_default: dict[str, Any] | None = None,
        metrics_optimal: dict[str, Any] | None = None,
        confusion_matrix: Any,
        artifact_paths: dict[str, Any] | None = None,
        feature_importance: pd.DataFrame | None = None,
        experiment_id: str | None = None,
        model_id: str | None = None,
        stage_durations: dict[str, Any] | None = None,
        total_time_seconds: float | None = None,
        top_n: int | None = None,
        generated_at: str | None = None,
    ) -> dict[str, Any]:
        """Build a JSON-serializable summary of a training run."""

        if top_n is None:
            top_n = config_module.TOP_VARIABLES
        if generated_at is None:
            generated_at = timestamp()

        confusion_df = self._coerce_confusion_matrix(confusion_matrix)
        top_variables = self._extract_top_variables(feature_importance, top_n)
        resolved_metrics_default = metrics_default or {}
        resolved_metrics_optimal = metrics_optimal or {}

        return {
            "pipeline_version": pipeline_version,
            "generated_at": generated_at,
            "framework": {
                "project_name": config_module.PROJECT_NAME,
                "framework_name": config_module.FRAMEWORK_NAME,
                "framework_version": config_module.FRAMEWORK_VERSION,
                "project_version": config_module.PROJECT_VERSION,
                "trainer_version": config_module.TRAINER_VERSION,
                "model_version": config_module.MODEL_VERSION,
                "author": config_module.AUTHOR,
                "institution": config_module.INSTITUTION,
                "crop": config_module.CROP,
            },
            "training": {
                "algorithm": algorithm,
                "parameters": parameters,
                "dataset": None if dataset is None else str(dataset),
                "train_samples": train_samples,
                "test_samples": test_samples,
                "variables_count": len(variables),
                "variables": list(variables),
                "null_policy": null_policy,
                "training_time_seconds": training_time_seconds,
                "default_threshold": default_threshold,
                "optimal_threshold": optimal_threshold,
            },
            "metrics_default": {
                "accuracy": resolved_metrics_default.get("accuracy"),
                "precision": resolved_metrics_default.get("precision"),
                "recall": resolved_metrics_default.get("recall"),
                "f1": resolved_metrics_default.get("f1"),
                "specificity": resolved_metrics_default.get("specificity"),
                "sensitivity": resolved_metrics_default.get("sensitivity"),
                "roc_auc": resolved_metrics_default.get(
                    "roc_auc",
                    resolved_metrics_default.get("auc"),
                ),
                "pr_auc": resolved_metrics_default.get("pr_auc"),
            },
            "metrics_optimal": {
                "accuracy": resolved_metrics_optimal.get("accuracy"),
                "precision": resolved_metrics_optimal.get("precision"),
                "recall": resolved_metrics_optimal.get("recall"),
                "f1": resolved_metrics_optimal.get("f1"),
                "specificity": resolved_metrics_optimal.get("specificity"),
                "sensitivity": resolved_metrics_optimal.get("sensitivity"),
                "roc_auc": resolved_metrics_optimal.get(
                    "roc_auc",
                    resolved_metrics_optimal.get("auc"),
                ),
                "pr_auc": resolved_metrics_optimal.get("pr_auc"),
            },
            "confusion_matrix": confusion_df.to_dict(orient="split"),
            "artifacts": self._stringify_paths(artifact_paths or {}),
            "top_variables": top_variables,
            "experiment_id": experiment_id,
            "model_id": model_id,
            "stage_durations": dict(stage_durations or {}),
            "total_time_seconds": total_time_seconds,
            "results_dir": str(config_module.RESULTS_DIR),
        }

    def build_report(self, summary: dict[str, Any]) -> str:
        """Build the human-readable TXT report body."""

        framework = summary["framework"]
        training = summary["training"]
        metrics_default = summary["metrics_default"]
        metrics_optimal = summary["metrics_optimal"]
        confusion = summary["confusion_matrix"]
        artifacts = summary["artifacts"]
        top_variables = summary["top_variables"]

        lines = [
            "=" * 60,
            framework["framework_name"],
            "=" * 60,
            "",
            "INFORMACION GENERAL",
            "-" * 60,
            f"Fecha              : {summary['generated_at']}",
            f"Proyecto           : {framework['project_name']}",
            f"Framework          : {framework['framework_name']}",
            f"Version framework  : {framework['framework_version']}",
            f"Version proyecto   : {framework['project_version']}",
            f"Version trainer    : {framework['trainer_version']}",
            f"Version modelo     : {framework['model_version']}",
            f"Pipeline           : {summary['pipeline_version']}",
            f"Autor              : {framework['author']}",
            f"Institucion        : {framework['institution']}",
            f"Cultivo            : {framework['crop']}",
            "",
            "MODELO",
            "-" * 60,
            f"Algoritmo          : {training['algorithm']}",
            f"Hiperparametros    : {training['parameters']}",
            f"Dataset            : {training['dataset']}",
            f"Train              : {training['train_samples']}",
            f"Test               : {training['test_samples']}",
            f"Variables          : {training['variables_count']}",
            f"Politica nulos     : {training['null_policy']}",
            f"Tiempo (s)         : {training['training_time_seconds']}",
            f"Threshold 0.50     : {training['default_threshold']}",
            f"Threshold optimo   : {training['optimal_threshold']}",
            f"Experiment ID      : {summary['experiment_id']}",
            f"Model ID           : {summary['model_id']}",
            "",
            "METRICAS DEFAULT",
            "-" * 60,
            f"Accuracy           : {metrics_default['accuracy']}",
            f"Precision          : {metrics_default['precision']}",
            f"Recall             : {metrics_default['recall']}",
            f"F1                 : {metrics_default['f1']}",
            f"Specificity        : {metrics_default['specificity']}",
            f"Sensitivity        : {metrics_default['sensitivity']}",
            f"ROC AUC            : {metrics_default['roc_auc']}",
            f"PR AUC             : {metrics_default['pr_auc']}",
            "",
            "METRICAS OPTIMAS",
            "-" * 60,
            f"Accuracy           : {metrics_optimal['accuracy']}",
            f"Precision          : {metrics_optimal['precision']}",
            f"Recall             : {metrics_optimal['recall']}",
            f"F1                 : {metrics_optimal['f1']}",
            f"Specificity        : {metrics_optimal['specificity']}",
            f"Sensitivity        : {metrics_optimal['sensitivity']}",
            f"ROC AUC            : {metrics_optimal['roc_auc']}",
            f"PR AUC             : {metrics_optimal['pr_auc']}",
            "",
            "MATRIZ DE CONFUSION",
            "-" * 60,
            self._format_confusion_matrix(confusion),
            "",
            "TIEMPOS",
            "-" * 60,
            f"Tiempo total (s)   : {summary['total_time_seconds']}",
            f"Etapas             : {summary['stage_durations']}",
            "",
            "ARCHIVOS GENERADOS",
            "-" * 60,
        ]

        if artifacts:
            lines.extend(
                f"{name:<18}: {path}" for name, path in sorted(artifacts.items())
            )
        else:
            lines.append("Sin artefactos registrados.")

        lines.extend(
            [
                "",
                "TOP VARIABLES",
                "-" * 60,
            ]
        )

        if top_variables:
            lines.extend(
                f"{index:02d}. {row['variable']:<25} {row['importancia']}"
                for index, row in enumerate(top_variables, start=1)
            )
        else:
            lines.append("Sin importancia de variables disponible.")

        return "\n".join(lines) + "\n"

    def save_txt(self, report_text: str, output_path: str | Path | None = None) -> Path:
        """Save the TXT report to disk."""

        resolved_path = self.report_txt_file if output_path is None else Path(output_path)
        return utils_save_txt(report_text, resolved_path)

    def save_json(
        self,
        summary: dict[str, Any],
        output_path: str | Path | None = None,
    ) -> Path:
        """Save the JSON summary to disk."""

        resolved_path = (
            self.report_json_file if output_path is None else Path(output_path)
        )
        return utils_save_json(summary, resolved_path)

    def generate(self, **kwargs: Any) -> dict[str, Path]:
        """Build and persist both TXT and JSON outputs."""

        print_header("GENERANDO REPORTE")
        summary = self.build_summary(**kwargs)
        report_text = self.build_report(summary)
        txt_path = self.save_txt(report_text)
        json_path = self.save_json(summary)
        print_info(f"Reporte TXT: {txt_path}")
        print_success(f"Reporte JSON: {json_path}")
        return {
            "report_txt": txt_path,
            "report_json": json_path,
        }

    @staticmethod
    def _coerce_confusion_matrix(confusion_matrix: Any) -> pd.DataFrame:
        """Normalize confusion matrix payloads to a labeled DataFrame."""

        if isinstance(confusion_matrix, pd.DataFrame):
            return confusion_matrix

        return pd.DataFrame(
            confusion_matrix,
            index=["true_0", "true_1"],
            columns=["pred_0", "pred_1"],
        )

    @staticmethod
    def _stringify_paths(artifact_paths: dict[str, Any]) -> dict[str, str]:
        """Convert any artifact path-like values to strings."""

        return {name: str(path) for name, path in artifact_paths.items()}

    @staticmethod
    def _extract_top_variables(
        feature_importance: pd.DataFrame | None,
        top_n: int,
    ) -> list[dict[str, Any]]:
        """Return top variable rows as serializable dictionaries."""

        if feature_importance is None or feature_importance.empty:
            return []

        required_columns = {"variable", "importancia"}
        if not required_columns.issubset(feature_importance.columns):
            raise ValueError(
                "feature_importance must include 'variable' and 'importancia' columns."
            )

        top_df = feature_importance.head(top_n).copy()
        return top_df.to_dict(orient="records")

    @staticmethod
    def _format_confusion_matrix(confusion_payload: dict[str, Any]) -> str:
        """Format a split-oriented confusion matrix for the TXT report."""

        confusion_df = pd.DataFrame(
            data=confusion_payload["data"],
            index=confusion_payload["index"],
            columns=confusion_payload["columns"],
        )
        return confusion_df.to_string()
