"""Modern plot engine for training evaluation artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

try:
    import config as config_module
except ImportError:  # pragma: no cover - compatibility for package execution
    from .. import config as config_module

try:
    from .utils import ensure_parent_dir, print_header, print_info, print_success
except ImportError:  # pragma: no cover - compatibility for script-style execution
    from utils import ensure_parent_dir, print_header, print_info, print_success


class TrainingPlotEngine:
    """Generate evaluation plots without training or computing new metrics."""

    def __init__(
        self,
        output_dir: str | Path | None = None,
        figure_dpi: int | None = None,
    ) -> None:
        """Initialize output paths and rendering settings."""

        self.output_dir = Path(
            config_module.CURVES_DIR if output_dir is None else output_dir
        )
        self.figure_dpi = (
            config_module.FIGURE_DPI if figure_dpi is None else figure_dpi
        )

    def plot_confusion_matrix(
        self,
        confusion_matrix: Any,
        *,
        output_path: str | Path | None = None,
        title: str = "Confusion Matrix",
    ) -> Path:
        """Render a labeled confusion matrix heatmap using plain matplotlib."""

        matrix_df = self._coerce_confusion_matrix(confusion_matrix)
        output_file = self._resolve_output_path(output_path, "confusion_matrix.png")

        fig, ax = plt.subplots(figsize=(6, 5))
        image = ax.imshow(matrix_df.values, cmap="Blues")
        fig.colorbar(image, ax=ax)

        ax.set_xticks(range(len(matrix_df.columns)))
        ax.set_xticklabels(matrix_df.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(matrix_df.index)))
        ax.set_yticklabels(matrix_df.index)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(title)

        for row_index, row in enumerate(matrix_df.values):
            for column_index, value in enumerate(row):
                ax.text(
                    column_index,
                    row_index,
                    str(value),
                    ha="center",
                    va="center",
                    color="black",
                )

        fig.tight_layout()
        fig.savefig(output_file, dpi=self.figure_dpi)
        plt.close(fig)
        return output_file

    def plot_roc_curve(
        self,
        fpr: Any,
        tpr: Any,
        roc_auc: float | None,
        *,
        output_path: str | Path | None = None,
    ) -> Path:
        """Render the ROC curve using precomputed false and true positive rates."""

        output_file = self._resolve_output_path(output_path, "roc_curve.png")
        fpr_series = pd.Series(list(fpr), name="fpr")
        tpr_series = pd.Series(list(tpr), name="tpr")

        fig, ax = plt.subplots(figsize=(8, 8))
        label = f"AUC = {roc_auc:.3f}" if roc_auc is not None else "ROC"
        ax.plot(fpr_series, tpr_series, linewidth=2, label=label)
        ax.plot([0, 1], [0, 1], "--")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve")
        ax.legend()
        ax.grid(True)
        fig.tight_layout()
        fig.savefig(output_file, dpi=self.figure_dpi)
        plt.close(fig)
        return output_file

    def plot_precision_recall_curve(
        self,
        recall: Any,
        precision: Any,
        *,
        output_path: str | Path | None = None,
    ) -> Path:
        """Render the precision-recall curve from precomputed arrays."""

        output_file = self._resolve_output_path(output_path, "precision_recall_curve.png")
        recall_series = pd.Series(list(recall), name="recall")
        precision_series = pd.Series(list(precision), name="precision")

        fig, ax = plt.subplots(figsize=(8, 8))
        ax.plot(recall_series, precision_series, linewidth=2)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("Precision Recall Curve")
        ax.grid(True)
        fig.tight_layout()
        fig.savefig(output_file, dpi=self.figure_dpi)
        plt.close(fig)
        return output_file

    def plot_threshold_metrics(
        self,
        threshold_table: pd.DataFrame,
        *,
        output_dir: str | Path | None = None,
    ) -> dict[str, Path]:
        """Render the legacy threshold sweep plots."""

        table = threshold_table.copy()
        self._require_columns(table, ["threshold", "f1", "precision", "recall"])
        resolved_output_dir = self.output_dir if output_dir is None else Path(output_dir)

        outputs = {
            "f1_vs_threshold": self._plot_threshold_metric(
                table,
                metric_column="f1",
                ylabel="F1",
                filename="f1_vs_threshold.png",
                output_dir=resolved_output_dir,
            ),
            "precision_vs_threshold": self._plot_threshold_metric(
                table,
                metric_column="precision",
                ylabel="Precision",
                filename="precision_vs_threshold.png",
                output_dir=resolved_output_dir,
            ),
            "recall_vs_threshold": self._plot_threshold_metric(
                table,
                metric_column="recall",
                ylabel="Recall",
                filename="recall_vs_threshold.png",
                output_dir=resolved_output_dir,
            ),
        }
        return outputs

    def plot_feature_importance(
        self,
        feature_importance: pd.DataFrame,
        *,
        output_path: str | Path | None = None,
        top_n: int | None = None,
    ) -> Path:
        """Render a horizontal bar chart for feature importance."""

        importance_df = feature_importance.copy()
        self._require_columns(importance_df, ["variable", "importancia"])
        if top_n is None:
            top_n = config_module.TOP_VARIABLES
        importance_df = importance_df.head(top_n).iloc[::-1]
        output_file = self._resolve_output_path(output_path, "feature_importance.png")

        fig_height = max(4, len(importance_df) * 0.35)
        fig, ax = plt.subplots(figsize=(10, fig_height))
        ax.barh(importance_df["variable"], importance_df["importancia"])
        ax.set_xlabel("Importance")
        ax.set_ylabel("Variable")
        ax.set_title("Feature Importance")
        ax.grid(True, axis="x")
        fig.tight_layout()
        fig.savefig(output_file, dpi=self.figure_dpi)
        plt.close(fig)
        return output_file

    def generate_all(
        self,
        *,
        evaluation: dict[str, Any],
        threshold_table: pd.DataFrame,
        feature_importance: pd.DataFrame | None = None,
        confusion_matrix: Any | None = None,
    ) -> dict[str, Path]:
        """Generate the full training evaluation plot set."""

        print_header("GENERANDO GRAFICOS")
        outputs: dict[str, Path] = {}

        outputs["roc_curve"] = self.plot_roc_curve(
            evaluation["fpr"],
            evaluation["tpr"],
            evaluation.get("auc", evaluation.get("roc_auc")),
        )
        outputs["precision_recall_curve"] = self.plot_precision_recall_curve(
            evaluation["recall_curve"],
            evaluation["precision_curve"],
        )
        outputs.update(self.plot_threshold_metrics(threshold_table))

        if confusion_matrix is not None:
            outputs["confusion_matrix"] = self.plot_confusion_matrix(confusion_matrix)

        if feature_importance is not None:
            outputs["feature_importance"] = self.plot_feature_importance(
                feature_importance
            )

        print_info(f"Graficos generados: {sorted(outputs)}")
        print_success(f"Carpeta de salida: {self.output_dir}")
        return outputs

    def _plot_threshold_metric(
        self,
        threshold_table: pd.DataFrame,
        *,
        metric_column: str,
        ylabel: str,
        filename: str,
        output_dir: Path,
    ) -> Path:
        """Render a single threshold-vs-metric line plot."""

        output_file = output_dir / filename
        ensure_parent_dir(output_file)

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(threshold_table["threshold"], threshold_table[metric_column], linewidth=2)
        ax.set_xlabel("Threshold")
        ax.set_ylabel(ylabel)
        ax.grid(True)
        fig.tight_layout()
        fig.savefig(output_file, dpi=self.figure_dpi)
        plt.close(fig)
        return output_file

    def _resolve_output_path(
        self,
        output_path: str | Path | None,
        default_filename: str,
    ) -> Path:
        """Resolve an output path while preserving legacy default filenames."""

        output_file = self.output_dir / default_filename if output_path is None else Path(output_path)
        ensure_parent_dir(output_file)
        return output_file

    @staticmethod
    def _require_columns(dataframe: pd.DataFrame, required_columns: list[str]) -> None:
        """Validate a DataFrame has the required columns."""

        missing_columns = [
            column for column in required_columns if column not in dataframe.columns
        ]
        if missing_columns:
            missing = ", ".join(missing_columns)
            raise ValueError(f"Missing required columns: {missing}")

    @staticmethod
    def _coerce_confusion_matrix(confusion_matrix: Any) -> pd.DataFrame:
        """Normalize confusion matrix input into a labeled DataFrame."""

        if isinstance(confusion_matrix, pd.DataFrame):
            return confusion_matrix

        return pd.DataFrame(
            confusion_matrix,
            index=["true_0", "true_1"],
            columns=["pred_0", "pred_1"],
        )
