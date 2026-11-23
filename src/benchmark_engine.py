"""Benchmark analysis engine for GeoCropAI experiment history."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

try:
    from .utils import (
        create_directory,
        print_info,
        print_success,
        save_csv,
        save_json,
        save_txt,
        timestamp,
    )
    from .experiment_tracker import ExperimentTracker
except ImportError:  # pragma: no cover - compatibility for script-style execution
    from utils import (
        create_directory,
        print_info,
        print_success,
        save_csv,
        save_json,
        save_txt,
        timestamp,
    )
    from experiment_tracker import ExperimentTracker

try:
    from ..config import RESULTS_DIR
except ImportError:  # pragma: no cover - compatibility for script-style execution
    try:
        from config import RESULTS_DIR
    except ImportError:  # pragma: no cover - optional config support
        RESULTS_DIR = Path(__file__).resolve().parents[1] / "resultados"


RANKING_METRICS = ["f1", "accuracy", "precision", "recall", "roc_auc", "pr_auc"]


class BenchmarkEngine:
    """Analyze and compare experiment history registered by ExperimentTracker."""

    def __init__(
        self,
        tracker: ExperimentTracker | None = None,
        output_dir: str | Path | None = None,
    ) -> None:
        """Initialize the benchmark engine and its output directory."""

        self.tracker = tracker or ExperimentTracker()
        base_output_dir = Path(output_dir) if output_dir is not None else Path(RESULTS_DIR)
        self.output_dir = create_directory(base_output_dir / "benchmarks")

    def _validate_metric(self, metric: str) -> None:
        """Validate that the requested metric is supported."""

        if metric not in RANKING_METRICS:
            supported = ", ".join(RANKING_METRICS)
            raise ValueError(f"Unsupported metric '{metric}'. Supported metrics: {supported}.")

    def _prepare_metric_series(self, df: pd.DataFrame, metric: str) -> pd.Series:
        """Return a numeric metric series with null-safe coercion."""

        self._validate_metric(metric)

        if metric not in df.columns:
            raise ValueError(f"Metric '{metric}' does not exist in experiment history.")

        return pd.to_numeric(df[metric], errors="coerce")

    def _empty_comparison(self, group_by: str) -> pd.DataFrame:
        """Return an empty grouped comparison structure."""

        return pd.DataFrame(columns=[group_by, "count", "mean", "max", "min", "std"])

    def _best_value(self, history_df: pd.DataFrame, metric: str) -> float | None:
        """Return the best numeric value for the requested metric."""

        if history_df.empty or metric not in history_df.columns:
            return None

        metric_series = pd.to_numeric(history_df[metric], errors="coerce").dropna()

        if metric_series.empty:
            return None

        return float(metric_series.max())

    def _generate_recommendations(
        self,
        ranking_df: pd.DataFrame,
        comparison_df: pd.DataFrame,
        metric: str,
    ) -> list[str]:
        """Generate simple benchmark recommendations."""

        if ranking_df.empty:
            return ["No hay experimentos disponibles para generar recomendaciones."]

        recommendations: list[str] = []
        best_experiment = ranking_df.iloc[0]
        best_value = best_experiment.get(metric)

        recommendations.append(
            f"Priorizar el experimento {best_experiment.get('experiment_id', 'N/A')} "
            f"como referencia actual para la metrica {metric} ({best_value})."
        )

        if not comparison_df.empty:
            best_group = comparison_df.iloc[0]
            recommendations.append(
                f"El algoritmo con mejor promedio en {metric} es "
                f"{best_group.get(comparison_df.columns[0], 'N/A')} "
                f"({best_group.get('mean')})."
            )

        if ranking_df[metric].notna().sum() < len(ranking_df):
            recommendations.append(
                "Completar metricas faltantes ayudara a mejorar la comparacion historica."
            )

        recommendations.append(
            "Mantener multiples corridas por algoritmo permitira comparaciones mas estables."
        )
        return recommendations

    def load_experiments(self) -> pd.DataFrame:
        """Load experiment history from the tracker."""

        return self.tracker.load_history().copy()

    def rank_experiments(
        self,
        metric: str = "f1",
        ascending: bool = False,
    ) -> pd.DataFrame:
        """Rank experiments according to a supported metric."""

        history_df = self.load_experiments()

        if history_df.empty:
            return history_df

        metric_series = self._prepare_metric_series(history_df, metric)
        ranked_df = history_df.assign(**{metric: metric_series})
        ranked_df = ranked_df.sort_values(
            by=metric,
            ascending=ascending,
            na_position="last",
        ).reset_index(drop=True)

        return ranked_df

    def best_experiment(self, metric: str = "f1") -> dict[str, Any] | None:
        """Return the best experiment for a given metric."""

        ranked_df = self.rank_experiments(metric=metric, ascending=False)

        if ranked_df.empty:
            return None

        if pd.isna(ranked_df.iloc[0][metric]):
            return None

        return ranked_df.iloc[0].to_dict()

    def compare_models(
        self,
        group_by: str = "algorithm",
        metric: str = "f1",
    ) -> pd.DataFrame:
        """Compare experiment groups using aggregate statistics."""

        history_df = self.load_experiments()

        if history_df.empty:
            return self._empty_comparison(group_by)

        if group_by not in history_df.columns:
            raise ValueError(f"Group column '{group_by}' does not exist in experiment history.")

        metric_series = self._prepare_metric_series(history_df, metric)
        comparison_df = history_df.assign(**{metric: metric_series})
        comparison_df = comparison_df.dropna(subset=[metric])

        if comparison_df.empty:
            return self._empty_comparison(group_by)

        grouped = (
            comparison_df.groupby(group_by, dropna=False)[metric]
            .agg(["count", "mean", "max", "min", "std"])
            .reset_index()
            .sort_values(by="mean", ascending=False, na_position="last")
            .reset_index(drop=True)
        )

        return grouped

    def summarize(self) -> dict[str, Any]:
        """Generate a high-level benchmark summary."""

        history_df = self.load_experiments()

        if history_df.empty:
            return {
                "generated_at": timestamp(),
                "total_experiments": 0,
                "algorithms": [],
                "best_f1": None,
                "best_accuracy": None,
                "best_recall": None,
                "best_precision": None,
                "last_experiment_id": None,
            }

        algorithms = (
            history_df["algorithm"].dropna().astype(str).drop_duplicates().sort_values().tolist()
            if "algorithm" in history_df.columns
            else []
        )

        last_experiment_id = (
            history_df.iloc[-1].get("experiment_id")
            if "experiment_id" in history_df.columns and not history_df.empty
            else None
        )

        return {
            "generated_at": timestamp(),
            "total_experiments": int(len(history_df)),
            "algorithms": algorithms,
            "best_f1": self._best_value(history_df, "f1"),
            "best_accuracy": self._best_value(history_df, "accuracy"),
            "best_recall": self._best_value(history_df, "recall"),
            "best_precision": self._best_value(history_df, "precision"),
            "last_experiment_id": last_experiment_id,
        }

    def generate_benchmark_report(self, metric: str = "f1") -> str:
        """Generate a text report summarizing benchmark results."""

        self._validate_metric(metric)
        history_df = self.load_experiments()
        summary = self.summarize()

        report_lines = [
            "=" * 60,
            "GEOCROPAI BENCHMARK REPORT",
            "=" * 60,
            f"Fecha: {timestamp()}",
            f"Experimentos totales: {summary['total_experiments']}",
            "",
        ]

        if history_df.empty:
            report_lines.extend(
                [
                    "No hay experimentos disponibles para analizar.",
                    "",
                    "Recomendaciones",
                    "-" * 60,
                    "Registrar experimentos de entrenamiento para habilitar benchmarks.",
                ]
            )
            return "\n".join(report_lines)

        ranking_df = self.rank_experiments(metric=metric, ascending=False)
        comparison_df = self.compare_models(group_by="algorithm", metric=metric)
        best_experiment = self.best_experiment(metric=metric)
        recommendations = self._generate_recommendations(
            ranking_df=ranking_df,
            comparison_df=comparison_df,
            metric=metric,
        )

        report_lines.extend(
            [
                f"Metrica de ranking: {metric}",
                "",
                "Top 10 Experimentos",
                "-" * 60,
            ]
        )

        top_columns = ["experiment_id", "algorithm", metric, "accuracy", "timestamp"]
        available_top_columns = [column for column in top_columns if column in ranking_df.columns]
        report_lines.append(ranking_df[available_top_columns].head(10).to_string(index=False))

        report_lines.extend(
            [
                "",
                "Mejor Experimento",
                "-" * 60,
                pd.Series(best_experiment if best_experiment is not None else {}).to_string(),
                "",
                "Comparacion por Algoritmo",
                "-" * 60,
                comparison_df.to_string(index=False)
                if not comparison_df.empty
                else "No hay datos suficientes para comparar algoritmos.",
                "",
                "Recomendaciones",
                "-" * 60,
            ]
        )

        report_lines.extend(recommendations)

        return "\n".join(report_lines)

    def export_benchmark_outputs(self, metric: str = "f1") -> dict[str, Path]:
        """Export benchmark ranking, summary, report, and grouped comparison."""

        self._validate_metric(metric)
        print_info("Generando salidas de benchmark...")

        ranking_df = self.rank_experiments(metric=metric, ascending=False)
        summary = self.summarize()
        comparison_df = self.compare_models(group_by="algorithm", metric=metric)
        report_text = self.generate_benchmark_report(metric=metric)

        ranking_path = self.output_dir / "benchmark_ranking.csv"
        summary_path = self.output_dir / "benchmark_summary.json"
        report_path = self.output_dir / "benchmark_report.txt"
        comparison_path = self.output_dir / "benchmark_by_algorithm.csv"

        save_csv(ranking_df, ranking_path, index=False)
        save_json(summary, summary_path)
        save_txt(report_text, report_path)
        save_csv(comparison_df, comparison_path, index=False)

        print_success(f"Benchmark ranking exportado en: {ranking_path}")
        print_success(f"Benchmark summary exportado en: {summary_path}")
        print_success(f"Benchmark report exportado en: {report_path}")
        print_success(f"Benchmark by algorithm exportado en: {comparison_path}")

        return {
            "benchmark_ranking_csv": ranking_path,
            "benchmark_summary_json": summary_path,
            "benchmark_report_txt": report_path,
            "benchmark_by_algorithm_csv": comparison_path,
        }
