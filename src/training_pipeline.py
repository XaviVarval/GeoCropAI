"""Modern end-to-end training pipeline for the GeoCropAI framework."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

try:
    import config as config_module
except ImportError:  # pragma: no cover - compatibility for package execution
    from .. import config as config_module

try:
    from . import evaluation_engine, trainer as trainer_module
    from .dataset_loader import DatasetLoader, DatasetSplit
    from .experiment_tracker import ExperimentTracker
    from .model_registry import ModelRegistry
    from .threshold_optimizer import ThresholdOptimizationResult, ThresholdOptimizer
    from .training_context import TrainingContext
    from .training_plot_engine import TrainingPlotEngine
    from .training_report_engine import TrainingReportEngine
    from .utils import print_header, print_info, print_success, print_warning, timestamp
except ImportError:  # pragma: no cover - compatibility for script-style execution
    import evaluation_engine
    import trainer as trainer_module
    from dataset_loader import DatasetLoader, DatasetSplit
    from experiment_tracker import ExperimentTracker
    from model_registry import ModelRegistry
    from threshold_optimizer import ThresholdOptimizationResult, ThresholdOptimizer
    from training_context import TrainingContext
    from training_plot_engine import TrainingPlotEngine
    from training_report_engine import TrainingReportEngine
    from utils import print_header, print_info, print_success, print_warning, timestamp


@dataclass(slots=True)
class TrainingPipelineResult:
    """Structured result of a full v2 training pipeline execution."""

    algorithm: str
    model: Any
    variables: list[str]
    best_threshold: float
    metrics_default: dict[str, Any]
    metrics_optimal: dict[str, Any]
    confusion_matrix: pd.DataFrame
    feature_importance: pd.DataFrame
    experiment_id: str | None
    model_id: str | None
    artifact_paths: dict[str, Path]
    total_time_seconds: float


class TrainingPipeline:
    """Coordinate the complete modern training workflow."""

    def __init__(
        self,
        dataset_loader: DatasetLoader | None = None,
        threshold_optimizer: ThresholdOptimizer | None = None,
        experiment_tracker: ExperimentTracker | None = None,
        model_registry: ModelRegistry | None = None,
        plot_engine: TrainingPlotEngine | None = None,
        report_engine: TrainingReportEngine | None = None,
    ) -> None:
        """Initialize dependencies and create the shared training context."""

        self.dataset_loader = dataset_loader or DatasetLoader()
        self.threshold_optimizer = threshold_optimizer or ThresholdOptimizer()
        self.experiment_tracker = experiment_tracker or ExperimentTracker()
        self.model_registry = model_registry or ModelRegistry(
            tracker=self.experiment_tracker
        )
        self.plot_engine = plot_engine or TrainingPlotEngine()
        self.report_engine = report_engine or TrainingReportEngine()
        self.context = TrainingContext(
            algorithm=config_module.TRAINING_ALGORITHM,
            dataset_file=Path(getattr(self.dataset_loader, "dataset_file", config_module.DATASET)),
            target_column=getattr(self.dataset_loader, "target_column", "clase"),
            excluded_columns=list(
                getattr(self.dataset_loader, "excluded_columns", [])
            ),
            test_size=getattr(self.dataset_loader, "test_size", config_module.TEST_SIZE),
            random_state=getattr(
                self.dataset_loader,
                "random_state",
                config_module.RANDOM_STATE,
            ),
            default_threshold=config_module.DEFAULT_THRESHOLD,
        )
        self._evaluation_payload: dict[str, Any] = {}
        self._certification_archives: dict[str, Path] = {}

    def load_dataset(self) -> DatasetSplit:
        """Load and split the training dataset."""

        print_header("PIPELINE V2 - DATASET")
        dataset_split = self.dataset_loader.run()
        summary = dataset_split.summary

        self.context.dataset_file = Path(summary.get("dataset_file", self.context.dataset_file))
        self.context.dataframe = dataset_split.dataframe
        self.context.X_train = dataset_split.X_train
        self.context.X_test = dataset_split.X_test
        self.context.y_train = dataset_split.y_train
        self.context.y_test = dataset_split.y_test
        self.context.variables = list(dataset_split.variables)
        self.context.initial_samples = int(summary.get("initial_samples", 0))
        self.context.final_samples = int(summary.get("final_samples", 0))
        self.context.dropped_null_rows = int(summary.get("dropped_null_rows", 0))
        self.context.training_samples = int(summary.get("training_samples", len(dataset_split.X_train)))
        self.context.test_samples = int(summary.get("test_samples", len(dataset_split.X_test)))
        self.context.features_count = int(summary.get("features_count", len(dataset_split.variables)))
        self.context.class_distribution = dict(summary.get("class_distribution", {}))
        self.context.dataset_summary = dict(summary)

        print_info(f"Algoritmo: {self.context.algorithm}")
        print_info(f"Dataset: {self.context.dataset_file}")
        print_info(f"Train/Test: {self.context.training_samples}/{self.context.test_samples}")
        return dataset_split

    def train_model(self) -> trainer_module.TrainingResult:
        """Train the configured model and persist basic artifacts."""

        print_header("PIPELINE V2 - TRAIN")
        trainer_module._resolve_algorithm_parameters(self.context.algorithm or "")

        training_result = trainer_module.run_training(
            self.context.X_train,
            self.context.y_train,
            self.context.variables,
            register_run=False,
        )

        self.context.model = training_result.model
        self.context.feature_importance = training_result.feature_importance
        self.context.algorithm = training_result.algorithm
        self.context.parameters = dict(training_result.parameters)
        self.context.training_time_seconds = training_result.training_time_seconds
        self.context.model_file = training_result.model_file
        self.context.variables_file = training_result.variables_file
        self.context.importance_file = config_module.IMPORTANCE_FILE

        if self.context.model_file is not None:
            self.context.register_artifact("model_file", self.context.model_file)
        if self.context.variables_file is not None:
            self.context.register_artifact("variables_file", self.context.variables_file)
        self.context.register_artifact("importance_file", self.context.importance_file)

        print_info(f"Parámetros: {self.context.parameters}")
        return training_result

    def evaluate_default_threshold(self) -> dict[str, Any]:
        """Generate probabilities and evaluate the default 0.50 threshold."""

        print_header("PIPELINE V2 - EVALUACION DEFAULT")
        probabilities = self._predict_probabilities(
            self.context.model,
            self.context.X_test,
        )
        predictions_default = (probabilities >= self.context.default_threshold).astype(int)
        metrics_default = evaluation_engine.calculate_classification_metrics(
            self.context.y_test,
            predictions_default,
            probabilities,
        )
        confusion_default = evaluation_engine.calculate_confusion_matrix(
            self.context.y_test,
            predictions_default,
        )
        metrics_default.update(self._confusion_derived_metrics(confusion_default))

        fpr, tpr, _ = roc_curve(self.context.y_test, probabilities)
        precision, recall, _ = precision_recall_curve(self.context.y_test, probabilities)

        self.context.probabilities = probabilities
        self.context.predictions_default = predictions_default
        self.context.metrics_default = metrics_default
        self.context.confusion_matrix_default = confusion_default
        self._evaluation_payload = {
            "fpr": self._to_list(fpr),
            "tpr": self._to_list(tpr),
            "auc": metrics_default.get("roc_auc"),
            "precision_curve": self._to_list(precision),
            "recall_curve": self._to_list(recall),
        }

        print_info(f"Métricas 0.50: {metrics_default}")
        return metrics_default

    def optimize_threshold(self) -> ThresholdOptimizationResult:
        """Optimize the threshold by F1 and persist the sweep artifacts."""

        print_header("PIPELINE V2 - THRESHOLD")
        optimization_result = self.threshold_optimizer.optimize(
            self.context.y_test,
            self.context.probabilities,
        )
        saved_paths = self.threshold_optimizer.save_results(optimization_result)

        predictions_optimal = (
            pd.Series(self.context.probabilities).reset_index(drop=True)
            >= optimization_result.best_threshold
        ).astype(int)
        confusion_optimal = evaluation_engine.calculate_confusion_matrix(
            self.context.y_test,
            predictions_optimal,
        )

        self.context.optimal_threshold = optimization_result.best_threshold
        self.context.predictions_optimal = predictions_optimal
        self.context.metrics_optimal = dict(optimization_result.best_metrics)
        self.context.threshold_table = optimization_result.metrics_table
        self.context.confusion_matrix_optimal = confusion_optimal
        self.context.threshold_file = saved_paths["threshold_file"]
        self.context.threshold_table_file = saved_paths["metrics_table_file"]
        self.context.register_artifact("threshold_file", self.context.threshold_file)
        self.context.register_artifact(
            "threshold_table_file",
            self.context.threshold_table_file,
        )

        print_info(f"Threshold óptimo: {self.context.optimal_threshold}")
        print_info(f"Métricas finales: {self.context.metrics_optimal}")
        return optimization_result

    def generate_plots(self) -> dict[str, Path]:
        """Generate evaluation plots using the configured plot engine."""

        print_header("PIPELINE V2 - PLOTS")
        plot_paths = self.plot_engine.generate_all(
            evaluation=self._evaluation_payload,
            threshold_table=self.context.threshold_table,
            feature_importance=self.context.feature_importance,
            confusion_matrix=self.context.confusion_matrix_optimal,
        )
        self.context.plot_files = dict(plot_paths)
        for name, path in plot_paths.items():
            self.context.register_artifact(name, path)
        return plot_paths

    def generate_reports(self) -> dict[str, Path]:
        """Generate TXT and JSON reports with final metrics."""

        print_header("PIPELINE V2 - REPORTES")
        report_paths = self.report_engine.generate(
            pipeline_version="v2",
            algorithm=self.context.algorithm or "",
            parameters=self.context.parameters,
            dataset=self.context.dataset_file,
            train_samples=self.context.training_samples,
            test_samples=self.context.test_samples,
            variables=self.context.variables,
            null_policy=self._null_policy_label(),
            training_time_seconds=self.context.training_time_seconds,
            default_threshold=self.context.default_threshold,
            optimal_threshold=self.context.optimal_threshold,
            metrics_default=self.context.metrics_default,
            metrics_optimal=self.context.metrics_optimal,
            confusion_matrix=self.context.confusion_matrix_optimal,
            artifact_paths=self.context.artifact_paths,
            feature_importance=self.context.feature_importance,
            experiment_id=self.context.experiment_id,
            model_id=self.context.model_id,
            stage_durations=self.context.stage_durations,
            total_time_seconds=self.context.total_time_seconds,
            generated_at=self.context.finished_at or timestamp(),
        )
        self.context.report_txt_file = report_paths["report_txt"]
        self.context.report_json_file = report_paths["report_json"]
        self.context.register_artifact("report_txt_file", self.context.report_txt_file)
        self.context.register_artifact("report_json_file", self.context.report_json_file)
        return report_paths

    def register_experiment(self) -> dict[str, Any] | None:
        """Register the final evaluated experiment once."""

        print_header("PIPELINE V2 - REGISTER EXPERIMENT")
        observations = (
            "TrainingPipeline v2 final registration. "
            f"parameters={self.context.parameters}; "
            f"test_samples={self.context.test_samples}."
        )

        try:
            record = self.experiment_tracker.register_experiment(
                algorithm=self.context.algorithm or config_module.TRAINING_ALGORITHM,
                dataset_file=self.context.dataset_file,
                model_file=self.context.model_file,
                variables_file=self.context.variables_file,
                accuracy=self.context.metrics_optimal.get("accuracy"),
                precision=self.context.metrics_optimal.get("precision"),
                recall=self.context.metrics_optimal.get("recall"),
                f1=self.context.metrics_optimal.get("f1"),
                roc_auc=self.context.metrics_optimal.get("roc_auc"),
                pr_auc=self.context.metrics_optimal.get("pr_auc"),
                threshold=self.context.optimal_threshold,
                training_samples=self.context.training_samples,
                features=self.context.features_count,
                training_time_seconds=self.context.training_time_seconds,
                observations=observations,
            )
        except Exception as error:
            message = f"No se pudo registrar el experimento: {error}"
            self.context.add_warning(message)
            print_warning(message)
            return None

        self.context.experiment_record = record
        self.context.experiment_id = record.get("experiment_id")
        print_success(f"experiment_id: {self.context.experiment_id}")
        return record

    def register_model(self) -> dict[str, Any] | None:
        """Register the final model once it has an associated experiment id."""

        print_header("PIPELINE V2 - REGISTER MODEL")
        if not self.context.experiment_id:
            message = "No se registrará el modelo porque no existe experiment_id."
            self.context.add_warning(message)
            print_warning(message)
            return None

        observations = (
            "TrainingPipeline v2 model registration. "
            f"parameters={self.context.parameters}; "
            f"test_samples={self.context.test_samples}."
        )

        try:
            record = self.model_registry.register_model(
                experiment_id=self.context.experiment_id,
                algorithm=self.context.algorithm,
                dataset_file=self.context.dataset_file,
                model_file=self.context.model_file,
                variables_file=self.context.variables_file,
                threshold=self.context.optimal_threshold,
                accuracy=self.context.metrics_optimal.get("accuracy"),
                precision=self.context.metrics_optimal.get("precision"),
                recall=self.context.metrics_optimal.get("recall"),
                f1=self.context.metrics_optimal.get("f1"),
                roc_auc=self.context.metrics_optimal.get("roc_auc"),
                pr_auc=self.context.metrics_optimal.get("pr_auc"),
                training_samples=self.context.training_samples,
                features=self.context.features_count,
                status="Registered",
                active=False,
                observations=observations,
            )
        except Exception as error:
            message = f"No se pudo registrar el modelo: {error}"
            self.context.add_warning(message)
            print_warning(message)
            return None

        self.context.model_record = record
        self.context.model_id = record.get("model_id")
        print_success(f"model_id: {self.context.model_id}")
        return record

    def run(self) -> TrainingPipelineResult:
        """Execute the exact v2 training flow end-to-end."""

        print_header("TRAINING PIPELINE V2")
        started = timestamp()
        total_start = perf_counter()
        self.context.started_at = started
        self._prepare_certification_histories()
        print_info("Training Pipeline: v2")
        print_info(f"Algoritmo: {self.context.algorithm}")
        print_info(
            f"Parámetros efectivos: "
            f"{trainer_module._resolve_algorithm_parameters(self.context.algorithm or '')}"
        )
        print_info(f"Dataset: {self.context.dataset_file}")
        print_info(f"Ruta del modelo: {config_module.TRAINING_MODEL_FILE}")
        print_info(f"Ruta del threshold: {config_module.TRAINING_THRESHOLD_FILE}")

        self._run_stage("load_dataset", self.load_dataset)
        self._run_stage("train_model", self.train_model)
        self._run_stage("evaluate_default_threshold", self.evaluate_default_threshold)
        self._run_stage("optimize_threshold", self.optimize_threshold)
        self._run_stage("generate_plots", self.generate_plots)
        self._run_stage("register_experiment", self.register_experiment)
        self._run_stage("register_model", self.register_model)

        self.context.total_time_seconds = perf_counter() - total_start
        self.context.finished_at = timestamp()
        self._run_stage("generate_reports", self.generate_reports)

        print_info(f"Rutas: {self.context.artifact_paths}")
        print_success(f"Tiempo total: {self.context.total_time_seconds:.2f} s")

        return TrainingPipelineResult(
            algorithm=self.context.algorithm or "",
            model=self.context.model,
            variables=list(self.context.variables),
            best_threshold=float(self.context.optimal_threshold or 0.0),
            metrics_default=dict(self.context.metrics_default),
            metrics_optimal=dict(self.context.metrics_optimal),
            confusion_matrix=self.context.confusion_matrix_optimal,
            feature_importance=self.context.feature_importance,
            experiment_id=self.context.experiment_id,
            model_id=self.context.model_id,
            artifact_paths=dict(self.context.artifact_paths),
            total_time_seconds=float(self.context.total_time_seconds or 0.0),
        )

    def _run_stage(self, stage_name: str, action: Any) -> Any:
        """Execute a stage and track its duration."""

        stage_start = perf_counter()
        try:
            return action()
        finally:
            self.context.register_stage_duration(stage_name, perf_counter() - stage_start)

    def _prepare_certification_histories(self) -> None:
        """Archive legacy active histories and recreate clean active files."""

        archive_token = timestamp().replace(":", "").replace(" ", "_")
        print_header("PIPELINE V2 - PREPARE REGISTRIES")
        experiment_archive = self.experiment_tracker.prepare_clean_active_history(
            timestamp_token=archive_token
        )
        registry_archive = self.model_registry.prepare_clean_active_registry(
            timestamp_token=archive_token
        )
        self._certification_archives = {**experiment_archive, **registry_archive}
        for name, path in self._certification_archives.items():
            self.context.register_artifact(f"archive_{name}", path)
        print_info(f"Archivos de respaldo: {self._certification_archives}")

    def _null_policy_label(self) -> str:
        """Return the explicit null policy observed by the current run."""

        if self.context.dropped_null_rows > 0:
            return f"dropna ({self.context.dropped_null_rows} filas eliminadas)"
        return "dropna (sin filas eliminadas)"

    @staticmethod
    def _predict_probabilities(model: Any, X_test: Any) -> pd.Series:
        """Return the positive-class probability vector from predict_proba()."""

        if not hasattr(model, "predict_proba"):
            raise ValueError(
                "El modelo entrenado no expone predict_proba(), requerido por el pipeline."
            )

        probabilities = model.predict_proba(X_test)
        if isinstance(probabilities, pd.DataFrame):
            proba_values = probabilities.iloc[:, -1]
        else:
            proba_array = pd.DataFrame(probabilities)
            if proba_array.shape[1] == 1:
                proba_values = proba_array.iloc[:, 0]
            elif proba_array.shape[1] >= 2:
                proba_values = proba_array.iloc[:, 1]
            else:
                raise ValueError("predict_proba() returned an empty probability array.")

        return pd.Series(proba_values).reset_index(drop=True)

    @staticmethod
    def _confusion_derived_metrics(confusion_df: pd.DataFrame) -> dict[str, float]:
        """Compute specificity and sensitivity from a confusion matrix."""

        true_negative = int(confusion_df.iloc[0, 0])
        false_positive = int(confusion_df.iloc[0, 1])
        false_negative = int(confusion_df.iloc[1, 0])
        true_positive = int(confusion_df.iloc[1, 1])

        specificity = (
            0.0 if true_negative + false_positive == 0 else true_negative / (true_negative + false_positive)
        )
        sensitivity = (
            0.0 if true_positive + false_negative == 0 else true_positive / (true_positive + false_negative)
        )

        return {
            "specificity": float(specificity),
            "sensitivity": float(sensitivity),
        }

    @staticmethod
    def _to_list(values: Any) -> list[Any]:
        """Convert vector-like outputs to a plain Python list."""

        if hasattr(values, "tolist"):
            return list(values.tolist())
        return list(values)
