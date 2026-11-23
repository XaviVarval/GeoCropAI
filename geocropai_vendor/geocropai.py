"""High-level facade and orchestrator for the GeoCropAI framework."""

from __future__ import annotations

from typing import Any

try:
    from .utils import (
        Timer,
        print_header,
        print_info,
        print_success,
        print_warning,
    )
except ImportError:  # pragma: no cover - compatibility for script-style execution
    from utils import (
        Timer,
        print_header,
        print_info,
        print_success,
        print_warning,
    )

try:
    from .DatasetBuilder import DatasetBuilder as _DatasetBuilder
except ImportError:  # pragma: no cover - optional engine
    try:
        from .dataset_builder import DatasetBuilder as _DatasetBuilder
    except ImportError:  # pragma: no cover - optional engine
        try:
            from DatasetBuilder import DatasetBuilder as _DatasetBuilder
        except ImportError:  # pragma: no cover - optional engine
            try:
                from dataset_builder import DatasetBuilder as _DatasetBuilder
            except ImportError:  # pragma: no cover - optional engine
                _DatasetBuilder = None

try:
    from .prediction_stack_builder import PredictionStackBuilder as _PredictionStackBuilder
except ImportError:  # pragma: no cover - optional engine
    try:
        from prediction_stack_builder import PredictionStackBuilder as _PredictionStackBuilder
    except ImportError:  # pragma: no cover - optional engine
        _PredictionStackBuilder = None

try:
    from .trainer import run_training as _run_training
except ImportError:  # pragma: no cover - optional engine
    try:
        from trainer import run_training as _run_training
    except ImportError:  # pragma: no cover - optional engine
        _run_training = None

try:
    from .experiment_tracker import ExperimentTracker as _ExperimentTracker
except ImportError:  # pragma: no cover - optional engine
    try:
        from experiment_tracker import ExperimentTracker as _ExperimentTracker
    except ImportError:  # pragma: no cover - optional engine
        _ExperimentTracker = None

try:
    from .benchmark_engine import BenchmarkEngine as _BenchmarkEngine
except ImportError:  # pragma: no cover - optional engine
    try:
        from benchmark_engine import BenchmarkEngine as _BenchmarkEngine
    except ImportError:  # pragma: no cover - optional engine
        _BenchmarkEngine = None

try:
    from .model_registry import ModelRegistry as _ModelRegistry
except ImportError:  # pragma: no cover - optional engine
    try:
        from model_registry import ModelRegistry as _ModelRegistry
    except ImportError:  # pragma: no cover - optional engine
        _ModelRegistry = None

try:
    from . import evaluation_engine as _evaluation_engine
except ImportError:  # pragma: no cover - optional engine
    try:
        import evaluation_engine as _evaluation_engine
    except ImportError:  # pragma: no cover - optional engine
        _evaluation_engine = None

try:
    from .training_pipeline import TrainingPipeline as _TrainingPipeline
except ImportError:  # pragma: no cover - optional engine
    try:
        from training_pipeline import TrainingPipeline as _TrainingPipeline
    except ImportError:  # pragma: no cover - optional engine
        _TrainingPipeline = None

try:
    from .inference_engine import InferenceEngine as _InferenceEngine
except ImportError:  # pragma: no cover - optional engine
    try:
        from inference_engine import InferenceEngine as _InferenceEngine
    except ImportError:  # pragma: no cover - optional engine
        _InferenceEngine = None

try:
    from .operational_pipeline import OperationalPipeline as _OperationalPipeline
except ImportError:  # pragma: no cover - optional engine
    try:
        from operational_pipeline import OperationalPipeline as _OperationalPipeline
    except ImportError:  # pragma: no cover - optional engine
        _OperationalPipeline = None


class GeoCropAI:
    """Facade that coordinates the main engines of the GeoCropAI framework."""

    def __init__(self) -> None:
        """Initialize the facade and available engine instances."""

        self.dataset_builder_class = _DatasetBuilder
        self.prediction_stack_builder_class = _PredictionStackBuilder
        self.run_training_fn = _run_training
        self.training_pipeline_class = _TrainingPipeline
        self.inference_engine_class = _InferenceEngine
        self.operational_pipeline_class = _OperationalPipeline
        self.experiment_tracker = _ExperimentTracker() if _ExperimentTracker else None
        self.benchmark_engine = (
            _BenchmarkEngine(tracker=self.experiment_tracker)
            if _BenchmarkEngine and self.experiment_tracker
            else None
        )
        self.model_registry = (
            _ModelRegistry(
                tracker=self.experiment_tracker,
                benchmark_engine=self.benchmark_engine,
            )
            if _ModelRegistry and self.experiment_tracker
            else None
        )
        self.evaluation_engine = _evaluation_engine

    def _require_component(self, component: Any, component_name: str) -> Any:
        """Require an optional component and raise a clear error if unavailable."""

        if component is None:
            print_warning(f"Engine no disponible: {component_name}")
            raise RuntimeError(
                f"The engine '{component_name}' is not available in this GeoCropAI installation."
            )

        return component

    def build_dataset(self) -> Any:
        """Build the training dataset using the configured dataset builder."""

        dataset_builder_class = self._require_component(
            self.dataset_builder_class,
            "DatasetBuilder",
        )
        print_header("BUILD DATASET")
        timer = Timer()
        builder = dataset_builder_class()
        result = builder.run()
        print_success(f"Dataset construido en {timer.elapsed()} ({timer.stop():.2f} s)")
        return result

    def build_prediction_stack(self) -> Any:
        """Build the prediction stack using the configured stack builder."""

        stack_builder_class = self._require_component(
            self.prediction_stack_builder_class,
            "PredictionStackBuilder",
        )
        print_header("BUILD PREDICTION STACK")
        timer = Timer()
        builder = stack_builder_class()
        result = builder.run()
        print_success(
            f"Prediction stack construido en {timer.elapsed()} ({timer.stop():.2f} s)"
        )
        return result

    def train(
        self,
        X_train: Any,
        y_train: Any,
        variables: Any,
    ) -> Any:
        """Run the high-level training workflow."""

        run_training_fn = self._require_component(self.run_training_fn, "trainer.run_training")
        print_header("TRAIN")
        return run_training_fn(X_train, y_train, variables)

    def run_training_pipeline(self) -> Any:
        """Run the full v2 training pipeline through the public facade."""

        training_pipeline_class = self._require_component(
            self.training_pipeline_class,
            "training_pipeline.TrainingPipeline",
        )
        pipeline = training_pipeline_class()
        return pipeline.run()

    def run_inference(self) -> dict[str, Any]:
        """Run the modern inference engine through the public facade."""

        inference_engine_class = self._require_component(
            self.inference_engine_class,
            "InferenceEngine",
        )
        engine = inference_engine_class()
        return engine.run()

    def run_operational_pipeline(
        self,
        run_inference_stage: bool = True,
    ) -> dict[str, Any]:
        """Run the modern operational pipeline through the public facade."""

        operational_pipeline_class = self._require_component(
            self.operational_pipeline_class,
            "OperationalPipeline",
        )
        pipeline = operational_pipeline_class(run_inference_stage=run_inference_stage)
        return pipeline.run()

    def load_experiments(self) -> Any:
        """Load historical experiments from the experiment tracker."""

        tracker = self._require_component(self.experiment_tracker, "ExperimentTracker")
        print_info("Cargando historial de experimentos...")
        history = tracker.load_history()
        print_success(f"Experimentos cargados: {len(history)}")
        return history

    def run_benchmark(self, metric: str = "f1") -> dict[str, Any]:
        """Run benchmark exports for the experiment history."""

        benchmark_engine = self._require_component(self.benchmark_engine, "BenchmarkEngine")
        print_header("RUN BENCHMARK")
        outputs = benchmark_engine.export_benchmark_outputs(metric=metric)
        print_success("Benchmark generado correctamente.")
        return outputs

    def active_model(self) -> dict[str, Any] | None:
        """Return the active model from the model registry."""

        model_registry = self._require_component(self.model_registry, "ModelRegistry")
        print_info("Consultando modelo activo...")
        return model_registry.active_model()

    def best_model(self, metric: str = "f1") -> dict[str, Any] | None:
        """Return the best registered model according to the requested metric."""

        model_registry = self._require_component(self.model_registry, "ModelRegistry")
        print_info(f"Consultando mejor modelo segun {metric}...")
        return model_registry.best_registered_model(metric=metric)

    def register_model_from_experiment(self, experiment_id: str) -> dict[str, Any]:
        """Register a model from a previously stored experiment."""

        tracker = self._require_component(self.experiment_tracker, "ExperimentTracker")
        model_registry = self._require_component(self.model_registry, "ModelRegistry")

        print_header("REGISTER MODEL")
        experiment = tracker.find_experiment(experiment_id)

        if experiment is None:
            raise RuntimeError(f"Experiment '{experiment_id}' was not found.")

        record = model_registry.register_model(
            experiment_id=experiment_id,
            status="Registered",
            active=False,
            observations="Model registered from historical experiment",
        )
        print_success(f"Modelo registrado desde experimento: {record.get('model_id')}")
        return record

    def framework_status(self) -> dict[str, Any]:
        """Return a high-level snapshot of framework and engine availability."""

        print_header("FRAMEWORK STATUS")

        experiments_count = 0
        active_model = None

        if self.experiment_tracker is not None:
            try:
                experiments_count = len(self.experiment_tracker.load_history())
            except Exception as error:  # pragma: no cover - defensive status check
                print_warning(f"No se pudo consultar experimentos: {error}")

        if self.model_registry is not None:
            try:
                active_model = self.model_registry.active_model()
            except Exception as error:  # pragma: no cover - defensive status check
                print_warning(f"No se pudo consultar modelo activo: {error}")

        status = {
            "dataset_builder_available": self.dataset_builder_class is not None,
            "prediction_stack_builder_available": (
                self.prediction_stack_builder_class is not None
            ),
            "trainer_available": self.run_training_fn is not None,
            "evaluation_engine_available": self.evaluation_engine is not None,
            "inference_engine_available": self.inference_engine_class is not None,
            "operational_pipeline_available": self.operational_pipeline_class is not None,
            "training_pipeline_available": self.training_pipeline_class is not None,
            "experiment_tracker_available": self.experiment_tracker is not None,
            "benchmark_engine_available": self.benchmark_engine is not None,
            "model_registry_available": self.model_registry is not None,
            "experiments_count": experiments_count,
            "active_model_id": (
                active_model.get("model_id") if isinstance(active_model, dict) else None
            ),
        }

        for key, value in status.items():
            print_info(f"{key}: {value}")

        return status
