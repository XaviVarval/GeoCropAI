# TrainingContext

## Propósito

`TrainingContext` es el contrato de datos compartido para una corrida de entrenamiento de GeoCropAI. Su objetivo es concentrar en una sola estructura el estado completo del pipeline para evitar el intercambio de múltiples diccionarios, tuplas y parámetros sueltos entre componentes.

## Qué responsabilidades tiene

- almacenar configuración de la corrida;
- almacenar dataset, particiones y metadatos derivados;
- almacenar modelo, métricas, thresholds y referencias a artefactos;
- almacenar trazabilidad, tiempos, warnings y errores;
- ofrecer utilidades mínimas para registrar warnings, errores, artefactos y duraciones;
- exponer un resumen serializable mediante `to_summary_dict()`.

## Qué responsabilidades no tiene

- no carga datasets por sí mismo;
- no entrena modelos;
- no evalúa métricas;
- no optimiza thresholds;
- no genera plots ni reportes;
- no registra experimentos o modelos por sí mismo;
- no persiste archivos automáticamente;
- no contiene lógica de negocio sobre cómo debe ejecutarse el pipeline.

## Uso previsto por componente

- `DatasetLoader`: completa `dataframe`, `X_train`, `X_test`, `y_train`, `y_test`, `variables`, conteos y `dataset_summary`.
- `Trainer`: completa `algorithm`, `parameters`, `model`, `feature_importance`, `training_time_seconds` y artefactos básicos del entrenamiento.
- `EvaluationEngine`: completa `probabilities`, predicciones por threshold, métricas y matrices de confusión.
- `ThresholdOptimizer`: completa `optimal_threshold`, `predictions_optimal`, `metrics_optimal` y `threshold_table`.
- `PlotEngine`: registra `plot_files`.
- `ReportEngine`: registra `report_txt_file` y `report_json_file`.
- `TrainingPipeline`: crea y posee la instancia, coordina el flujo y completa trazabilidad general como `started_at`, `finished_at`, `stage_durations` y `total_time_seconds`.
- `ExperimentTracker`: completa `experiment_id` y `experiment_record`.
- `ModelRegistry`: completa `model_id` y `model_record`.

## Ejemplo mínimo

```python
from pathlib import Path

from src.training_context import TrainingContext

context = TrainingContext(
    algorithm="XGBoost",
    dataset_file=Path("datasets/training.csv"),
    target_column="clase",
    test_size=0.30,
    random_state=42,
)

context.variables = ["B2_inv23", "NDVI_inv23"]
context.metrics_default = {"f1": 0.89, "roc_auc": 0.98}
context.register_artifact("model", Path("modelos/xgboost_model.pkl"))
context.add_warning("Se eliminaron filas nulas durante la carga del dataset.")

summary = context.to_summary_dict()
```
