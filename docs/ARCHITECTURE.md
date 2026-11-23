# GeoCropAI — Arquitectura del framework Python/CLI

> Este documento describe únicamente el framework Python/CLI. La arquitectura
> del producto GeoCrop Studio está en [PROJECT_MAP.md](PROJECT_MAP.md) y en los
> [flujos de infraestructura actuales](architecture/FLUJOS_INFRAESTRUCTURA_ACTUAL.md).
> Requisitos, controles y proceso documental están en [docs/README.md](README.md).

Fecha de revisión del documento: 2026-11-20. Los resultados de pruebas y
métricas que aparecen en las secciones históricas corresponden a su fecha de
registro, no a una ejecución de esta auditoría.

## Estado oficial

GeoCropAI opera con arquitectura moderna V2-only:

* fachada publica: `GeoCropAI`;
* entrenamiento oficial: `TrainingPipeline`;
* inferencia raster oficial: `InferenceEngine`;
* runtime operacional: `OperationalPipeline`;
* vectorizacion operacional activa: `PredictionVectorizerV2`;
* runtime vigente: `VECTORIZER_RUNTIME = "v2"`;
* fallback operacional V1: ninguno.

`PredictionVectorizer` V1 fue archivado en:

```text
legacy/vectorization/prediction_vectorizer_v1.py
```

V1 se conserva como referencia historica y no forma parte del runtime activo.

## Arquitectura logica

### Entrenamiento

```text
train.py
-> GeoCropAI
-> TrainingPipeline
-> DatasetLoader
-> ModelFactory
-> Trainer
-> EvaluationEngine
-> ThresholdOptimizer
-> TrainingPlotEngine
-> ExperimentTracker
-> ModelRegistry
-> TrainingReportEngine
```

Responsabilidades:

* `DatasetLoader`: lectura, validacion, nulos y split reproducible.
* `ModelFactory`: resolucion del algoritmo configurado.
* `Trainer`: entrenamiento puro y guardado de artefactos basicos.
* `EvaluationEngine`: metricas y matriz de confusion.
* `ThresholdOptimizer`: busqueda de threshold.
* `TrainingPlotEngine`: curvas y graficos.
* `ExperimentTracker`: registro del experimento final.
* `ModelRegistry`: registro del modelo final.
* `TrainingReportEngine`: reporte TXT y JSON.

### Inferencia

```text
run_inference.py
-> GeoCropAI
-> InferenceEngine
-> Probability Raster
-> Binary Raster
```

`InferenceEngine` carga artefactos `ACTIVE_*`, respeta nodata y genera raster de
probabilidad y raster binario.

### Operacional

```text
run_operational_pipeline.py
-> GeoCropAI
-> OperationalPipeline
-> InferenceEngine (opcional segun flag)
-> OperationalPredictionVectorizerV2Adapter
-> PredictionVectorizerV2
-> SpatialProcessingEngine
-> GeometryMetricsEngine
-> PolygonQualityEngine
-> ExportEngine
-> ReportingEngine
```

`OperationalPipeline` es el runtime operacional vigente. Si se configura
`VECTORIZER_RUNTIME = "v1"`, el pipeline falla temprano porque V1 fue archivado.

## Engines GIS activos

| Engine | Responsabilidad | Estado |
| --- | --- | --- |
| `SpatialProcessingEngine` | Limpieza binaria, polygonizacion, dissolve, holes, islas y simplificacion. | Activo |
| `GeometryMetricsEngine` | Area, perimetro, bbox, compactness, circularity, rectangularity y aspect ratio. | Activo |
| `PolygonQualityEngine` | Quality score, clase, rank y percentil de poligonos. | Activo |
| `ExportEngine` | Export GIS a GeoPackage, Shapefile y GeoJSON. | Activo |
| `ReportingEngine` | Summary TXT/JSON de vectorizacion. | Activo |

## Implementacion fisica actual

Modulos core activos:

* `src/geocropai.py`
* `src/training_pipeline.py`
* `src/inference_engine.py`
* `src/operational_pipeline.py`
* `src/prediction_vectorizer_v2.py`
* `src/spatial_processing_engine.py`
* `src/geometry_metrics_engine.py`
* `src/polygon_quality_engine.py`
* `src/export_engine.py`
* `src/reporting_engine.py`

Modulos de soporte:

* `src/dataset_loader.py`
* `src/model_factory.py`
* `src/trainer.py`
* `src/evaluation_engine.py`
* `src/threshold_optimizer.py`
* `src/training_plot_engine.py`
* `src/training_report_engine.py`
* `src/training_context.py`
* `src/experiment_tracker.py`
* `src/model_registry.py`
* `src/DatasetBuilder.py`
* `src/prediction_stack_builder.py`
* `src/spatial_validation.py`
* `src/utils.py`

Compatibilidad historica:

* `src/prediction_vectorizer.py`: shim historico hacia V1 legacy; no es runtime
  activo.

## Entrypoints

* `train.py`: entrenamiento oficial.
* `run_inference.py`: inferencia raster oficial.
* `run_operational_pipeline.py`: flujo end-to-end oficial.
* `build_dataset.py`: construccion de dataset.
* `build_prediction_stack.py`: stack raster para prediccion.
* `spatial_validation.py`: validacion espacial.
* `legacy/entrypoints/predict.py`: wrapper deprecated hacia `GeoCropAI.run_inference()`.
* `legacy/entrypoints/prediction_vectorizer.py`: wrapper historico; no recomendado como entrada.

## Legacy archivado

* `legacy/training/`: entrenamiento historico.
* `legacy/inference/`: predictor historico.
* `legacy/vectorization/prediction_vectorizer_v1.py`: V1 historico.

El codigo moderno no debe depender de legacy para el runtime activo.

## Experimentos

`experiments/` no forma parte del runtime oficial.

* `experiments/active/`: investigacion vigente.
* `experiments/validation/`: referencias de validacion.
* `legacy/experiments/historical/`: baselines historicos archivados.

## Estado validado

* `TrainingPipeline`: validado.
* `PredictionVectorizerV2`: runtime operacional activo.
* algoritmo certificado: `XGBoost`.
* algoritmo adicional soportado: `RandomForest`.
* threshold certificado: `0.37`.
* suite activa al cierre de Sprint 5: `238 passed`, `3 xfailed`, `610 warnings`.
