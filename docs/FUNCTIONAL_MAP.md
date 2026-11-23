# Functional Map

> Este inventario describe principalmente el framework Python/CLI y su
> vectorización V2. La plataforma web, la API y GEE por usuario están en
> [PROJECT_MAP.md](PROJECT_MAP.md) y
> [FLUJOS_INFRAESTRUCTURA_ACTUAL.md](architecture/FLUJOS_INFRAESTRUCTURA_ACTUAL.md).

Fecha: 2026-11-13

## 1. Estado funcional actual

GeoCropAI queda en estado V2-only para vectorizacion operacional:

* entrenamiento oficial: `TrainingPipeline`;
* inferencia raster oficial: `InferenceEngine`;
* pipeline operacional oficial: `OperationalPipeline`;
* vectorizacion operacional activa: `PredictionVectorizerV2`;
* V1 archivado en `legacy/vectorization/prediction_vectorizer_v1.py`;
* fallback operacional V1: ninguno.

Este documento es un mapa funcional, no una guia final de usuario.

## 2. Raiz del proyecto

| Archivo | Que hace | Cuando se usa | Vigencia | Tipo |
| --- | --- | --- | --- | --- |
| `config.py` | Configuracion central: rutas, algoritmos, artefactos, parametros GIS, runtime `v2`. | En todos los flujos. | Vigente critico. | Configuracion. |
| `train.py` | Llama `GeoCropAI().run_training_pipeline()`. | Entrenamiento oficial. | Vigente. | Entrypoint oficial. |
| `run_inference.py` | Llama `GeoCropAI().run_inference()`. | Inferencia raster operacional. | Vigente. | Entrypoint oficial. |
| `run_operational_pipeline.py` | Llama `GeoCropAI().run_operational_pipeline(...)`. | Flujo end-to-end raster + GIS. | Vigente. | Entrypoint oficial. |
| `build_dataset.py` | Ejecuta `DatasetBuilder().run()`. | Construccion de dataset supervisado. | Vigente, mas tecnico. | Entrypoint/script. |
| `build_prediction_stack.py` | Ejecuta `PredictionStackBuilder().run()`. | Construccion de stack raster para prediccion. | Vigente, mas tecnico. | Entrypoint/script. |
| `spatial_validation.py` | Delegacion directa a `src.spatial_validation.main`. | Validacion espacial. | Vigente soporte. | Wrapper. |
| `legacy/entrypoints/predict.py` | Wrapper deprecated hacia `GeoCropAI.run_inference()`. | Compatibilidad historica. | Archivado. | Wrapper deprecated. |
| `legacy/entrypoints/prediction_vectorizer.py` | Wrapper hacia shim V1 archivado. | Historico/no operacional. | Archivado. | Wrapper historico. |
| `README.md` | Entrada general del proyecto y enlaces canónicos. | Onboarding. | Vigente; comenzar por `docs/PROJECT_MAP.md`. | Documento raíz. |
| `requirements.txt` | Dependencias Python. | Instalacion/entorno. | Vigente. | Configuracion de entorno. |
| `skills_ideales.md` | Notas internas de skills/agentes. | Uso interno. | Redundante con `docs/skills_ideales.md`. | Nota interna. |

## 3. `src/` - nucleo activo

| Modulo | Responsabilidad | Estado | Relaciones | Rol |
| --- | --- | --- | --- | --- |
| `geocropai.py` | Fachada publica que orquesta entrenamiento, inferencia, dataset, stack y pipeline operacional. | Activo. | Invoca `TrainingPipeline`, `InferenceEngine`, `OperationalPipeline`, `DatasetBuilder`, `PredictionStackBuilder`. | Core/fachada. |
| `operational_pipeline.py` | Coordina inferencia, vectorizacion V2, procesamiento GIS, export y reporting. | Activo critico. | Usa `InferenceEngine`, `PredictionVectorizerV2`, config, utils. | Core operacional. |
| `inference_engine.py` | Carga modelo activo, variables, threshold y genera raster de probabilidad/binario. | Activo critico. | Usa config, artefactos `ACTIVE_*`, rasterio/numpy. | Core inferencia. |
| `prediction_vectorizer_v2.py` | Vectorizador operacional activo por fases, con contexto y adapters. | Activo critico. | Usa engines GIS, export/reporting, config. | Core GIS V2. |
| `spatial_processing_engine.py` | Procesamiento espacial Phase A/B: limpieza, polygonizacion, dissolve, holes, simplificacion. | Activo. | Usado por V2 y tests. | Engine GIS. |
| `geometry_metrics_engine.py` | Calcula area, perimetro, bbox, compactness, circularity, rectangularity, aspect ratio. | Activo. | Usado por V2. | Engine GIS. |
| `polygon_quality_engine.py` | Calcula quality score, clase/rank/percentil de poligonos. | Activo. | Usado por V2. | Engine GIS. |
| `export_engine.py` | Exporta productos GIS: GPKG, SHP, GeoJSON. | Activo. | Usado por V2/adapter operacional. | Engine salida. |
| `reporting_engine.py` | Construye y guarda summary TXT/JSON de vectorizacion. | Activo. | Usado por V2/adapter operacional. | Engine reporting. |
| `training_pipeline.py` | Orquesta entrenamiento moderno reproducible. | Activo critico. | Usa dataset/model/trainer/evaluation/threshold/reporting/tracker/registry. | Core entrenamiento. |
| `dataset_loader.py` | Carga dataset, valida columnas/nulos y split reproducible. | Activo. | Usado por training. | Soporte entrenamiento. |
| `model_factory.py` | Crea modelos soportados. | Activo. | Usa config de algoritmos. | Soporte entrenamiento. |
| `trainer.py` | Entrena modelo y persiste artefactos basicos. | Activo. | Usado por `TrainingPipeline`. | Soporte entrenamiento. |
| `evaluation_engine.py` | Calcula metricas de clasificacion y matriz de confusion. | Activo. | Usado por training/experimentos. | Soporte validacion ML. |
| `threshold_optimizer.py` | Optimiza threshold por metrica configurada. | Activo. | Usado por `TrainingPipeline`. | Soporte ML. |
| `training_plot_engine.py` | Genera curvas/graficos de entrenamiento. | Activo. | Usado por training. | Reporting ML. |
| `training_report_engine.py` | Genera reportes TXT/JSON de entrenamiento. | Activo. | Usado por training. | Reporting ML. |
| `experiment_tracker.py` | Registra historial de experimentos. | Activo. | Usado por training. | Observabilidad ML. |
| `model_registry.py` | Registra modelos asociados a experimentos. | Activo. | Usado por training. | Registro ML. |

## 4. `src/` - soporte y compatibilidad

| Modulo | Responsabilidad | Estado | Relaciones | Rol |
| --- | --- | --- | --- | --- |
| `src/prediction_vectorizer.py` | Shim historico hacia V1 legacy. | No operacional. | Apunta a `legacy/vectorization/prediction_vectorizer_v1.py`. | Compatibilidad historica. |
| `DatasetBuilder.py` | Construccion de dataset desde insumos geoespaciales. | Activo soporte. | Usado por `build_dataset.py` y fachada. | Soporte datos. |
| `prediction_stack_builder.py` | Construye stack raster de prediccion. | Activo soporte. | Usado por `build_prediction_stack.py`. | Soporte raster. |
| `spatial_validation.py` | Validacion espacial contra ground truth. | Activo soporte. | Usa config, raster/vector outputs. | Validacion GIS. |
| `benchmark_engine.py` | Benchmarking/medicion de ejecucion. | Soporte. | Puede apoyar pruebas comparativas. | Auxiliar. |
| `training_context.py` | Contexto estructurado de entrenamiento. | Activo soporte. | Usado por training pipeline. | Contrato interno. |
| `utils.py` | Utilidades comunes: timers, prints, validaciones, carga pickle. | Activo. | Usado transversalmente. | Auxiliar compartido. |
| `__init__.py` | Paquete Python. | Activo. | Import package. | Infraestructura. |

## 5. `legacy/`

| Ruta | Funcion | Estado |
| --- | --- | --- |
| `legacy/training/` | Implementaciones historicas de entrenamiento. | Archivado. |
| `legacy/inference/` | Predictor historico. | Archivado. |
| `legacy/vectorization/prediction_vectorizer_v1.py` | V1 funcional archivado. | Archivado, no runtime activo. |
| `legacy/tests/` | Tests legacy. | Historico/soporte. |
| `legacy/README.md` | Politica e inventario de archivos legacy. | Vigente. |

## 6. Flujo operacional activo

```text
run_operational_pipeline.py
-> GeoCropAI.run_operational_pipeline()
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

## 7. Fuentes activas recomendadas

Documentos que deben seguir visibles como fuentes activas:

* `docs/PROJECT_STATUS.md`;
* `docs/ROADMAP.md`;
* `docs/CHANGELOG.md`;
* `docs/V1_LEGACY_ARCHIVE.md`;
* `docs/SPRINT_5_CLOSURE.md`;
* `docs/FUNCTIONAL_MAP.md`;
* `docs/BASELINE_v3.0.md`;
* `docs/validation/TRAINING_PIPELINE_V2_VALIDATION.md`.

Archivos raiz que siguen siendo entrada oficial:

* `train.py`;
* `run_inference.py`;
* `run_operational_pipeline.py`;
* `build_dataset.py`;
* `build_prediction_stack.py`;
* `spatial_validation.py`.

Los wrappers deprecated se conservaron en `legacy/entrypoints/`; usa
`run_inference.py` y `run_operational_pipeline.py` para los flujos CLI.
