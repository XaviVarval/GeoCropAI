# GeoCropAI - Integration Guide

> Esta guía describe el framework Python/CLI complementario, no la aplicación
> web completa. Para la arquitectura y el estado del producto vigente, empieza
> por [PROJECT_MAP.md](PROJECT_MAP.md). Los wrappers `predict.py` y
> `prediction_vectorizer.py` fueron movidos a `legacy/entrypoints/`.

Fecha: 2026-11-13

## 1. Resumen ejecutivo

GeoCropAI es un framework Python geoespacial de Machine Learning para construir
datasets, entrenar modelos, ejecutar inferencia raster y generar productos GIS
auditables.

Estado actual para integracion:

* `GeoCropAI` es la fachada publica recomendada.
* `OperationalPipeline` es el flujo oficial end-to-end.
* `InferenceEngine` es el motor oficial de inferencia raster.
* `TrainingPipeline` es el flujo oficial de entrenamiento.
* `PredictionVectorizerV2` es la unica ruta operacional activa de
  vectorizacion.
* `VECTORIZER_RUNTIME = "v2"` es el runtime vigente.
* `PredictionVectorizer` V1 esta archivado en
  `legacy/vectorization/prediction_vectorizer_v1.py`.
* No existe fallback operacional activo a V1.

GeoCropAI debe integrarse como paquete Python orientado a artefactos: lee rutas y
archivos configurados, ejecuta capacidades concretas y escribe rasters,
vectores, summaries y reportes.

## 2. Quick Start de integracion

| Necesidad | Usa | Entrada minima | Outputs |
| --- | --- | --- | --- |
| Solo necesito raster | `GeoCropAI().run_inference()` o `python run_inference.py` | `PREDICTION_STACK_FILE`, `ACTIVE_MODEL_FILE`, `ACTIVE_VARIABLES_FILE`, `ACTIVE_THRESHOLD_FILE` | `PREDICTION_OUTPUT`, `PREDICTION_BINARY`, summaries TXT/JSON |
| Necesito flujo completo con productos GIS | `GeoCropAI().run_operational_pipeline(...)` o `python run_operational_pipeline.py` | Raster binario existente o insumos de inferencia activos; `ACTIVE_THRESHOLD_FILE` | GPKG, SHP, GeoJSON, summary TXT/JSON de vectorizacion |
| Necesito reentrenar | `GeoCropAI().run_training_pipeline()` o `python train.py` | Dataset configurado en `DATASET` y parametros de entrenamiento | Modelo, variables, threshold, metricas, curvas, reportes, registry |

Decision rapida:

* Raster solamente: `InferenceEngine`.
* Raster + GIS final: `OperationalPipeline`.
* Nuevos artefactos ML: `TrainingPipeline`.
* Orquestacion programatica: `GeoCropAI`.

## 3. Que integrar y que no integrar

### Integrar

| Elemento | Por que |
| --- | --- |
| `GeoCropAI` | Fachada publica estable para la plataforma. |
| `OperationalPipeline` | Ruta oficial para flujo completo raster + GIS. |
| `InferenceEngine` | Ruta oficial si solo se requiere raster. |
| `TrainingPipeline` | Ruta oficial si se necesita reentrenar. |
| Entry points oficiales | Buen contrato para jobs externos o CLI. |
| Modulos activos de `src/` | Solo cuando la plataforma necesita control fino. |

### No integrar como contrato nuevo

| Elemento | Motivo |
| --- | --- |
| `legacy/` | Zona historica; no runtime activo. |
| `PredictionVectorizer` V1 | Archivado, sin fallback operacional. |
| `src/prediction_vectorizer.py` | Shim historico hacia V1 legacy. |
| `legacy/entrypoints/prediction_vectorizer.py` | Wrapper histórico de raíz, archivado. |
| `legacy/entrypoints/predict.py` | Wrapper deprecated; usar `run_inference.py`. |
| Documentos historicos | Evidencia pasada; no fuente principal del estado actual. |

## 4. Principios de integracion

* Integrar por capacidad: inferencia, pipeline operacional, entrenamiento,
  dataset, stack o validacion.
* Preferir `GeoCropAI` si la plataforma puede importar Python.
* Preferir entrypoints oficiales si la plataforma orquesta procesos externos.
* No acoplarse a `legacy/`.
* No cambiar modelos, thresholds, runtime ni rutas activas sin validacion formal.
* Respetar artefactos activos: `ACTIVE_MODEL_FILE`, `ACTIVE_VARIABLES_FILE` y
  `ACTIVE_THRESHOLD_FILE`.
* Separar outputs oficiales, temporales, QA y pruebas.
* Tratar `experiments/` como investigacion/evidencia, no como runtime.
* Consultar `docs/PROJECT_STATUS.md` antes de automatizar cambios.

## 5. Contratos minimos por capacidad

### Inferencia raster

| Campo | Contrato |
| --- | --- |
| Entrada minima | Stack raster multibanda en `PREDICTION_STACK_FILE`. |
| Artefactos requeridos | `ACTIVE_MODEL_FILE`, `ACTIVE_VARIABLES_FILE`, `ACTIVE_THRESHOLD_FILE`. |
| Salida principal | `PREDICTION_OUTPUT` y `PREDICTION_BINARY`. |
| Salida secundaria | `PREDICTION_SUMMARY_TXT`, `PREDICTION_SUMMARY_JSON`. |
| Modulo responsable | `src/inference_engine.py` (`InferenceEngine`). |

### Pipeline operacional

| Campo | Contrato |
| --- | --- |
| Entrada minima | `PREDICTION_BINARY` existente si se omite inferencia; o insumos completos de inferencia si se regenera. |
| Artefactos requeridos | `ACTIVE_THRESHOLD_FILE`; si `run_inference_stage=True`, tambien modelo, variables y stack activos. |
| Salida principal | `VECTOR_GPKG`, `VECTOR_SHP`, `VECTOR_GEOJSON`. |
| Salida secundaria | `VECTORIZATION_SUMMARY_TXT`, `VECTORIZATION_SUMMARY_JSON`, conteos y duraciones. |
| Modulo responsable | `src/operational_pipeline.py` (`OperationalPipeline`) con `PredictionVectorizerV2`. |

### Entrenamiento

| Campo | Contrato |
| --- | --- |
| Entrada minima | Dataset tabular configurado en `DATASET`. |
| Artefactos requeridos | Configuracion de algoritmo, target, columnas excluidas y split. |
| Salida principal | Modelo, variables y threshold de entrenamiento. |
| Salida secundaria | Metricas, matriz de confusion, curvas, importancia, reportes, experiment tracking y model registry. |
| Modulo responsable | `src/training_pipeline.py` (`TrainingPipeline`). |

### Construccion de dataset

| Campo | Contrato |
| --- | --- |
| Entrada minima | Acceso a Earth Engine y asset configurado. |
| Artefactos requeridos | `PROJECT_ID`, `ASSET_ID`, parametros Sentinel-2 y fechas en `config.py`. |
| Salida principal | Dataset supervisado para entrenamiento. |
| Salida secundaria | Muestras y variables derivadas. |
| Modulo responsable | `src/DatasetBuilder.py` (`DatasetBuilder`). |

### Construccion de prediction stack

| Campo | Contrato |
| --- | --- |
| Entrada minima | Asset/ROI de prediccion en Earth Engine. |
| Artefactos requeridos | `PREDICTION_STACK_ASSET_ID`, temporada, buffer, escala y carpeta de exportacion. |
| Salida principal | Stack multibanda para inferencia. |
| Salida secundaria | Export task/archivo esperado en `PREDICTION_STACK_FILE`. |
| Modulo responsable | `src/prediction_stack_builder.py` (`PredictionStackBuilder`). |

### Validacion espacial

| Campo | Contrato |
| --- | --- |
| Entrada minima | Raster de prediccion y ground truth. |
| Artefactos requeridos | `ACTIVE_THRESHOLD_FILE`, `GROUND_TRUTH_FILE` y rutas de validacion. |
| Salida principal | Metricas de validacion espacial. |
| Salida secundaria | Summary, matriz de confusion y tablas exportables. |
| Modulo responsable | `src/spatial_validation.py` (`SpatialValidator`). |

## 6. Mapa de capacidades

| Capacidad | Entry point | Modulo real | Usar cuando | Outputs |
| --- | --- | --- | --- | --- |
| Entrenamiento | `python train.py` | `TrainingPipeline` | Regenerar artefactos ML. | Modelo, variables, threshold, reportes. |
| Inferencia raster | `python run_inference.py` | `InferenceEngine` | Obtener probabilidad/binario. | Raster probabilidad, raster binario, summaries. |
| Pipeline operacional | `python run_operational_pipeline.py` | `OperationalPipeline` | Obtener paquete GIS final. | GPKG, SHP, GeoJSON, summaries. |
| Dataset | `python build_dataset.py` | `DatasetBuilder` | Crear dataset supervisado. | Dataset tabular. |
| Prediction stack | `python build_prediction_stack.py` | `PredictionStackBuilder` | Crear stack raster de prediccion. | Stack multibanda. |
| Validacion espacial | `python spatial_validation.py` | `SpatialValidator` | Auditar resultados. | Metricas y reportes de validacion. |

Wrappers historicos:

* `legacy/entrypoints/predict.py`: deprecated; usar `run_inference.py`.
* `legacy/entrypoints/prediction_vectorizer.py`: historico/no operacional; usar
  `run_operational_pipeline.py`.

## 7. Entry points oficiales

| Archivo | Proposito | Flujo interno | Integrarlo cuando |
| --- | --- | --- | --- |
| `train.py` | Entrenamiento oficial. | `GeoCropAI -> TrainingPipeline` | La plataforma necesita regenerar/certificar artefactos ML. |
| `run_inference.py` | Inferencia raster oficial. | `GeoCropAI -> InferenceEngine` | La plataforma necesita raster de probabilidad/binario. |
| `run_operational_pipeline.py` | Flujo end-to-end. | `GeoCropAI -> OperationalPipeline -> PredictionVectorizerV2` | La plataforma necesita productos GIS finales. |
| `build_dataset.py` | Dataset supervisado. | `DatasetBuilder` | Se preparan datos de entrenamiento. |
| `build_prediction_stack.py` | Stack raster. | `PredictionStackBuilder` | Se preparan insumos raster para inferencia. |
| `spatial_validation.py` | Validacion espacial. | `SpatialValidator` | Se auditan resultados contra ground truth. |

Nota operacional: `run_operational_pipeline.py` usa `RUN_INFERENCE_STAGE = False`
en el script de raiz. Si la plataforma necesita regenerar inferencia dentro del
pipeline, conviene invocar programaticamente:

```python
from src.geocropai import GeoCropAI

result = GeoCropAI().run_operational_pipeline(run_inference_stage=True)
```

Si la plataforma ya genero o recibio el raster binario activo:

```python
from src.geocropai import GeoCropAI

result = GeoCropAI().run_operational_pipeline(run_inference_stage=False)
```

## 8. Fachada publica recomendada

La fachada publica vive en:

```text
src/geocropai.py
```

Usarla reduce acoplamiento con clases internas. Metodos principales:

| Metodo | Capacidad |
| --- | --- |
| `GeoCropAI().run_inference()` | Inferencia raster. |
| `GeoCropAI().run_operational_pipeline(run_inference_stage=True/False)` | Pipeline operacional completo. |
| `GeoCropAI().run_training_pipeline()` | Entrenamiento oficial. |
| `GeoCropAI().build_dataset()` | Construccion de dataset. |
| `GeoCropAI().build_prediction_stack()` | Construccion de stack raster. |
| `GeoCropAI().framework_status()` | Diagnostico de disponibilidad de engines. |

## 9. Modulos de `src/`: core, soporte y auxiliares

| Modulo | Rol | Integracion directa | Advertencia |
| --- | --- | --- | --- |
| `src/geocropai.py` | Core/fachada | Si, recomendado. | Primera opcion programatica. |
| `src/operational_pipeline.py` | Core operacional | Si, para control fino. | Solo runtime `v2`; `v1` falla temprano. |
| `src/inference_engine.py` | Core inferencia | Si, para rutas custom o inferencia aislada. | Validar bandas contra variables activas. |
| `src/prediction_vectorizer_v2.py` | Core GIS V2 | Preferir via `OperationalPipeline`. | Uso directo requiere contratos V2. |
| `src/training_pipeline.py` | Core entrenamiento | Si, via fachada o clase. | No promover artefactos sin validacion. |
| `src/spatial_processing_engine.py` | Engine GIS | No como contrato principal. | Invocado por `PredictionVectorizerV2`. |
| `src/geometry_metrics_engine.py` | Engine GIS | No como contrato principal. | Requiere geometrias validas/proyectadas. |
| `src/polygon_quality_engine.py` | Engine GIS | No como contrato principal. | Score geometrico, no QA completo. |
| `src/export_engine.py` | Engine salida | Solo pruebas tecnicas. | Normalmente lo llama V2. |
| `src/reporting_engine.py` | Engine reporting | Solo pruebas tecnicas. | Normalmente lo llama V2. |
| `src/dataset_loader.py` | Soporte entrenamiento | Solo entrenamiento custom. | Respetar target y columnas excluidas. |
| `src/model_factory.py` | Soporte ML | No normalmente. | `XGBoost` certificado; `RandomForest` soportado. |
| `src/trainer.py` | Soporte ML | Solo flujos custom. | Preferir `TrainingPipeline`. |
| `src/evaluation_engine.py` | Soporte validacion ML | Para reportes custom. | No modifica artefactos. |
| `src/threshold_optimizer.py` | Soporte ML | Solo entrenamiento/validacion. | Cambiar threshold activo exige validacion. |
| `src/training_plot_engine.py` | Reporting ML | No normalmente. | Usado por `TrainingPipeline`. |
| `src/training_report_engine.py` | Reporting ML | No normalmente. | Usado por `TrainingPipeline`. |
| `src/experiment_tracker.py` | Observabilidad ML | Opcional. | No es runtime de prediccion. |
| `src/model_registry.py` | Registro ML | Opcional. | No cambiar activo sin proceso formal. |
| `src/DatasetBuilder.py` | Soporte datos | Si, en batch. | Requiere Earth Engine. |
| `src/prediction_stack_builder.py` | Soporte raster | Si, en batch. | Produce insumo, no inferencia local. |
| `src/spatial_validation.py` | Soporte QA | Si, para auditoria. | No es parte obligatoria del runtime. |
| `src/utils.py` | Auxiliar | No como API externa. | Usar indirectamente mediante pipelines. |

## 10. Flujos recomendados de integracion

### A. Inferencia raster

| Campo | Detalle |
| --- | --- |
| Objetivo | Generar raster de probabilidad y raster binario. |
| Punto de entrada recomendado | `GeoCropAI().run_inference()` o `python run_inference.py`. |
| Precondiciones | Stack multibanda, modelo activo, variables activas y threshold activo disponibles. |
| Outputs | `PREDICTION_OUTPUT`, `PREDICTION_BINARY`, summary TXT/JSON. |
| Conviene usarlo cuando | La plataforma solo necesita raster o quiere separar inferencia de GIS. |
| No conviene usarlo cuando | Se requieren GPKG/SHP/GeoJSON finales; usar `OperationalPipeline`. |

Pasos:

1. Validar existencia de stack, modelo, variables y threshold activos.
2. Ejecutar `GeoCropAI().run_inference()`.
3. Registrar rutas de salida y summary JSON.
4. Pasar a pipeline operacional solo si se requieren productos GIS.

### B. Pipeline operacional

| Campo | Detalle |
| --- | --- |
| Objetivo | Generar productos GIS y summaries finales. |
| Punto de entrada recomendado | `GeoCropAI().run_operational_pipeline(...)` o `python run_operational_pipeline.py`. |
| Precondiciones | `PREDICTION_BINARY` existente o insumos de inferencia completos; threshold activo. |
| Outputs | GPKG, SHP, GeoJSON, summary TXT/JSON, conteos y duraciones. |
| Conviene usarlo cuando | La plataforma necesita salida GIS lista para consumo. |
| No conviene usarlo cuando | Solo se necesita raster; usar `InferenceEngine`. |

Pasos:

1. Decidir `run_inference_stage=True` o `False`.
2. Si es `False`, validar que `PREDICTION_BINARY` corresponde al estado activo.
3. Ejecutar `GeoCropAI().run_operational_pipeline(...)`.
4. Consumir `final_products` del resultado.
5. Registrar productos y summary JSON en la plataforma.

### C. Entrenamiento

| Campo | Detalle |
| --- | --- |
| Objetivo | Regenerar modelo, variables, threshold y evidencia ML. |
| Punto de entrada recomendado | `GeoCropAI().run_training_pipeline()` o `python train.py`. |
| Precondiciones | Dataset supervisado valido y parametros de entrenamiento definidos. |
| Outputs | Modelo, variables, threshold, metricas, curvas, reportes, tracker y registry. |
| Conviene usarlo cuando | Se necesita un nuevo ciclo formal de entrenamiento. |
| No conviene usarlo cuando | Solo se quiere ejecutar prediccion con artefactos activos. |

Pasos:

1. Validar dataset y configuracion de entrenamiento.
2. Ejecutar `GeoCropAI().run_training_pipeline()`.
3. Revisar metricas y reportes.
4. Promover artefactos a activos solo con decision formal.
5. Revalidar inferencia y pipeline operacional.

### D. Validacion espacial

| Campo | Detalle |
| --- | --- |
| Objetivo | Auditar resultados contra ground truth. |
| Punto de entrada recomendado | `python spatial_validation.py`. |
| Precondiciones | Raster de prediccion, ground truth y threshold activo. |
| Outputs | Metricas, summary, confusion matrix y tablas exportables. |
| Conviene usarlo cuando | Se necesita QA, auditoria o evidencia espacial. |
| No conviene usarlo cuando | Se espera generar predicciones nuevas; usar inferencia/pipeline. |

Pasos:

1. Confirmar raster y ground truth.
2. Confirmar threshold activo.
3. Ejecutar validacion.
4. Guardar metricas y tablas como evidencia.
5. Mantener outputs de QA separados de outputs oficiales.

## 11. Inputs, outputs y artefactos

| Grupo | Artefactos | Rol en integracion |
| --- | --- | --- |
| Entrenamiento | `DATASET`, `TRAINING_MODEL_FILE`, `TRAINING_VARIABLES_FILE`, `TRAINING_THRESHOLD_FILE`, metricas, curvas, reportes | Inputs/outputs de entrenamiento; no todos son runtime. |
| Activos | `ACTIVE_MODEL_FILE`, `ACTIVE_VARIABLES_FILE`, `ACTIVE_THRESHOLD_FILE` | Requeridos por runtime de inferencia. |
| Inferencia | `PREDICTION_STACK_FILE`, `PREDICTION_OUTPUT`, `PREDICTION_BINARY`, `PREDICTION_SUMMARY_TXT`, `PREDICTION_SUMMARY_JSON` | Stack es input; rasters y summaries son outputs. |
| Operacionales | `VECTORIZATION_SUMMARY_TXT`, `VECTORIZATION_SUMMARY_JSON`, conteos, duraciones | Outputs del pipeline operacional. |
| GIS | `VECTOR_GPKG`, `VECTOR_SHP`, `VECTOR_GEOJSON` | Productos finales para consumo GIS/downstream. |
| Historicos | `legacy/`, `experiments/` | Evidencia o referencia; no fuente activa de runtime. |

Notas:

* Requeridos para runtime: artefactos activos y, segun el flujo, stack o raster
  binario.
* Outputs: rasters, vectores, summaries, metricas y reportes.
* No usar como fuente activa: `legacy/`, docs historicos y experimentos.
* Si una plataforma crea pruebas, escribirlas en rutas separadas o ejecutar en
  ambiente controlado para no sobrescribir outputs oficiales.

## 12. Patrones recomendados de integracion

| Patron | Recomendacion practica |
| --- | --- |
| Jobs separados | Separar `build_stack`, `inference`, `operational_pipeline`, `validation` y `training`. |
| Fachada primero | Usar `GeoCropAI` antes de acoplarse a clases internas. |
| Config con cuidado | No editar `config.py` dinamicamente sin estrategia de ambientes/perfiles. |
| Trazabilidad por corrida | Registrar inputs, artefactos activos, outputs y summaries JSON. |
| Outputs separados | Mantener outputs oficiales separados de QA, temporales y pruebas. |
| Promocion formal | No promover nuevos modelos o thresholds sin validacion documentada. |
| Historico aislado | No mezclar `legacy/` o `experiments/` con runtime activo. |
| GIS via pipeline | Para productos finales, preferir `OperationalPipeline` sobre engines aislados. |

## 13. Legacy e historico

No usar para integracion nueva:

* `legacy/`;
* `legacy/vectorization/prediction_vectorizer_v1.py`;
* `legacy/training/`;
* `legacy/inference/`;
* `src/prediction_vectorizer.py`;
* `legacy/entrypoints/prediction_vectorizer.py`;
* `legacy/entrypoints/predict.py`.

Contrato actual:

```text
PredictionVectorizerV2 only
VECTORIZER_RUNTIME = "v2"
fallback V1 = none
```

Si un documento historico menciona V1 como fallback, describe un estado anterior
al cierre de Sprint 5.

## 14. Errores comunes de integracion

| Error comun | Que pasa | Como evitarlo |
| --- | --- | --- |
| Usar `legacy/entrypoints/prediction_vectorizer.py` | Se intenta ejecutar una ruta historica/no operacional. | Usar `GeoCropAI().run_operational_pipeline(...)`. |
| Usar `legacy/entrypoints/predict.py` como contrato | La plataforma queda atada a un wrapper deprecated. | Usar `GeoCropAI().run_inference()` o `run_inference.py`. |
| Configurar `VECTORIZER_RUNTIME = "v1"` | `OperationalPipeline` falla temprano. | Mantener `VECTORIZER_RUNTIME = "v2"`. |
| Llamar `legacy/` desde la plataforma | Se acopla a codigo historico. | Integrar solo fachada o `src/` activo. |
| Mezclar modelo, variables y threshold de distintas corridas | Resultados no reproducibles o invalidos. | Versionar y promover artefactos como conjunto. |
| Ejecutar pipeline sin inferencia y sin `PREDICTION_BINARY` vigente | Error por archivo ausente o resultado incoherente. | Validar raster binario y threshold antes. |
| Leer docs historicos como fuente vigente | Se aplican decisiones obsoletas. | Usar `docs/PROJECT_STATUS.md` y `docs/README.md`. |
| Usar engines GIS como API publica | Se pierden pasos de contexto, export y reporting. | Entrar por `OperationalPipeline`. |
| Sobrescribir outputs oficiales durante pruebas | Se pierde trazabilidad de resultados. | Separar rutas o ambientes de prueba. |

## 15. Decision final de integracion

Si vas a integrar GeoCropAI hoy:

1. Usa `GeoCropAI` como fachada principal.
2. Usa `OperationalPipeline` para el flujo completo con productos GIS.
3. Usa `InferenceEngine` solo si necesitas raster aislado.
4. Usa `TrainingPipeline` solo para ciclos formales de reentrenamiento.
5. No uses V1, `legacy/`, `src/prediction_vectorizer.py` ni los wrappers
   `legacy/entrypoints/` como contrato activo.

Ruta recomendada para plataforma externa:

```text
Plataforma externa
-> job Python controlado
-> GeoCropAI().run_operational_pipeline(run_inference_stage=True/False)
-> outputs raster/GIS/summaries
-> ingestion o publicacion downstream
```

Esta ruta mantiene el estado V2-only, reduce acoplamiento y evita reactivar
contratos historicos.
