# GeoCropAI - Executive Integration Brief

> Este brief describe la integración del framework Python/CLI. Para el producto
> web vigente y GEE por usuario, consulta [PROJECT_MAP.md](PROJECT_MAP.md) y la
> [guía de conexión](guides/GEE_GOOGLE_CLOUD_SETUP.md).

Fecha: 2026-11-13

## 1. Que es GeoCropAI hoy

GeoCropAI es un framework Python geoespacial de Machine Learning para ejecutar
entrenamiento, inferencia raster y generacion de productos GIS auditables.

Estado vigente para integracion:

* `GeoCropAI` es la fachada publica recomendada.
* `OperationalPipeline` es el flujo oficial end-to-end.
* `InferenceEngine` es el motor oficial para inferencia raster.
* `TrainingPipeline` es el flujo oficial de entrenamiento.
* `PredictionVectorizerV2` es la unica ruta operacional activa de
  vectorizacion.
* `VECTORIZER_RUNTIME = "v2"` es el runtime vigente.
* V1 esta archivado en `legacy/vectorization/prediction_vectorizer_v1.py`.
* V1 no es fallback operacional.

## 2. Que debe usar un integrador

| Necesidad | Usar |
| --- | --- |
| Integracion programatica principal | `GeoCropAI` |
| Flujo completo raster + GIS | `OperationalPipeline` |
| Solo raster de probabilidad/binario | `InferenceEngine` |
| Reentrenamiento formal | `TrainingPipeline` |
| Jobs externos o CLI | `train.py`, `run_inference.py`, `run_operational_pipeline.py`, `build_dataset.py`, `build_prediction_stack.py`, `spatial_validation.py` |

Ruta preferida:

```text
Plataforma externa -> GeoCropAI -> OperationalPipeline -> outputs raster/GIS/summaries
```

## 3. Que no debe usar

No integrar como contrato nuevo:

* `legacy/`;
* `PredictionVectorizer` V1;
* `src/prediction_vectorizer.py`;
* `legacy/entrypoints/prediction_vectorizer.py`;
* `legacy/entrypoints/predict.py`;
* documentos historicos como fuente principal de estado.

Estos elementos existen por compatibilidad, auditoria o trazabilidad historica,
pero no representan el runtime vigente.

## 4. Quick Start de integracion

### A. Solo inferencia raster

Usar:

```python
GeoCropAI().run_inference()
```

o:

```bash
python run_inference.py
```

Requiere:

* `PREDICTION_STACK_FILE`;
* `ACTIVE_MODEL_FILE`;
* `ACTIVE_VARIABLES_FILE`;
* `ACTIVE_THRESHOLD_FILE`.

Entrega:

* raster de probabilidad `PREDICTION_OUTPUT`;
* raster binario `PREDICTION_BINARY`;
* summary TXT/JSON.

### B. Pipeline completo con GIS

Usar:

```python
GeoCropAI().run_operational_pipeline(run_inference_stage=True)
```

o:

```bash
python run_operational_pipeline.py
```

Requiere:

* insumos activos de inferencia si se regenera raster;
* o `PREDICTION_BINARY` existente si se reutiliza inferencia;
* `ACTIVE_THRESHOLD_FILE`.

Entrega:

* GeoPackage;
* Shapefile;
* GeoJSON;
* summary TXT/JSON de vectorizacion.

### C. Entrenamiento

Usar:

```python
GeoCropAI().run_training_pipeline()
```

o:

```bash
python train.py
```

Requiere:

* dataset configurado en `DATASET`;
* parametros de entrenamiento en `config.py`.

Entrega:

* modelo;
* variables;
* threshold;
* metricas;
* curvas y reportes;
* registros de experimento/modelo.

## 5. Inputs y outputs clave

| Tipo | Artefactos clave | Rol |
| --- | --- | --- |
| Input raster | `PREDICTION_STACK_FILE` | Stack multibanda para inferencia. |
| Artefactos activos | `ACTIVE_MODEL_FILE`, `ACTIVE_VARIABLES_FILE`, `ACTIVE_THRESHOLD_FILE` | Requeridos por runtime de inferencia. |
| Outputs raster | `PREDICTION_OUTPUT`, `PREDICTION_BINARY` | Probabilidad y clase binaria. |
| Outputs GIS | GeoPackage, Shapefile, GeoJSON | Productos finales para consumo GIS/downstream. |
| Outputs de reporte | summary TXT/JSON | Evidencia y superficie practica para integracion. |

## 6. Recomendacion de integracion

Integrar GeoCropAI a traves de su fachada publica y del pipeline operacional
oficial.

Recomendacion ejecutiva:

1. Usar `GeoCropAI` como punto de entrada programatico.
2. Usar `OperationalPipeline` para el flujo completo con productos GIS.
3. Usar `InferenceEngine` solo cuando la plataforma necesita raster aislado.
4. Usar `TrainingPipeline` solo para ciclos formales de reentrenamiento.
5. No integrar `legacy`, V1 ni wrappers historicos como contrato activo.

Si el integrador solo recuerda una cosa:

```text
GeoCropAI + OperationalPipeline + PredictionVectorizerV2 es la ruta vigente.
V1 esta archivado y no debe usarse como fallback.
```
