# GeoCropAI Baseline v3.0

Fecha: 2026-07-13

## Estado del framework

GeoCropAI queda consolidado como framework geoespacial de Machine Learning con arquitectura moderna estable, documentacion canonica alineada y baseline certificado para iniciar Sprint 4.

Estado: `Production Ready (Research)`

## Arquitectura

- `TrainingPipeline v2`: ruta oficial de entrenamiento
- `InferenceEngine`: ruta oficial de inferencia raster
- `OperationalPipeline`: ruta oficial end-to-end
- `GeoCropAI`: fachada publica oficial

## Algoritmos soportados

- `XGBoost`
- `RandomForest`

## Metricas certificadas

- `F1 = 0.9183553597650514`
- `ROC AUC = 0.9899257912991406`
- `PR AUC = 0.9728539851082013`
- `Threshold = 0.37`
- split:
  - train: `37354`
  - test: `16009`
- variables: `50`

## Resultados de pruebas

- `78 passed`
- `1 warning`

## Legacy

Archivado en `legacy/training/` y `legacy/inference/`.

## Experimentos

Reorganizados en `experiments/active/`, `experiments/validation/` y `experiments/historical/`.

## Proximo objetivo

`Sprint 4 - Refactorizacion del pipeline geoespacial`
