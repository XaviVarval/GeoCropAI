# Repository Stabilization

Fecha: 2026-07-12

## Estado

El repositorio quedó estabilizado sobre la arquitectura moderna oficial.

## Arquitectura oficial

- Entrenamiento:
  - `train.py`
  - `GeoCropAI`
  - `TrainingPipeline`
- Inferencia:
  - `run_inference.py`
  - `GeoCropAI`
  - `InferenceEngine`
- Operacional:
  - `run_operational_pipeline.py`
  - `GeoCropAI`
  - `OperationalPipeline`

## Legacy archivado

- `legacy/training/`
- `legacy/inference/`

El runtime moderno no depende de esos modulos.

## Estado validado

- `TrainingPipeline v2`: `VALIDATED`
- `XGBoost` integrado y validado
- `f1 = 0.9183553597650514`
- `roc_auc = 0.9899257912991406`
- `pr_auc = 0.9728539851082013`
- `threshold = 0.37`
- baseline vigente: `78 passed, 1 warning`

## Resultado de pruebas

- validacion posterior de estabilizacion del repositorio: `78 passed, 1 warning`

## Deuda técnica restante

- refactorizar el pipeline geoespacial concentrado en `PredictionVectorizer`
- limpiar artefactos `.pyc` legacy remanentes en `__pycache__`

## Veredicto

`STABLE WITH OBSERVATIONS`
