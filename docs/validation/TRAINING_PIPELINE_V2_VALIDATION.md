# Training Pipeline v2 Validation

Fecha de validacion: 2026-07-12

## Veredicto

**VALIDATED**

## Alcance

La corrida certificada de `TrainingPipeline v2` fue validada contra el experimento XGBoost hold-out de referencia.

## Arquitectura validada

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

## Resultado certificado

- algoritmo: `XGBoost`
- `f1 = 0.9183553597650514`
- `roc_auc = 0.9899257912991406`
- `pr_auc = 0.9728539851082013`
- `threshold = 0.37`
- baseline de pruebas vigente: `78 passed, 1 warning`

## Criterios cumplidos

- equivalencia cientifica exacta con el hold-out de referencia
- mismos parametros efectivos
- mismas variables
- mismo split efectivo
- misma politica de nulos
- TXT moderno
- JSON moderno
- registro unico en `ExperimentTracker`
- registro unico en `ModelRegistry`
- sin colision de artefactos
- `InferenceEngine` usando rutas `ACTIVE_*`

## Estado actual derivado

- `TrainingPipeline v2` es el pipeline oficial de entrenamiento
- `XGBoost` queda integrado y validado en la ruta oficial
- los modulos legacy ya no forman parte de la arquitectura activa y fueron archivados en `legacy/`
