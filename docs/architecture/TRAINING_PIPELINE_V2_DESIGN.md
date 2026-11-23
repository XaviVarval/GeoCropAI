# Training Pipeline v2 Design

## Estado del documento

Este documento queda como registro de diseño de la migracion ya completada.

## Resultado final

`TrainingPipeline v2` ya es el pipeline oficial de entrenamiento.

Ruta oficial:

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

## Componentes oficiales

- `src/training_pipeline.py`
- `src/dataset_loader.py`
- `src/model_factory.py`
- `src/trainer.py`
- `src/evaluation_engine.py`
- `src/threshold_optimizer.py`
- `src/training_plot_engine.py`
- `src/training_report_engine.py`
- `src/experiment_tracker.py`
- `src/model_registry.py`

## Requisitos logrados

- misma logica de split y orden de variables
- misma politica de nulos
- optimizacion de threshold por `F1`
- persistencia explicita de threshold y tabla
- registro final unico en tracker y registry
- reportes TXT y JSON modernos
- compatibilidad de artefactos operacionales

## Estado científico validado

- `XGBoost` integrado y validado
- `f1 = 0.9183553597650514`
- `roc_auc = 0.9899257912991406`
- `pr_auc = 0.9728539851082013`
- `threshold = 0.37`
- baseline de certificacion vigente: `78 passed, 1 warning`

## Módulos legacy

Los modulos legacy ya no deben considerarse parte del diseño activo.

Fueron archivados en:

- `legacy/training/`
- `legacy/inference/`

## Próximo paso técnico

La siguiente fase ya no es modernizar entrenamiento, sino refactorizar el pipeline geoespacial alrededor de `PredictionVectorizer`.
