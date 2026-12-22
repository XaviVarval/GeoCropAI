# Legacy Modules

Fecha de migracion inicial: 2026-07-12
Actualizado: 2026-07-14

## Proposito

`legacy/` conserva modulos historicos retirados de `src/` para referencia,
auditoria y reproduccion acotada de versiones antiguas del framework.

Legacy no forma parte del runtime activo.

## Modulos archivados

Training:

* `legacy/training/pipeline.py`
* `legacy/training/evaluation.py`
* `legacy/training/threshold.py`
* `legacy/training/plots.py`
* `legacy/training/report.py`
* `legacy/training/dataset.py`

Inference:

* `legacy/inference/predictor.py`

Vectorization:

* `legacy/vectorization/prediction_vectorizer_v1.py`

## Reemplazos modernos

| Legacy | Ruta moderna |
| --- | --- |
| `legacy/training/pipeline.py` | `src/training_pipeline.py` |
| `legacy/training/evaluation.py` | `src/evaluation_engine.py` |
| `legacy/training/threshold.py` | `src/threshold_optimizer.py` |
| `legacy/training/plots.py` | `src/training_plot_engine.py` |
| `legacy/training/report.py` | `src/training_report_engine.py` |
| `legacy/training/dataset.py` | `src/dataset_loader.py` |
| `legacy/inference/predictor.py` | `src/inference_engine.py` |
| `legacy/vectorization/prediction_vectorizer_v1.py` | `src/prediction_vectorizer_v2.py` via `OperationalPipeline` |

## Estado de V1

`PredictionVectorizer` V1 fue archivado en:

```text
legacy/vectorization/prediction_vectorizer_v1.py
```

V1 se conserva como referencia historica y para pruebas de caracterizacion. No
es fallback operacional y no debe usarse como ruta activa por defecto.

El runtime operacional vigente es:

```text
VECTORIZER_RUNTIME = "v2"
```

## Politica

* No usar modulos legacy como API publica.
* No importar legacy desde codigo moderno para runtime activo.
* No extender legacy con nuevas funcionalidades.
* No modificar legacy salvo correccion historica estrictamente necesaria.
* No reactivar V1 como fallback silencioso.

## Consulta de versiones antiguas

Para revisar comportamientos previos:

1. consultar este directorio y la documentacion historica del proyecto;
2. revisar `docs/V1_LEGACY_ARCHIVE.md`;
3. revisar cierres de Sprint 4 y Sprint 5;
4. revisar auditorias en `docs/`;
5. usar el historial del repositorio cuando se necesite contexto adicional.

## Advertencia

Estos modulos se conservan para trazabilidad. Cualquier recuperacion operacional
de una ruta legacy requeriria una decision formal, nueva validacion y cambios
documentados.
