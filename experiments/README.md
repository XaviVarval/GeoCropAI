# Experimentos vigentes

Esta carpeta contiene experimentación y validación científica que se conserva
fuera del runtime web.

## Código vigente

| Ruta | Estado | Uso |
| --- | --- | --- |
| `active/xgboost_cross_validation.py` | Investigación activa | Revisa estabilidad de XGBoost mediante validación cruzada. |
| `active/xgboost_shap_analysis.py` | Investigación activa | Interpreta el modelo XGBoost con SHAP. |
| `validation/xgboost_experiment.py` | Referencia de validación | Valida el pipeline de entrenamiento CLI con un holdout independiente. |

Ejecutar desde la raíz:

```bash
python experiments/active/xgboost_cross_validation.py
python experiments/active/xgboost_shap_analysis.py
python experiments/validation/xgboost_experiment.py
```

Las dependencias de cada script y los artefactos esperados están documentados
en el índice histórico conservado en
[`legacy/experiments/README_2026-07.md`](../legacy/experiments/README_2026-07.md).
El antiguo experimento Random Forest está en
[`legacy/experiments/historical/`](../legacy/experiments/historical/) y no es
la ruta vigente de entrenamiento.

No ejecutar estos análisis automáticamente en producción ni usarlos para
reemplazar `src/training_pipeline.py`.
