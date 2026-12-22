# Auditoría de reutilización del baseline — 2026-12-13

## Alcance

Inspección de solo lectura de entrenamiento, contratos de features y validación para decidir dónde puede apoyarse el módulo espectral. El árbol `main` ya tenía cambios locales antes de esta revisión; no se alteró el código operacional. El inventario de commits, dependencias y estado de las pruebas se completará antes de proponer integrar componentes.

## Contratos actuales

- La integración GEE operacional genera `cerezo_sentinel2_50_v1` y `cerezo_sentinel2_sentinel1_60_v1`. La construcción y orden están en [`src/data/gee_common.py`](../../src/data/gee_common.py:22) y `:192`.
- Esos contratos representan variables temporales para cerezo. No describen muestras espectrales hiperespectrales ni sus unidades; no adaptar los CSV Cannabis a 50/60 columnas.
- El entrenamiento multiclase admite cadenas de contrato y columnas numéricas sin comprobar estrictamente que correspondan a las features GEE esperadas: [`src/models/multiclass.py`](../../src/models/multiclass.py:99) y `:156`. Las pruebas usan además `gee_50_v1` (`tests/test_multiclass_training.py:47`), distinto del identificador de contrato operacional. No copiar esa ambigüedad al nuevo módulo: sus contratos deben validar identidad, orden, forma y unidades.

## Particiones y riesgo de fuga

- Multiclase divide por `polygon_id` y conserva grupos entre particiones; su código comprueba solapamiento de grupos y pliegues: [`src/models/multiclass.py`](../../src/models/multiclass.py:27), `:170`.
- El flujo binario usa grupos cuando el campo `polygon_id` existe; si falta, cae a una división por filas y advierte que la métrica puede ser optimista: [`src/models/train.py`](../../src/models/train.py:200).
- El entrenamiento ad hoc de catastro divide filas sin agrupar: [`src/api/routes/upload.py`](../../src/api/routes/upload.py:251).
- Para la biblioteca de Colombia hay ocho firmas por grupo variedad-planta. Para Matros son tres hojas técnicas por grupo cultivar-suelo-planta, con IDs reutilizados entre suelos. Un split aleatorio por fila filtraría la identidad de la planta y la campaña al test. Adaptar conceptualmente el helper por grupos para usar claves biológicas; no importar `polygon_id` como supuesto del dominio.
- Para imagen, agrupar parcelas no garantiza independencia espacial si hay parcelas contiguas. La unidad de exclusión debe corresponder al objetivo de generalización acordado en P0.

## Reutilización posible (a confirmar al implementar)

- Reutilizar utilidades de features GEE sólo como referencia de validación/orden, no sus contratos de 50/60.
- Reutilizar el helper de particiones agrupadas como base si admite un identificador biológico general sin dependencia conceptual de parcelas.
- Evaluar el uso de `ExperimentTracker`/MLflow existentes para registrar parámetros y resultados. Verificar aislamiento de nombres, artefactos y metadatos antes de escribir en registros compartidos.
- No crear otro modelo Registry/experiment framework hasta confirmar las capacidades y límites del actual.

## Pruebas existentes relevantes

Las dependencias declaradas incluyen NumPy, pandas, scikit-learn, XGBoost, CatBoost, LightGBM, librerías geoespaciales, Earth Engine y pytest (`requirements.txt:11,21,35,61`). El auditor CSV nuevo importa sólo biblioteca estándar. El estado real y la ejecución inicial están en [`BASELINE_TESTS_2026-12-13.md`](BASELINE_TESTS_2026-12-13.md).

Tests existentes útiles como caracterización: `tests/test_gee_sentinel1_profile.py:43` comprueba orden/nombres 50/60; `tests/test_portable_multiclass_profiles.py:43` cubre intercambio de perfiles; `tests/test_multiclass_training.py:77` cubre partición/pliegues por polígono; `tests/test_auto_tuning.py:132` comprueba ajuste/calibración/test; `tests/test_preprocessing.py:21` cubre índices y normalización. El primero no reemplaza una prueba de contrato estricta porque hay identificadores divergentes en otro test. Para Cannabis hacen falta tests nuevos que bloqueen columnas faltantes/extra, orden incorrecto, unidades incompatibles y cruces del mismo grupo planta.

El entorno comprobado es Python 3.14 con dependencias incompletas frente a `requirements.txt`. Se ejecutó una suite aislada con la API de base de datos excluida; el conteo, límites y fallos están en [`BASELINE_TESTS_2026-12-13.md`](BASELINE_TESTS_2026-12-13.md).

## Conclusión

La plataforma ya tiene capacidades útiles de entrenamiento, seguimiento y partición por grupos, pero los contratos operacionales son de cerezo y las claves espaciales no equivalen a unidades vegetales. El nuevo módulo requiere contratos propios y una abstracción de grupo biológico, conectada mediante una interfaz/adaptador explícito. Mantener las bibliotecas y experimentos dentro de `experiments/spectral/`; no alterar el baseline para hacerlos encajar.

## Pendientes

- Confirmar versiones/dependencias y disponibilidad del entorno Python antes de ejecutar las pruebas existentes.
- Revisar las implementaciones completas de tracking/registry y la batería exacta de tests antes de decidir reutilización.
- Cerrar objetivo/unidad P0 y el esquema de grupo correspondiente a cada evaluación.
