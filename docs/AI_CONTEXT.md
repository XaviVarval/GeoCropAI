# GeoCropAI - Contexto para agentes (framework Python/CLI)

Fecha: 2026-11-25

> La plataforma web vigente es GeoCrop Studio. Este documento cubre el
> subsistema Python/CLI y continuidad técnica; para estado y arquitectura de
> todo el producto, usar primero [PROJECT_MAP.md](PROJECT_MAP.md) y
> [PROJECT_STATUS.md](PROJECT_STATUS.md).

## Uso

Este documento resume el estado real del proyecto para futuros chats o agentes.
Usarlo junto con:

* `docs/PROJECT_STATUS.md`;
* `docs/ROADMAP.md`;
* `docs/FUNCTIONAL_MAP.md`;
* `docs/V1_LEGACY_ARCHIVE.md`;
* `docs/SPRINT_5_CLOSURE.md`.

## Protocolo de continuidad: grafo + Obsidian

Este proyecto mantiene un contexto vivo para que los siguientes chats y agentes
puedan retomar el trabajo sin volver a cargar todo el repositorio:

1. Leer primero este archivo y `docs/CONTEXT_GRAPH.md`.
2. Consultar `tasks/plan.md` y `tasks/todo.md` solo para el trabajo pendiente.
3. Mantener actualizado el grafo fuente compacto en `docs/CONTEXT_GRAPH.md`.
4. Registrar cada ciclo significativo en la bóveda
   `Bóveda GeocropAI/00 - Contexto vivo GeoCropAI.md`.
5. Cuando haya cambios estructurales, regenerar `graphify-out/` con `graphify`.
   Actualizar directamente las notas fuente de Obsidian relevantes. No repetir
   una exportación integral de la bóveda mientras las notas generadas no estén
   excluidas: esa exportación previa superó ocho minutos y contiene decenas de
   miles de archivos.

El grafo y la nota de Obsidian son índices de continuidad, no una copia del
código. Deben contener decisiones, estado, riesgos y próximos pasos; los
detalles de implementación permanecen en el repositorio y en los documentos
fuente enlazados.

## Cambio vigente del Studio — 2026-11-25

- TESSERA v1.1/dClimate 2024 permite dataset binario o multiclase; el objetivo
  multiclase es `especie_original` y `clase` sigue siendo CEREZO=1/resto=0.
- La preparación de predicción TESSERA acepta modelos multiclase y parte de
  un GeoTIFF Sentinel-2 + Sentinel-1 de 60 bandas. Requiere consentimiento
  por operación para consultar bloques geográficos públicos.
- Los entrenamientos activos tienen cancelación desde Studio. El ajuste corre
  en un proceso hijo; la API supervisa y registra `cancelling`/`cancelled`,
  sin publicar checkpoints incompletos.
- El visor evita descargas GeoJSON duplicadas y libera cachés al cambiar de
  proyecto. Persisten límites de rendimiento con capas vectoriales grandes;
  las prioridades y cifras están en `docs/quality/PERFORMANCE_REVIEW_2026-11-25.md`.
- `graphify-out/` y las notas generadas de `Bóveda GeocropAI/` son artefactos
  locales ignorados por Git. La nota `00 - Contexto vivo GeoCropAI.md`, este
  archivo, `docs/CONTEXT_GRAPH.md` y las guías son el contexto transportable
  al remoto.

## Estado operacional actual

GeoCrop Studio exporta el composite Cerezo de 50 bandas a Drive con preferencia
`automatic` (Earth Engine decide si divide en teselas) o `single_file` (solicita
un COG único, sujeto a límites). El usuario descarga el TIFF o todas las
teselas; para estas últimas crea un ZIP y lo sube como mosaico. El sistema no
descarga automáticamente desde Drive ni genera el ZIP.

### GeoCrop Studio al 2026-11-16

- Los modelos importados aceptan `.zip` portable y `.pkl` GeoCropAI de
  confianza. La conversión `.pkl` corre en `model-importer`, sin red y sin
  montar datos, modelos ni secretos; la API guarda únicamente el ZIP validado.
- La predicción libera su transacción inicial antes del cálculo y confirma la
  señal de cancelación en el job. El procesamiento consulta esa señal en puntos
  seguros y limpia los archivos parciales al cancelar.
- Existe borrado de predicciones terminadas con sus salidas. El registro y las
  capas de entrada se mantienen independientes.
- En el proyecto Cannabis (17) se limpiaron 10 predicciones, 3 experimentos y
  13 jobs; se conservaron 4 datasets y 3 GeoTIFF fuente. No hay trabajos
  activos. La eliminación de esos 3 TIFF quedó pendiente de aprobación
  específica porque son entradas originales.
- Verificación: compilación React, Python y Compose; importación directa y
  predicción de prueba con RF sintético de 50 variables; cancelación con bloqueo
  de fila (respuesta en 0,04 s); borrado sintético conservando el TIFF fuente.
  Los artefactos de prueba se borraron.

### Verificación de seguridad y runtime — 2026-11-20

- Suite aislada: 465 passed, 3 xfailed, 0 failed; se excluyeron tests legacy y
  `tests/test_api.py` (requiere DB de integración sembrada). `pip-audit` y
  `npm audit` sin vulnerabilidades conocidas; `pip check` correcto.
- Dependencias actualizadas en Docker: Vite 6.4.6, Pillow 13.0.0, Streamlit
  1.67.0, cryptography 50.0.2, MLflow 3.18.0 y xgboost-cpu 3.2.0. MLflow AI
  Gateway está deshabilitado. Las imágenes Python bajaron de 4,94 GB a 3,81 GB.
- API, web, dashboard, MLflow y DB saludables; el importador está activo. MLflow
  migró su SQLite con backup verificado. No había trabajos activos.
- La prueba sintética chunked de 201 MiB fue rechazada con 413 al límite
  genérico de 200 MiB. Los límites TIFF/ZIP son 3/2 GiB.
- GEE OAuth aparece configurado para `teledeteccion-497716`; una inspección nueva
  de `CEREZO_2022_MAULE_CC` respondió HTTP 200. No se probó exportación a Drive
  ni acceso al asset `OHIGGINS_2024`. No se ejecutó una predicción con entradas
  científicas para medir desempeño ni un pentest externo.

GeoCropAI opera con V2 como unica ruta operacional activa.

* Sprint 5 esta cerrado.
* `VECTORIZER_RUNTIME = "v2"` es el runtime vigente.
* `PredictionVectorizerV2` es la ruta activa de vectorizacion.
* `PredictionVectorizer` V1 fue archivado en
  `legacy/vectorization/prediction_vectorizer_v1.py`.
* V1 no es fallback operacional.
* Si alguien configura `v1`, `OperationalPipeline` debe fallar temprano.

## Entry points oficiales

* `train.py`: entrenamiento.
* `run_inference.py`: inferencia raster.
* `run_operational_pipeline.py`: pipeline operacional end-to-end.
* `build_dataset.py`: construccion de dataset.
* `build_prediction_stack.py`: construccion de stack raster.
* `spatial_validation.py`: validacion espacial.

Wrappers historicos, archivados físicamente:

* `legacy/entrypoints/predict.py`: deprecated hacia `run_inference.py`.
* `legacy/entrypoints/prediction_vectorizer.py`: histórico; no usar como ruta activa.

## Arquitectura operacional

```text
run_operational_pipeline.py
-> GeoCropAI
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

## Modulos centrales

Core:

* `src/geocropai.py`
* `src/training_pipeline.py`
* `src/inference_engine.py`
* `src/operational_pipeline.py`
* `src/prediction_vectorizer_v2.py`

GIS:

* `src/spatial_processing_engine.py`
* `src/geometry_metrics_engine.py`
* `src/polygon_quality_engine.py`
* `src/export_engine.py`
* `src/reporting_engine.py`

Training/ML:

* `src/dataset_loader.py`
* `src/model_factory.py`
* `src/trainer.py`
* `src/evaluation_engine.py`
* `src/threshold_optimizer.py`
* `src/training_plot_engine.py`
* `src/training_report_engine.py`
* `src/experiment_tracker.py`
* `src/model_registry.py`

Compatibilidad historica:

* `src/prediction_vectorizer.py`: shim hacia V1 legacy.
* `legacy/vectorization/prediction_vectorizer_v1.py`: V1 archivado.

## ML certificado

* Algoritmo certificado: `XGBoost`.
* Algoritmo adicional soportado: `RandomForest`.
* `f1 = 0.9183553597650514`.
* `roc_auc = 0.9899257912991406`.
* `pr_auc = 0.9728539851082013`.
* `threshold = 0.37`.

No declarar `LightGBM`, `CatBoost`, Sentinel-1, DEM, API, Docker ni dashboard
como implementados.

## Documentos fuente de verdad

* Estado actual: `docs/PROJECT_STATUS.md`.
* Inventario de la raíz: `docs/ROOT_INVENTORY.md`.
* Índice documental: `docs/README.md`.
* Roadmap: `docs/ROADMAP.md`.
* Arquitectura: `docs/ARCHITECTURE.md`.
* Mapa funcional: `docs/FUNCTIONAL_MAP.md`.
* Archivo V1: `docs/V1_LEGACY_ARCHIVE.md`.
* Cierre Sprint 5: `docs/SPRINT_5_CLOSURE.md`.
* Baseline ML: `docs/BASELINE_v3.0.md`.

## Próximos pasos plausibles

* Mantener el paquete `legacy/` hasta desacoplar y validar por separado las
  pruebas de caracterización/shadow y el shim de compatibilidad.
* Completar una guía breve del flujo vigente de GeoCrop Studio.
* Mantener identificados como históricos los reportes y rutas superados;
  consultar el inventario antes de nuevas reorganizaciones.

## Integración GEE del Studio

GeoCrop Studio expone conexión Earth Engine por usuario/proyecto, inspección de
assets, generación de CSV y exportación asíncrona del composite Sentinel-2 de
50 bandas al Drive de la cuenta autorizada. Las imágenes grandes no se bajan
por el navegador. Consulta [PROJECT_MAP.md](PROJECT_MAP.md) y la
[guía GEE/Google Cloud](guides/GEE_GOOGLE_CLOUD_SETUP.md) para el flujo vigente;
no tomes notas históricas de credenciales como configuración actual.

### Calidad de datos y modelos del Studio al 2026-11-18

Esta evaluación corresponde a los modelos/datasets de GeoCrop Studio y usa
validación agrupada cuando existe `polygon_id`. No sustituye ni se compara
directamente con el baseline certificado del pipeline Python/CLI, que tiene
su propio dataset y protocolo documentado arriba.

En una revisión posterior del mismo día se inspeccionó el CSV real y sus
modelos, con detalles en [la auditoría de cerezo](../tasks/cherry-dataset-audit-2026-11-18.md).
El ajuste reserva ahora las muestras del umbral antes de seleccionar los
hiperparámetros, valida la composición de cada pliegue agrupado y conserva el
estimador nativo de CatBoost. La búsqueda LightGBM habilita el subsampling y
se registran los parámetros efectivos. Los reportes nuevos desglosan errores
por etiqueta original; la gráfica precisión-recall corrige los ejes, incluso
al visualizar reportes históricos del formato v1. El motor operacional
descarta NoData, no finitos y `-9999`, y rechaza bandas requeridas ambiguas.

Posteriormente se compararon tres políticas de limpieza sobre los mismos
pliegues agrupados: original, exclusión de vectores de clases opuestas en el
entrenamiento y esa exclusión más deduplicación por parcela. El F1 medio fue
0,7818, 0,7829 y 0,7814, respectivamente; no se concluye una mejora sólida.
Se guardó una copia experimental con 14 filas conflictivas en cuarentena y un
manifiesto de procedencia en
`data/processed/cherry-cleaning-2026-11-18/`. El original no se modificó. La
reserva previa ya se observó en experimentos anteriores y la validación de
territorio requiere referencias independientes.

- La UI permite descargar el CSV de un dataset por una ruta autenticada y
  limitada al proyecto. En el listado, el conteo de predictores excluye
  `polygon_id` y metadata GEE; se muestran grupos de parcela cuando existen y
  perfil parcial al llegar al límite de 200.000 filas.
- Antes del muestreo, GEE valida que los polígonos tengan etiqueta y que la
  clase positiva exista. Se guarda el conteo de etiquetas del asset en los
  metadatos para poder contrastarlo con el CSV descargado.
- El pipeline vigente de GeoCrop Studio mantiene 50 variables Sentinel-2 y
  usa separación por `polygon_id` en holdout, tuning y calibración cuando el
  CSV lo contiene. Los CSV antiguos sin ese ID permanecen utilizables, pero sus
  métricas de split por fila pueden ser optimistas.
- El F1 histórico cercano a 0,92 y el F1 agrupado de 0,78–0,79 no se deben
  comparar como si midieran el mismo protocolo. Los scripts históricos
  dividían por fila y no retenían `polygon_id`; esto puede filtrar información
  de la misma parcela entre train y test. También cambió la máscara de nubes
  (QA60 histórica frente a SCL actual), así que la fuga no es la única causa
  posible del cambio.
- No se retocaron umbrales ni se eligió otro modelo para elevar la métrica. Para
  mejorar detección en mapa hay que añadir negativos difíciles verificados y
  medir sobre polígonos/zonas independientes. Ver
  [hoja de ruta de calidad](../tasks/cherry-detection-quality-roadmap.md).
- La build web y la compilación sintáctica Python pasaron; las imágenes Docker
  de web y API se reconstruyeron y los dos servicios quedaron saludables. La
  descarga autenticada no se verificó mediante un clic de navegador, ni se
  ejecutó una evaluación de campo independiente.

## Reglas

* No reactivar V1 como fallback silencioso.
* No presentar experimentos como runtime oficial.
* No cambiar metricas certificadas sin nueva validacion.
* No modificar modelos, thresholds ni artefactos validados sin plan formal.
* No mover documentos historicos sin actualizar indices y referencias.
