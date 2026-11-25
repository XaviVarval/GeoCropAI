# GeoCropAI - Roadmap

## GeoCrop Studio — prioridades al 2026-11-25

1. Medir el visor con las nueve capas vectoriales visibles del proyecto 17;
   servir geometrías grandes por extensión visible, conservando descarga
   completa y atributos. Ver `quality/PERFORMANCE_REVIEW_2026-11-25.md`.
2. Registrar duración y memoria por etapa de predicción. Evaluar
   vectorización diferida solo tras comprobar equivalencia espacial.
3. Reducir la memoria del índice de muestras TESSERA mediante SQLite temporal
   o clasificación externa con las mismas reglas de deduplicación.
4. Migrar entrenamiento y predicción a workers durables. La preparación
   TESSERA ya tiene un worker aislado, pero su cola aún no es durable.
5. Validar modelos TESSERA multiclase con polígonos y zonas independientes
   antes de interpretar sus métricas como calidad de detección real.

Los sprints siguientes documentan el framework CLI histórico y conservan sus
resultados originales.

Ultima actualizacion: 2026-07-14

## Sprint 3.5

Estado: `CLOSED`

Entregables consolidados:

* `TrainingPipeline v2`.
* `DatasetLoader`.
* `ModelFactory`.
* `Trainer`.
* `ThresholdOptimizer`.
* `TrainingPlotEngine`.
* `TrainingReportEngine`.
* `ExperimentTracker`.
* `ModelRegistry`.
* `InferenceEngine`.
* `OperationalPipeline`.
* `XGBoost` validado.
* Reorganizacion de legacy y experimentos.
* Baseline `v3.0 RC1`.

## Sprint 4

Estado: `COMPLETED`

Objetivo cerrado:

* refactorizar el pipeline geoespacial;
* extraer engines dedicados;
* implementar `PredictionVectorizerV2`;
* preservar contratos operacionales;
* validar compatibilidad V1/V2;
* hacer cutover reversible a V2.

Entregables completados:

* `SpatialProcessingEngine`.
* `GeometryMetricsEngine`.
* `PolygonQualityEngine`.
* `ExportEngine`.
* `ReportingEngine`.
* `PredictionVectorizerV2`.
* Selector reversible del runtime.
* Adapter operacional V2.
* Shadow validation runner.
* Default operacional `VECTORIZER_RUNTIME = "v2"`.
* Fallback inmediato a `v1`.

Validacion de cierre:

* A/B por fases compatible.
* Shadow validation compatible.
* Suite completa verde: `242 passed`, `3 xfailed`, `778 warnings`.

## Sprint 5

Estado: `COMPLETED`

Objetivo cerrado:

* estabilizar el estado post-cutover con V2 como default;
* observar estabilidad operacional con corridas reales;
* revisar outputs GIS, summary y reporting reales;
* ejecutar el archivado controlado de V1.

Entregables completados:

* monitoreo de corridas operacionales reales;
* revision de GeoPackage, Shapefile, GeoJSON, TXT y JSON;
* revision de conteos, summaries y errores;
* criterios de incidentes post-cutover;
* `V1_LEGACY_ARCHIVE.md`;
* `SPRINT_5_CLOSURE.md`;
* archivado de V1 en `legacy/vectorization/prediction_vectorizer_v1.py`;
* retiro de V1 del runtime operacional activo;
* V2 como unica ruta operacional activa.

Estado de V1:

* V1 fue archivado en `legacy/`.
* V1 ya no es fallback operativo.
* `v1` falla temprano si se intenta configurar como runtime activo.

## Etapa posterior - Limpieza y consolidacion

Estado: `IN_PROGRESS`

Objetivo:

* estabilizacion ligera post-migracion;
* limpieza documental gradual;
* consolidacion de tests historicos;
* mejoras no criticas sobre V2.

Avance documental:

* archivo documental consolidado en la única carpeta `legacy/`;
* documentos historicos organizados en `legacy/documentation/history/`;
* fuentes activas mantenidas visibles en `docs/`;
* inventario de la raíz y el indice documental actualizados.

## Mejoras futuras

Estas iniciativas quedan fuera de Sprint 4 y deben planificarse por separado:

* limpieza tecnica post-migracion;
* benchmarks masivos;
* nuevas capacidades GIS;
* `LightGBM`;
* `CatBoost`;
* Sentinel-1;
* DEM;
* validacion espacial por predios;
* `Context Engine`;
* `Decision Engine`;
* `Temporal Engine`;
* API;
* Docker;
* dashboard.

## Criterios de avance

* no romper metricas ML certificadas;
* no cambiar modelos ni thresholds sin migracion documentada;
* mantener V2 como unica ruta operacional activa;
* mantener verde la suite automatizada;
* no reactivar V1 como fallback silencioso.
