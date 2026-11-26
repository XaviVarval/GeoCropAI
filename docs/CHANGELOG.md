# Changelog

## 2026-11-26 — Cobertura completa y filtros de capas grandes

- El visor conserva la cobertura completa de vectores grandes con un resumen
  rasterizado transparente y carga las geometrías detalladas por ventana para
  inspección. Los filtros de etiqueta y las clases multiclase se reflejan en
  toda la cobertura, incluso cuando una categoría no está en la muestra visible.
- Se añadieron teselas XYZ con lectura acotada por ventana para visualizar
  GeoTIFF grandes y cachés derivadas para los resúmenes vectoriales.
- Se corrigió la consulta al inspector de la capa seleccionada: puede obtener
  atributos y controles de filtro sin activar la capa, y usa metadatos para
  completar las categorías disponibles.
- La revisión de rendimiento conserva mediciones, límites, verificación en la
  interfaz y trabajo pendiente: `quality/PERFORMANCE_REVIEW_2026-11-25.md`.

## 2026-11-25 — Vista espacial e instrumentación

- El mapa carga por extensión las capas grandes de predicción usando un índice
  temporal en disco; informa preparación y solicita acercar cuando supera los
  límites de respuesta. El archivo original sigue siendo descargable.
- Reducida la memoria usada para identificar duplicados TESSERA conservando
  el comportamiento binario y multiclase; se añadieron pruebas de equivalencia.
- Se registran tiempos de lectura, modelo, vectorización, escritura y fases
  principales de entrenamiento. Se documentaron mediciones y limitaciones.

## 2026-11-25 — Rendimiento de capas grandes

- Compresión de GeoJSON en el proxy y carga diferida de la referencia de
  evaluación hasta abrir la sección correspondiente.
- Las nuevas predicciones presentan primero sus rasteres cuando los polígonos
  son muy numerosos; el usuario puede activar la capa vectorial desde Capas.
  La selección de capas previa se conserva.
- Mediciones y límites en `docs/quality/PERFORMANCE_REVIEW_2026-11-25.md`.

## 2026-11-25 — Nombres de datasets y visibilidad del mapa

- Los datasets pueden renombrarse desde el flujo de entrenamiento. La API actualiza
  solo el nombre de presentación en el proyecto; el CSV, su identificador y los
  experimentos asociados siguen intactos.
- El visor guarda las capas visibles por usuario y proyecto en el navegador y
  restaura esa selección al recargar. Las capas nuevas mantienen su visibilidad
  inicial; el cambio de proyecto ya no reutiliza capas cargadas por una respuesta
  tardía del proyecto anterior.
- Se añadieron pruebas de validación y alcance del cambio de nombre; la SPA
  compila con TypeScript y Vite.

## 2026-11-25 — TESSERA multiclase y rendimiento del visor

- El entrenamiento ahora ofrece **Cancelar** en cada experimento activo. La API
  ejecuta el ajuste en un proceso aislado y detiene ese proceso al cancelar,
  incluso durante un `fit` prolongado; el estado pasa por `cancelling` hasta
  `cancelled`, sin publicar un modelo parcial.
- Los datasets TESSERA pueden conservar cada `especie_original` como clase;
  `clase` conserva su significado auxiliar binario. El entrenamiento multiclase
  y la preparación del TIFF aceptan el mismo contrato de 128 o 188 variables.
- El zoom con rueda del mapa tiene pasos más graduales. El visor evita descargas
  simultáneas duplicadas de GeoJSON, conserva la memoización de capas al
  seleccionar entidades y libera capas/previews al cambiar de proyecto.
- Se registraron mediciones de capas y prioridades de optimización en
  `docs/quality/PERFORMANCE_REVIEW_2026-11-25.md`; no se atribuye una mejora
  porcentual sin una traza representativa del navegador.
- Se actualizaron el estado, el mapa del proyecto, el grafo de contexto y la
  nota de continuidad Obsidian; Graphify se regeneró localmente.

## 2026-11-24 — Integración TESSERA en GeoCrop Studio

- Incluida `libexpat1` en el worker para que las dependencias nativas de
  TESSERA y raster puedan cargar `libexpat.so.1` durante la generación del CSV.
- La creación TESSERA valida en GEE que existan etiquetas positivas y negativas
  antes de consultar embeddings; si el filtrado elimina una clase, el error
  expone conteos por clase y motivo para orientar la corrección de la fuente.
- Separados el máximo de cada lote CSV de Earth Engine (32 MiB) y el máximo
  acumulado local (256 MiB por defecto). El tope acumulado anterior de 32 MiB
  impedía completar datasets válidos descargados en varios lotes; ahora se
  configura con `GEOCROPAI_MAX_GEE_DATASET_DOWNLOAD_BYTES`.
- Integrada la preparación TESSERA v1.1/dClimate 2024 desde Predicción raster, optativa y con consentimiento por operación para consultar los bloques públicos necesarios. Las coordenadas se procesan localmente; las solicitudes HTTP pueden revelar la zona consultada.
- Añadido el worker Docker privado Python 3.12, progreso y cancelación; el TIFF preparado se registra como una capa y la predicción sigue siendo una acción separada.
- Añadida la creación de datasets TESSERA 128 y combinado 188 desde polígonos etiquetados de GEE, con limpieza de puntos duplicados/compartidos y entrenamiento binario por parcela.
- Los modelos TESSERA entrenados en GeoCrop ahora conservan su contrato de variables y pueden preparar su raster de inferencia sin exportarlos primero a ZIP portable.
- Conservados los perfiles Sentinel de 50 y 60 bandas como flujos predeterminados; actualizada la documentación del piloto y de la CLI de respaldo.

## 2026-11-19 — Archivo raíz

- Se consolidó todo el material histórico en una única carpeta física `legacy/`:
  código V1, backups, cachés, auditorías, historiales, manuales antiguos,
  experimentos retirados y directorios vacíos heredados. No se eliminaron datos.
- Se archivaron manuales y auditorías antiguas, historial de sprints y el
  experimento histórico de Random Forest; los índices actuales enlazan a sus
  nuevos destinos.
- Compose monta `./legacy` para compatibilidad y lee checkpoints archivados
  solo como semilla de volúmenes vacíos. Docker excluye el archivo, secretos y
  datos locales del contexto de la imagen.
- Se creó `docs/ROOT_INVENTORY.md` para clasificar todos los elementos de primer
  nivel y se actualizaron README, mapas, índices y la nota de continuidad.

## 2026-11-13 — Mapa del proyecto y conexión GEE

### Added

- `docs/PROJECT_MAP.md` identifica la SPA/API actual, CLI, framework
  vendorizado, datos y archivo.
- `docs/guides/GEE_GOOGLE_CLOUD_SETUP.md` documenta Earth Engine, OAuth por
  usuario, URI de retorno, test users y diagnóstico.

### Reorganized

- Wrappers deprecated, logs de build, nota de comprobación GEE y changelog
  anterior se trasladaron a ubicaciones identificadas dentro de `legacy/`.
- El README y la guía técnica anteriores, los instaladores Windows y los
  scripts de backup/restore ligados al esquema `parcelas` también se archivaron
  sin borrarlos; la raíz ahora describe GeoCrop Studio.
- El índice documental distingue GeoCrop Studio del framework CLI descrito por
  documentos anteriores.

## Unreleased

### Security and reliability — 2026-11-20

- Se eliminaron claves/passwords débiles de Compose y ahora `API_KEY` y
  `POSTGRES_PASSWORD` son obligatorios. API y dashboard quedan enlazados a
  loopback; el bind de la web también usa loopback por defecto.
- Se limitaron cuerpos ASGI contando bytes del stream incluso cuando falta
  `Content-Length`; se añadieron rate limits de autenticación, verificación
  scrypt acotada, cabeceras de seguridad, gzip y caché de assets versionados.
- ZIPs de shapefile ahora se extraen por streaming con límite de tamaño
  expandido y miembros; se retiró la carga directa de pickle desde la API y los
  tokens ya no aparecen en URLs de capas.
- Streamlit queda fijado a loopback porque no tiene login propio y conoce la
  API key. La web no debe exponerse sin proxy TLS autenticado.
- La imagen web usa `npm ci` con lockfile y CORS acepta `PATCH`, requerido por
  operaciones de edición de capas/usuarios.
- Al arrancar la API se reconcilian predicciones locales interrumpidas y se
  limpian sus salidas parciales en rutas validadas.
- Rutas de lectura con SQLAlchemy síncrono se movieron al threadpool de FastAPI.
- Se documentaron requisitos, alineación ISO/NIST/OWASP, auditoría de seguridad,
  calidad/rendimiento y procedimientos operacionales.
- La carga de enriquecimiento se guarda en spool temporal y limita a un job
  activo por proceso; los jobs activos no se pueden eliminar hasta terminalizar.
- Se corrigió el endpoint legacy de enriquecimiento, que podía fallar por una
  lista de nombres no inicializada; ahora valida y normaliza los nombres antes
  de escribirlos al spool temporal.
- Se completó el despliegue local después de validar que no hubiera trabajos
  activos y respaldar PostgreSQL, `app_data`, `app_models` y MLflow en
  `legacy/backups/deployments/pre-runtime-rebuild-2026-11-20/`. Se generó una
  API key nueva; el password de PostgreSQL se verificó contra el volumen y se
  conservó sin rotación. `.env` quedó con permisos 0600. Los servicios
  principales pasan sus healthchecks y los puertos host están en loopback.
- El escaneo CVE en línea sigue pendiente por falta de DNS/conectividad.

### Added

- La evaluación espacial explica qué compara y permite evaluar cerezo frente a
  todas las demás etiquetas no vacías de un campo como `ESPECIE`. Los errores
  por etiqueta ausente muestran los valores disponibles; las evaluaciones
  finalizadas se pueden quitar del historial sin borrar sus predicciones.
- Herramientas cartográficas operativas: medición geodésica aproximada,
  selección de entidades vectoriales con atributos y reordenamiento de capas
  por arrastre manteniendo los botones de flecha.
- El nombre visible de cada capa se puede editar desde su inspector. El cambio
  se guarda en el proyecto y conserva intactos el archivo fuente y sus datos.

- La generación de CSV de entrenamiento desde GEE conserva `polygon_id`; el
  entrenamiento, la validación cruzada y la calibración separan muestras por
  parcela para reducir fuga entre puntos vecinos de la misma unidad etiquetada.
- El reporte indica el protocolo de validación y advierte cuando un CSV antiguo
  no contiene identificador de parcela. La predicción permite ajustar el
  umbral por corrida, inicialmente desde el umbral guardado en el modelo.
- Se valida que cada `polygon_id` tenga una sola clase, evitando usar grupos con
  etiquetas contradictorias.
- Las exportaciones Sentinel-2 de GEE escriben y declaran `-9999` para NoData;
  la inferencia excluye ese centinela, rechaza rasters sin CRS y comprueba
  discrepancias grandes de escala contra los cuantiles espectrales del modelo.

- Ayuda contextual en Google Earth Engine para configurar el proyecto Cloud y
  entender cliente OAuth propio, audiencia External, test users, URL de retorno
  y requisitos de publicación/verificación.
- Se actualizaron Graphify y las notas de contexto de Obsidian de forma
  dirigida; no se ejecutó la reindexación masiva de las notas generadas.
- La exportación del composite Sentinel-2 a Drive permite salida automática o
  solicitar un único GeoTIFF COG, sujeto a los límites de Earth Engine.
- Studio acepta modelos `.pkl` GeoCropAI de confianza; un servicio aislado los
  convierte a ZIP portable antes de validarlos y almacenarlos.
- Se puede cancelar una predicción en curso y eliminar predicciones terminadas
  junto con sus capas derivadas, manteniendo las imágenes de entrada.
- Se eliminaron del proyecto Cannabis (17) las predicciones, experimentos y
  jobs obsoletos para permitir nuevas pruebas; se preservaron los datasets y
  GeoTIFF originales.

### Documentation

- Se sincronizaron la guía OAuth/GEE, los flujos de arquitectura, el contrato
  de exportación, las decisiones y las notas de continuidad con el flujo manual
  TIFF/ZIP y las dos preferencias de salida.
- Se actualizó el grafo estructural de Graphify, su reporte y vista agregada.
  No se reindexaron las 47 mil notas generadas de la bóveda; se actualizaron
  las notas fuente de Obsidian de forma dirigida.
- Se documentaron el worker `model-importer`, los límites de conversión `.pkl`,
  la causa de la cancelación bloqueada y la limpieza del proyecto de prueba.

- Se ejecuto el archivo documental controlado: la documentacion historica se
  reorganizo por sprint en `docs/history/` sin cambios de codigo ni runtime.
- Se cerro Sprint 5 y se documento el archivado controlado de
  `PredictionVectorizer` V1.
- Se abrio Sprint 5 como estabilizacion post-cutover y planificacion del
  archivado controlado de V1.
- Se agrego el plan tecnico para criterios, riesgos, evidencia y rollback del
  archivado futuro de V1.
- Se agrego el paquete documental de observacion post-cutover de Sprint 5:
  plan de observacion, log operacional y criterios de incidentes.
- Se documento que la observacion operacional ya inicio y que la validacion
  visual inicial en QGIS fue positiva.
- Se agregaron `docs/V1_LEGACY_ARCHIVE.md` y `docs/SPRINT_5_CLOSURE.md`.

### Changed

- `PredictionVectorizerV2` queda como unica ruta operacional activa.
- `VECTORIZER_RUNTIME = "v1"` ahora falla temprano con un mensaje claro.
- `src/prediction_vectorizer.py` queda como shim historico hacia legacy.

### Validated

- `py_compile`, `docker compose config -q` y build de React correctos.
- Importación API completa de un Random Forest sintético de 50 variables y
  predicción portable; cancelación con fila bloqueada respondió en 0,04 s;
  borrado sintético conservó su GeoTIFF fuente. Los artefactos de prueba se
  eliminaron.

- Suite activa al cierre de Sprint 5: `238 passed`, `3 xfailed`,
  `610 warnings`.
- `TrainingPipeline v2` fue validado como ruta oficial de entrenamiento.
- Se confirmo equivalencia exacta con el experimento hold-out XGBoost de referencia.
- Metricas certificadas:
  - `f1 = 0.9183553597650514`
  - `roc_auc = 0.9899257912991406`
  - `pr_auc = 0.9728539851082013`
  - `threshold = 0.37`
- Suite automatizada: `78 passed, 1 warning`.

### Changed

- `TrainingPipeline v2` reemplaza funcionalmente la ruta legacy de entrenamiento.
- `InferenceEngine` queda como motor oficial de inferencia.
- `OperationalPipeline` queda como pipeline oficial end-to-end.
- Parametros XGBoost validados fueron promovidos a la configuracion estable.
- Se separaron rutas de artefactos `TRAINING_*` y `ACTIVE_*`.
- `Trainer` queda como engine de entrenamiento puro.
- `TrainingPipeline` coordina el registro final en `ExperimentTracker` y `ModelRegistry`.

### Added

- `DatasetLoader` como ruta oficial de preparacion de dataset para entrenamiento.
- `ThresholdOptimizer` como optimizador oficial de threshold.
- `TrainingPlotEngine` para graficos modernos de evaluacion.
- `TrainingReportEngine` para reportes TXT y JSON modernos.
- `docs/README.md` como indice documental.

### Stabilized

- `ExperimentTracker` registra una corrida final por entrenamiento.
- `ModelRegistry` registra un modelo final asociado al experimento.
- `InferenceEngine` carga artefactos mediante rutas `ACTIVE_*`.
- Repositorio estabilizado sin dependencias activas hacia `legacy/`.

### Archived

- `PredictionVectorizer` V1 fue archivado en
  `legacy/vectorization/prediction_vectorizer_v1.py`.
- Modulos legacy de entrenamiento archivados en `legacy/training/`.
- Predictor legacy archivado en `legacy/inference/`.
- `dataset.py` archivado en `legacy/training/dataset.py`.

### Reorganized

- `experiments/active/` para investigacion vigente.
- `experiments/validation/` para referencias de validacion.
- `experiments/historical/` para baselines historicos.
- Documentacion reorganizada en `docs/validation/`, `docs/audits/`, `docs/history/`, `docs/architecture/` y `docs/guides/`.

## GeoCropAI v3.0 RC1

- `TrainingPipeline v2` consolidado como ruta oficial de entrenamiento.
- `InferenceEngine` consolidado como motor oficial de inferencia raster.
- `OperationalPipeline` consolidado como pipeline oficial end-to-end.
- `GeoCropAI` consolidado como fachada publica oficial.
- `XGBoost` integrado y validado como algoritmo certificado.
- `RandomForest` mantenido como algoritmo soportado.
- `DatasetLoader` consolidado como ruta oficial de carga y split del dataset.
- `ThresholdOptimizer` consolidado como optimizador oficial de threshold.
- `TrainingPlotEngine` consolidado como motor oficial de curvas y graficos.
- `TrainingReportEngine` consolidado como motor oficial de reportes.
- `ExperimentTracker` consolidado para registro final de experimentos.
- `ModelRegistry` consolidado para registro final de modelos.
- modulos legacy archivados en `legacy/`.
- `experiments/` reorganizado por rol.
- repositorio estabilizado sobre la arquitectura moderna oficial.

## 3.0.0 Candidate

- Consolidacion del pipeline operacional raster y vectorial.
- GeoPackage como producto GIS principal.

## 2.3.1

- Validacion espacial y salidas de auditoria raster.

## 2.2.1

- Inferencia operacional raster con resumen TXT y JSON.

## 2.2.0

- Entrenamiento historico con RandomForest y optimizacion de threshold.
