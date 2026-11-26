# GeoCropAI — grafo de contexto vivo

> Snapshot: 2026-11-26. Este archivo es el índice corto que se debe leer al
> comenzar un nuevo chat o delegar trabajo a un agente.

## Cómo usarlo

Leer este grafo junto a `docs/AI_CONTEXT.md`, `tasks/plan.md` y `tasks/todo.md`.
No volver a recorrer todo el repositorio salvo que una arista o un riesgo lo
requiera. Después de cada ciclo importante actualizar estado, decisiones y
próximos pasos aquí y en `Bóveda GeocropAI/00 - Contexto vivo GeoCropAI.md`.

## Cambios vigentes al 2026-11-26

- Las capas vectoriales grandes combinan cobertura general rasterizada desde
  caché derivada y detalle GeoJSON de la ventana. El filtro se aplica a la
  cobertura completa; los recuentos de atributos describen la muestra visible,
  mientras que las categorías declaradas se completan desde metadatos. Los
  flujos científicos y las descargas conservan las fuentes completas. TESSERA
  reduce estructuras duplicadas y los logs registran tiempos de fases.

- Los GeoJSON se comprimen en nginx. Las nuevas capas vectoriales de predicción
  de 50.000 geometrías o 25 MiB se activan manualmente desde Capas; la referencia
  de evaluación se descarga al abrir su sección. Véase la revisión de rendimiento.

- La API permite cambiar el nombre visible de un dataset dentro de su proyecto.
  El CSV y los experimentos siguen vinculados por ID. La SPA guarda las capas
  activas por usuario y proyecto en `localStorage` y restaura la selección tras
  recargar; las capas recién creadas usan su visibilidad inicial.

- GeoCrop Studio ofrece TESSERA 128 o Sentinel-2 + Sentinel-1 + TESSERA 188
  para dataset binario o multiclase. En multiclase conserva cada
  `especie_original`; `clase` sigue siendo el indicador auxiliar CEREZO=1/resto=0.
- La API solicita al worker aislado preparar un TIFF compatible con el modelo
  desde un TIFF Sentinel de 60 bandas. La predicción se inicia por separado.
- El entrenamiento se supervisa desde la API y ajusta el modelo en un proceso
  hijo aislado. **Cancelar** termina el proceso, marca el experimento como
  `cancelled` y elimina el checkpoint parcial; la cola no persiste reinicios.
- El visor usa zoom gradual, deduplica descargas GeoJSON simultáneas y libera
  datos/previews al cambiar de proyecto. Las capas vectoriales grandes se
  representan con una cobertura general transparente cacheada y detalle
  GeoJSON por ventana; los filtros de etiquetas afectan toda la cobertura.
  Las categorías multiclase declaradas se ofrecen aunque no caigan en la
  muestra visible. Los TIFF usan teselas XYZ leídas por ventanas. Ver
  `docs/quality/PERFORMANCE_REVIEW_2026-11-25.md`.
- `graphify-out/` contiene el grafo estructural local actualizado. Este
  resumen, la nota de contexto vivo de Obsidian y los documentos fuente se
  versionan; el grafo y las notas generadas de la bóveda están excluidos de
  Git. Los conteos históricos más abajo son snapshots,
  no describen el grafo actual.

## Grafo actual

```mermaid
flowchart LR
    User[Usuario / operador]
    Studio[GeoCrop Studio]
    Web[Web React + Leaflet]
    MapCanvas[Mapa principal + controles flotantes]
    LayerManager[Gestor de capas y detalle]
    LayerRename[Edición del nombre visible]
    LayerOrder[Orden de capas por proyecto]
    LayerPanes[Leaflet panes / z-index]
    FitBounds[Zoom a extensión de capa]
    VectorOverview[Resumen vectorial completo cacheado]
    VectorViewport[GeoJSON detallado por ventana]
    RasterTiles[Teselas raster XYZ por ventana]
    LayerFilters[Filtros de etiquetas y clases]
    BulkDelete[Selección múltiple y eliminación atómica]
    API[API FastAPI / studio]
    TesseraWorker[Worker TESSERA privado]
    TesseraSource[(Bloques TESSERA públicos)]
    RGBPreview[Preview RGB configurable]
    DB[(PostgreSQL: metadatos)]
    Files[(Volúmenes locales: TIFF, modelos, salidas)]
    Jobs[Entrenamiento y predicción]
    ImportQueue[(model_import_queue temporal)]
    ModelImporter[model-importer sin red]
    GroupValidation[Validación por polygon_id]
    DatasetDownload[Descarga CSV para inspección]
    DatasetProfile[Perfil de dataset: bandas y grupos]
    GEELabelPreflight[Preflight de etiquetas GEE]
    RasterContract[NoData + CRS + escala de reflectancia]
    ThresholdControl[Umbral por predicción]
    PredictionCancel[Cancelación cooperativa]
    PredictionDelete[Borrado de predicción y salidas]
    SpatialEvaluation[Evaluación espacial por píxel]
    AllOtherLabels[Otras etiquetas no vacías como clase negativa]
    EvaluationHistoryDelete[Borrado de registro de evaluación]
    MapTools[Medición y selección de entidades]
    LayerDragDrop[Reordenamiento de capas por arrastre]
    GEE[GEE: OAuth, Asset, CSV y composite]
    Drive[Drive de la cuenta OAuth: TIFF(s)]
    ML[ML: RF, XGBoost, CatBoost, LightGBM]
    Raster[Capas raster: fuente, probabilidad, máscara]
    Vector[Polígonos + GeoJSON/GeoPackage]
    Docs[Documentación y ADRs]
    Obsidian[Bóveda Obsidian]
    Graphify[graphify-out: graph.json/html/report]
    SecurityAudit[Auditoría seguridad y desarrollo 2026-11]
    Runbook[Runbook de despliegue seguro]

    User --> Studio
    Studio --> Web
    Web --> MapCanvas
    MapCanvas --> LayerManager
    LayerManager --> API
    LayerManager --> VectorOverview
    LayerManager --> VectorViewport
    LayerManager --> RasterTiles
    LayerManager --> LayerFilters
    VectorOverview --> API
    VectorViewport --> API
    RasterTiles --> API
    LayerFilters --> VectorOverview
    LayerFilters --> VectorViewport
    LayerManager --> LayerOrder
    LayerManager --> LayerRename
    LayerRename --> API
    LayerOrder --> LayerPanes
    LayerManager --> FitBounds
    LayerManager --> BulkDelete
    BulkDelete --> API
    Web --> API
    API --> RGBPreview
    Raster --> RGBPreview
    RGBPreview --> MapCanvas
    API --> DB
    API --> Files
    API --> Jobs
    API --> TesseraWorker
    TesseraWorker --> TesseraSource
    API --> ImportQueue
    ImportQueue --> ModelImporter
    ModelImporter --> ImportQueue
    Jobs --> GroupValidation
    GEE --> GroupValidation
    GEE --> GEELabelPreflight
    GEE --> DatasetProfile
    API --> DatasetDownload
    DatasetDownload --> Files
    DatasetProfile --> GroupValidation
    GEE --> RasterContract
    Raster --> RasterContract
    Web --> ThresholdControl
    ThresholdControl --> Raster
    API --> PredictionCancel
    PredictionCancel --> Jobs
    API --> PredictionDelete
    PredictionDelete --> Raster
    Web --> SpatialEvaluation
    SpatialEvaluation --> Raster
    SpatialEvaluation --> AllOtherLabels
    API --> EvaluationHistoryDelete
    Web --> MapTools
    MapTools --> Vector
    LayerManager --> LayerDragDrop
    LayerDragDrop --> LayerPanes
    API --> GEE
    GEE --> Files
    GEE --> Drive
    Drive --> User
    Jobs --> ML
    Jobs --> Raster
    Raster --> Vector
    Studio --> Raster
    Studio --> Vector
    Docs --> Obsidian
    Docs --> Graphify
    Docs --> SecurityAudit
    Docs --> Runbook
    Graphify --> Obsidian
```

## Estado resumido

| Nodo | Estado | Evidencia |
|---|---|---|
| Web + mapa | Rediseño carbón/verde aplicado; capas gestionadas sobre el mapa | `web/src/App.tsx`, `web/src/styles.css` |
| Anotaciones del visor | Selección y borrado múltiple atómico, modal con nombres largos ajustados, RGB multibanda y paneles carbón | `web/src/App.tsx`, `web/src/styles.css`, `src/api/routes/studio.py` |
| API Studio | Operativo | `src/api/routes/studio.py` |
| Seguridad y confiabilidad | Auditoría aplicada al runtime local: límites de request, rate limits, ZIP acotados, `.pkl` aislado, puertos loopback y recuperación de predicciones; npm/PyPI sin advisories en el escaneo del 2026-11-20 | `docs/security/SECURITY_AUDIT_2026-11.md`; pentest y revisión externa siguen pendientes |
| Requisitos y estándares | Baseline de requisitos y matriz ISO/NIST/OWASP; alineación de ingeniería, no certificación | `docs/requirements/SYSTEM_REQUIREMENTS.md`, `docs/standards/ISO_ALIGNMENT_MATRIX.md` |
| Verificación de cierre | 465 tests pasan, 3 xfail; `pip-audit`, `npm audit`, build y healthchecks correctos; comprobación chunked HTTP 413; medición de healthchecks internos | `docs/quality/QUALITY_AND_PERFORMANCE_AUDIT_2026-11.md` |
| Importación `.pkl` | Operativa | supervisor limitado; deserialización en hijo UID/GID 1001, sin red y con solo la cola montada; aislamiento inspeccionado en Docker |
| Reemplazo de GeoTIFF | Operativo | reset de input, preview y selección automática |
| Orden y zoom de capas | Implementado; usuario confirma pruebas | Orden por usuario/proyecto en navegador, z-index de panes Leaflet y encuadre al seleccionar |
| Predicción raster | Operativo | alias de bandas, preflight y salida de 3 capas |
| Calidad de entrenamiento | Actualizada | GEE preserva `polygon_id`; holdout, CV y calibración agrupan por parcela. La UI separa bandas de metadata y permite descargar el CSV. CSV históricos siguen con advertencia por split aleatorio |
| Auditoría de cerezo | Realizada | Dataset de 53.362 filas, errores por especie y comparación exploratoria de duplicados: `tasks/cherry-dataset-audit-2026-11-18.md` |
| Limpieza experimental de cerezo | Evaluada sin cambio concluyente | `data/processed/cherry-cleaning-2026-11-18/README.md`: tres políticas, CSV experimental con 14 filas en cuarentena y original conservado |
| Selección de umbral | Actualizada | la reserva ocurre antes de la búsqueda y el estimador guardado es el evaluado; la validación agrupada comprueba ambos tipos de clase por pliegue |
| Informe por especie | Implementado para nuevos entrenamientos | prueba interna por `especie_original`; curva precisión-recall corregida para reportes anteriores y nuevos |
| Inferencia CLI operacional | Endurecida | valores no finitos, `-9999`, máscaras y bandas requeridas ambiguas se detectan antes de inferir |
| Preflight de dataset GEE | Implementado | rechaza etiquetas faltantes o clase positiva ausente y registra conteo por etiqueta en metadata |
| Preflight raster | Actualizado | rechazo sin CRS, centinela `-9999` excluido y control de escala contra cuantiles del modelo cuando existan |
| Diagnóstico de falsos positivos | Evidencia parcial | predicción real `8c37e13f`: TIFF EPSG:4326/50 bandas, 60,35 % de píxeles válidos; dataset sin `polygon_id`; calidad requiere referencias negativas urbanas independientes |
| Umbral de predicción | Disponible por corrida | comienza con el umbral del modelo; subirlo reduce detecciones a costa de omitir cerezas |
| Cancelación de predicción | Corregida y verificada | señal de job se confirma antes; se comprobó respuesta con fila de predicción bloqueada |
| Limpieza de predicciones | Implementada y verificada | elimina historial/salidas y conserva GeoTIFF fuente |
| Polígonos | Operativo | corrida `e8d26b67e68b49dc80a447a6e2bd2924` |
| Auto-tuning ML | Operativo y probado | `src/models/tuning.py`, 50 tests focalizados |
| Ayuda OAuth/GEE | Disponible desde el icono de información de la sección GEE; explica proyecto Cloud, cliente opcional, audiencia, usuarios de prueba y retorno OAuth | `web/src/App.tsx`, `web/src/styles.css`, `docs/guides/GEE_GOOGLE_CLOUD_SETUP.md` |
| Persistencia local configurable | Diseñada, pendiente | `docs/architecture/storage-and-raster-lifecycle.md` |
| Retención/cuotas | Pendiente | `tasks/todo.md` |
| Worker durable / MinIO | Fase futura | `tasks/plan.md` |
| Seguridad de secretos | No se inspeccionó `secrets/`; `.env` tiene permisos 0600, API key nueva y contraseña actual de DB validada sin rotación; runtime desplegado | `docs/security/SECURITY_AUDIT_2026-11.md`, `docs/operations/OPERATIONS_RUNBOOK.md` |
| GEE y Drive | Exporta el composite de 50 bandas por OAuth del usuario; salida automática o intento COG único. El usuario descarga TIFF(s); el ZIP de teselas se carga manualmente | `docs/architecture/gee-drive-export.md` |

## Decisiones activas

- Los binarios de usuario viven por ahora en volúmenes locales del host; la DB
  guarda metadatos y rutas relativas, no el contenido raster.
- Las capas derivadas de una predicción se mantienen seleccionables por
  separado: probabilidad, máscara y polígonos.
- El contrato de raster acepta alias temporales como `B11_flor23` cuando el
  modelo requiere `B11_flor`, pero el preflight debe rechazar faltantes reales.
- El threshold del modelo se toma de `decision_threshold`, luego
  `optimal_threshold` y finalmente `0.5`.
- El área de exportación GEE puede venir de un Asset, una capa vectorial subida
  o un polígono AOI dibujado y guardado como capa del proyecto. El AOI dibujado
  sirve para solicitar imágenes, no sustituye polígonos etiquetados para CSV.
- El gestor, la búsqueda, carga y visibilidad de capas viven como controles
  superpuestos al mapa; los flujos de entrenamiento y GEE permanecen en el
  panel operativo lateral.
- El orden visual se controla desde el gestor: subir/bajar cambia el orden de
  dibujo real de los panes Leaflet y se conserva por usuario/proyecto en el
  navegador. Seleccionar una capa encuadra sus límites EPSG:4326 con zoom
  máximo 17; capas sin límites válidos no alteran la vista.
- La interfaz adopta paneles carbón con acentos verde turquesa; el mapa sigue
  siendo el área principal y el inspector de capa aparece sobre su lado derecho.
- El gestor flotante limita su altura a 460 px y la lista de capas a 300 px,
  con scroll. Ofrece selección múltiple y borrado atómico; una selección se
  cancela completa si contiene un TIFF de entrada referenciado por una
  predicción. La API limpia solo archivos registrados dentro del directorio
  del proyecto y mantiene la eliminación individual.
- El diálogo de borrado envuelve nombres de archivo largos y lista los
  elementos al eliminar varias capas.
- Los GeoTIFF multibanda se previsualizan como RGB usando interpretación de
  color, nombres Sentinel-2 o, como fallback, las bandas 3/2/1. El inspector
  permite elegir canales RGB alternativos sin alterar el TIFF usado para ML.
- GEE aparece visualmente como primera sección operativa; el panel lateral
  mide 350 px en desktop y usa separadores y superficies más contrastadas.
- La ayuda contextual de GEE distingue el proyecto de cómputo de la identidad
  OAuth/Drive; muestra la URI de retorno configurada y aclara que External más
  Testing/test users sirve para pruebas, mientras que el acceso público puede
  requerir publicación y verificación de Google.
- Las exportaciones grandes usan tareas batch `Export.image.toDrive` bajo el
  OAuth del usuario y aparecen en el Drive de esa cuenta, en la carpeta
  `EarthEngine`. `automatic` (predeterminado) deja el particionado a GEE;
  `single_file` solicita un COG único sujeto a límites. GeoCrop no descarga de
  Drive ni crea ZIP: el usuario sube un TIFF o agrupa todas las teselas en ZIP.
- El composite Cerezo sigue siendo el producto estacional anual de 50 bandas.
  Las dos preferencias sólo cambian la forma de salida; no cambian la
  temporalidad, las bandas, la región ni la composición.
- Los `.pkl` subidos se convierten en un ZIP portable fuera de la API. La
  frontera de aislamiento no convierte en confiables los pickles de terceros.
- El `.pkl` directo admite clasificadores binarios compatibles con las 50
  bandas y nombres ordenados embebidos; sidecars externos requieren conversión
  a ZIP portable. El frontend servido se reconstruyó para mostrar `.pkl`.
- Los CSV nuevos de GEE separan puntos por `polygon_id` durante holdout, CV y
  calibración. Métricas de datasets viejos sin el ID se mantienen disponibles
  pero se reportan como validación aleatoria de fila, no transferencia espacial.
- El CSV se descarga mediante una ruta autenticada y aislada por proyecto. La
  lista muestra variables predictoras excluyendo columnas metadata, grupos de
  parcela si están disponibles y un indicador parcial cuando el perfil llega
  al máximo de 200.000 filas.
- GEE valida que todas las geometrías tengan etiqueta y que exista la clase
  positiva configurada antes de muestrear. El conteo de etiquetas de origen se
  conserva en el perfil para inspección.
- Earth Engine exporta píxeles enmascarados con `-9999` y configura GeoTIFF
  NoData; la predicción descarta el centinela, exige CRS y compara escala con
  cuantiles guardados si están disponibles.
- Forense de la corrida con falsos positivos urbanos: el TIFF tenía CRS y
  escala Sentinel-2 plausible en una muestra; no tenía NoData declarado, sin
  píxeles completamente cero en esa muestra. La evidencia apunta a etiquetas,
  negativos difíciles y generalización del modelo; el root cause no se declara
  confirmado sin polígonos urbanos independientes.
- La cancelación de predicción actualiza primero el job, evitando que el
  cálculo retenga la transacción que necesita el guardado de progreso.
- Limpieza del proyecto Cannabis (17): 10 predicciones, 3 experimentos/modelos
  y 13 jobs borrados; se conservaron 4 datasets y 3 TIFF fuente. Los trabajos
  activos quedaron en cero; la eliminación de esos TIFF requiere confirmación
  específica.
- Verificación: build React exitoso; API/web saludables en Docker; el usuario
  confirmó que probó y que el reordenamiento y zoom funcionan correctamente.
  La consola del navegador no reportó errores en la verificación realizada.

## Próximo foco recomendado

1. Descargar e inspeccionar el CSV generado por GeoCrop: bandas, etiquetas,
   clases, nulos/infinitos, duplicados y consistencia de `polygon_id`.
2. Generar un nuevo dataset GEE con `polygon_id`, incluyendo negativos de casas,
   caminos, suelo desnudo y cultivos diferentes confirmados.
3. Entrenar y comparar con separación por parcela; medir el sector problemático
   con polígonos de referencia que no participaron en entrenamiento ni ajuste.
4. Usar el control de umbral sólo como comparación hasta validar precisión y
   recall sobre esas referencias.
5. Hacer configurable el root de almacenamiento y normalizar rutas relativas.
6. Añadir retención, cuotas y eliminación explícita de artefactos.
7. Migrar jobs `BackgroundTasks` a worker durable antes de producción; el
   conversor `model-importer` no ejecuta entrenamiento ni predicción.
8. Resolver ownership de capas/jobs legacy y proteger/rotar los secretos GEE.
9. Completar la prueba real del modo `single_file` con un AOI representativo;
   el modo ya está implementado, pero el resultado depende de cuota y límites
   de Earth Engine. Mantener `automatic` como alternativa.

## Artefactos de grafo

- Graphify se regeneró el 2026-11-26 con `graphify update .`: 5587 nodos,
  13690 relaciones y 212 comunidades. `graph.json`, `GRAPH_REPORT.md` y la
  vista agregada `graph.html` se actualizaron localmente. La extracción fue
  estructural, sin LLM ni reindexación semántica de las notas de Obsidian.

- Diagnóstico GEE de dataset: el asset `CEREZO_2022_MAULE_CC` tiene 9344
  polígonos y una sola etiqueta. El perfil Sentinel-2 + Sentinel-1 construye
  60 bandas, pero la descarga interactiva del CSV falló con `Computation timed
  out`. Para el muestreo se usa ahora `FeatureCollection.bounds(100)` en lugar
  de unir todos los polígonos como AOI de los composites; se siguen muestreando
  las geometrías originales. En un punto real las 60 variables coincidieron
  entre ambos métodos; esto no demuestra equivalencia global. El timeout ahora
  produce un error específico y se registra la causa sin URL de descarga.
  Para colecciones grandes el dataset se descarga ahora en lotes de hasta 500
  polígonos, manteniendo los índices originales como `polygon_id`; los CSV se
  unen comprobando sus cabeceras, tamaño y cancelación. En una prueba real de
  dos lotes con 1000 polígonos se obtuvieron 3745 muestras y 60 bandas; 1894
  muestras pertenecían al segundo lote. Una extracción completa está en prueba.

- Actualización estructural del trabajo multiclase y Sentinel-1: `graphify
  update .` generó 152357 nodos, 236481 relaciones y 4493 comunidades;
  actualizó `graph.json`, `GRAPH_REPORT.md` y `graph.html`. No se ejecutó una
  extracción semántica masiva de los documentos del vault. Una pasada final
  `--no-cluster` actualizó `graph.json` tras el último ajuste de interfaz:
  152357 nodos y 303462 relaciones en el multigrafo; el informe y la vista
  HTML corresponden al recálculo completo anterior.

- Multiclase y perfil experimental Sentinel-2 + Sentinel-1: ver
  `tasks/multiclass-sentinel1-implementation.md`. Los valores predeterminados
  conservan el clasificador binario y las 50 variables Sentinel-2. El nuevo
  perfil agrega 10 variables VV/VH en las cinco ventanas y exige regenerar
  dataset e imagen. Se verificaron contratos sintéticos y regresiones, pero
  queda pendiente probar cuadrícula, máscaras y valores reales CSV/Drive y
  evaluar detecciones con referencias independientes. Una consulta GEE real
  en una pequeña zona y temporada 2023 confirmó 60 nombres en el orden esperado;
  no verificó equivalencia de píxeles ni cobertura en otras zonas.

- Informe del snapshot anterior: `graphify-out/GRAPH_REPORT.md`.
- El 2026-11-18, después de las mejoras de entrenamiento e inferencia, se
  actualizó `graph.json` con `graphify update . --no-cluster`: 152175 nodos y
  302964 aristas. Se omitió el recálculo de comunidades después de que el
  proceso completo consumiera varios minutos; `GRAPH_REPORT.md` y
  `graph.html` conservan el estado anterior. La extracción semántica de los
  documentos y la exportación integral a Obsidian no se ejecutaron.
- `graphify update .` actualizó el grafo de código el 2026-11-18:
  152135 nodos, 235904 aristas y 5018 comunidades. `graph.json` y
  `GRAPH_REPORT.md` quedaron actualizados. `graph.html` no se regeneró porque
  el grafo supera el límite de 5000 nodos de esa visualización. Graphify
  respaldó seis archivos curados en `graphify-out/2026-11-18/`. La extracción semántica de documentos
  conserva el límite descrito abajo. El update anterior el 2026-11-15 había
  actualizado el grafo y luego el
  clustering regeneró `graph.json` y `GRAPH_REPORT.md` el 2026-11-15: 152062
  nodos, 4206 comunidades y 235677 aristas según el reporte. El JSON multigrafo
  conserva 302626 relaciones. `graph.html` es una vista agregada con 4206
  comunidades y 9503 conexiones intercomunitarias.
- El clustering se ejecutó con `--no-label`; no se regeneraron etiquetas con
  LLM. El número de comunidades cambió desde las 5480 etiquetas guardadas y
  4187 comunidades se renombraron usando sus hubs; algunas pueden conservar
  nombres genéricos.
- Esta actualización de Graphify fue estructural para el código. La extracción
  semántica de documentos no se repitió porque el detector considera cambiadas
  47184 notas/documentos, en su mayoría notas generadas de Obsidian. No correr
  una reindexación masiva hasta excluir esos archivos; el grafo semántico
  documental conserva el snapshot anterior y las notas fuente se actualizaron
  directamente.
- Datos consultables: `graphify-out/graph.json`.
- Snapshot actual 2026-11-20: `graph.json` y `GRAPH_REPORT.md` tienen 153136
  nodos, 237429 aristas y 5795 comunidades. `graph.html` sigue siendo la vista
  anterior: supera el límite de 5000 nodos y la regeneración ampliando el
  límite a 6000 no terminó en tiempo razonable. No usar el HTML como evidencia
  del estado actual; consultar el JSON y el reporte.
- Tras los cambios documentales de esta auditoría se intentó actualizar Graphify
  completo y con `--no-cluster`; ambas ejecuciones se detuvieron por la demora
  sin alterar `graph.json` ni `GRAPH_REPORT.md`. El snapshot vigente refleja el
  último cambio de código; las modificaciones posteriores fueron documentación.
- La exportación completa a Obsidian sigue pendiente: el vault contiene decenas
  de miles de archivos y la exportación previa superó ocho minutos. Se mantienen
  las notas fuente de continuidad actualizadas de forma dirigida; excluir las
  notas generadas antes de intentar una exportación integral.
- Este archivo es la vista humana estable y deliberadamente compacta.

## Organización de archivos (2026-11-19)

- Todo el material no vigente se consolidó en la única carpeta física
  `legacy/`: código V1, backups, cachés, auditorías, historial, manuales
  antiguos, experimentos retirados y placeholders vacíos. No se eliminaron
  datos.
- El paquete Python en `legacy/` sigue requerido por las pruebas de
  caracterización/shadow. Compose lo monta en solo lectura y usa los checkpoints
  archivados como semilla opcional de volúmenes vacíos; Docker excluye el archivo.
- Datos, modelos, stacks, ground truth, código, pruebas, planes activos y fuentes
  vigentes permanecen en la raíz. `docs/ROOT_INVENTORY.md` clasifica cada
  elemento de primer nivel.
- `graphify update . --no-cluster` regeneró `graphify-out/graph.json` el
  2026-11-19: 153076 nodos y 304313 aristas. `GRAPH_REPORT.md` y `graph.html`
  siguen mostrando la agrupación de comunidades anterior porque no se ejecutó
  el clustering completo.
