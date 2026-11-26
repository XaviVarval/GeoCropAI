# GeoCropAI — contexto vivo

> Nota de continuidad para retomar el proyecto con el mínimo contexto
> necesario. Actualizada: 2026-11-26.

## Continuidad vigente — 2026-11-26

- Las capas vectoriales grandes muestran una cobertura general transparente
  derivada y cacheada, junto con geometrías detalladas consultadas por ventana.
  Se conserva la distribución completa al alejar y el detalle para inspección
  y selección al acercar. Los filtros de etiqueta/clase afectan la cobertura
  completa; las clases multiclase se completan desde los metadatos aunque no
  estén presentes en la muestra de la ventana. Las capas medianas siguen como
  vectores. Los GeoTIFF se sirven con teselas XYZ leídas por ventanas.

- GeoJSON se comprime en tránsito. Algunas predicciones recién creadas dejan
  inicialmente oculta la capa de polígonos para que el usuario decida activarla;
  cuando se activa, el resumen rasterizado conserva la extensión completa y el
  detalle vectorial se consulta por ventana.

- Los datasets se pueden renombrar desde entrenamiento sin modificar CSV ni
  modelos. El visor conserva las capas activas en este navegador por usuario y
  proyecto y las restaura tras recargar. Las preferencias no viajan entre PCs.

- [[../../docs/guides/TESSERA_END_TO_END.md|TESSERA en GeoCrop Studio]]:
  datasets de 128 o 188 variables en modo binario o multiclase. El modo
  multiclase usa `especie_original`; `clase` permanece como indicador binario
  CEREZO=1/resto=0. Para predecir, se prepara un TIFF desde el stack Sentinel
  de 60 bandas con el modelo elegido y luego se ejecuta la predicción.
- [[../../docs/quality/PERFORMANCE_REVIEW_2026-11-25.md|Rendimiento]]: registra
  límites, cachés, mediciones y verificación del visor. La experiencia fue
  confirmada en el navegador del usuario; las pruebas de carga con 1, 9 y 25
  capas simultáneas y la comparación de memoria/latencia siguen pendientes.
- Los entrenamientos activos muestran **Cancelar**. El ajuste del modelo se
  ejecuta en un proceso hijo que la API puede detener; un trabajo cancelado
  termina como `cancelled` y no deja un checkpoint publicable.
- El grafo estructural local está en `graphify-out/`; el índice compartido
  para otros equipos o computadores es `docs/CONTEXT_GRAPH.md`. Esta nota
  se versiona; el grafo y las notas generadas de la bóveda permanecen fuera
  de Git.
- Graphify se regeneró el 2026-11-26 (5.587 nodos, 13.690 relaciones y 212
  comunidades); fue una extracción estructural local, sin reindexar la bóveda.

- El inspector permite filtrar por etiquetas/clases en capas vectoriales
  grandes sin activar primero la capa. La muestra visible sirve para explorar
  atributos y conteos; las opciones de clase provienen de metadatos completos.
  El changelog y el estado integral están en `docs/CHANGELOG.md` y
  `docs/PROJECT_STATUS.md`.

## Regla de trabajo

En cada ciclo significativo del proyecto se debe actualizar:

1. el grafo corto del repositorio: `/home/dev/Desarrollos_CEN/GeoCropAI/docs/CONTEXT_GRAPH.md`;
2. esta nota de Obsidian con estado, decisiones, riesgos y próximos pasos;
3. el grafo generado de `graphify` cuando cambie la arquitectura o el mapa de
   dependencias.

El siguiente chat debe leer primero esta nota y luego el grafo corto, antes de
explorar el código completo.

## Estado vigente al 2026-11-18

### Calidad de modelos y validación espacial

- Se realizó un EDA y se compararon tres limpiezas en las mismas particiones
  agrupadas. El F1 medio fue 0,7818 con el original, 0,7829 excluyendo
  conflictos de clase en entrenamiento y 0,7814 excluyendo además
  duplicados por parcela; las diferencias no prueban una mejora. Se conserva
  un CSV experimental de 53.348 filas y otro con los 14 casos en cuarentena;
  el original permanece intacto. Resultados y procedencia: [EDA y limpieza](../data/processed/cherry-cleaning-2026-11-18/README.md).

- Se inspeccionó el dataset real `gee_SECTOR_2_2024` y los modelos que lo
  usan. El F1 por parcelas se mantiene en 0,7935 para LightGBM y 0,7809 para
  XGBoost; el detalle de negativos por especie y la comparación exploratoria de
  muestras duplicadas se guardó en [la auditoría](../tasks/cherry-dataset-audit-2026-11-18.md).
- La selección del umbral se reserva ahora antes de buscar hiperparámetros;
  el mismo modelo ajusta el umbral y se evalúa en el test. El ajuste usa menos
  muestras y la separación por parcela sigue sin sustituir una zona
  independiente. Se valida que cada pliegue agrupado incluya ambas clases.
- La búsqueda LightGBM activa `subsample_freq`, el ajuste CatBoost conserva el
  estimador nativo, y el reporte registra los parámetros efectivos. La curva
  precisión-recall se corrigió (incluidos los reportes v1 al visualizarlos) y
  los entrenamientos nuevos reportan errores por etiqueta original.
- El motor operacional excluye píxeles con cualquier banda enmascarada, no
  finita o `-9999`, soporta rasters enteros enmascarados y rechaza nombres
  ambiguos en las bandas requeridas. Studio ya excluía esos valores.

- El CSV de cada dataset ahora se puede descargar desde la lista para revisar
  etiquetas, bandas y filas. La descarga está autenticada y restringida al
  proyecto; la ruta solo sirve archivos dentro del almacenamiento administrado.
- La interfaz distingue predictores de metadata: `polygon_id`, `.geo`,
  `system:index` y `especie_original` no se cuentan como bandas. Los datasets
  GEE exponen el número de parcelas y marcan el perfil como parcial cuando se
  alcanza el límite de 200.000 filas.
- La creación de CSV desde GEE comprueba antes del muestreo que todas las
  geometrías tengan la etiqueta configurada y que la clase positiva exista.
  El perfil registra el conteo de etiquetas de origen para facilitar la
  inspección del CSV descargado.
- No se modificaron algoritmos, hiperparámetros ni umbrales para perseguir el
  F1 histórico. El F1 de aproximadamente 0,92 del flujo antiguo y el 0,78–0,79
  agrupado actual no son comparables: el flujo anterior dividía filas al azar
  y no conservaba `polygon_id`, lo que podía repartir muestras de una misma
  parcela entre entrenamiento y prueba. También difieren máscaras y muestreo;
  la fuga es una causa probable del optimismo, no una explicación única
  demostrada.
- La receta actual e histórica mantiene las mismas 50 variables estacionales,
  pero la máscara de nubes actual usa SCL y la antigua QA60. Por tanto, nombres
  de bandas iguales no garantizan valores idénticos. Se mantienen reflectancia,
  periodos y contrato de 50 bandas sin cambios en este ciclo.
- El principal vacío para mejorar detecciones reales son negativos difíciles
  etiquetados (otros cultivos, urbano/casas, caminos y suelo desnudo) y una
  evaluación raster sobre polígonos independientes. Las métricas tabulares no
  demuestran por sí solas que el mapa detecte bien una zona nueva. No se debe
  bajar el rigor de la partición espacial para elevar artificialmente el F1.
- Plan de trabajo y criterios de promoción: [calidad de datos y detección de
  cerezo](../tasks/cherry-detection-quality-roadmap.md).

## Cambios de GeoCrop Studio al 2026-11-19

- La evaluación espacial de una predicción binaria se puede explicar en la
  interfaz y comparar contra una columna como `ESPECIE`, usando una etiqueta
  negativa específica o agrupando explícitamente todas las demás etiquetas no
  vacías. Los blancos/NoData y los píxeles con solape de clases se excluyen.
  El error de etiqueta ausente muestra los valores encontrados. Una validación
  técnicamente exitosa no demuestra independencia: los polígonos de referencia
  no deben ser los mismos usados para entrenar o ajustar el umbral.
- El historial permite eliminar evaluaciones terminadas sin borrar modelos,
  predicciones o capas.
- Las herramientas `M` y `S` habilitan medición geodésica aproximada y
  selección de polígonos con lectura de atributos; `Esc` desactiva la
  herramienta. Las capas se pueden reordenar arrastrándolas o usando las
  flechas existentes. El usuario puede cambiar el nombre visible de una capa
  desde su inspector; el archivo fuente se conserva con su nombre original.
- La prueba sintética de la evaluación “CEREZO vs resto” produjo 4 TP, 4 TN y
  cero falsos positivos/negativos en una muestra controlada. Esto verifica el
  cálculo y el agrupamiento; no es una medición de calidad de un modelo real.
- Guía: `docs/guides/MODEL_QUALITY_AND_IMPORT.md`; estado de producto:
  `docs/PROJECT_STATUS.md`.

- Los CSV nuevos generados desde GEE incluyen `polygon_id`. El split de prueba,
  la búsqueda de hiperparámetros y la calibración mantienen los puntos de cada
  parcela en un solo lado para reducir fuga entre muestras correlacionadas.
- Los CSV históricos sin ese campo siguen admitidos, con advertencia explícita:
  las métricas aleatorias por fila pueden ser optimistas. Para reevaluar,
  regenera el dataset y vuelve a entrenar.
- El reporte distingue parcelas separadas de filas aleatorias. La separación por
  parcela es una validación interna; no reemplaza zonas de terreno independientes.
- La detección permite ajustar el umbral por corrida desde el umbral guardado en
  el modelo. Subirlo reduce positivos, pero puede omitir cerezos; no corrige
  etiquetas deficientes ni demuestra calidad por sí solo.
- Para falsos positivos urbanos, hace falta incorporar negativos difíciles
  confirmados (casas, caminos, suelo desnudo y otros cultivos) y medir en
  sectores independientes. No se debe enmascarar automáticamente lo urbano sin
  validar que no se excluyan huertos.
- La exportación GEE escribe `-9999` en píxeles enmascarados y declara ese valor
  como NoData; la predicción lo excluye aun si se pierde la máscara GDAL al
  armar un mosaico. Se rechaza un GeoTIFF sin CRS y se valida una discrepancia
  grande de escala contra cuantiles del modelo cuando están disponibles.
- Estas comprobaciones corrigen riesgos del contrato de imagen; no diagnostican
  por sí solas la captura. La causa de una corrida histórica se confirma con su
  TIFF, modelo y polígonos de referencia independientes.
- Revisión forense de la predicción visible `8c37e13f`: LightGBM, umbral 0,57,
  aproximadamente 11,49 % de positivos entre píxeles válidos y 6,94 % del total;
  cobertura válida 60,35 % (39,65 % inválidos). Usó el dataset `SECTOR_2_MOD_XGBOOST`, cuyo reporte
  tiene split aleatorio y no registra `polygon_id`. El TIFF tiene 50 bandas,
  EPSG:4326 y no declara NoData; en una muestra acotada no hubo píxeles
  completamente cero y la escala reflectancia fue plausible. El resumen de
  deriva compara 50 bandas: fracción media fuera de q01–q99 = 9,1 %, ninguna
  banda supera 50 %. Esto orienta a negativos difíciles/generalización, pero no
  confirma qué píxeles son falsos sin etiquetas de referencia independientes.
- El build React y la recreación de `web`/`api` se completaron. El bundle ahora
  servido contiene “Subir modelo entrenado (.pkl o .zip)”; si la pestaña abierta
  conserva la UI antigua, hacer una recarga forzada.
- `.pkl` está permitido en el código actual de la interfaz y la API. Si el
  navegador sigue mostrando solo ZIP, hay que reconstruir y recrear el servicio
  `web`, que sirve una copia estática de la interfaz.

- El producto mantiene el flujo Cerezo y el composite Sentinel-2 anual de 50
  bandas; esta actualización no incorpora fechas libres ni otros perfiles.
- En **Detección → Importar imagen desde GEE** se puede elegir `automatic`
  (predeterminado: GEE decide TIFF único o teselas) o `single_file` (solicita
  un único COG, sujeto a los límites del servicio).
- Las dos opciones exportan el mismo composite a `EarthEngine` en el Drive de
  la cuenta OAuth conectada. GeoCrop consulta el estado, pero el usuario baja
  el resultado desde Drive. Un TIFF se carga individualmente; todas las teselas
  de una tarea se agrupan en ZIP para cargarlas como mosaico. Earth Engine no
  crea el ZIP y GeoCrop no importa automáticamente desde Drive.
- El área puede proceder de un Asset, de una capa vectorial subida o de un AOI
  dibujado y guardado como capa. El AOI de predicción no reemplaza polígonos
  etiquetados para generar el CSV de entrenamiento.
- La preferencia `single_file` está implementada en la solicitud, pero su éxito
  depende de tamaño, cuota y capacidad temporal de Earth Engine; la prueba real
  queda pendiente. El modo `automatic` es la alternativa.
- Referencias vigentes: [exportación GEE a Drive](../docs/architecture/gee-drive-export.md),
  [flujos de infraestructura](../docs/architecture/FLUJOS_INFRAESTRUCTURA_ACTUAL.md)
  y [procedimiento GEE/OAuth](../docs/guides/GEE_GOOGLE_CLOUD_SETUP.md). Nota
  de operación en Obsidian: [[Exportación GEE a Drive - TIFF único o teselas]].
- El encabezado de la sección Google Earth Engine tiene un icono de información
  con una guía accesible para conectar la cuenta. Separa el ID del proyecto
  Cloud (cuotas/cómputo) de la cuenta OAuth (identidad y Drive), muestra la URI
  de retorno activa y permite copiarla.
- El cliente OAuth propio es opcional si GeoCrop ofrece uno del sistema. Para
  Gmail personal se usa audiencia External; en Testing se agrega la cuenta como
  test user. External no vuelve pública la app y la disponibilidad general
  puede requerir publicación y verificación de Google. Ver
  `docs/guides/GEE_GOOGLE_CLOUD_SETUP.md`.

### Cancelación, limpieza e importación de modelos

- La importación admite `.pkl` de confianza y `.zip` portable. El supervisor
  de `model-importer` usa UID 0 con capacidades limitadas para atender la cola;
  copia el archivo a un `tmpfs` privado y lanza la conversión como UID/GID 1001.
  El contenedor no tiene red ni monta datos, modelos o secretos; solo almacena
  el paquete portable validado.
- Se corrigió el bloqueo de transacciones que podía dejar la predicción cerca
  del 93 % y la cancelación en “solicitado”. La API confirma la señal primero;
  la predicción la consulta en puntos seguros y limpia sus archivos parciales.
- Se añadieron borrado de predicciones terminadas y limpieza de sus capas de
  salida. Las capas de entrada se conservan por separado.
- Limpieza del proyecto Cannabis (17): 10 predicciones, 3 experimentos/modelos
  y 13 jobs eliminados; 4 datasets y 3 GeoTIFF de entrada conservados. No hay
  jobs activos. La eliminación de los TIFF originales queda pendiente de
  aprobación específica por ser irreversible.
- Verificación sintética: conversión `.pkl` de un Random Forest de 50 variables
  y predicción portable; cancelación con fila bloqueada respondió en 0,04 s;
  eliminación de predicción preservó su capa TIFF de entrada. Los artefactos
  usados para estas pruebas se borraron.

## Estado operativo histórico al 2026-11-11

- GeoCrop Studio funciona con frontend React/Leaflet y API FastAPI.
- Se pueden cargar y reemplazar GeoTIFF; el mismo archivo se puede volver a
  elegir y la vista previa raster se carga en el mapa.
- Una predicción exitosa produce capas independientes de probabilidad, máscara
  y polígonos; cada una puede activarse o desactivarse.
- Se corrigió el caso de nombres temporales de bandas (`B11_flor23` frente a
  `B11_flor`) mediante resolución de aliases y validación previa.
- La corrida `e8d26b67e68b49dc80a447a6e2bd2924` fue reprocesada correctamente:
  5000 polígonos, 801450 píxeles válidos y threshold 0.38.
- El auto-tuning de RF/XGBoost/CatBoost/LightGBM tiene cobertura focalizada:
  `50 passed` en la suite ejecutada.
- Se añadió la vertical GEE del Studio: credenciales por proyecto, prueba,
  inspección de asset, creación de dataset CSV y descarga de un stack de 50
  bandas como capa raster.
- La cuenta montada autentica en GEE, pero no tiene permiso sobre
  `projects/teledeteccion-497716/assets/CEREZO_2022_MAULE_CC`.

## Rediseño visual del visor al 2026-11-11

- Se adoptó la referencia de GeoRisk/Stitch: navegación carbón, acento verde
  turquesa y paneles oscuros sobre el mapa claro.
- El gestor de capas salió del panel lateral y ahora flota dentro del mapa;
  incluye búsqueda, carga GeoJSON/GeoTIFF y control de visibilidad.
- Al seleccionar una capa, sus metadatos se muestran en un inspector flotante
  a la derecha. El mapa también resume capas activas, modelos listos y última
  predicción.
- La columna lateral conserva proyecto, dataset, entrenamiento y GEE. No se
  agregan AOI: la extensión se deriva de las capas, como ya está decidido.
- Implementación: `web/src/App.tsx` y `web/src/styles.css`. Compilación de
  producción exitosa con `npm --prefix web run build`.

### Anotaciones visuales y del visor resueltas

- El gestor flotante de capas quedó limitado a 460 px y la lista tiene scroll
  hasta 300 px; cada fila incluye eliminar con confirmación.
- La eliminación protege capas TIFF usadas como entrada de predicciones. La
  API borra metadatos/artefactos huérfanos y solo limpia archivos exactos bajo
  el directorio administrado del proyecto.
- El gestor de capas permite seleccionar varias y eliminarlas en una operación
  atómica. Si una está protegida como raster de entrada de una predicción
  guardada, el lote completo se cancela. Se conserva también la eliminación
  individual. El modal envuelve nombres largos y enumera el lote.
- Los TIFF multibanda ahora generan una composición RGB por bandas identificadas
  (colorinterp/Sentinel-2; fallback 3/2/1). El inspector permite cambiar R/G/B;
  la composición solo afecta la vista y no modifica los datos de inferencia.
- GEE quedó primero visualmente en el panel operativo; el sidebar desktop se
  amplió a 350 px y las secciones se distinguen con fondos y separadores más
  notorios.
- Verificación: build de producción del frontend, API/web saludables en Docker y
  13 pruebas focalizadas de GEE y contrato/render raster aprobadas dentro del
  contenedor de API.
- Se dejó fuera la integración con Visor Chile Preparado, por indicación del
  usuario; este ciclo atendió únicamente las anotaciones del visor GeoCropAI.
- Se añadieron controles accesibles para subir/bajar cada capa. La lista ordenada
  se persiste localmente por usuario y proyecto, y Leaflet refleja la prioridad
  mediante panes/z-index. Seleccionar una capa encuadra su extensión guardada
  (EPSG:4326, zoom máximo 17; si no hay límites válidos, conserva la vista).
- El usuario confirmó que realizó las pruebas manuales y que ambas funciones
  operan bien. No se requieren más pruebas de navegador para este ciclo.

## Estado del grafo y Obsidian

- El 2026-11-18 se volvió a extraer el código con
  `graphify update . --no-cluster`: `graph.json` contiene 152175 nodos y 302964 aristas. El
  informe y la vista HTML conservan el estado anterior, pues se omitió el
  recálculo de comunidades para evitar el costo del grafo completo. Las notas
  de continuidad y la auditoría de cerezo se actualizaron directamente.
- `graphify update . --no-cluster` y `graphify cluster-only . --no-label --no-viz`
  terminaron el 2026-11-15. El reporte registra 152062 nodos, 235677 aristas y
  4206 comunidades; `graph.json` conserva 302626 relaciones multigrafo.
  `graph.html` quedó como vista agregada de 4206 comunidades y 9503 enlaces
  intercomunitarios. El clustering se hizo con `--no-label`; 4187 comunidades
  tomaron nombres derivados de sus hubs y algunas etiquetas pueden ser genéricas.
- La extracción semántica masiva de la bóveda no se ejecutó: Graphify detecta
  47184 notas/documentos generados como modificados, así que se actualizaron
  las notas fuente pertinentes de manera dirigida. Las etiquetas de comunidad
  se dejaron sin llamadas LLM; algunas siguen con nombres genéricos.
- La exportación completa a Obsidian se detuvo después de más de ocho minutos
  sin actualizar `graph.canvas`. El vault contiene 47146 archivos; evitar una
  reexportación completa hasta excluir las notas generadas para no reindexarlas
  recursivamente.

## Arquitectura de almacenamiento vigente

Por ahora los TIFF, modelos y salidas se conservan en volúmenes locales de la
máquina donde se ejecuta GeoCrop Studio. PostgreSQL conserva metadatos y estados
de jobs. Esto permite privacidad local y evita introducir MinIO antes de tener
claro el ciclo de vida.

Referencia: `docs/architecture/storage-and-raster-lifecycle.md`.

La integración GEE está documentada en
`docs/architecture/gee-studio-integration.md`; la descarga directa está
limitada a áreas pequeñas por `getDownloadURL`.

### Diagnóstico GEE histórico al 2026-11-11 (superado)

- El backend recibió el POST de conexión y de stack, creó un job y falló antes
  de construir el compositado: ee.data.getAsset no pudo leer
  projects/teledeteccion-497716/assets/OHIGGINS_2024.
- El Code Editor muestra el asset bajo la identidad activa del navegador; GeoCrop
  usa cerezos-batch@cerezos-503113.iam.gserviceaccount.com. Hay que compartir el
  asset/carpeta con esa cuenta o configurar una identidad que tenga permisos.
  La app ahora muestra un diagnóstico específico de acceso.
- La pestaña Tasks vacía es esperada: el flujo actual usa getDownloadURL, que
  descarga directamente y no crea tareas batch. Para ver Tasks y procesar áreas
  grandes hace falta implementar exportación a Drive o Cloud Storage y acordar
  destino y retención.
- La captura del Code Editor también muestra el import users/andresjwv/prueba1
  no encontrado; es un error del script abierto allí, distinto del request del
  Studio.
- La base conserva un job CatBoost/model_training en estado running desde
  2026-11-11 11:27 UTC, sin actualización posterior y sin actividad de worker
  observada al revisar. No se cambió ese registro.

## Riesgos que no deben olvidarse

- Falta configurar root de almacenamiento, retención, cuotas y limpieza.
- Los jobs GEE locales, entrenamiento y predicción todavía dependen de
  `BackgroundTasks`; `model-importer` solo convierte `.pkl`, no es un worker
  durable para esos jobs.
- Las rutas legacy no tienen ownership completo por usuario/proyecto.
- La ruta `secrets/gee_service_account.json` no se inspeccionó durante la
  auditoría. Revisa sus permisos de forma local y rótala si se compartió o se
  expuso; no copies su contenido a documentación ni a logs.

## Próximo recorrido

El asset `CEREZO_2022_MAULE_CC` contiene 9344 polígonos de una sola clase;
para un clasificador se necesitan ejemplos etiquetados de otras clases. La
descarga interactiva del dataset de 60 bandas agotó el tiempo de Earth Engine.
Se optimizó el límite espacial de los composites sin sustituir los polígonos
de muestreo; una comparación puntual de 60 bandas coincidió. La extracción
se dividió en lotes de 500 polígonos y se probó con 1000 polígonos reales.
La extracción del asset completo terminó: 38.921 muestras, 60 variables y
7.856 parcelas con datos. Para entrenar aún faltan ejemplos etiquetados de
otras clases.

El plan revisado de clasificación multiclase y Sentinel-1 está en
`tasks/multiclass-sentinel1-implementation.md`. La opción original de cerezo
binario y 50 variables sigue predeterminada. El perfil experimental de 60
variables requiere generar un nuevo dataset, entrenar de nuevo y exportar una
imagen compatible. Falta validar paridad real de CSV/GeoTIFF y el rendimiento
con zonas independientes; una clasificación multiclase asigna toda entrada
válida a una clase conocida, sin identificar automáticamente lo desconocido.
Una consulta pequeña a Earth Engine para la temporada 2023 confirmó que el
perfil combinado construye 60 bandas con el orden previsto.

1. confirmar si se eliminan los 3 GeoTIFF fuente preservados del proyecto 17;
2. almacenamiento configurable y rutas relativas;
3. retención/cuotas y eliminación segura;
4. worker durable y versionado de artefactos;
5. ownership, autenticación y protección de secretos.
6. compartir `OHIGGINS_2024` y `CEREZO_2022_MAULE_CC` con la cuenta de servicio
   configurada y validar inspección/descarga.

## Enlaces de navegación

- Grafo corto: `/home/dev/Desarrollos_CEN/GeoCropAI/docs/CONTEXT_GRAPH.md`
- Contexto AI: `/home/dev/Desarrollos_CEN/GeoCropAI/docs/AI_CONTEXT.md`
- Plan: `/home/dev/Desarrollos_CEN/GeoCropAI/tasks/plan.md`
- Pendientes: `/home/dev/Desarrollos_CEN/GeoCropAI/tasks/todo.md`
- Grafo navegable: `/home/dev/Desarrollos_CEN/GeoCropAI/graphify-out/graph.html`
- Informe graphify: `/home/dev/Desarrollos_CEN/GeoCropAI/graphify-out/GRAPH_REPORT.md`

## Organización del repositorio — 2026-11-19

Todo el material histórico se consolidó en una única carpeta física
`/home/dev/Desarrollos_CEN/GeoCropAI/legacy/`: código V1, respaldos, cachés,
auditorías, historiales, manuales antiguos y experimentos retirados. El paquete
Python conserva esa ruta porque las pruebas de caracterización/shadow importan
el shim V1; Studio mantiene V2 como ruta operacional. Compose monta `legacy/`
en solo lectura y usa los checkpoints archivados como semilla de volúmenes
vacíos. Los datos, modelos, stacks, ground truth, experimentos vigentes, Obsidian
y Graphify permanecen en sus ubicaciones. No se eliminaron archivos.

El inventario completo de primer nivel está en
`/home/dev/Desarrollos_CEN/GeoCropAI/docs/ROOT_INVENTORY.md`; las fuentes
documentales vigentes están indexadas en `docs/README.md`.

Graphify regeneró `graph.json` y `GRAPH_REPORT.md` el 2026-11-20: 153136 nodos,
237429 aristas y 5795 comunidades. `graph.html` conserva la visualización del
2026-11-19 porque rebasa el límite de 5000 nodos; la regeneración elevando el
límite a 6000 no terminó en tiempo razonable. Consultar el JSON y el reporte,
no el HTML, para el estado actual.

Tras las modificaciones de dependencias/código del 2026-11-20 se ejecutaron
`graphify update .` y `graphify update . --no-cluster`. Las dos pasadas
reextrajeron correctamente los archivos AST modificados; la segunda actualizó
`graph.json`, y `graphify query` confirmó **153148 nodos**. La generación global
de comunidades/reportes tomó más de cinco minutos y se interrumpió. Por eso
`GRAPH_REPORT.md` conserva la versión de las 11:15 UTC (153136 nodos,
237429 aristas y 5795 comunidades); `graph.html` es todavía anterior. Consultar
`graphify query`/`graph.json` para el código actual; no usar el reporte ni HTML
como inventario completo actualizado hasta la próxima regeneración exitosa.

## Auditoría de seguridad, desarrollo y rendimiento — 2026-11-20

- Se revisaron autenticación y autorización, cargas grandes y ZIP, OAuth/GEE,
  importación de modelos, CORS, Nginx, Compose, dependencias y flujos GIS. Las
  skills ECC de seguridad/perímetro y revisión de código, junto con skills de
  calidad, rendimiento y documentación, guiaron la revisión; un agente de
  seguridad hizo una inspección independiente.
- El checkout ahora exige `API_KEY` y `POSTGRES_PASSWORD`, enlaza API y
  Streamlit a loopback, limita requests aunque falte `Content-Length`, aplica
  throttling de login/registro y extrae ZIP de shapefile por streaming con
  límites de cantidad/tamaño. El endpoint legacy de enriquecimiento usa spool
  temporal, procesa un trabajo por proceso y no permite borrar trabajos activos.
- La API ya no deserializa `.pkl` en `/modelo/cargar`; devuelve HTTP 410. La
  importación de Studio usa `model-importer` aislado. Docker confirmó red none,
  raíz de solo lectura, `no-new-privileges`, `CapDrop=ALL` y el único montaje de
  la cola; el supervisor lanza `pickle.load` en un hijo UID/GID 1001. No se
  ejecutó un pickle malicioso de prueba. Las URLs de capas dejaron de incluir
  el bearer token y los trabajos de predicción interrumpidos se registran como
  terminales al iniciar la API.
- Se formalizaron requisitos, trazabilidad ISO/NIST/OWASP, auditorías de
  seguridad y calidad, decisiones técnicas y el runbook. La matriz expresa
  alineación de ingeniería, no certificación.
- En la verificación del 2026-11-20, la suite aislada pasó **465 tests**, con
  **3 xfail**, 0 fallidos y 975 warnings. Se excluyeron `legacy/tests` y
  `tests/test_api.py`, que requiere una base de integración sembrada. El
  escaneo `pip-audit` de dependencias directas y transitivas no encontró
  avisos; `npm audit` reportó 0 vulnerabilidades; `pip check` pasó.
- Vite se actualizó a 6.4.6; Pillow a 13.0.0; Streamlit a 1.67.0;
  `cryptography` a 50.0.2 y MLflow a 3.18.0. Se retiró el paquete sin uso
  `python-jose` y se deshabilitó explícitamente MLflow AI Gateway. XGBoost usa
  el paquete oficial CPU 3.2.0: no se configura GPU y el tamaño de las imágenes
  Python bajó de 4,94 GB a 3,81 GB (aprox. 23 %).
- Se verificó la carga chunked sintética de 201 MiB: el middleware devuelve
  HTTP 413 al superar el límite genérico de 200 MiB sin guardar un archivo de
  ese tamaño. Los límites efectivos observados son 3 GiB para GeoTIFF y 2 GiB
  para ZIP.
- Después del despliegue, API, web, dashboard, PostgreSQL y MLflow están
  saludables; model-importer está activo. API `/health` devolvió 200 y web
  `/health` `healthy`. En 40 solicitudes internas secuenciales, API p50/p95
  fue 1,04/1,38 ms y web 0,45/0,62 ms. Son healthchecks, no mediciones de
  predicción, entrenamiento o carga geoespacial.
- MLflow se respaldó y migró desde una copia probada con el servicio detenido.
  La base real pasó `PRAGMA integrity_check` y conserva su experimento. No había
  jobs de GeoCrop ni corridas MLflow activos; `.env` no se modificó en esta
  actualización.
- El runtime local ya se actualizó: se generó una API key, se verificó la
  contraseña PostgreSQL existente sin rotarla, no había jobs activos y se
  respaldaron PostgreSQL, `app_data`, `app_models` y MLflow. Los healthchecks
  quedaron correctos y los puertos host en loopback. Los respaldos están en
  `legacy/backups/deployments/pre-runtime-rebuild-2026-11-20/`; `.env` está en
  modo 0600. No usar `docker compose down -v`.
- Próxima mejora de rendimiento: perfilar vectorización raster y carga de
  GeoJSON por viewport con datos reales, medir RSS/latencia y verificar
  equivalencia espacial antes de alterar esas rutas.
- Una inspección nueva de solo lectura a `CEREZO_2022_MAULE_CC` respondió HTTP
  200 en `/api/v1/projects/17/gee/asset` con OAuth del usuario y el proyecto
  `teledeteccion-497716`. Esto valida lectura de ese asset; no verifica el
  asset `OHIGGINS_2024` ni una exportación a Drive.
- Pendiente externo: revisión independiente de sesión/XSS y pentest autorizado.
  Tampoco se midió inferencia/entrenamiento con insumos científicos grandes.
