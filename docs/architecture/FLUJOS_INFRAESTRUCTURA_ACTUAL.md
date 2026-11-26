# Arquitectura y flujos actuales de GeoCropAI

> Vista: [mapa interactivo de arquitectura](../../.archify/architecture-geocropai-actual-20261112-010944/arquitectura-geocropai.html) · [índice de documentación](README.md).

**Revisión:** 2026-11-26

**Alcance:** lectura del grafo Graphify existente, verificación de rutas y procesos en el código, `docker-compose.yml` y estado de contenedores. No describe una arquitectura futura.

## 1. Infraestructura que está corriendo

Los servicios persistentes son `web`, `api`, `db`, `mlflow`, `dashboard`, `model-importer` y `tessera-worker`; `bootstrap` es de una sola ejecución para inicializar volúmenes. `model-importer` procesa la cola temporal de conversiones `.pkl`. `tessera-worker` es privado, usa Python 3.12 y atiende la preparación TESSERA optativa.

```mermaid
flowchart LR
    user[Usuario / navegador] -->|:3000| web[web · SPA React servida por Nginx]
    web -->|API REST dentro de cerezos_net| api[api · FastAPI :8000]
    dashboard[dashboard · Streamlit :8501] -->|API_URL interno| api

    api -->|SQL / metadata y estado| db[db · PostgreSQL 15 + PostGIS 3.3]
    api -->|tracking interno| mlflow[mlflow :5000]
    api -->|API Earth Engine| gee[Google Earth Engine]
    api -->|HTTP interno autenticado| tessera[TESSERA worker · Python 3.12]
    tessera -->|lecturas de bloques Zarr públicos según coordenadas locales| source[TESSERA data.source.coop]
    gee -->|Export.image.toDrive| drive[Drive de la cuenta Google autorizada]
    api -->|checkpoint .pkl temporal| importqueue[(model_import_queue)]
    importqueue --> importer[model-importer · sin red]
    importer -->|ZIP portable convertido| importqueue
    importqueue -->|respuesta temporal| api

    db --- pgdata[(volumen pgdata)]
    api --- appdata[(volumen app_data · capas, CSV, TIFF, OAuth key)]
    api --- appmodels[(volumen app_models · modelos)]
    tessera --- appdata
    tessera --- appmodels
    api --- importqueue
    importer --- importqueue
    mlflow --- mlflowdata[(volumen mlflow_data · SQLite y artifacts)]
    bootstrap[bootstrap · seed inicial] -.-> appdata
    bootstrap -.-> appmodels
    bootstrap -.-> mlflowdata
```

- El navegador entra por `web` en el puerto 3000; FastAPI escucha en 8000 dentro de Docker y se publica en `127.0.0.1:8001` por defecto (configurable mediante `GEOCROPAI_API_PORT`). PostgreSQL se publica sólo en `127.0.0.1:5432`; MLflow sólo en `127.0.0.1:5000`; Streamlit sólo en `127.0.0.1:8501`. La web se enlaza a loopback por defecto y su bind se configura con `GEOCROPAI_WEB_BIND_ADDRESS`. No se debe exponer directamente HTTP: el acceso remoto requiere un proxy frontal con TLS y autenticación. `web`, `api`, `db`, `mlflow` y `dashboard` comparten la red interna `cerezos_net`.
- No hay un contenedor GEE: la API llama a Earth Engine. `model-importer` convierte checkpoints `.pkl`; `tessera-worker` prepara imágenes de embedding en una imagen Python 3.12 aislada y no participa en entrenamiento. Ambos workers no tienen puertos publicados. El dashboard Streamlit es otro cliente de la API, separado de la SPA.
- PostgreSQL guarda usuarios, proyectos, capas/datasets como metadata, artifacts y jobs. Los archivos viven en volúmenes Docker; no se guardan los TIFF/CSV grandes como blobs de PostgreSQL.
- MLflow usa actualmente un backend SQLite y artifacts en `mlflow_data`, no PostgreSQL. Es razonable para este despliegue local; para producción conviene definir backups, autenticación y un backend de tracking administrado.

## 2. Entrada de un SHP/ZIP y construcción del dataset

```mermaid
flowchart TD
    shp[Usuario sube SHP empaquetado en ZIP] --> api[FastAPI]
    api --> validate[Valida componentes y .prj]
    validate --> reproject[Repara geometrías y convierte a EPSG:4326]
    reproject --> files[(app_data · GeoJSON de la capa)]
    reproject --> metadata[(PostgreSQL · StudioLayer / StudioArtifact)]

    metadata --> request[Solicita dataset con año, campo de clase, valor positivo y muestreo]
    request --> job[(PostgreSQL · StudioJob queued)]
    job --> localtask[BackgroundTasks dentro del proceso API]
    localtask --> ee[Earth Engine · colección Sentinel-2 SR Harmonized]
    ee --> composite[5 composites medianos · 50 bandas]
    composite --> samples[Genera puntos por polígono y sampleRegions]
    samples --> url[getDownloadURL CSV]
    url --> stream[API descarga y transmite el CSV]
    stream --> csv[(app_data · datasets/*.csv)]
    csv --> registry[(PostgreSQL · StudioDataset + StudioArtifact)]
    registry --> train[Dataset disponible para entrenar]
```

El SHP local no se publica como Asset de GEE: se convierte a GeoJSON y su geometría se envía a Earth Engine como una FeatureCollection. También se puede seleccionar un Asset GEE existente. Para el CSV, GEE crea una URL temporal de descarga y la API trae el resultado al volumen de la plataforma; este flujo **no usa Drive**. La clase se obtiene del atributo seleccionado (por defecto `ESPECIE`) y se deriva la columna `clase` a partir del valor positivo (por defecto `CEREZO`).

La plataforma también acepta CSV propios: los valida, los deja en `app_data` y registra su esquema en PostgreSQL. Las capas vectoriales requieren `.prj` en el ZIP para reproyección; las geometrías que se envían a Sentinel-2 deben ser polígonos. El ZIP se extrae por streaming, acepta hasta 256 miembros y 512 MiB descomprimidos por defecto (`GEOCROPAI_MAX_SHAPEFILE_UNCOMPRESSED_BYTES`); no se usa `extractall`. El flujo legacy de enriquecimiento guarda la carga en un directorio temporal, procesa un job a la vez y no permite borrar un job mientras siga activo (HTTP 409).

## 3. Stack Sentinel-2 grande: exportación a Drive

```mermaid
sequenceDiagram
    actor U as Usuario
    participant SPA as SPA (web)
    participant API as FastAPI
    participant DB as PostgreSQL
    participant EE as Earth Engine
    participant Drive as Drive del usuario Google

    U->>SPA: Selecciona origen, año y preferencia de salida
    SPA->>API: POST /gee/drive/exports (origen + año + export_mode)
    API->>DB: Registra StudioJob + identidad/proyecto GEE
    API->>EE: Export.image.toDrive bajo OAuth del usuario
    EE-->>API: ID de tarea remota
    API->>DB: Guarda task ID y etapa
    EE->>Drive: Uno o varios GeoTIFF en carpeta EarthEngine
    SPA->>API: Consulta jobs (cada 10 s)
    API->>EE: Reconciliación del estado remoto
    EE-->>API: READY / RUNNING / COMPLETED / FAILED
    U->>Drive: Descarga el TIFF o todas las teselas
    U->>SPA: Sube TIFF o ZIP de teselas para predecir
```

- La UI usa `createGeeDriveExport` y envía el origen (capa local o Asset GEE), el año y `export_mode`: `automatic` (predeterminado) o `single_file`. En Automática, GEE decide si divide la exportación en teselas; en un solo archivo se solicita un COG grande, sujeto a los límites de Earth Engine. Si el intento único falla, vuelve a solicitar en Automática. La ruta antigua `/gee/stack` devuelve HTTP 410; la descarga directa de un TIFF grande al servidor está deshabilitada.
- La tarea construye un composite estacional de **50 bandas** (7 bandas Sentinel-2 + 3 índices en 5 ventanas), con mediana por ventana, filtro de nubes fijo, 10 m y un buffer de 1 km alrededor de la geometría. El sufijo de las bandas se mantiene como `23` para compatibilidad con los nombres que espera el modelo. El año modifica la temporalidad consultada; no cambia ese sufijo.
- Earth Engine escribe en la carpeta `EarthEngine` del Drive correspondiente a la cuenta Google que autorizó la conexión. El ID de proyecto GEE seleccionado determina el contexto/cuota de Earth Engine; el cliente OAuth JSON identifica la aplicación y **no** es la cuenta de Drive ni concede capacidad de cómputo.
- La plataforma actualiza el estado de la tarea GEE, pero no descarga el TIFF desde Drive, no crea ZIP y no verifica el archivo mediante Drive API. Después de `COMPLETED`, el usuario descarga el TIFF único y lo sube, o descarga todas las teselas de esa misma tarea, las comprime en ZIP y sube el mosaico.

## 4. OAuth y propiedad de las credenciales

Cada autorización Google está asociada a un usuario y proyecto GeoCropAI. El usuario puede cargar su propio JSON OAuth de tipo **Aplicación web**; la API valida que incluya exactamente la URL de retorno configurada para el sistema. Luego el usuario inicia el consentimiento Google en el navegador. La API intercambia el código OAuth con PKCE y guarda el refresh token cifrado; los secretos no se devuelven al navegador.

El JSON de cliente y el token son registros distintos: el secreto del cliente y el refresh token se cifran en PostgreSQL con una llave Fernet que se conserva en `app_data`. Esa llave y el backup de PostgreSQL deben respaldarse juntos. Si la URL pública cambia, cada cliente OAuth propio debe autorizar la nueva URL y el usuario debe reconectar.

Hay además un flujo separado para JSON de **cuenta de servicio**. Puede servir para algunas consultas GEE/CSV, pero no representa una cuenta personal de Drive y no sirve para exportar a `toDrive`. Para stack a Drive el código exige OAuth de usuario y verifica que la identidad y el proyecto GEE no hayan cambiado desde que se creó el job. El administrador de GeoCropAI administra usuarios de la plataforma; no necesita prestar su propia cuenta GEE ni sus cuotas a los demás.

## 5. CSV/TIFF propios, entrenamiento y predicción

```mermaid
flowchart LR
    csv[CSV propio o CSV GEE] --> data[(app_data · datasets)]
    raster[TIF propio o TIFF descargado de Drive] --> rasterupload[API por streaming]
    rasterupload --> rasterdata[(app_data · layers)]
    rasterdata --> prep{¿Modelo TESSERA?}
    prep -->|sí; consentimiento por operación| tesserajob[StudioJob / TESSERA worker]
    tesserajob -->|lectura local de coordenadas; consulta HTTP de bloques| tessera[Embeddings TESSERA públicos]
    tessera --> enriched[GeoTIFF TESSERA 128/188 bandas]
    enriched --> rasterdata
    data --> trainjob[StudioJob / BackgroundTasks]
    trainjob --> train[train_model]
    train --> model[(app_models · checkpoint del entrenamiento)]
    train --> experiment[(PostgreSQL · experimento y métricas)]
    pkl[Usuario sube modelo .pkl] --> apiimport[API · cola temporal]
    apiimport --> queue[(model_import_queue)]
    queue --> importer[model-importer · conversión aislada]
    importer --> portable[ZIP portable]
    portable --> apiimport
    apiimport --> imported[(app_models · ZIP validado)]
    rasterdata --> predictjob[StudioJob / BackgroundTasks]
    model --> predictjob
    imported --> predictjob
    predictjob --> predict[Predicción raster por ventanas]
    predict --> prob[probability.tif]
    predict --> binary[binary.tif]
    predict --> polygons[polygons.geojson]
    prob --> outputs[(app_data + StudioLayer / StudioArtifact)]
    binary --> outputs
    polygons --> outputs
    outputs --> map[Capas del proyecto / mapa]
    user[Usuario] -->|solicita cancelar| cancelapi[API confirma señal cancelling]
    cancelapi --> predictjob
    predictjob --> cancelcheck[Worker comprueba la señal en puntos seguros]
    cancelcheck --> cleanup[Elimina salidas parciales]
```

El GeoTIFF subido se valida y sus bandas se contrastan con los nombres de features del modelo antes de predecir. La predicción lee por ventanas y genera una capa de probabilidad, una máscara binaria y polígonos GeoJSON; las tres quedan registradas para el mapa. La carga TIFF grande usa streaming y hoy tiene un límite configurable de 3 GiB. La cancelación confirma primero el estado del job y se aplica en el siguiente punto seguro; las salidas parciales se limpian. Las predicciones terminales tienen una acción de borrado que elimina sus capas derivadas y registros, conservando el TIFF de entrada.

El flujo TESSERA de Studio puede crear un CSV de entrenamiento desde polígonos etiquetados de GEE o preparar un TIFF de inferencia. El worker usa `.geo` localmente para leer bloques del Zarr público; las solicitudes HTTP pueden revelar qué zona cubren esos bloques, pero no envían las etiquetas, muestras CSV, valores Sentinel ni IDs/nombres de assets. El dataset conserva `polygon_id` y `especie_original`; `clase` mantiene el indicador binario CEREZO/resto. El entrenamiento permite usar `especie_original` como objetivo multiclase. El modelo registra contrato y orden de variables. Para inferir, el worker enriquece el TIFF Sentinel de 60 bandas con 128 embeddings anuales 2024, registra la capa resultante y la selecciona. La inferencia sigue siendo una acción manual. La ruta admite modelos binarios y multiclase con TESSERA v1.1/dClimate 2024, una zona UTM por imagen y salida estimada de hasta 3 GiB. Los CSV GEE se descargan en lotes de hasta 32 MiB por solicitud y el acumulado local tiene un tope predeterminado de 256 MiB, configurable mediante `GEOCROPAI_MAX_GEE_DATASET_DOWNLOAD_BYTES`. Las operaciones muestran avance y permiten cancelación; si API/worker se reinicia, no se reanudan automáticamente.

Studio acepta modelos importados en `.zip` portable o `.pkl` de confianza. El segundo se convierte mediante `model-importer`, que no tiene red ni monta los volúmenes de datos, modelos o secretos; solo el ZIP validado se registra en `app_models`. La ruta legacy `/modelo/cargar` responde HTTP 410 y no deserializa pickles dentro de la API. Las predicciones consultan cancelación en puntos seguros y liberan su transacción inicial antes del cálculo para que el avance y la cancelación no se bloqueen mutuamente. Las predicciones terminadas pueden borrarse junto con sus salidas; las imágenes de entrada se conservan.

## 6. Hallazgos y prioridades

### Visualización del mapa

Las capas vectoriales grandes se sirven en dos escalas: una imagen general
transparente derivada y almacenada en caché cubre toda la extensión; el endpoint
`/api/v1/layers/{layer_id}/viewport` entrega geometrías GeoJSON de la ventana
actual para inspección y selección. El endpoint
`/api/v1/layers/{layer_id}/overview.png` genera la cobertura general en segundo
plano y respeta filtros de atributos/clases. Las categorías del inspector se
completan con metadatos, aunque la ventana consultada no contenga ejemplos de
ellas. Los rasteres se presentan con
`/api/v1/layers/{layer_id}/tiles/{z}/{x}/{y}.png`, leyendo solo la ventana
necesaria del GeoTIFF. Estas cachés son derivadas: no alteran los archivos
fuente ni las exportaciones completas. Al alejar, entidades menores que un
píxel pueden agregarse en el resumen; acercando se recupera el detalle vectorial.

1. **La división GEE está alineada con lo conversado:** CSV pequeño/usable entra al proyecto automáticamente; el stack grande se exporta a Drive de la persona y el usuario lo sube cuando vaya a predecir.
2. **Drive es una etapa manual, no una integración de importación.** Si más adelante se desea eliminar la descarga/re-carga manual, se puede añadir un importador que copie el resultado de Drive a `app_data`; eso no elimina el espacio local requerido ni el tiempo de transferencia.
3. **Los trabajos locales no se reanudan tras reinicio.** La API coordina dataset, entrenamiento y predicción; el ajuste del modelo corre en un proceso hijo aislado para permitir su cancelación, y la preparación TESSERA corre en un worker separado. Estas colas no son durables: tras reinicio, el estado se reconcilia como `failed` o `cancelled` y no se reintenta automáticamente. La exportación a Drive sí cuenta con reconciliación del estado remoto de Earth Engine.
4. **El estado `COMPLETED` lo confirma Earth Engine, no Drive API.** No equivale a comprobar independientemente que el GeoTIFF esté visible en la carpeta esperada. La UI muestra estado/etapa y consulta jobs cada 10 segundos.
5. **Respaldo y capacidad:** guardar juntos `pgdata` y `app_data` (incluida la llave OAuth); vigilar espacio en `app_data` para TIFF de hasta 3 GiB más salidas de predicción, ZIP de mosaico de hasta 2 GiB comprimidos y 16 GiB descomprimidos por defecto; revisar también límites/timeouts de cualquier proxy delante de Docker.

## Fuentes de implementación

- [Servicios, puertos, dependencias y volúmenes](../../docker-compose.yml#L11)
- [Subida y reproyección SHP/ZIP](../../src/api/routes/studio.py#L1219), [ingesta de capas](../../src/api/routes/studio.py#L2070)
- [Solicitud y ejecución del CSV GEE](../../src/api/routes/studio.py#L1786), [muestreo y descarga CSV](../../src/data/gee_studio.py#L533)
- [Exportación Sentinel-2 a Drive](../../src/api/routes/studio.py#L1927), [tarea `toDrive`](../../src/data/gee_studio.py#L263), [composites y bandas](../../src/data/gee_common.py#L118)
- [OAuth GEE/Drive](../../src/api/routes/studio.py#L404), [configuración/PKCE](../../src/data/gee_oauth.py#L68)
- [Subida CSV](../../src/api/routes/studio.py#L858), [subida TIFF por streaming](../../src/api/routes/studio.py#L2193), [entrenamiento](../../src/api/routes/studio.py#L947), [predicción](../../src/api/routes/studio.py#L1424)
- [Detalle anterior de exportación GEE/Drive](gee-drive-export.md)
