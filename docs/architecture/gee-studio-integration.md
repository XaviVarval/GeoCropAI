# Integración Google Earth Engine en GeoCrop Studio

> Documento histórico de la primera versión con descarga directa pequeña.
> El flujo vigente de CSV y exportación batch a Drive se describe en
> [gee-drive-export.md](gee-drive-export.md). `/gee/stack` ahora devuelve 410;
> no se debe seguir esta página para una instalación nueva.

> Diseño e implementación inicial: 2026-11-11. Diagnóstico de acceso y Tasks:
> 2026-11-11.

## Objetivo

Permitir que un usuario autenticado conecte un proyecto GCP con Earth Engine,
consulte un asset vectorial y descargue un compositado multitemporal compatible
con los modelos de GeoCropAI. El resultado se publica como una capa raster
normal del proyecto y puede entrar directamente al flujo de predicción.

## Flujo implementado

1. El usuario crea o selecciona un proyecto del Studio.
2. Carga un JSON de cuenta de servicio y declara el proyecto GCP.
3. El API valida el JSON, lo guarda en el volumen local del proyecto con modo
   `0600` y sólo registra en PostgreSQL checksum, email, proyecto y ruta interna.
4. El usuario prueba la conexión y consulta el asset; no se muestra la clave
   privada en ninguna respuesta.
5. El usuario puede elegir como origen un asset GEE o una capa vectorial del
   proyecto. Los shapefiles se cargan como ZIP con `.shp`, `.shx`, `.dbf` y `.prj`;
   el API los valida, los transforma a GeoJSON EPSG:4326 y los añade al mapa.
   La FeatureCollection local se construye directamente en Earth Engine, por lo
   que el polígono no necesita publicarse previamente en Assets.
6. Puede solicitar un dataset CSV: el job genera puntos aleatorios por entidad,
   asigna `clase` desde un campo configurable (por defecto `ESPECIE`, positiva
   `CEREZO`) y descarga las 50 features más las etiquetas.
7. O puede solicitar un stack de predicción: el job construye los cinco
   composites Sentinel-2 mediante la lógica existente de `src/data/gee_common.py`,
   genera 50 bandas y descarga un GeoTIFF.
8. El GeoTIFF se valida, se etiquetan sus bandas y se publica con preview en el
   catálogo de capas. La SPA lo muestra y lo ofrece como entrada del predictor.

El enmascarado de nubes usa la banda SCL para no depender de QA60, que el
catálogo Sentinel-2 SR Harmonized documenta como enmascarada entre enero de
2022 y febrero de 2024.

## Usar shapefiles locales

- Comprime los componentes del shapefile en un ZIP. El `.prj` es necesario para
  reproyectar correctamente; el ZIP debe contener un solo archivo `.shp`.
- Carga el ZIP desde el botón de capas o desde el panel GEE y selecciónalo como
  origen. El sistema conserva los atributos para construir el dataset y usa su
  geometría para recortar el stack.
- En la opción CSV, indica el campo de clase y el valor positivo. Para un catastro
  como el de los scripts anteriores, `ESPECIE` y `CEREZO` mantienen esa misma
  convención.
- Esta ruta usa la cuenta de servicio configurada para consultar Sentinel-2,
  pero no necesita que esa cuenta tenga permisos de lectura sobre un asset privado.

## Diagnóstico del intento OHIGGINS_2024

La conexión GEE activa desde Docker se valida, pero la cuenta de servicio
`cerezos-batch@cerezos-503113.iam.gserviceaccount.com` no puede leer los assets
privados del proyecto `teledeteccion-497716`. Que un asset aparezca en el Code
Editor solo confirma acceso para la identidad Google del navegador. Para usar
directamente esos assets hay que dar acceso a la cuenta de servicio desde el
Asset Manager o IAM; la alternativa local SHP/ZIP evita ese permiso de lectura.

La operación actual usa ee.Image.getDownloadURL; por eso **no crea una tarea en
la pestaña Tasks de Earth Engine**. La pestaña vacía de la captura es coherente
con el flujo implementado, no prueba que no haya llegado el request al backend.
Earth Engine separa este mecanismo de las exportaciones batch
[Export.image.toDrive / Export.image.toCloudStorage](https://developers.google.com/earth-engine/guides/exporting_images), que sí crean tareas. La descarga directa está destinada a
archivos pequeños y tiene límites de 32 MB y 10.000 píxeles por dimensión
([documentación de getDownloadURL](https://developers.google.com/earth-engine/apidocs/ee-image-getdownloadurl)).

Para procesar áreas que excedan esos límites, sigue siendo necesario un modo
batch con destino autorizado (Drive o un bucket Cloud Storage), seguimiento de
estados y posterior importación del GeoTIFF al almacenamiento del proyecto.
Ese destino y su retención siguen pendientes; no se inicia una exportación sin
configurarlos.

## Contrato API

- `GET /api/v1/projects/{project_id}/gee/status`
- `POST /api/v1/projects/{project_id}/gee/credentials`
- `POST /api/v1/projects/{project_id}/gee/test`
- `POST /api/v1/projects/{project_id}/gee/asset`
- `POST /api/v1/projects/{project_id}/gee/dataset` (acepta `asset_id` o `layer_id`, más los campos de clase)
- `POST /api/v1/projects/{project_id}/gee/stack` (acepta `asset_id` o `layer_id`)

Los errores usan `detail.code` y `detail.message`. Las operaciones GEE están
protegidas por sesión y frontera de proyecto.

## Credenciales y privacidad

- En desarrollo se admiten credenciales por proyecto o el secreto montado por
  Docker mediante `GEE_SERVICE_ACCOUNT_KEY_PATH`.
- No se guarda el JSON completo en PostgreSQL ni se devuelve por API.
- La clave privada no se registra en logs.
- El archivo existente `secrets/gee_service_account.json` debe rotarse y no
  debe entrar a Git, backups públicos ni imágenes Docker.
- Para un despliegue multiusuario real se debe reemplazar este archivo local
  por un secret manager o KMS y completar ownership/rotación/auditoría.

## Restricción deliberada de descarga

La primera versión utiliza `ee.Image.getDownloadURL` para importar directamente
al workspace. Earth Engine limita esta operación a descargas pequeñas (32 MB y
dimensiones de grilla de hasta 10.000); áreas grandes deberán usar un job de
exportación a Cloud Storage y un adaptador de importación posterior.

## Acceso a assets y caso de prueba actual

El formulario queda preconfigurado con:

```text
projects/teledeteccion-497716/assets/CEREZO_2022_MAULE_CC
```

La conexión configurada como cerezos-batch@cerezos-503113.iam.gserviceaccount.com
autentica, pero el intento más reciente no pudo leer el asset OHIGGINS_2024.
El siguiente paso operativo es compartir ese asset o su carpeta con esa cuenta
de servicio, o configurar una identidad que ya tenga acceso. El asset
CEREZO_2022_MAULE_CC también requiere validar permisos antes de usarlo.

## Siguiente fase

- Previsualización GEE antes de descargar.
- Exportación asíncrona a Cloud Storage para regiones grandes.
- Configuración de propiedades de etiqueta distinta de `ESPECIE/CEREZO`.
- Reintentos y cancelación con worker durable.
- Registro de configuración sin secretos, rotación y auditoría por proyecto.
