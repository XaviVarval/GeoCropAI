# Arquitectura de archivos, rasters y modelos

Fecha: 2026-11-11

## Objetivo

GeoCropAI procesa archivos geoespaciales y modelos que pertenecen al usuario.
La base de datos debe registrar identidad, ownership, estado, checksums y
metadata, pero no debe convertirse en un contenedor de GeoTIFF, CSV o pickles.
El mapa debe consumir una representación autorizada del artefacto, y no
exponer rutas internas del servidor.

## Almacenamiento vigente en Docker Compose

La API guarda los archivos en el volumen nombrado `app_data`, montado dentro
del contenedor en `/app/data`. En el despliegue Compose actual, los CSV quedan
en `/app/data/projects/{project_id}/datasets/`; los rasters y demás archivos
del proyecto también se guardan bajo `/app/data`. Los checkpoints de modelos
van al volumen nombrado `app_models`, montado en `/app/models`.

Los volúmenes son almacenamiento persistente administrado por Docker: los
datos no están dentro de la imagen del contenedor ni se pierden al recrear la
imagen. El nombre físico incluye el nombre del proyecto Compose; en este
entorno es `geocropai_app_data`. Para consultar la ruta del host en cualquier
instalación:

```bash
docker volume inspect geocropai_app_data --format '{{ .Mountpoint }}'
```

En este servidor esa ruta es `/var/lib/docker/volumes/geocropai_app_data/_data`.
MinIO no está configurado actualmente. PostgreSQL/PostGIS conserva el catálogo,
las relaciones y los metadatos, no los bytes del CSV o GeoTIFF. Cada objeto registra
al menos `project_id`, `owner_id`, tipo, nombre original, ruta interna,
checksum SHA-256, tamaño, MIME, fecha, CRS, bounds, bandas, nodata y estado.
El binario no se guarda como `bytea` en PostgreSQL. La ruta nunca llega al
navegador: el API la resuelve contra raíces allowlisted y sirve el contenido
sólo después de comprobar ownership.

### Importación de checkpoints `.pkl`

Studio admite checkpoints `.pkl` de confianza y paquetes `.zip` portables. La
carga directa no deserializa el pickle en el proceso API: la API escribe el
archivo temporalmente en el volumen nombrado `model_import_queue`; el servicio
`model-importer` lo convierte a formato nativo portable y devuelve el ZIP para
validación. Tras completar o fallar la solicitud, la cola se limpia. Solo el
ZIP portable validado queda en `app_models`.

El conversor no tiene red, ejecuta con filesystem raíz de solo lectura, no
monta `app_data`, `app_models` ni `secrets`, y tiene límites de 4 GiB de memoria,
2 CPU y 180 segundos por conversión. El volumen compartido solo contiene las
solicitudes temporales. Pickle puede ejecutar código durante la carga; estas
medidas reducen la exposición, pero no hacen confiable un archivo de origen
desconocido. El checkpoint debe ser binario, compatible con un algoritmo
admitido e incluir los 50 nombres ordenados de `cerezo_sentinel2_50_v1`.

## Ciclo de vida

```text
uploaded → validated → published → processing → succeeded
                                      └──────→ failed
published/succeeded → expired → deleted
```

- **Datasets y rasters de entrada:** por defecto privados y retenidos mientras
  el proyecto exista; una política `session`, `30d`, `90d` o `keep` define si
  se limpian automáticamente.
- **Modelos entrenados:** se conservan hasta archivado/eliminación explícita,
  porque un resultado debe poder reproducirse con el mismo checkpoint.
- **Predicciones y previews:** son derivados; pueden regenerarse y tienen una
  retención independiente más corta.
- **PostgreSQL:** conserva metadata de objetos eliminados durante un periodo
  breve para auditoría y luego elimina el registro; la eliminación física debe
  ser idempotente y comprobada contra la raíz de storage.

## Contrato funcional del raster

1. Al subir un GeoTIFF se valida extensión, magic bytes, límite de tamaño,
   CRS, dimensiones, bandas, nodata, bounds y descripciones de bandas.
2. Se crea una capa fuente privada y un preview PNG autorizado para el mapa.
3. El panel de capas permite mostrar/ocultar, seleccionar, ajustar opacidad y
   hacer zoom a la extensión. Una capa nueva se muestra inmediatamente.
4. Antes de crear una predicción se compara el modelo con el stack raster. Se
   aceptan nombres exactos y el alias seguro de sufijo temporal, por ejemplo
   `B11_flor23 → B11_flor`, únicamente si la coincidencia es única.
5. Si falta una feature, el API responde `422 RASTER_FEATURE_MISMATCH` con las
   bandas faltantes y disponibles; no se crea un job que vaya a fallar después.
6. Una predicción exitosa publica tres capas derivadas: probabilidad, máscara y
   polígonos. Se hidratan automáticamente en el mapa, pero cada una queda
   seleccionable y ocultable de forma independiente.

## Evolución a MinIO/PostGIS

### Fase local — ahora

- Volúmenes Docker nombrados `app_data`, `app_models` y `mlflow_data`.
- PostgreSQL sólo para catálogo, permisos, jobs y métricas resumidas.
- API local con descarga autorizada y previews pequeños.
- Respaldos de los volúmenes Docker; la ruta del host se consulta con
  `docker volume inspect`.

### Fase multiusuario — siguiente

- MinIO/S3 para objetos inmutables con `object_key` estable.
- PostgreSQL guarda `storage_backend`, `bucket`, `object_key`, checksum,
  versión y política de retención.
- El API emite URLs firmadas de corta duración o hace proxy autorizado.
- Un worker de garbage collection elimina objetos sin referencias después de un
  periodo de gracia.

### Fase de escala geoespacial

- Convertir rasters grandes a Cloud-Optimized GeoTIFF cuando sea posible.
- Servir tiles raster server-side; el navegador no descarga un TIFF completo.
- Mantener PostGIS para vectores, polígonos, índices espaciales y consultas,
  no para almacenar imágenes completas.
- Mover entrenamiento/predicción a un worker separado con cola, manteniendo el
  mismo contrato `jobs` y los mismos estados persistentes.

## Seguridad y privacidad

- Toda lectura y mutación verifica pertenencia al proyecto.
- El cliente recibe IDs y endpoints, nunca rutas del filesystem.
- Las subidas se validan por contenido, no sólo por extensión; se aplican
  límites de tamaño y nombres sanitizados.
- El API almacena y usa modelos portables validados. La conversión de `.pkl`
  ocurre en el servicio aislado `model-importer`; solo se deben subir archivos
  propios y confiables.
- Los errores se guardan en el job con un mensaje acotado; el navegador recibe
  un código accionable, sin stack traces ni secretos.
- Las políticas de retención se muestran al usuario antes de iniciar el
  procesamiento y deben incluir una acción de eliminar/exportar.

## Plan de implementación

1. Completar el vertical local: capas reemplazables, previews automáticos,
   validación previa modelo/GeoTIFF y capas de salida seleccionables.
2. Cambiar `docker-compose` para aceptar rutas del host sin romper los
   volúmenes actuales; documentar backup y restauración.
3. Extender `StudioArtifact` con `storage_backend`, `object_key`,
   `retention_policy`, `expires_at`, `deleted_at` y estado de validación.
4. Crear un endpoint de metadata/descarga y un job de limpieza idempotente.
5. Separar el worker del proceso API y hacer que los jobs sobrevivan reinicios.
6. Agregar un adaptador S3/MinIO detrás del mismo contrato de artifacts; la UI
   no debe saber si el objeto está en disco local o en MinIO.
7. Incorporar tiles/COG sólo cuando el preview ya no sea suficiente para el
   tamaño real de los rasters.

## Criterios de aceptación

- Un usuario puede cargar dos GeoTIFF distintos, incluso repetir el mismo
  archivo después de un error, y cada uno aparece como capa independiente.
- El TIFF de entrada se ve antes de predecir y puede ocultarse sin borrar el
  artefacto.
- Una incompatibilidad de bandas se explica antes de iniciar el job.
- Una predicción compatible publica y muestra probabilidad, máscara y
  polígonos como capas independientes.
- El cierre o reinicio de la API no cambia la ubicación ni la propiedad de los
  artefactos.
- La migración a MinIO sólo cambia el adaptador de storage y configuración, no
  los contratos de proyectos, capas, jobs o predicciones.
