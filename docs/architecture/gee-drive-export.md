# Earth Engine: CSV en Studio y composite Sentinel-2 a Drive

## Alcance vigente

El usuario elige una capa vectorial del proyecto (ZIP de shapefile con `.shp`,
`.shx`, `.dbf`, `.prj`, o GeoJSON), una FeatureCollection en Assets de GEE o,
para la imagen, un polígono AOI que dibuja en el mapa y guarda como capa.
Studio transforma la capa subida a WGS84 y ofrece dos operaciones distintas:

1. **Dataset CSV**: muestrea los polígonos con 50 variables Sentinel-2 y guarda
   el CSV en el proyecto para entrenar. Cada lote de descarga mantiene el
   límite de 32 MiB de Earth Engine y el CSV agregado local admite 256 MiB por
   defecto (`GEOCROPAI_MAX_GEE_DATASET_DOWNLOAD_BYTES`); se puede reducir
   `puntos por polígono` o ajustar el límite local en `.env`.
2. **Imagen a mi Drive**: solicita a GEE una exportación batch de un composite
   estacional de 50 bandas a 10 m. El único parámetro de imagen es el año de la
   temporada (junio de ese año a abril del siguiente); los nombres de banda
   usan el sufijo histórico `23` para corresponder al CSV generado aquí. La
   región es la unión de los polígonos con buffer de 1 km, como en el script
   legado. Earth Engine escribe uno o varios GeoTIFF en la carpeta `EarthEngine`
   del Drive de la cuenta autorizada por el usuario. El usuario puede dejar que
   GEE elija entre un archivo y varias teselas, o pedir un único GeoTIFF COG
   sujeto a los límites de Earth Engine. Si el intento de archivo único excede
   esos límites, debe reintentarse en modo automático. La API no transfiere el
   TIFF grande ni crea una capa local automáticamente.

### Preferencia de salida de la exportación

En **Detección → Importar imagen desde GEE**, el usuario puede elegir:

- **Automática** (`automatic`, predeterminada): GeoCrop no impone un tamaño de
  archivo; Earth Engine aplica sus reglas y puede guardar un GeoTIFF o varias
  teselas espaciales.
- **Intentar un solo GeoTIFF** (`single_file`): GeoCrop solicita un COG con una
  dimensión máxima de tesela de 131072 píxeles. Es una preferencia, no una
  garantía: tamaño, cuota y capacidad temporal de Earth Engine pueden hacer que
  la tarea falle. Si falla, vuelve a enviarla en modo automático.

Ambos modos ejecutan **una exportación del mismo composite**. No solicitan una
imagen por escena ni cambian bandas, temporalidad, resolución o área. Earth
Engine no empaqueta sus teselas en ZIP: cuando la salida automática produce
varios TIFF, descarga todas las piezas de esa misma tarea desde Drive y
comprímelas juntas para subirlas como mosaico. Para una salida de un solo TIFF,
usa **Subir TIFF**. No hay importación automática desde Drive.

El usuario puede, por separado, subir un CSV, entrenar un modelo, bajar el
GeoTIFF de su Drive y subirlo a Studio para predecir y vectorizar. Esos flujos
no dependen del nuevo OAuth. Los `.tif/.tiff` se envían por streaming a
`POST /api/v1/projects/{id}/rasters`, con un límite inicial de 3 GiB configurable
(`GEOCROPAI_MAX_RASTER_UPLOAD_BYTES`); el navegador no carga el archivo entero
en memoria. Para TIFF superiores al límite se requiere verificar espacio
disponible, proxy y volumen Docker antes de ajustar la configuración.

Una exportación GEE grande puede aparecer en Drive como varias teselas TIFF
espaciales con el mismo prefijo. No son fechas ni composites adicionales: las
50 bandas y cinco ventanas ya están dentro de cada pieza. Para predecir todo
el conjunto, descarga todas las piezas de esa tarea, comprímelas en un ZIP y
súbelo desde **Detección → Subir mosaico GeoTIFF (ZIP)**. El endpoint
`POST /api/v1/projects/{id}/rasters/mosaic` transmite el ZIP sin cargarlo en
memoria, comprueba rutas peligrosas y límites, valida CRS, bandas/nombres,
resolución, alineamiento, duplicados, solapes y huecos internos, y guarda un
VRT por proyecto. Cuando los nombres siguen el patrón de teselas de GEE,
también exige un prefijo común para no mezclar exportaciones distintas. El
predictor lo lee en ventanas y publica GeoTIFFs de
probabilidad/máscara y polígonos sobre toda la extensión aportada. El ZIP
original queda descargable desde la capa; borrar esa capa libera su mosaico
si no está referenciado por una predicción. El límite comprimido comparte
`GEOCROPAI_MAX_RASTER_UPLOAD_BYTES`; el límite extraído es
`GEOCROPAI_MAX_MOSAIC_UNCOMPRESSED_BYTES` (16 GiB por defecto). Revisa espacio
del volumen antes de subir/exportar decenas de gigabytes. El mosaico virtual
también tiene un límite de mil millones de píxeles para evitar que un TIFF
pequeño pero con dimensiones declaradas absurdas agote recursos del servidor.

La validación detecta huecos **dentro** de la cuadrícula rectangular de las
piezas entregadas, pero sin un manifiesto externo no puede saber si falta una
fila o columna en el borde. Por eso se debe incluir todo el conjunto de Drive;
un TIFF aislado sigue siendo una capa válida, pero su predicción sólo cubre
esa pieza. No hay importación automática desde Drive en esta iteración.

El AOI dibujado sirve para exportar una imagen de predicción; no tiene clases
ni sustituye los polígonos etiquetados necesarios para construir un dataset
CSV de entrenamiento. No se añaden selecciones libres de mes/fecha ni perfiles
de otros cultivos en el contrato Cerezo vigente.

## Configuración GEE/OAuth por usuario

Cada usuario autoriza su cuenta Google y elige en el panel el ID del proyecto
Google Cloud que usará Earth Engine. Ese proyecto debe tener habilitada la API
de Earth Engine, estar registrado en EE y contar con el acceso/facturación que
Google requiera. Las cuotas y capacidades dependen de la cuenta/proyecto y de
las reglas vigentes de Google; Studio no las amplía ni las comparte entre
usuarios. Para leer un Asset privado, la identidad Google debe tener acceso al
Asset.

El OAuth JSON no es una credencial de Gmail ni configura el plan Earth Engine:
identifica el cliente de una aplicación. GeoCrop puede ofrecer un cliente OAuth
de plataforma como opción predeterminada. Si una organización o usuario quiere
administrar su propio cliente, puede subirlo desde la sección **Configuración
de Google OAuth** del proyecto. El sistema muestra el callback efectivo; antes
de subirlo se debe copiar y registrar exactamente como URI autorizada en el
cliente de tipo **Aplicación web** de Google Cloud Console. Sólo se admite ese
formato; los JSON de cuenta de servicio o de escritorio no sirven para este
flujo. El JSON no se devuelve ni se guarda en bruto: su secreto se cifra con la
llave Fernet del servidor en PostgreSQL. Reemplazar o quitar el cliente propio
desconecta únicamente la autorización Google de ese usuario/proyecto, que se
debe volver a otorgar.

Para operar la opción predeterminada, el administrador puede configurar el
cliente de plataforma en `secrets/google_oauth_client.json` (excluido de Git e
imagen) y `GEE_OAUTH_REDIRECT_URI`. Para clientes propios, esa variable debe
contener el callback público actual de la SPA (por ejemplo
`http://localhost:3000/` en desarrollo), incluso si no existe un JSON global.
En Docker, la llave Fernet que cifra tanto clientes propios como refresh tokens
se genera una vez en el volumen `app_data`; conservar ese volumen y respaldarlo
junto con PostgreSQL. Si se pierde o rota la llave, las credenciales cifradas
no se pueden recuperar y deben volver a cargarse/autorizarse.

En un volumen Postgres ya inicializado, aplicar la migración aditiva
`db/migrations/007_studio_user_oauth_clients.sql` después de
`db/migrations/006_large_raster_sizes.sql`. Los `db/init` sólo se ejecutan al
crear un volumen vacío.
Reconstruir/reiniciar `api` y `web` para aplicar las rutas, interfaz y proxy
`/api` del mismo origen. El proxy desactiva el buffering de requests grandes; si
hay otro proxy delante, ajustar también sus límites y timeouts.

El OAuth solicita acceso offline a Earth Engine y Drive, más identidad Google.
Se usa código de autorización con PKCE y estado de un uso ligado al usuario y
proyecto Studio. El intercambio ocurre en el backend; PostgreSQL guarda sólo
el refresh token cifrado, identidad y proyecto Cloud, nunca el token en una
respuesta HTTP. Cada exportación se ejecuta bajo la identidad Google del dueño
del job, no bajo una cuenta de servicio compartida. El job guarda un hash de
esa identidad y el proyecto EE; si cambian, se bloquea el inicio o se pausa
el seguimiento hasta reconectar la identidad original.

## Seguimiento de tareas

`POST /api/v1/projects/{id}/gee/drive/exports` acepta exactamente un origen
(`layer_id` o `asset_id`), `reference_year` y `export_mode` (`automatic` o
`single_file`; por defecto `automatic`). `Idempotency-Key` evita lanzar
dos tareas por reintento de la misma solicitud; reutilizarla con otros
parámetros devuelve 409. El job guarda antes de iniciar un prefijo descriptivo
con zona/asset, año, perfil de bandas, fecha y doce caracteres únicos del job,
por ejemplo `geocropai_ohiggins_2024_s2s1_60b_20261119_1430_a1b2c3d4e5f6`. No usa el
ID del proyecto, que antes se repetía como `p17`. El job persiste también el ID
que Earth Engine asigna en `start()`. Si la API cae justo
después, puede localizarla de nuevo por la descripción. `GET /api/v1/jobs/{job_id}` y
`GET /api/v1/projects/{id}/gee/jobs` consultan el estado remoto:
`READY`/`RUNNING` siguen activos, `COMPLETED` marca éxito,
`FAILED`/`CANCELLED` muestran el error. Recargar la SPA o reiniciar la API no
interrumpe una tarea enviada a GEE. Si el proceso cae antes de obtener ID
remoto, el job se marca interrumpido para un reintento explícito.

El panel muestra la cuenta Google, nombre de carpeta, prefijo del archivo e ID
de tarea. El selector de predicción ordena los rasters cargados del más reciente
al más antiguo y muestra `Carga #<id>`, nombre y fecha para distinguir nombres
de archivo repetidos. `toDrive(folder=...)` selecciona **por nombre**, no por ID de carpeta:
si existen carpetas duplicadas con ese nombre, Google puede elegir la más
reciente. El estado `COMPLETED` viene de Earth Engine; no equivale a una
verificación independiente mediante Drive API de que el archivo está visible.
Los límites de cuota, tamaño, disponibilidad de escenas y permisos de GEE/Drive
siguen aplicando. Una capa GeoJSON muy grande enviada en línea a GEE puede
exceder los límites de request; en ese caso conviene cargarla como Asset GEE.

## API de autorización

- `GET /api/v1/projects/{id}/gee/drive`: capacidad y cuenta conectada.
- `POST /api/v1/projects/{id}/gee/drive/authorization`: genera URL de Google.
- `POST /api/v1/projects/{id}/gee/drive/complete`: intercambio de código tras
  redirección a la SPA autenticada.
- `POST /api/v1/projects/{id}/gee/drive/oauth-client`: carga un JSON de cliente
  OAuth Web propio, valida el callback y cifra el secreto en el servidor.
- `DELETE /api/v1/projects/{id}/gee/drive/oauth-client`: elimina sólo el cliente
  propio del usuario/proyecto y vuelve a la opción de plataforma si existe.
- `DELETE /api/v1/projects/{id}/gee/drive`: elimina la autorización local. Para
  revocar también el consentimiento en Google, el usuario debe hacerlo desde
  su cuenta Google.

El antiguo `POST /gee/stack` devuelve 410; nunca intentará una descarga local
grande. `POST /gee/dataset` sigue disponible. Un JSON de cuenta de servicio
puede usarse para CSV, aislado por usuario/proyecto, pero no autoriza el Drive
personal. El usuario puede escoger `auto`, `google` o `service` para crear el
CSV o inspeccionar un Asset; «Probar GEE» en la opción avanzada prueba la cuenta
de servicio. Los Assets privados deben ser accesibles a la identidad elegida.

## Referencias oficiales

- [OAuth 2.0 para aplicaciones web](https://developers.google.com/identity/protocols/oauth2/web-server)
- [Autenticación y alcances Earth Engine](https://developers.google.com/earth-engine/guides/auth)
- [Export.image.toDrive](https://developers.google.com/earth-engine/apidocs/export-image-todrive)
- [Exportaciones COG y límites de archivos](https://developers.google.com/earth-engine/guides/cog_overview)
- [Cuentas de servicio en Earth Engine](https://developers.google.com/earth-engine/guides/service_account)
