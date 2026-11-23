Decisión #001

El cálculo definitivo del área
se realiza después del
postprocesamiento espacial.

Motivo

Evitar inconsistencias entre
las geometrías finales y los atributos.

---

Decisión #002

GeoPackage será el formato principal.

Motivo

No tiene las limitaciones del Shapefile
(longitud de campos, número de archivos, etc.).

---

Decisión #003

Prediction Vectorizer
es independiente del modelo.

Motivo

Debe poder reutilizarse para cualquier
clasificador que genere un raster de probabilidades.

---

Decisión #004 — Exportación de composite GEE a Drive

Se conservan dos preferencias para el mismo composite Cerezo de 50 bandas:
salida automática (predeterminada) y solicitud de un solo GeoTIFF COG.
La preferencia de archivo único no garantiza que Earth Engine pueda completar
la tarea. Cuando entrega teselas, el usuario descarga todas las piezas de la
tarea y las agrupa en ZIP para subirlas como mosaico; cuando entrega un TIFF,
lo sube como raster individual.

Motivo

Permitir probar una salida monolítica sin dar por hecho que cabe en los límites
de Earth Engine, conservando el modo que deja al servicio gestionar el
particionado. La aplicación no descarga desde Drive ni crea ZIP por el usuario.

---

Decisión #005 — Importación directa de checkpoints `.pkl` (2026-11-16; revisada 2026-11-20)

Studio acepta `.pkl` para que el usuario pueda cargar su checkpoint sin
preparar manualmente un ZIP. La API no deserializa el archivo: lo entrega a un
servicio conversor separado, sin red ni acceso a los volúmenes de datos,
modelos o secretos. El servicio convierte el checkpoint al ZIP portable; la
API valida ese formato y solo entonces lo registra en `app_models`.

Motivo

Mantener la experiencia de carga directa solicitada y conservar el formato
portable como contrato interno de predicción. Ejecutar `pickle.load` dentro de
la API expondría credenciales y archivos del contenedor a código del modelo.
La contención reduce el impacto, pero no elimina el riesgo: se aceptan solo
checkpoints propios y confiables.

La ruta legacy `POST /modelo/cargar` fue retirada con HTTP 410 y ya no carga
pickles dentro de la API. La importación directa se ofrece en GeoCrop Studio,
que delega la conversión al servicio aislado `model-importer`.

---

Decisión #006 — Cancelación cooperativa de predicción (2026-11-16)

La API confirma primero la señal `cancelling` en el job. El worker consulta
esa señal en sus puntos seguros de avance y limpia los productos parciales al
cancelar. La tarea libera su transacción inicial antes del cálculo raster para
que el guardado de progreso y la cancelación no esperen el mismo bloqueo.

Motivo

Una transacción prolongada de la predicción mantenía bloqueadas las filas que
necesita el progreso; al llegar cerca del 93 %, la cancelación podía quedarse
esperando sin confirmar. Los cambios de progreso y cancelación usan ahora
transacciones cortas e independientes.

