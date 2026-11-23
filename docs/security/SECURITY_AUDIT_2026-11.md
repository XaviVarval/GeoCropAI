# Auditoría de seguridad — 2026-11

**Fecha:** 2026-11-20 · **Tipo:** revisión de código y configuración ·
**Resultado:** correcciones aplicadas al runtime local y riesgos residuales
identificados; no es una certificación ni una prueba de penetración.

## Alcance y método

Se revisaron FastAPI, autenticación, autorización por proyecto, cargas CSV/
GeoTIFF/ZIP, OAuth GEE, importación de modelos, CORS, proxy Nginx, Dockerfiles,
Compose, exclusiones de build y dependencias declaradas. Se usaron Graphify,
revisión ECC de seguridad/perímetro OWASP, revisión de código y un agente de
seguridad independiente.

No se mostraron ni revisaron manualmente secretos de `.env` o `secrets/`; no se
probaron credenciales OAuth reales, no se hizo fuzzing ni pentest externo. Para
desplegar, el password configurado en el contenedor PostgreSQL se leyó solo en
memoria, se validó contra la DB y se guardó sin imprimirlo en `.env`. La ronda
final sí consultó los feeds de advisories de npm y PyPI; el resultado fue cero
vulnerabilidades conocidas en los árboles auditados el 2026-11-20.

## Hallazgos corregidos y desplegados

| Severidad | Hallazgo | Corrección |
| --- | --- | --- |
| Alta | Compose aceptaba claves y password de ejemplo conocidos como fallback. | `API_KEY` y `POSTGRES_PASSWORD` ahora son obligatorios; `.env.example` no incluye valores débiles. |
| Alta | El límite de request dependía de `Content-Length`; una carga chunked podía superar el tope antes de llegar a la validación de ruta. | Middleware ASGI revisa cabecera y cuenta bytes recibidos en el stream. Mantiene topes separados para TIFF/ZIP. |
| Alta | Login y registro no tenían defensa contra intentos repetidos. | Se añadió throttling acotado por proceso, respuesta 429 y rate limit adicional de Nginx. Las claves internas son hash; los errores de login son genéricos y se verifica un hash dummy si el usuario no existe. |
| Alta | Hash scrypt recuperaba parámetros desde el registro sin limitar coste. | Sólo se aceptan los parámetros y tamaños de hash generados por GeoCropAI. |
| Alta | ZIP de shapefile tenía validación de traversal, pero no de expansión ni número de miembros. | Extracción por streaming sin `extractall`, máximo 256 miembros y 512 MiB descomprimidos por defecto; se rechazan enlaces/archivos especiales, cifrado, rutas y nombres duplicados. |
| Media | Predicciones locales podían permanecer `running` después de un reinicio. | Startup marca trabajos interrumpidos `failed`/`cancelled`, sincroniza la predicción y limpia solo su directorio parcial validado. |
| Media | Editar nombres de capa y administrar usuarios usa `PATCH`, ausente de CORS. | `PATCH` se incluyó en métodos permitidos junto a GET/POST/DELETE. |
| Media | Una ruta legacy deserializaba `.pkl` en el proceso API. | `/modelo/cargar` responde 410; el dashboard informa que la importación debe hacerse desde Studio y su worker aislado. |
| Media | El bearer token se añadía a query strings además de enviarse por header. | Las URLs de capas ya no incluyen el token; se usa únicamente `Authorization: Bearer`. |
| Media | El dashboard conoce la API key de servicio y no tiene login propio. | El puerto Streamlit queda fijado a loopback, independiente del bind web. |
| Media | Los puertos host podían exponer dashboard/API/web en todas las interfaces. | API y dashboard permanecen en loopback; solo la web permite `GEOCROPAI_WEB_BIND_ADDRESS`, loopback por defecto. Para acceso remoto se requiere proxy TLS autenticado. |
| Media | Nginx no comprimía assets ni definía cabeceras/caché para bundles versionados. | Gzip y cabeceras defensivas; `/assets/` usa caché inmutable. Se evita herencia accidental de `add_header` al repetirlas en esa ubicación. |
| Media | La imagen web resolvía dependencias con `npm install` sin respetar el lockfile de manera estricta. | `npm ci` con `package-lock.json`; no se consulta auditoría remota durante build. |

Además, las rutas de lectura SQL síncrona revisadas se pasaron a funciones
síncronas de FastAPI para ejecutarse en su threadpool y no bloquear el event
loop.

## Actualización y escaneo de dependencias — 2026-11-20

- Vite quedó fijado en 6.4.6, versión que corrige los avisos publicados para la
  rama Vite 6 ([GHSA-p4f5-76q4-ffq7](https://github.com/vitejs/vite/security/advisories/GHSA-p4f5-76q4-ffq7),
  [esbuild GHSA-67mh-4wv8-2f99](https://github.com/evanw/esbuild/security/advisories/GHSA-67mh-4wv8-2f99)).
- Pillow quedó en 13.0.0 y Streamlit en 1.67.0 para mantener la compatibilidad
  declarada con Pillow 13; `cryptography` quedó en 50.0.2. Se retiró
  `python-jose`, que no tiene corrección para el aviso detectado y no es
  importado por el código canónico.
- MLflow quedó en 3.18.0 y `MLFLOW_ENABLE_AI_GATEWAY=false`, pues el sistema usa
  tracking y no necesita el gateway. El acceso al servicio sigue publicado solo
  en loopback. Referencias: [advisories de MLflow](https://github.com/mlflow/mlflow/security/advisories)
  y [releases](https://github.com/mlflow/mlflow/releases).
- `pip-audit --requirement requirements.txt` resolvió y auditó el árbol
  transitivo: **sin vulnerabilidades conocidas**. `npm audit --audit-level=moderate`:
  **0 vulnerabilidades**.
- XGBoost cambió a la variante oficial CPU 3.2.0. GeoCrop configura entrenamiento
  en CPU; no se habilitan rutas CUDA. Esto eliminó NCCL/CUDA de las imágenes.

Estos resultados describen los feeds consultados en esa fecha y no sustituyen
una revisión de nuevas versiones durante el siguiente despliegue.

## Controles observados

- Sesiones opacas de alta entropía; la base guarda SHA-256 del token, expiración
  y revocación. Passwords usan scrypt.
- Studio comprueba membresía/propiedad de proyecto antes de acceder a datos.
- Estado OAuth usa PKCE, state de un solo uso y vinculación a usuario/proyecto;
  refresh tokens y secreto del cliente se cifran en servidor.
- ZIP de mosaico valida traversal, enlaces/archivos especiales, número de
  miembros, expansión, grilla, CRS, bandas y NoData antes de procesar.
- ZIP de shapefile se descomprime por streaming bajo un límite agregado de
  miembros y bytes; el enriquecimiento no expone extracción sin límites.
- El importador de `.pkl` no ejecuta la deserialización en la API. Su supervisor
  permanece como root con cinco capacidades explícitas (`CHOWN`, `DAC_OVERRIDE`,
  `KILL`, `SETGID`, `SETUID`) para manejar la cola y crear el proceso aislado. El
  supervisor copia el archivo a un `tmpfs` privado y el subproceso que ejecuta
  el conversor —y por tanto `pickle.load`— baja a UID/GID 1001 antes de cargarlo.
  El contenedor no tiene red, secretos ni volúmenes de datos/modelos; su raíz es
  de solo lectura, tiene `no-new-privileges`, límites de CPU/memoria/PIDs y solo
  monta la cola. Esta configuración efectiva se confirmó con `docker inspect`
  y `docker top` el 2026-11-20. Mantener el modelo portable como formato normal;
  un pickle sólo debe aceptarse de una fuente de confianza.
- La imagen Python instala dependencias en etapa builder, corre con usuario no
  root y excluye `.env`, `secrets/`, datos, pruebas y archivo histórico del
  contexto Docker según `.dockerignore`.
- MLflow/Postgres y los servicios publicados se enlazan a loopback por defecto.

## Despliegue y verificación del runtime — 2026-11-20

- Se generó `API_KEY` y se guardó en `.env`; se comprobó que la contraseña ya
  configurada en el contenedor PostgreSQL autentica contra el volumen existente
  y se conservó sin rotarla. `.env` quedó con permisos `0600`.
- Antes del despliegue se confirmó que `studio_jobs` no tenía estados activos.
  Se respaldaron y verificaron PostgreSQL, `app_data`, `app_models` y MLflow en
  `legacy/backups/deployments/pre-runtime-rebuild-2026-11-20/`. No se guardó una
  copia de `.env` y no se eliminó ningún volumen.
- `docker compose config --quiet`, `docker compose build` y
  `docker compose up -d --no-build` terminaron correctamente. Los healthchecks
  de web, API, PostgreSQL, MLflow y dashboard quedaron saludables; el
  model-importer quedó activo. La web respondió HTTP 200 y `/health` de API
  devolvió `healthy`.
- `docker compose ps` confirmó los puertos host de web, API, PostgreSQL, MLflow
  y dashboard enlazados a `127.0.0.1`. No se publicó ningún puerto en todas las
  interfaces.
- La inspección dinámica del `model-importer` confirmó `NetworkMode=none`, raíz
  de solo lectura, `no-new-privileges`, `CapDrop=ALL` y las cinco capacidades
  declaradas arriba. El proceso supervisor activo usa UID 0; el código inicia
  la conversión mediante un hijo con UID/GID 1001. No se ejecutó una muestra
  maliciosa de pickle ni un pentest del contenedor.

- Para esta actualización se respaldó MLflow en
  `legacy/backups/deployments/pre-mlflow-3.18-upgrade-2026-11-20/mlflow.db`
  (modo `0600`, `PRAGMA integrity_check=ok`). No había ejecuciones activas en
  GeoCrop ni corridas activas en MLflow. La migración de esquema se ensayó sobre
  una copia, se aplicó con MLflow detenido y volvió a pasar la comprobación de
  integridad; se conservó el experimento existente.
- Las imágenes API, dashboard, MLflow, model-importer y web se reconstruyeron.
  Los servicios están saludables; API `/health` devolvió HTTP 200, web `/health`
  respondió `healthy`, y `pip check` pasó en el API. No se modificó `.env` en
  esta actualización.

## Riesgos residuales y acciones

| Prioridad | Riesgo residual | Acción operativa/recomendada |
| --- | --- | --- |
| Media | Rate limits de aplicación viven en memoria de cada proceso y no coordinan réplicas. | Mantener una sola réplica local; para despliegue multi-réplica usar almacenamiento distribuido o gateway gestionado y límites por IP confiable. |
| Media | La SPA almacena el bearer token en el navegador; un XSS podría robarlo. | Mantener dependencias actualizadas, sanitizar contenido, limitar HTML/URLs y evaluar cookies HttpOnly + protección CSRF si se rediseña autenticación. No habilitar CORS amplio. |
| Media | El API expone OpenAPI/Swagger y endpoints antiguos de análisis con datos sintéticos. | No publicar el API directamente en Internet; deshabilitar/proteger docs en despliegues expuestos y no usar resultados simulados para producción. |
| Media | Clave local de cifrado OAuth es persistente en `app_data`; perderla invalida tokens y copiarla amplía impacto. | Respaldo cifrado y controlado de `pgdata` + `app_data`; restringir operadores. No borrar ni regenerar la clave sin plan de reautorización. |
| Media | El inventario CVE solo representa el estado de los feeds consultados el 2026-11-20. | Ejecutar `pip-audit`/`npm audit` en CI en cada cambio de dependencias, registrar SBOM y atender nuevos advisories. |
| Baja | Un único `GEOCROPAI_WEB_ORIGIN` es configurable, mientras localhost está permitido para desarrollo. | Para producción, compilar/configurar origen exacto HTTPS y revisar cada entrada CORS. |

## Decisión de despliegue

Las correcciones se desplegaron en el runtime local después de validar jobs,
respaldos y credenciales. El password del rol PostgreSQL no se rotó: se conservó
el que ya autenticaba contra el volumen. Nunca usar `docker compose down -v` como
procedimiento de actualización.

## Verificación pendiente

- Revisión externa de sesión/XSS y prueba de aislamiento multiusuario.
- Fuzzing y pentest de los servicios publicados, incluida evaluación ASVS.
- Prueba GEE de exportación a Drive y descarga; esta ronda solo probó inspección
  de asset de solo lectura, no inició exportaciones.

La inspección nueva del asset `CEREZO_2022_MAULE_CC` devolvió HTTP 200 desde
`POST /api/v1/projects/17/gee/asset` bajo `user_oauth`, con el proyecto
`teledeteccion-497716`. Esto confirma acceso de lectura para ese asset; no
prueba acceso a todos los assets ni cuotas de exportación.
