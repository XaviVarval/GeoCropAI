# Estado actual de GeoCropAI

Actualizado: 2026-11-26

## Producto

GeoCrop Studio es la interfaz web principal. Docker Compose inicia la SPA React,
la API FastAPI, PostgreSQL/PostGIS, el dashboard Streamlit auxiliar, MLflow,
el conversor aislado `model-importer` y el bootstrap de datos/modelos.

La plataforma se enfoca actualmente en detección de cerezo. GEE conserva el
stack estacional Sentinel-2 de 50 bandas. El usuario puede cargar su propio CSV
o GeoTIFF para entrenar y predecir.

Los datasets admiten un nombre de presentación editable sin alterar el CSV ni
las asociaciones de entrenamiento. La selección de capas visibles se conserva
por usuario y proyecto en el almacenamiento de este navegador; no se sincroniza
entre equipos.

Las capas vectoriales grandes combinan un resumen rasterizado transparente de
toda su extensión con geometrías GeoJSON de la ventana visible. Esto mantiene
la distribución completa al alejar el mapa y los objetos detallados al acercar;
el resumen respeta filtros de etiquetas y clases multiclase. El inspector usa
una muestra de la ventana para mostrar atributos y filtros, con las clases
completas de metadatos. Los GeoTIFF grandes se sirven por teselas XYZ acotadas.
Las mediciones y límites figuran en
`quality/PERFORMANCE_REVIEW_2026-11-25.md`.

El flujo experimental TESSERA v1.1/dClimate 2024 admite datasets de 128
embeddings o 188 variables combinadas y entrenamiento binario o multiclase.
En multiclase, `especie_original` es el objetivo y `clase` mantiene la marca
auxiliar CEREZO=1/resto=0. El worker prepara un TIFF compatible con el modelo
desde un GeoTIFF Sentinel-2 + Sentinel-1 de 60 bandas; después el usuario
inicia la predicción. Esto no valida por sí solo la calidad científica de una
especie en una zona independiente.

El entrenamiento binario y multiclase se ejecuta en un proceso hijo aislado.
Cada experimento activo se puede cancelar desde la interfaz; la API termina
el ajuste y limpia el modelo incompleto antes de liberar el servidor para otro
entrenamiento. La cola aún no es durable tras reiniciar la API.

## Rutas vigentes

- Interfaz: web/ y web/Dockerfile.
- API y trabajos Studio: src/api/; entrada src/api/main.py.
- GEE, OAuth, CSV y exportación Drive: src/data/gee_oauth.py,
  src/data/gee_studio.py y src/data/gee_common.py.
- Entrenamiento/predicción Studio: src/models/ y src/api/routes/studio.py.
- Persistencia: Postgres/PostGIS, migraciones en db/ y volúmenes Docker.
- Framework CLI complementario: entrypoints Python de raíz y módulos src/.
- Framework vendorizado: geocropai_vendor/, ejecutado en subprocesos donde
  corresponde.
- Worker TESSERA: docker/tessera_worker.py, src/data/tessera_dataset.py y
  src/data/tessera_stack.py; el piloto reproducible está en
  experiments/validation/tessera_pilot/.

El detalle está en [PROJECT_MAP.md](PROJECT_MAP.md). Los historiales por sprint
se preservan en `legacy/documentation/history/`; no sustituyen el mapa actual.

## Orden de la raíz (2026-11-19)

El código V1, respaldos, cachés, manuales, auditorías e historiales se
consolidaron en la única carpeta física `legacy/`. Su subárbol Python se
conserva porque las pruebas históricas y shadow importan el shim V1; API y
dashboard montan esa ruta en solo lectura. Compose usa checkpoints archivados
como semilla opcional al crear un volumen vacío. Datos, modelos, resultados,
experimentos vigentes, la bóveda Obsidian y Graphify permanecen en sus
ubicaciones.

## Alcance vigente

- Usuarios, proyectos, capas, datasets, modelos y trabajos en GeoCrop Studio.
- Solicitud de CSV a Earth Engine y exportación del composite anual a Drive,
  con salida automática o intento de un solo GeoTIFF COG.
- OAuth por usuario; cada persona selecciona su proyecto Cloud de GEE.
- La sección GEE incluye ayuda contextual sobre proyecto Cloud, audiencia OAuth,
  test users, URL de retorno y carga opcional de un cliente OAuth propio.
- Subida de CSV y GeoTIFF, mosaicos ZIP, entrenamiento y predicción raster.
- Importación de modelos `.pkl` de confianza, convertidos sin red a un ZIP
  portable antes de almacenarlos y utilizarlos.
- Cancelación cooperativa de predicciones y borrado de predicciones terminadas
  con sus resultados; las imágenes de entrada permanecen separadas.
- Evaluación espacial de predicciones binarias con polígonos independientes:
  etiqueta negativa concreta o agrupación explícita de todas las demás
  etiquetas no vacías. El historial de evaluaciones terminadas se puede borrar
  sin alterar predicciones ni capas.
- Herramientas del mapa para medir distancia geodésica aproximada y seleccionar
  entidades vectoriales mostrando sus atributos; el orden de capas admite
  arrastrar y soltar además de los controles con flechas. El nombre visible de
  una capa se puede editar desde su inspector sin renombrar el archivo fuente.
- El visor usa zoom gradual, comparte las descargas simultáneas de una misma
  capa vectorial y libera GeoJSON/previews al cambiar de proyecto. Las capas
  grandes mantienen cobertura completa con un resumen rasterizado en caché y
  reservan las geometrías vectoriales detalladas para la extensión visible;
  las capas medianas conservan el render vectorial completo. Véase la revisión
  de rendimiento para medidas, topes y límites de detalle.
- Drive entrega TIFF(s), no un ZIP. El usuario descarga el resultado y, si son
  teselas, las comprime para cargarlas como mosaico; no existe importación
  automática desde Drive.
- Otras especies y detección forestal son líneas futuras, no contratos ya
  implementados.

## Conexión Google

El procedimiento está en
[GEE_GOOGLE_CLOUD_SETUP.md](guides/GEE_GOOGLE_CLOUD_SETUP.md). La URI local
predeterminada es http://localhost:3000/; producción debe configurar su URI
HTTPS real. El cliente OAuth Web no es una cuenta de servicio.

## Auditoría de seguridad y desarrollo

El estado del checkout y sus pendientes de operación están documentados en
[auditoría de seguridad](security/SECURITY_AUDIT_2026-11.md),
[auditoría de calidad/rendimiento](quality/QUALITY_AND_PERFORMANCE_AUDIT_2026-11.md),
[revisión de rendimiento vigente](quality/PERFORMANCE_REVIEW_2026-11-25.md)
y [runbook](operations/OPERATIONS_RUNBOOK.md). Compose falla cerrado si no se
definen `API_KEY` y `POSTGRES_PASSWORD`; el `.env` local ya fue configurado con
ambas variables sin exponer sus valores y conserva permisos `0600`. El 2026-11-20
se reconstruyeron y actualizaron API, dashboard, MLflow, model-importer y web;
sus healthchecks están saludables. No fue necesario editar `.env` en esa
actualización de dependencias. Los puertos host continúan enlazados a loopback.

La documentación se organiza conforme a un baseline de requisitos, arquitectura,
operación, calidad y seguridad, con la
[matriz de alineación](standards/ISO_ALIGNMENT_MATRIX.md). Es alineación de
ingeniería, no certificación ISO.
