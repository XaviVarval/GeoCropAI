# Arquitectura de GeoCropAI

## Vista interactiva

[Abrir el mapa interactivo de arquitectura](../../.archify/architecture-geocropai-actual-20261112-010944/arquitectura-geocropai.html) · [Editar su especificación Archify](../../.archify/architecture-geocropai-actual-20261112-010944/candidate.json)

La vista interactiva representa la topología anterior al conversor `.pkl` agregado el 2026-11-16. El mapa Mermaid de [flujos actuales](FLUJOS_INFRAESTRUCTURA_ACTUAL.md) refleja la configuración vigente, incluido `model-importer`. Ninguna de estas vistas es un monitor de salud en tiempo real.

Las referencias de código apuntan al árbol de trabajo actual. Este entorno no contiene metadatos Git utilizables, por lo que no se presenta la documentación como fijada a un commit concreto.

## Documentación del sistema

### Infraestructura y persistencia

- [Flujos de infraestructura actuales](FLUJOS_INFRAESTRUCTURA_ACTUAL.md): servicios Docker, CSV GEE, exportación a Drive, cargas, entrenamiento y predicción.
- [Ciclo de vida de almacenamiento y rasters](storage-and-raster-lifecycle.md)
- [Estabilización del repositorio](REPOSITORY_STABILIZATION.md)

### Google Earth Engine

- [Dataset CSV y composite Sentinel-2 a Drive](gee-drive-export.md): OAuth por usuario, parámetros, seguimiento de tareas y límites operativos.
- [Integración de GeoCrop Studio con GEE](gee-studio-integration.md)

### Modelos y entrenamiento

- [Diseño del pipeline de entrenamiento v2](TRAINING_PIPELINE_V2_DESIGN.md)
- [Autoajuste de modelos](ml-auto-tuning.md)
- [Calidad, validación e importación de modelos](../guides/MODEL_QUALITY_AND_IMPORT.md): métricas de predicción y carga aislada de `.pkl`.
- [Decisiones técnicas](../guides/DESIGN_DECISIONS.md): razones de la conversión portable y cancelación cooperativa.

## Trazabilidad principal

- [Servicios, puertos, red y volúmenes de Docker Compose](../../docker-compose.yml#L1)
- [Roles y tablas del workspace](../../src/api/models_orm.py#L63)
- [Control de sesión y rol administrador](../../src/api/studio_auth.py#L74)
- [Administración de usuarios](../../src/api/routes/studio.py#L222)
- [Solicitud de dataset GEE](../../src/api/routes/studio.py) y [muestreo/descarga CSV](../../src/data/gee_studio.py)
- [Exportación del stack al Drive del usuario](../../src/api/routes/studio.py) y [tarea `Export.image.toDrive`](../../src/data/gee_studio.py)
- [Carga de capas](../../src/api/routes/studio.py#L2070), [entrenamiento](../../src/api/routes/studio.py#L1064) y [predicción raster](../../src/api/routes/studio.py#L2374)
