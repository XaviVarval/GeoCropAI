# Mapa actual del proyecto GeoCropAI

Actualizado: 2026-11-26

Este es el punto de entrada para distinguir qué código ejecuta el producto,
qué herramientas CLI se conservan y qué material es histórico. Para configurar
Earth Engine, sigue la [guía GEE/OAuth](guides/GEE_GOOGLE_CLOUD_SETUP.md).

## Qué se ejecuta hoy

La aplicación principal es GeoCrop Studio: la interfaz React se sirve en el
puerto 3000, la API FastAPI en el 8001 y PostGIS persiste usuarios, proyectos,
capas y trabajos. Streamlit en 8501 y las herramientas CLI son superficies
auxiliares; no son la interfaz React.

```mermaid
flowchart LR
    Browser[web/ · React] --> API[src/api/main.py · FastAPI]
    API --> DB[(PostgreSQL + PostGIS)]
    API --> GEE[src/data/gee_studio.py + gee_common.py]
    GEE --> Google[Earth Engine y Drive del usuario OAuth]
    API --> ML[src/models · entrenamiento y predicción]
    API --> Tessera[docker/tessera_worker.py · embeddings]
    API --> Storage[(volúmenes app_data y app_models)]
    Dashboard[src/dashboard · Streamlit auxiliar] --> API
    CLI[Entrypoints CLI] --> Framework[src/ · framework GeoCropAI]
    Jobs[scripts/geocropai_*.py] --> Vendor[geocropai_vendor · subprocesos aislados]
```

### Código canónico del producto

| Ruta | Uso actual |
| --- | --- |
| web/ | SPA React/TypeScript de GeoCrop Studio. |
| src/api/main.py y src/api/routes/ | API, autenticación, proyectos, capas, GEE, entrenamiento y predicción. |
| src/api/vector_viewport.py, src/api/vector_overview.py y src/api/raster_tiles.py | Índice espacial y detalle vectorial por ventana, cobertura vectorial general cacheada y teselas XYZ de raster. |
| src/data/gee_oauth.py | OAuth por usuario para Earth Engine y el Drive asociado. |
| src/data/gee_studio.py y src/data/gee_common.py | CSV y exportación anual del composite Sentinel-2 de 50 bandas; salida automática o solicitud de un COG único a Drive. |
| src/data/tessera_dataset.py, src/data/tessera_stack.py y docker/tessera_worker.py | Dataset TESSERA binario/multiclase y preparación del GeoTIFF compatible con el modelo. |
| src/data/raster_mosaic.py | Validación y mosaico de teselas GeoTIFF para predicción. |
| src/models/ | Modelos usados por trabajos de entrenamiento y predicción del Studio. |
| src/api/database.py, src/api/models_orm.py y db/ | Postgres, modelos ORM y migraciones. |
| config/ | Configuración YAML de los componentes Python actuales. |
| docker-compose.yml, Dockerfile, web/Dockerfile y docker/bootstrap_runtime.sh | Construcción y ejecución de servicios Docker. |
| tests/ | Pruebas de API, GEE, modelos, raster y plataforma. |

### Renderizado de capas geoespaciales

El mapa mantiene completas las capas grandes en todos los niveles de zoom sin
transferir cientos de miles de entidades a Leaflet: muestra una imagen
transparente derivada que cubre la extensión total y solicita GeoJSON de la
ventana para inspeccionar/seleccionar las geometrías detalladas. Los filtros de
etiqueta y clase se aplican al resumen completo; el inspector usa la ventana
para recuentos y atributos e incluye las categorías declaradas en metadatos,
aunque no aparezcan en la muestra. Los TIFF se visualizan mediante teselas XYZ
con lectura por ventanas. Los archivos fuente y las descargas completas no se
simplifican ni se alteran.

### Herramientas que se conservan

Los entrypoints Python de la raíz no son todos obsoletos. Son una interfaz CLI
del framework GeoCropAI; no representan el flujo principal de la SPA.

| Entrypoint/ruta | Clasificación |
| --- | --- |
| train.py, run_inference.py, run_operational_pipeline.py | CLI soportada para entrenamiento, inferencia y productos GIS. |
| build_dataset.py, build_prediction_stack.py, spatial_validation.py | CLI técnica para datos, stacks y validación. |
| config.py | Configuración Python del framework CLI; distinta de config/. |
| scripts/model_metrics_cli.py | CLI de métricas lanzada desde Streamlit. |
| scripts/geocropai_import_model.py | Importa un candidato vendorizado como subproceso. |
| scripts/geocropai_run_batch.py | Compatibilidad batch; no es la ruta del mapa de Studio. |
| geocropai_vendor/ | Framework vendorizado que Docker monta y algunas herramientas ejecutan aislado. No archivar como un bloque. |
| experiments/ | Investigación y validación; no se carga como runtime web. |

predict.py y prediction_vectorizer.py estaban clasificados como wrappers
deprecated/no operacionales. Se conservaron en
`legacy/entrypoints/` y ya no se
presentan como entradas vigentes.

## Qué significan las carpetas de la raíz

El inventario completo, incluidos archivos ocultos y entrypoints, está en
[ROOT_INVENTORY.md](ROOT_INVENTORY.md).

| Ruta | Clasificación | Instrucción |
| --- | --- | --- |
| data/, datasets/, modelos/, resultados/, stacks/, ground_truth/ | Datos, modelos o artefactos | Se conservan: son entradas del usuario, referencias científicas, resultados o fuentes de bootstrap. |
| logs/ | Salida configurada del CLI | Se conserva porque `config.py` escribe allí; estaba vacío en la auditoría. |
| legacy/ | Archivo histórico físico y paquete Python de compatibilidad | Contiene código retirado, backups, cachés, documentación y experimentos históricos. Consultar `legacy/README.md`. Tests/shadow y Compose requieren conservar esta ruta. |
| secrets/ y .env | Secretos locales | No compartir ni mover; están excluidos de Git/Docker. |
| assets/ | Recursos gráficos del producto | Se conservan en su ubicación. |
| Bóveda GeocropAI/ | Bóveda de conocimiento Obsidian | No es runtime. Conservar el material del usuario; actualizar las notas fuente de forma dirigida mientras existan decenas de miles de notas generadas. |
| graphify-out/ | Índice generado de código y documentos | No es runtime. Se actualiza con `graphify update .`; su fecha y estado se anotan en `docs/CONTEXT_GRAPH.md`. El grafo y las notas generadas de la bóveda están excluidos de Git; `docs/CONTEXT_GRAPH.md` y la nota de contexto vivo de Obsidian conservan el resumen compartido. |
| docs/ | Documentación vigente | Historiales, auditorías y manuales anteriores se movieron a `legacy/documentation/`; `docs/README.md` mantiene el índice. |
| experiments/ | Investigación vigente | Conserva `active/` y `validation/`; `historical/` se archivó en `legacy/experiments/`. |
| scripts/ | Utilidades operativas/CLI | Se conservan: algunos servicios las invocan como subprocesos. |
| tasks/ | Planes y listas de trabajo | Referencia de trabajo; no es runtime. |
| tests/ | Pruebas del producto y framework | Se conservan como parte del proyecto; no se ejecutaron en esta auditoría. |
| web/ y node_modules/dist locales | Fuente y artefactos de desarrollo | Se mantienen para la UI y el servidor local; no se mueven a legacy. Docker excluye dependencias y salida local del contexto Python. |

config.py y config/ son contratos distintos: config.py es configuración Python
del framework CLI; config/ contiene YAML del runtime. No fusionarlos sin revisar
sus consumidores.

## Por dónde empezar

| Necesidad | Fuente |
| --- | --- |
| Requisitos, auditoría de seguridad, calidad y normas | [Requisitos](requirements/SYSTEM_REQUIREMENTS.md), [seguridad](security/SECURITY_AUDIT_2026-11.md), [calidad](quality/QUALITY_AND_PERFORMANCE_AUDIT_2026-11.md), [matriz de alineación](standards/ISO_ALIGNMENT_MATRIX.md). |
| Operar, respaldar o actualizar Docker Compose | [Runbook operacional](operations/OPERATIONS_RUNBOOK.md). |
| Entender la estructura vigente | Este mapa y [flujos actuales](architecture/FLUJOS_INFRAESTRUCTURA_ACTUAL.md). |
| Conectar Earth Engine/Drive | [Guía GEE y Google Cloud](guides/GEE_GOOGLE_CLOUD_SETUP.md). |
| Revisar exportación, 50 bandas y mosaicos | [Exportación GEE a Drive](architecture/gee-drive-export.md). |
| Levantar la plataforma | README.md y docker-compose.yml. |
| Entender el framework CLI/V2 | [Mapa funcional](FUNCTIONAL_MAP.md) y [arquitectura](ARCHITECTURE.md). |
| Consultar decisiones anteriores | `legacy/documentation/` y [V1_LEGACY_ARCHIVE.md](V1_LEGACY_ARCHIVE.md). |

Las menciones anteriores a “V2-only” describen el framework CLI y su
vectorizador; no describen por sí solas GeoCrop Studio ni todo el sistema.
