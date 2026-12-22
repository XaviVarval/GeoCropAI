# Mapa actual del proyecto GeoCropAI

Actualizado: 2026-11-20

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
| src/data/gee_oauth.py | OAuth por usuario para Earth Engine y el Drive asociado. |
| src/data/gee_studio.py y src/data/gee_common.py | CSV y exportación anual Sentinel de 50 o 60 variables; salida automática o solicitud de un COG único a Drive. |
| src/data/raster_mosaic.py | Validación y mosaico de teselas GeoTIFF para predicción. |
| src/models/ | Modelos usados por trabajos de entrenamiento y predicción del Studio. |
| src/api/database.py, src/api/models_orm.py y db/ | Postgres, modelos ORM y migraciones. |
| config/ | Configuración YAML de los componentes Python actuales. |
| docker-compose.yml, Dockerfile, web/Dockerfile y docker/bootstrap_runtime.sh | Construcción y ejecución de servicios Docker. |
| tests/ | Pruebas de API, GEE, modelos, raster y plataforma. |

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
| experiments/ | Investigación y validación; los módulos de preparación TESSERA también se usan en la API de predicción. |

La línea de Cannabis tiene un módulo de investigación separado en Studio, con
anotación y extracción espectral. La detección satelital sigue en investigación
y requiere validación independiente; ver [estado](PROJECT_STATUS.md).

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
| `../GeoCrop_Boveda/` | Bóveda de conocimiento Obsidian, hermana del repositorio | No es runtime. Entrada: `00 - Inicio GeoCropAI.md`; mantener las notas fuente y el canvas de módulos. |
| graphify-out/ | Índice generado de código | No es runtime. `graph.json` se regeneró el 2026-12-12 con AST, sin clustering (5386 nodos, 13476 aristas); documentos y bibliotecas se resumen en la bóveda. |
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
