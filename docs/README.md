# GeoCropAI Documentation

Este es el índice documental principal. Para orientarse en el repositorio,
empieza por el [mapa del proyecto](PROJECT_MAP.md), los
[requisitos del sistema](requirements/SYSTEM_REQUIREMENTS.md) y el
[inventario completo de la raíz](ROOT_INVENTORY.md).

## Fuentes vigentes

| Documento | Uso |
| --- | --- |
| [PROJECT_MAP.md](PROJECT_MAP.md) | Distingue el producto, las CLI, los datos y el archivo. |
| [PROJECT_STATUS.md](PROJECT_STATUS.md) | Estado integral de GeoCrop Studio y el framework CLI. |
| [requirements/SYSTEM_REQUIREMENTS.md](requirements/SYSTEM_REQUIREMENTS.md) | Requisitos funcionales/no funcionales y límites del producto. |
| [standards/ISO_ALIGNMENT_MATRIX.md](standards/ISO_ALIGNMENT_MATRIX.md) | Trazabilidad de alineación con ISO, NIST y OWASP; no certificación. |
| [security/SECURITY_AUDIT_2026-11.md](security/SECURITY_AUDIT_2026-11.md) | Alcance, controles corregidos y riesgos de seguridad pendientes. |
| [quality/QUALITY_AND_PERFORMANCE_AUDIT_2026-11.md](quality/QUALITY_AND_PERFORMANCE_AUDIT_2026-11.md) | Hallazgos de fiabilidad/rendimiento y plan de medición. |
| [operations/OPERATIONS_RUNBOOK.md](operations/OPERATIONS_RUNBOOK.md) | Secrets, Docker Compose, backup, actualización y recuperación. |
| [ROADMAP.md](ROADMAP.md) | Trabajo siguiente y líneas futuras. |
| [research/PLAN_TRABAJO_V1.md](research/PLAN_TRABAJO_V1.md) | Plan científico multisensor de Cannabis, autorizado para ejecución por etapas; integración operacional requiere una decisión posterior. |
| [research/REVISION_CRITICA.md](research/REVISION_CRITICA.md) | Revisión metodológica del plan, brechas de evidencia y decisiones abiertas. |
| [CHANGELOG.md](CHANGELOG.md) | Cambios por fecha. |
| [CONTEXT_GRAPH.md](CONTEXT_GRAPH.md) | Contexto compacto, decisiones y riesgos. |
| [ROOT_INVENTORY.md](ROOT_INVENTORY.md) | Clasificación de cada elemento de primer nivel. |
| [FUNCTIONAL_MAP.md](FUNCTIONAL_MAP.md) | Entrypoints y módulos del framework Python/CLI. |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Arquitectura del framework Python/CLI. |
| [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) | Contexto técnico de la plataforma y el framework. |
| [AI_CONTEXT.md](AI_CONTEXT.md) | Instrucciones de continuidad para futuros chats y agentes. |
| [SKILLS_INDEX.md](SKILLS_INDEX.md) | Catálogo local actualizable de skills; prioridad ECC en coincidencias. |
| [V1_LEGACY_ARCHIVE.md](V1_LEGACY_ARCHIVE.md) | Decisión y límites de compatibilidad del vectorizador V1. |
| [SPRINT_5_CLOSURE.md](SPRINT_5_CLOSURE.md) | Evidencia del cierre que sustenta la separación V1/V2. |
| [BASELINE_v3.0.md](BASELINE_v3.0.md) | Baseline histórico de referencia del framework CLI. |

La bóveda Obsidian vigente está en `../../GeoCrop_Boveda/` y comienza en
`00 - Inicio GeoCropAI.md`. Su carpeta `Documentacion/` enlaza a este directorio.

## Arquitectura, integración y operación

| Documento | Uso |
| --- | --- |
| [architecture/FLUJOS_INFRAESTRUCTURA_ACTUAL.md](architecture/FLUJOS_INFRAESTRUCTURA_ACTUAL.md) | Flujos web, API, GEE, entrenamiento y predicción actuales. |
| [architecture/gee-drive-export.md](architecture/gee-drive-export.md) | Composite Cerezo de 50 bandas y salidas de GEE/Drive. |
| [guides/GEE_GOOGLE_CLOUD_SETUP.md](guides/GEE_GOOGLE_CLOUD_SETUP.md) | Conexión OAuth de usuario con GEE y Google Cloud. |
| [guides/MODEL_QUALITY_AND_IMPORT.md](guides/MODEL_QUALITY_AND_IMPORT.md) | Calidad de modelos y carga portable. |
| [guides/DESIGN_DECISIONS.md](guides/DESIGN_DECISIONS.md) | Decisiones técnicas GIS y de modelos. |
| [INTEGRATION_GUIDE.md](INTEGRATION_GUIDE.md) | Contratos de integración y límites entre subsistemas. |
| [INTEGRATION_BRIEF.md](INTEGRATION_BRIEF.md) | Resumen de integración. |
| [architecture/TRAINING_PIPELINE_V2_DESIGN.md](architecture/TRAINING_PIPELINE_V2_DESIGN.md) | Diseño del pipeline del framework CLI. |
| [architecture/REPOSITORY_STABILIZATION.md](architecture/REPOSITORY_STABILIZATION.md) | Registro de estabilización del repositorio. |

## Validación y calidad

Los documentos de validación vigentes están en [validation/](validation/).
Las pruebas se conservan en `tests/`; cada cambio debe actualizar su evidencia
de verificación. El reporte de esta auditoría identifica las comprobaciones
ejecutadas y las que siguen pendientes.

## Archivo histórico

Todo el material histórico está reunido en una sola carpeta física,
[`../legacy/`](../legacy/README.md). Incluye código anterior, respaldos,
cachés, manuales de la plataforma previa, auditorías, historiales de sprint y
experimentos retirados. La ruta `legacy/` también sigue siendo un paquete de
compatibilidad requerido por pruebas de caracterización y validación shadow;
no es una interfaz para nuevas funciones.

| Contenido archivado | Ubicación |
| --- | --- |
| Código Python anterior y notas del archivo original | [legacy/](../legacy/README.md) y [code_archive/](../legacy/code_archive/README.md) |
| Historiales documentales y auditorías anteriores | [legacy/documentation/](../legacy/documentation/) |
| Manuales previos a GeoCrop Studio | [legacy/documentation/manuales/](../legacy/documentation/manuales/) |
| Experimento Random Forest histórico | [legacy/experiments/historical/](../legacy/experiments/historical/) |
| Auditoría, inventario y plan documental anteriores | [legacy/documentation/audits/](../legacy/documentation/audits/) |

Los historiales no sustituyen el estado de [PROJECT_STATUS.md](PROJECT_STATUS.md)
ni el inventario actual de [ROOT_INVENTORY.md](ROOT_INVENTORY.md).
