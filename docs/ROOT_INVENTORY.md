# Inventario de la raíz

Actualizado: 2026-11-19

Este inventario clasifica cada archivo y carpeta de primer nivel del checkout.
Las carpetas de datos pueden contener archivos del usuario y se conservan aunque
no formen parte del código. El único archivo general es [`legacy/`](../legacy/);
ahí se concentran las implementaciones retiradas y otros elementos archivados.

## Archivos y carpetas vigentes

| Ruta | Clasificación | Por qué se conserva |
| --- | --- | --- |
| `.agents/`, `.aws/` | Integración local del entorno | Directorios reservados por herramientas del workspace; no son código del producto y se excluyen de la imagen Docker. |
| `.archify/` | Artefactos de arquitectura | Los mapas se enlazan desde `docs/architecture/README.md`; no son runtime y se excluyen de Docker. |
| `.codex/` | Configuración de herramientas de desarrollo | Contiene hooks/instrucciones del entorno de Codex; se excluye de Docker. |
| `.dockerignore` | Configuración de build | Define el contexto permitido para `COPY . .`; excluye credenciales, datos pesados, archivos generados y tooling local. |
| `.env` | Configuración privada local | Compose consume valores locales. No leer, compartir, archivar ni incluir en imágenes. Ignorado por Git y Docker. |
| `.env.example` | Plantilla de configuración | Punto de partida documentado para configurar el despliegue local. |
| `.git/`, `.gitignore` | Metadatos/reglas de Git | Estado del repositorio y exclusiones de archivos locales. No son código ejecutable. |
| `AGENTS.md` | Instrucciones de trabajo del repositorio | Define descubrimiento de skills, Graphify y contexto del proyecto para agentes. |
| `README.md` | Entrada principal del proyecto | Explica GeoCrop Studio, el arranque y dónde encontrar el mapa canónico. |
| `assets/` | Recursos del producto | Recursos gráficos usados por la interfaz. |
| `web/` | Runtime canónico, interfaz | Aplicación React/TypeScript. Incluye fuentes, Dockerfile, dependencias instaladas y salida local de build; no se reubica mientras sirve al desarrollo local. |
| `src/` | Runtime canónico, API y lógica | API FastAPI, acceso a GEE, modelos, datos y procesamiento geoespacial de Studio/framework. |
| `config/` | Configuración del runtime | YAML montado por Compose en API y dashboard. Distinto de `config.py`. |
| `config.py` | Configuración del framework CLI | Define rutas y parámetros de los entrypoints CLI de Python. Distinto de `config/`. |
| `docker-compose.yml`, `Dockerfile`, `docker/` | Runtime e infraestructura | Compose, imagen Python y bootstrap de volúmenes que inicia GeoCrop Studio. |
| `db/` | Runtime de persistencia | Inicialización y migraciones de PostgreSQL/PostGIS. |
| `requirements.txt` | Manifiesto de dependencias | Instalado por la imagen Python principal. |
| `geocropai_vendor/` | Framework auxiliar vigente | Montado e invocado por subprocesos aislados; no importar directamente desde el proceso de Uvicorn. |
| `scripts/` | Herramientas operativas vigentes | Incluye procesos aislados y CLI que API/dashboard invocan. Compose monta esta carpeta. |
| `train.py`, `run_inference.py`, `run_operational_pipeline.py` | Entrypoints CLI soportados | Interfaz complementaria para entrenamiento, inferencia y productos GIS. |
| `build_dataset.py`, `build_prediction_stack.py`, `spatial_validation.py` | Entrypoints CLI soportados | Herramientas complementarias de datos, stacks y validación. |
| `docs/` | Documentación vigente | Índices, arquitectura actual, procedimientos y decisiones. Historiales, auditorías y manuales anteriores se archivaron en `legacy/documentation/`. |
| `experiments/` | Investigación/validación vigente | Mantiene experimentos activos y validaciones. El experimento histórico de Random Forest pasó a `legacy/experiments/historical/`. No es runtime web. |
| `tasks/` | Registro de trabajo del proyecto | Planes y listas de trabajo de mejoras recientes; no son runtime. |
| `tests/` | Verificación del código | Pruebas automatizadas del producto y del framework. No se ejecutaron durante esta auditoría. |
| `data/` | Datos/artefactos | Entrada de bootstrap para el volumen persistente `app_data`; conservar. |
| `datasets/` | Datos del usuario/proyecto | CSVs fuente y de entrenamiento; inputs CLI y evidencia de trabajo. |
| `modelos/` | Artefactos de modelos | Modelos/checkpoints de entrada usados para inicializar volúmenes vacíos; conservar. |
| `resultados/` | Artefactos de trabajo | Métricas, reportes, modelos y resultados del framework CLI; bootstrap los conserva. |
| `stacks/` | Datos geoespaciales | GeoTIFFs de entrada para inferencia CLI; no son código obsoleto. |
| `ground_truth/` | Referencias científicas | Shapefile de referencia para evaluación espacial; conservar íntegro. |
| `logs/` | Salida de ejecución configurada | Directorio usado por `config.py`; estaba vacío al auditarlo. Se conserva porque el CLI escribe ahí. |
| `secrets/` | Credenciales locales | Compose monta las credenciales GEE en solo lectura; ignorado por Git y Docker. No inspeccionar ni compartir. |
| `../GeoCrop_Boveda/` | Conocimiento del usuario | Bóveda Obsidian externa al repositorio. Su entrada es `00 - Inicio GeoCropAI.md`. |
| `graphify-out/` | Índice generado de código | Usado para explorar relaciones estructurales del código. No es runtime; se excluye de Docker. El estado del grafo actual se registra en `../GeoCrop_Boveda/00 - Inicio GeoCropAI.md`. |
| `legacy/` | Archivo histórico único y paquete de compatibilidad | Contiene código V1, respaldos, cachés, documentación y experimentos archivados. La ruta Python se requiere para el shim V1 usado por caracterización/shadow; Compose la monta en solo lectura. No añadir nuevas funciones aquí. |

## Carpetas retiradas de la raíz

| Elemento anterior | Destino | Evidencia |
| --- | --- | --- |
| `Legacy e Historicos/` y el symlink raíz `legacy/` | Consolidado como carpeta física `legacy/` | Se unificaron código, backups y cachés; Compose y pruebas conservan el contrato `/app/legacy`. |
| `docs/history/`, `docs/audits/`, `docs/Manuales/` | `legacy/documentation/` | Historial, auditorías y manuales describían etapas anteriores. Se preservan y están indexados desde `docs/README.md`. |
| `experiments/historical/` | `legacy/experiments/historical/` | Baseline antiguo de Random Forest; no es el entrenamiento vigente. |
| `docs/PROJECT_AUDIT_REPORT.md`, inventario/plan documental anteriores | `legacy/documentation/audits/` | Evidencia de una auditoría anterior, reemplazada por este inventario. |
| `docs/RELEASE_SUMMARY_v3.0.md`, `docs/SPRINT_5_INCIDENT_CRITERIA.md`, `docs/PLAN_PROYECTO.md` | `legacy/documentation/` | Documentos de release, sprint o planificación inicial ya superados. |
| Directorios vacíos `predicciones/` y `registry/` | `legacy/empty-directories/` | No tenían contenido ni referencias de runtime; la configuración CLI escribe resultados bajo `resultados/`. Se preservaron como evidencia de la estructura anterior. |

## Límites de esta auditoría

Se inspeccionaron referencias del código, configuración y Compose, además de
los índices de Graphify. No se inspeccionó el contenido de `.env` ni las
credenciales de `secrets/`. No se movieron datos de usuario, modelos, stacks,
ground truth ni volúmenes Docker. No se reconstruyeron/reiniciaron servicios y
no se ejecutaron tests.
