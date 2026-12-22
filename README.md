# GeoCropAI · GeoCrop Studio

GeoCrop Studio es la aplicación geoespacial principal del proyecto, enfocada
actualmente en detección de cerezo. Permite administrar proyectos y capas,
generar datasets con Earth Engine, exportar composites Sentinel-2 al Drive del
usuario, cargar CSV/GeoTIFF, entrenar modelos y ejecutar predicciones.

Para orientarte en el repositorio, empieza por el [mapa canónico](docs/PROJECT_MAP.md),
los [requisitos del sistema](docs/requirements/SYSTEM_REQUIREMENTS.md) y la
[auditoría de seguridad](docs/security/SECURITY_AUDIT_2026-11.md). El README anterior describía
una etapa previa del framework y se conservó en
[`legacy/documentation/README-framework-pre-platform.md`](legacy/documentation/README-framework-pre-platform.md).

## Levantar con Docker

Requisitos: Docker Engine/Desktop con Docker Compose y las imágenes/dependencias
necesarias disponibles para construir los servicios. El bind de red por defecto
es `127.0.0.1`; API y dashboard permanecen en loopback. Para la web existe
`GEOCROPAI_WEB_BIND_ADDRESS`, que solo debe usarse detrás de un proxy TLS
autenticado.

```bash
test -f .env || cp .env.example .env
# Edita .env con una API_KEY aleatoria y credenciales Postgres correctas.
# Si ya existe el volumen pgdata, no cambies POSTGRES_PASSWORD sin rotar primero
# el password del rol dentro de la base. Ver docs/operations/OPERATIONS_RUNBOOK.md.
docker compose up -d --build
docker compose ps
```

Servicios locales:

| Servicio | Dirección |
| --- | --- |
| GeoCrop Studio | http://localhost:3000 |
| API FastAPI / OpenAPI | http://localhost:8001/docs |
| Dashboard Streamlit auxiliar | http://localhost:8501 |
| MLflow (solo host local) | http://localhost:5000 |
| PostgreSQL/PostGIS (solo host local) | localhost:5432 |

El primer inicio puede tardar mientras se construyen las imágenes, arranca la
base y se inicializan los volúmenes. Revisa `docker compose ps` y los logs con
`docker compose logs -f api web db`. No elimines los volúmenes `pgdata` ni
`app_data`: contienen la base y datos/llaves persistentes, incluidos los tokens
OAuth cifrados.

## Google Earth Engine y Drive

La conexión la configura cada usuario con su cuenta Google, un proyecto Cloud
registrado en Earth Engine y un cliente OAuth Web. Sigue la
[guía de conexión GEE/Google Cloud](docs/guides/GEE_GOOGLE_CLOUD_SETUP.md) antes
de cargar un JSON. Para desarrollo local la URI OAuth es exactamente
`http://localhost:3000/`.

La exportación grande de Sentinel-2 se envía como tarea de Earth Engine al Drive
de la cuenta autorizada, dentro de `EarthEngine`; no se descarga en el navegador.
El perfil histórico de cerezo contiene 50 bandas Sentinel-2; existe además un
perfil experimental de 60 variables Sentinel-2 + Sentinel-1. Para modelos
entrenados con TESSERA, Studio prepara y alinea los embeddings al iniciar la
predicción. El entrenamiento requiere previamente un dataset enriquecido con
manifiesto verificado. Consulta la [guía TESSERA](experiments/cherry_tessera/README.md)
y el [resultado de la prueba real](docs/research/TESSERA_PREDICCION_AUTOMATICA_2026-12-22.md).

## Documentación y normas

La documentación canónica está indexada en [docs/README.md](docs/README.md).
El proyecto adopta prácticas de ciclo de vida y seguridad inspiradas en
ISO/IEC/IEEE 12207:2026, ISO/IEC/IEEE 15289:2019, ISO/IEC 25010:2023,
ISO/IEC 27001/27002, NIST SSDF y OWASP ASVS. Esto es alineación de ingeniería,
no una certificación ni declaración de conformidad.

## Qué se considera vigente

- `web/`: SPA React/TypeScript.
- `src/api/`: API FastAPI y trabajos de GeoCrop Studio.
- `src/data/`: Earth Engine, OAuth, dataset y exportaciones.
- `src/models/`: entrenamiento y predicción de Studio.
- `db/` y `docker-compose.yml`: Postgres/PostGIS, migraciones y servicios.
- Entry points CLI de la raíz (`train.py`, `run_inference.py`,
  `run_operational_pipeline.py`, `build_dataset.py`,
  `build_prediction_stack.py`, `spatial_validation.py`): se conservan como
  interfaz complementaria del framework, no como la SPA.
- `geocropai_vendor/`: framework auxiliar usado por algunos procesos aislados;
  no se archiva completo.
- Los instaladores Windows y respaldos PowerShell anteriores se conservan en
  `legacy/operations/`; no son el procedimiento operativo actual.

Los archivos en `data/`, `datasets/`, `modelos/`, `resultados/`, `stacks/` y
`ground_truth/` son datos, modelos o artefactos y se conservan en su ruta actual.
Los respaldos están en `legacy/backups/`; Compose los lee solo
como fuente opcional para inicializar checkpoints en volúmenes vacíos. `legacy/`
es la única carpeta de archivo y conserva código retirado, documentación
histórica, experimentos antiguos, cachés y respaldos. La ruta física se mantiene
porque pruebas de caracterización y validación shadow importan el paquete
`legacy`; API y dashboard también lo montan en solo lectura. No se usa para
nuevas funciones del producto. La clasificación completa está en
[docs/PROJECT_MAP.md](docs/PROJECT_MAP.md) y
[docs/ROOT_INVENTORY.md](docs/ROOT_INVENTORY.md). Todo el material se movió,
no se eliminó.
