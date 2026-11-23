# Auditoría de calidad y rendimiento — 2026-11

**Fecha:** 2026-11-20 · **Alcance:** código, arquitectura y rutas principales.

## Resumen

La inferencia raster de Studio ya trabaja por ventanas y el mapa configura
Leaflet con `preferCanvas`. Por tanto, no se cambió el algoritmo de clasificación
ni el estilo de geometrías sin una medición que demuestre beneficio y preserve
resultados. Se corrigieron riesgos de estado y bloqueos del servidor, y se
estandarizó la instalación frontend.

No se ejecutó una carga de predicción/entrenamiento representativa ni se afirma
un porcentaje de aceleración del procesamiento geoespacial. Sí se midieron
healthchecks internos después del despliegue y se redujo el tamaño de las
imágenes Python al usar la variante CPU de XGBoost.

## Hallazgos y tratamiento

| Prioridad | Área | Hallazgo | Tratamiento/estado |
| --- | --- | --- | --- |
| Alta | Jobs | Predicción en `BackgroundTasks` podía sobrevivir como registro `running` pero no como proceso tras reiniciar API. | Corregido: recuperación de startup y limpieza restringida de outputs parciales. La ejecución todavía no es durable ni reanudable. |
| Alta | Enriquecimiento | El borrado de un job activo podía borrar el estado consultable mientras su hilo seguía usando el registro. | Corregido: delete devuelve 409 mientras el estado es activo; el ID permanece consultable hasta completar/fallar. |
| Media | Enriquecimiento | La ruta legacy de carga usaba una lista de nombres no inicializada y podía fallar antes de iniciar el job. | Corregido: nombres se validan, normalizan a basename, se rechazan vacíos/duplicados y se escriben dentro del spool privado. |
| Media | Event loop | Algunas rutas `async def` ejecutaban consultas SQLAlchemy síncronas. | Corregido para lecturas en `estadisticas.py` y `parcelas.py`, que ahora se ejecutan en el threadpool de FastAPI. |
| Media | Memoria de cargas | El manejo de archivos de enriquecimiento retenía buffers completos y podía multiplicar uso de RAM concurrente. | Corregido: spool por job a disco, limpieza al terminar/fallar y una operación simultánea por proceso. ZIP usa el extractor seguro y limitado. |
| Media | GIS vectorización | Ciertos caminos del polygonizer recorren el raster completo por polígono; potencial coste `pixeles × polígonos`. | No cambiado sin confirmar que sea la ruta de Studio ni baseline espacial. Requiere perfilado y fixture de equivalencia. |
| Media | GIS ventanas | Polígonos que cruzan bordes de ventana pueden salir fragmentados. | Riesgo conocido para geometrías grandes; unión/merge de teselas exige prueba de equivalencia y memoria antes de implementarse. |
| Media | Frontend | La capa vectorial puede transferir y montar mucho GeoJSON cuando cambia visibilidad/inspección. | Próxima optimización recomendada: medir tamaño de payload, latencia y número de features; introducir carga por viewport o simplificación solo con contrato espacial probado. |
| Baja | Build web | `npm install` podía resolver un árbol distinto al lockfile. | Corregido a `npm ci`; build local y de Docker correctos. |
| Media | Imagen Python | XGBoost instalaba CUDA/NCCL aunque el flujo configurado usa CPU, aumentando el tamaño de las imágenes compartidas. | Cambiado a `xgboost-cpu==3.2.0`; las imágenes bajaron de 4,94 GB a 3,81 GB (≈23%). Las rutas de entrenamiento/importación XGBoost siguen usando el módulo Python `xgboost`; no hay configuración CUDA. |

## Estado de desempeño por componente

- **Carga:** middleware cuenta bytes del stream; las rutas de TIFF/ZIP mantienen
  límites configurables y validación geoespacial. Los topes pueden ser costosos
  en disco/descompresión y no equivalen a capacidad de concurrencia probada.
  El enriquecimiento legacy conserva los uploads en spool temporal privado, con
  un slot concurrente por proceso y límite de expansión de shapefile.
- **Predicción:** procesamiento por ventanas y persistencia incremental del
  progreso. La vectorización, exportación y previews pueden dominar el tramo
  final; `93%` no es una métrica de tiempo restante.
- **Entrenamiento:** parámetros de búsqueda pueden ser costosos; el proceso
  está ligado a la API y no se reanuda después de reinicio. No se cambiaron
  hiperparámetros que alterarían las métricas sin experimento controlado.
- **Mapa:** `preferCanvas` ya está activo. Evitar volver a serializar/montar
  todas las geometrías es oportunidad de perfilado, no una optimización
  implementada todavía.
- **API:** lecturas SQL síncronas fueron movidas al threadpool para liberar el
  event loop. El acceso a base sigue siendo síncrono; carga extrema puede
  saturar el pool de hilos/DB y debe medirse.

## Plan de medición para cerrar rendimiento

Registrar entorno, hardware, tamaño de TIFF/ZIP, número de features y capas,
concurrencia, versión de modelo y semilla. Medir como mínimo:

1. p50/p95 de endpoints de catálogo y estado de jobs.
2. RSS máxima y throughput de carga TIFF/ZIP por tamaño y concurrencia.
3. tiempo de entrenamiento separado por carga, folds, tuning y serialización.
4. predicción: lectura de ventanas, clasificación, vectorización, preview y
   publicación, además de throughput de megapíxeles/segundo.
5. mapa: bytes transferidos, tiempo a primera capa y latencia al cambiar
   filtros/visibilidad.

Comparar en el mismo host y dataset, al menos tres repeticiones; conservar
resultados y confirmar equivalencia de métricas/geometrías antes de cambiar una
ruta científica.

## Verificación de cierre

Comprobaciones ejecutadas en el checkout:

- `python -m compileall -q src/api src/data src/models src/train.py`: correcto
  (comprobación sintáctica; no importa ni ejecuta la aplicación).
- `npm run build`: correcto; Vite produjo el bundle de producción.
- `docker compose config --quiet`: correcto con el `.env` local.
- `docker compose build` y `docker compose up -d --no-build`: correctos; el
  despliegue conserva volúmenes y tiene respaldo previo verificado.
- Healthchecks de web, API, PostgreSQL, MLflow y dashboard correctos; web HTTP
  200 y API `/health` en estado `healthy`. El model-importer está activo.

Verificación adicional posterior al endurecimiento del 2026-11-20:

- Suite en contenedor sin red, con el árbol de fuentes en solo lectura y una
  configuración DB ficticia: **465 passed, 3 xfailed, 0 failed**. Se excluyeron
  `legacy/tests` y `tests/test_api.py`, que requiere una base de integración
  sembrada. Permanecen 975 warnings, entre ellos deprecaciones de FastAPI/
  Pydantic, operaciones affine de Rasterio, nombres truncados por Shapefile y
  un parámetro XGBoost ignorado en una ruta multicategoría.
- `pip-audit` resolvió el árbol de `requirements.txt` y encontró cero avisos;
  `pip check` pasó. `npm audit` encontró cero vulnerabilidades. El build web de
  producción con Vite 6.4.6 terminó correctamente.
- Se envió un flujo sintético chunked de 201 MiB al middleware de carga: fue
  rechazado con HTTP 413 al superar el tope general de 200 MiB. El flujo se
  generó en memoria por fragmentos; no se escribió un ZIP de ese tamaño. Los
  topes específicos observados siguen en 3 GiB para GeoTIFF y 2 GiB para ZIP.
- Benchmark de 40 solicitudes secuenciales desde el contenedor API, en loopback
  de la red Docker: API `/health` p50 1,04 ms, p95 1,38 ms, máximo 10,77 ms;
  web `/health` p50 0,45 ms, p95 0,62 ms, máximo 1,36 ms. Son mediciones de
  endpoints de salud, no de catálogos, cargas, entrenamiento o predicción.
- MLflow 3.18 migró su SQLite desde una copia probada, conservó 1 experimento y
  pasó `PRAGMA integrity_check`; no había ejecuciones activas antes de migrar.

El benchmark de salud no permite concluir que la inferencia raster, la
vectorización o el entrenamiento sean rápidos; para ello sigue pendiente medir
con TIFF/ZIP y datasets representativos, memoria máxima y concurrencia. El
escaneo cubre las dependencias declaradas/resueltas, no el sistema operativo
base ni un pentest. Una consulta nueva de inspección de solo lectura al asset
`CEREZO_2022_MAULE_CC` devolvió HTTP 200 con OAuth; no se probó exportar a Drive
ni inspeccionar el asset `OHIGGINS_2024`.
