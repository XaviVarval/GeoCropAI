# Corrección del límite de descarga CSV de GEE — 2026-12-14

## Causa comprobada

El generador de CSV aplicaba MAX_DOWNLOAD_BYTES = 32 MiB como máximo acumulado del dataset, aunque dividía la consulta en lotes. El límite no estaba expuesto en Docker Compose. La API registró el error GEE_DOWNLOAD_TOO_LARGE; un reintento llegó al lote 7 de 19 y quedó cancelado antes del reinicio.

Este límite era distinto del máximo de 300 MiB que ya usaba la ruta de carga CSV manual. El límite raster de 32 MiB tiene otro propósito y se conserva independiente.

## Cambio

- GEE usa GEOCROPAI_MAX_DATASET_BYTES para el máximo acumulado del CSV y el tamaño final. El valor predeterminado es 314572800 bytes (300 MiB).
- La carga CSV manual y la generación GEE comparten GEOCROPAI_MAX_DATASET_BYTES.
- GEOCROPAI_MAX_GEE_DOWNLOAD_BYTES permanece en 33554432 bytes (32 MiB) para descargas raster HTTP directas.
- Ambas variables ya están expuestas por docker-compose.yml y documentadas en .env.example.

## Verificación

- Pruebas focalizadas: tests/test_gee_sentinel1_profile.py — 24 passed.
- docker compose config --quiet pasó.
- Se recreó sólo geocropai-api-1 con docker compose up -d --no-deps --no-build api.
- Variables efectivas verificadas en el contenedor: dataset 314572800; raster 33554432.
- Healthcheck de la API: healthy.
- Base de datos, volúmenes y demás servicios conservaron su estado.

## Para reintentar

El usuario puede volver a iniciar “Crear dataset con GEE” desde GeoCrop Studio. El límite admite CSV de hasta 300 MiB; puede ajustarse en .env mediante GEOCROPAI_MAX_DATASET_BYTES y aplicarse recreando sólo la API. No se inició una operación GEE nueva desde esta corrección.
