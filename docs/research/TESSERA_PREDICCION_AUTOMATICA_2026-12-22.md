# Preparación automática de TESSERA para predicción — 2026-12-22

Al seleccionar un modelo Sentinel + TESSERA y una capa Sentinel, el trabajo de predicción obtiene el embedding de la versión y año guardados en el modelo, lo alinea y crea un GeoTIFF combinado y su manifiesto. El stack se valida contra el modelo antes de clasificar. Las exportaciones GEE siguen conteniendo Sentinel; la preparación ocurre al iniciar la predicción y requiere conexión a la fuente TESSERA. Un stack combinado previamente cargado también se valida.

La imagen Docker incluye Python 3.12 y GeoTessera 0.11.1 aislados de la API Python 3.11. La exportación añade un margen espacial, limita la estimación a 8 GiB y rechaza más de una zona UTM o cobertura incompleta. La comprobación de espacio usa una estimación conservadora para el stack. La cancelación solicitada durante la descarga se atiende al terminar la etapa de preparación; no interrumpe inmediatamente la descarga.

## Prueba real

En el proyecto 1 se usó la capa Sentinel 16 (`prueba tessera`, 1.056 × 668 píxeles, 60 bandas), con el modelo LightGBM `bf1324541a584b3680b4b347976d358b`, TESSERA 1.1 dClimate de 2024. El trabajo de predicción `35620606c45341adbe4d55737f4b6492` terminó `succeeded`. Se validaron 188 bandas, se procesaron 670.532 píxeles válidos y 34.876 sin datos válidos; con umbral 0,66 se generaron 3.702 polígonos y las capas 17, 18 y 19. El stack y su sidecar permanecen en el directorio de la predicción. La prueba confirma funcionamiento técnico, no exactitud ni transferencia geográfica; contrastar con referencias independientes.

La primera prueba en Docker falló porque el contexto excluía `contract.py`; se corrigió y se repitió con éxito. También se preparó y validó por separado un stack real en `resultados/tessera_verificacion_real/`. 47 pruebas enfocadas pasaron y `npm run build` pasó. API y web se reconstruyeron y quedaron saludables.

Durante la construcción se agotó el espacio de C: y Docker se detuvo. La caché de pip se movió sin borrar a `D:/Fach/GeocropAI/pip-cache-recuperacion-20261222`, se reinició Docker y sus volúmenes se conservaron. Quedaron aproximadamente 1,87 GB libres en C: tras la prueba; nuevas escenas pueden requerir más espacio.
