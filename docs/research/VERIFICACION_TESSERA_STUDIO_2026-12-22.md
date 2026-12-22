# Verificación de entrenamiento TESSERA en GeoCrop Studio — 2026-12-22

## Resultado

El entrenamiento real desde la API consumió las 128 dimensiones TESSERA al seleccionar un paquete CSV con manifiesto verificado, aunque la petición dejara `feature_mode=sentinel_only` (valor por defecto antiguo). El modelo final guardó el contrato `cerezo_sentinel2_sentinel1_60_tessera_128_v1` y 188 variables, con `tessera_000` a `tessera_127`.

Se importó `resultados/cherry_tessera_2026-12-21/gee_SECTOR_2_OHIGGINS_2024_tessera.zip` como dataset id 5 del proyecto Studio id 1 (`Cannabis`; el contenido corresponde a cerezo y otras especies, no a Cannabis): 78.475 filas, 60 variables Sentinel + 128 TESSERA, distribución `clase=0: 61.600`, `clase=1: 16.875`. El manifiesto y checksum del CSV pasaron la ruta de importación de Studio.

XGBoost finalizó con validación de retención estratificada y agrupada por polígono. Métricas reportadas: F1 optimizado 0,8011, PR-AUC 0,8743, recall optimizado 0,8130, ROC-AUC 0,9533. A umbral fijo 0,5: F1 0,7923, precisión 0,8611, recall 0,7337 y accuracy 0,9172. Son resultados internos de cerezo frente a otras especies del mismo conjunto O’Higgins 2024; no prueban transferencia a otra región/temporada ni detección de Cannabis.

## Error de target de una sola clase

La API rechazó el dataset id 2 con HTTP 422 antes de crear experimento o trabajo. El detalle fue `El target 'clase' debe ser binario y estar codificado como 0/1; valores encontrados: [1.0]`.

El origen registrado de ese CSV es `projects/teledeteccion-497716/assets/CEREZO_2022_MAULE_CC`, campo `ESPECIE`, positivo `CEREZO`. El asset aportó 9.344 polígonos fuente, todos `CEREZO`, y generó 178.319 observaciones positivas. GEE no inventa negativos: solo asigna clase 0 a polígonos presentes cuyo valor del atributo sea distinto del positivo configurado. `SECTOR_2_OHIGGINS` contiene cerezo y otras especies, por eso sí generó clases 0 y 1.

La interfaz ahora muestra la distribución de clases y bloquea el entrenamiento binario cuando el perfil completo indica que no están exactamente 0 y 1. La API sigue comprobando toda la columna objetivo para cubrir perfiles antiguos o muestreados.

## Predicción con TESSERA

Se probó la API de predicción con el modelo TESSERA recién entrenado y la capa Sentinel GEE de 60 bandas id 11 (`geocropai_aoi_2024_s2s1_60b_20261222_0022_7f8d253c2d73`). Fue rechazada antes de crear predicción porque faltan las 128 dimensiones TESSERA. La interfaz ahora avisa y deshabilita la ejecución si se elige un modelo combinado junto a una capa sin un ZIP TESSERA reconocido.

La exportación GEE habitual sigue generando solo bandas Sentinel. El embedding no se calcula al entrenar ni al ejecutar predicción. Para la inferencia el usuario aún debe exportar el raster anual TESSERA compatible con el manifiesto del modelo, construir el GeoTIFF combinado con `experiments/cherry_tessera/build_inference_stack.py` y cargar el ZIP plano que contiene ese GeoTIFF más su `.tessera.json`. La API comprueba contrato, checksum, orden, identidad temporal y grilla antes de aceptar la predicción.

No se ejecutó una predicción válida sobre una escena real con un stack TESSERA co-registrado. Por tanto, queda pendiente la automatización del paso de preparación/exportación del embedding y la comprobación con una escena real; el entrenamiento sí quedó integrado y verificado.

## Verificación ejecutada

- Prueba real de importación del paquete y entrenamiento por la ruta de Studio: completada; experimento `76d81f19…` quedó `succeeded` y el checkpoint contenía las 188 variables esperadas.
- Preflight binario de dataset id 2: HTTP 422, sin experimento ni job creado.
- Preflight de predicción Sentinel-only con modelo TESSERA: HTTP 422, sin predicción ni job creado.
- Suite enfocada: 64 passed, 1 skipped.
- `npm run build`: correcto.
- La exportación GEE terminó; al consultar la base no había trabajos activos. Se recrearon API y web desde las imágenes construidas. Ambos servicios quedaron `healthy`; `/health` respondió correctamente y el navegador sirvió `assets/index-BoEhMZyQ.js`, el mismo bundle de `web/dist` con el bloqueo de predicción sin stack TESSERA.
- Graphify se regeneró (6.000 nodos, 14.720 relaciones, 252 comunidades) y la vista curada se exportó a `D:/Fach/GeocropAI/GeoCrop_Boveda/Grafo de codigo` (409 notas).

## Nota pendiente de calidad de visualización

El visor «Ver en alta calidad» abre para la capa GEE `geocropai_aoi_2024_s2s1_60b_20261222_0022_7f8d253c2d73` (60 bandas, 2.707 × 2.364 px, aproximadamente 1,38 GB), pero el canvas permanece negro. La vista normal de la capa sí aparece. Investigar la lectura por fragmentos, el endpoint de contenido y los errores del navegador en un trabajo separado.
