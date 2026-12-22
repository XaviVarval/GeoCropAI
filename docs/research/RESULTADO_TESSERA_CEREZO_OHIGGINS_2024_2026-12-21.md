# Resultado preliminar: TESSERA para cerezo en O’Higgins 2024

Fecha de análisis: 2026-12-21  
Alcance: experimento interno y aislado del flujo operacional. Las etiquetas son de **cerezo**; este resultado no evalúa Cannabis.

## Resultado actualizado — validación espacial con las 25 muestras por parcela

Esta sección incorpora el análisis completo terminado el 21-12-2026 y es el resultado de referencia actual. Sustituye como evidencia principal la comparación inicial de un medoid por parcela que aparece más abajo. Los dos análisis usan unidades de muestreo y particiones distintas, por lo que sus AP no deben compararse directamente.

- Se usaron las 78.475 muestras de origen: 3.139 parcelas completas, 25 puntos por parcela; 675 parcelas positivas CEREZO y 2.464 negativas. Las 78.475 coordenadas recibieron embeddings TESSERA válidos; no se excluyó ninguna muestra ni parcela.
- Comparación idéntica entre Sentinel (60 variables), TESSERA (128) y la combinación (188), con Random Forest de 200 árboles y pesos de entrenamiento por parcela para que cada parcela aporte peso total uno.
- Protocolo primario: cinco franjas espaciales contiguas norte-sur, asignadas por centroide de parcela, con purge de parcelas de entrenamiento a menos de 1 km del borde de la franja de prueba. Las cinco franjas conservaron ambas clases. La métrica primaria es la media del AP por parcela entre las cinco franjas.
- AP parcelario medio por franja: Sentinel **0,7949** (rango 0,6293–0,9080), TESSERA **0,8727** (0,8540–0,8942) y Sentinel + TESSERA **0,8794** (0,8450–0,9232). El incremento combinado frente a Sentinel es **+0,0845**; las cinco diferencias por franja fueron positivas (+0,0441, +0,0414, +0,0152, +0,0903 y +0,2316).
- Bootstrap pareado de bloques espaciales de 5 km dentro de cada franja, sobre predicciones OOF ya calculadas: diferencia media de AP **+0,0845**, IC 95% **[+0,0479; +0,1279]**, con 999 de 1.000 réplicas válidas. Para TESSERA sola frente a Sentinel: +0,0778, IC 95% [+0,0375; +0,1238], 998 réplicas válidas. El bootstrap no vuelve a entrenar los modelos y no mide incertidumbre por selección de sitios, años o reentrenamiento.
- Resumen OOF global secundario, agregando la probabilidad media de los 25 puntos por parcela: AP Sentinel 0,7418, TESSERA 0,8555 y combinación 0,8561. No reemplaza la métrica primaria promediada por franja.

Interpretación: en este conjunto de O’Higgins 2024, TESSERA aporta señal predictiva que se mantiene al reservar franjas espaciales internas y la combinación mejora frente a Sentinel en cada franja. Es una evidencia más exigente que el holdout agrupado anterior, pero **no es validación externa**: sigue siendo una sola zona, una temporada y una fuente de etiquetas. No demuestra transferencia a otras regiones/años, detección operacional de cerezos ni detección de Cannabis. El umbral 0,5 y la matriz de confusión siguen siendo exploratorios.

## Resumen inicial (histórico)

## Resumen

El archivo entregado es la exportación espacial de GeoCropAI que permite unir muestras Sentinel con TESSERA. El CSV original contiene 60 variables Sentinel y no incluye las 128 dimensiones TESSERA: esas dimensiones se consultaron después para sus coordenadas y se unieron por `sample_id`.

En una comparación de Random Forest con la misma cohorte de 3.139 parcelas y cinco folds por parcela, TESSERA sola superó al bloque Sentinel. La combinación de ambos obtuvo el mejor resultado: AP 0,8960, frente a 0,7768 para Sentinel. La diferencia combinada frente a Sentinel fue +0,1192 AP, con intervalo bootstrap condicional al OOF de [0,0942; 0,1443]. Es una señal preliminar prometedora en este territorio y conjunto de etiquetas; todavía no demuestra transferencia geográfica, temporal ni capacidad de inferencia raster.

## Auditoría del CSV fuente

Archivo recibido: `gee_SECTOR_2_OHIGGINS_2024 (1).csv`  
SHA-256: `ded3aac1a065d2a1794fb365ac1758de5f10c1f27502e71e5c1cdd3f19614330`

- 78.475 filas y 67 columnas: 60 predictores Sentinel y siete columnas de etiqueta/identidad/posición.
- 3.139 parcelas; exactamente 25 muestras por parcela.
- 16.875 muestras positivas CEREZO y 61.600 negativas. Hay 675 parcelas CEREZO y 2.464 parcelas negativas, procedentes de 19 especies frutales distintas.
- `sample_id` es único; `source_polygon_id` y `polygon_id` tienen relación 1:1 en este archivo. Cada parcela tiene una sola etiqueta.
- Los 60 predictores son numéricos, sin valores vacíos, infinitos ni columnas constantes. IDs y coordenadas requeridos están presentes.
- El archivo no contenía columnas `tessera_*`; el diseño espacial permitía obtenerlas mediante consulta posterior.

Para hacer comparable la unidad de decisión parcelaria y limitar consultas remotas se eligió **un píxel medoid por parcela**: entre las 25 muestras, la que está más cerca de la media de longitud/latitud. La cohorte derivada conserva las 3.139 parcelas y su prevalencia natural: 675 CEREZO y 2.464 negativas. No usa todas las 25 muestras por parcela, por lo que no mide variabilidad interna del huerto.

## Extracción TESSERA

- Producto: TESSERA v1.1 dClimate, embedding anual de 128 dimensiones, año 2024, resolución publicada de 10 m.
- Cliente: GeoTessera 0.11.1, build 0.10.3.
- Las 3.139 coordenadas devolvieron 128 valores finitos cada una; se rechazaron cero muestras por nodata.
- La consulta se hizo en la coordenada exacta (`search_px=0`, sin reparación por vecino ni por borde de zona).
- Unión 1:1 por `sample_id`: 3.139 de 3.139 filas emparejadas.

## Comparación preliminar histórica: medoid por parcela y folds no espaciales

Los tres brazos usan la misma cohorte, etiquetas, particiones y configuración. `StratifiedGroupKFold` creó cinco folds, manteniendo cada `polygon_id` en un único fold. Random Forest: 200 árboles, profundidad máxima 30, `min_samples_split=5`, `min_samples_leaf=4`, `max_features=sqrt`, `class_weight=balanced_subsample`, semilla 42. Las métricas son OOF agregadas; umbral fijo 0,5.

| Variables | Predictores | AP | ROC-AUC | Precisión | Recall | F1 | Exactitud | TN / FP / FN / TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Sentinel-1/2 | 60 | 0,7768 | 0,9112 | 0,7947 | 0,6193 | 0,6961 | 0,8837 | 2356 / 108 / 257 / 418 |
| TESSERA | 128 | 0,8826 | 0,9576 | 0,8507 | 0,7259 | 0,7834 | 0,9137 | 2378 / 86 / 185 / 490 |
| Sentinel + TESSERA | 188 | **0,8960** | **0,9614** | **0,8839** | **0,7333** | **0,8016** | **0,9219** | 2399 / 65 / 180 / 495 |

La prevalencia positiva es 21,5%; ese sería aproximadamente el AP de un orden aleatorio. El AP sube 10,59 puntos al usar TESSERA sola y 11,92 puntos al combinarla con Sentinel. La combinación supera TESSERA sola por 1,33 puntos de AP.

Bootstrap pareado por parcela, 1.000 réplicas, condicionado a las predicciones OOF:

| Comparación de AP | Diferencia | IC 95% |
|---|---:|---:|
| TESSERA − Sentinel | +0,1059 | [0,0809; 0,1320] |
| Sentinel + TESSERA − Sentinel | +0,1192 | [0,0942; 0,1443] |
| Sentinel + TESSERA − TESSERA | +0,0133 | [0,0081; 0,0187] |

Los intervalos no incluyen incertidumbre de reentrenamiento ni corrigen dependencia espacial. En los cinco folds, el AP fue 0,740–0,810 para Sentinel, 0,874–0,898 para TESSERA y 0,881–0,912 para la combinación. Se reprodujeron las métricas con una segunda ejecución independiente: diferencia máxima 0 y hash de partición idéntico.

Al umbral 0,5, el brazo combinado detecta 495 de 675 parcelas CEREZO y deja 180 sin detectar; marca 65 de 2.464 parcelas negativas como positivas. El umbral no fue calibrado ni seleccionado para una operación, por lo que estos conteos son exploratorios.

## Interpretación y límites

El resultado indica que el embedding TESSERA aporta señal útil para distinguir parcelas etiquetadas CEREZO de otras especies frutales dentro de esta muestra de O’Higgins. La mejora de la combinación frente a Sentinel se observa en los cinco folds y en la comparación OOF. Esto es una prueba de separabilidad predictiva dentro de este conjunto; no demuestra que el modelo haya aprendido una firma botánica causal ni que mantenga esas métricas en otras regiones.

1. La validación separa parcelas, pero no bloques geográficos: parcelas vecinas pueden quedar en entrenamiento y prueba y compartir condiciones espaciales.
2. La fuente de etiquetas y sus fechas no fueron verificadas independientemente; el comparador recibió año de referencia GEE 2024 y corte declarado 2025-04-30. No se cotejó la fecha real de cada escena ni el momento de confirmación de cada parcela.
3. El resultado usa un píxel por parcela, no los 25 píxeles originales. Una prueba con todas las muestras debe mantener particiones por parcela y ponderación parcelaria apropiada.
4. Es un solo territorio y periodo; faltan holdouts de zonas y temporadas independientes.
5. El modelo no se integró en Studio ni se validó como inferencia sobre GeoTIFF. Tampoco es un resultado sobre Cannabis o sobre detección de plantaciones ilegales.

## Pendientes tras la validación espacial

1. Verificar las fechas reales de adquisición y las fechas de confirmación de las etiquetas del CSV.
2. Obtener parcelas etiquetadas de otra zona y/o temporada para un test externo congelado; no ajustar el modelo ni los umbrales con ese test.
3. Evaluar el stack raster y el flujo de inferencia sobre escenas Sentinel fuera de este CSV, incluyendo AOI que cruce zonas UTM antes de declararlo compatible.
4. Acordar umbrales y costos de omisión/falsa alarma con especialistas; no interpretar el umbral exploratorio 0,5 como regla de uso.

## Artefactos reproducibles

Los archivos de resultados están en la carpeta local ignorada por Git `resultados/cherry_tessera_2026-12-21/`:

- `gee_SECTOR_2_OHIGGINS_2024_one_pixel_per_parcel.csv`: cohorte derivada de 3.139 parcelas.
- `gee_SECTOR_2_OHIGGINS_2024_one_pixel_per_parcel.protocol.json`: selección medoid y checksums.
- `gee_SECTOR_2_OHIGGINS_2024_one_pixel_per_parcel_tessera_2024.csv` y su `.manifest.json`: vectores extraídos y procedencia.
- `sentinel_features.json`: contrato de las 60 variables Sentinel.
- `comparison_one_pixel_per_parcel.json` y `comparison_one_pixel_per_parcel_fold_map.csv`: métricas y asignación de folds.
- `oof_predictions_one_pixel_per_parcel.csv` y `oof_metric_reconciliation.json`: probabilidades OOF y reconciliación independiente.
- `pairwise_combined_vs_tessera_bootstrap.json`: bootstrap directo entre TESSERA sola y combinación.
- `spatial_validation_1000m.json`, `.fold_map.csv` y `.oof.csv`: comparación principal con las 78.475 muestras, particiones espaciales, métricas por franja y probabilidades fuera de fold.

No se generó un artefacto operacional ni se hizo commit o push.
