# Plan de implementación mejorado — integración opcional de TESSERA en cerezo

Estado al 2026-12-22: entrenamiento automático desde paquetes TESSERA verificados y preparación automática del raster al predecir implementados y comprobados con una escena real. La validación espacial interna de las 78.475 muestras favoreció el modelo combinado; falta validación geográfica y temporal independiente. Ver [ejecución real](research/TESSERA_PREDICCION_AUTOMATICA_2026-12-22.md). El plan histórico siguiente conserva sus propuestas originales; prevalece esta actualización si difieren.

## Objetivo

Permitir que el usuario entrene y use modelos de cerezo con Sentinel solamente (comportamiento predeterminado) o con Sentinel + TESSERA, manteniendo aislado el módulo Cannabis. El modo TESSERA queda experimental hasta contar con validación espacial y temporal independiente suficiente.

## Plan inicial

1. Tomar el extractor y comparador experimental como base y ampliar el análisis a todas las muestras por parcela.
2. Añadir TESSERA al dataset cuando el usuario active una opción de GEE.
3. Permitir elegir Sentinel o Sentinel + TESSERA al entrenar y guardar en el modelo las 188 variables.
4. Obtener o adjuntar una imagen TESSERA anual para la zona de predicción y combinarla con Sentinel.
5. Mantener modelos actuales compatibles; agregar pruebas de contrato, entrenamiento, predicción y regresión.

## Análisis del plan inicial

La revisión ECC y las dos revisiones de agentes encontraron que la propuesta inicial saltaba directamente de añadir columnas al entrenamiento a usar un modelo de 188 variables. Eso omitía la pieza crítica: obtener TESSERA para cada píxel de predicción y alinearlo con Sentinel. También fijaba 60 variables Sentinel como única posibilidad aunque el sistema ya tiene contratos de 50 y 60 variables, y no consideraba que GeoTessera 0.11.1 requiere Python 3.12+ mientras la API de Docker usa Python 3.11.

El primer benchmark, histórico y de un medoid por parcela, usó folds agrupados no espaciales y tenía alta cercanía entre parcelas de entrenamiento y prueba. Se sustituyó como evidencia principal por cinco franjas espaciales con purge de 1 km, todas las 25 muestras por parcela y ponderación por parcela. La validación resultante reduce la cercanía interna, pero sigue siendo de una sola zona y un periodo, por lo que no estima transferencia externa.

La librería GeoTessera sí ofrece `export_geotiffs` para obtener embeddings por región como raster de 128 bandas en la grilla nativa. Por tanto, el serving puede resolverse mediante una etapa aislada que exporte y reproyecte TESSERA a la cuadrícula exacta del GeoTIFF Sentinel, valide nodata y nombres, y produzca un stack multibanda consumible por el predictor actual. La dependencia no se instalará dentro del runtime principal.

## Plan corregido

### Fase 1 — validación científica espacial y por parcela

1. Extraer los 128 valores TESSERA para las 78.475 ubicaciones (25 puntos por parcela) con lotes, checkpoints, manifiesto y unión estricta por `sample_id`.
2. Evaluar los tres brazos sobre los mismos puntos: Sentinel, TESSERA y Sentinel + TESSERA. La inspección previa de 1,2 millones de pares de centroides encuentra que la similitud de etiqueta vuelve aproximadamente al nivel de fondo alrededor de 1 km; usar como protocolo primario cinco franjas espaciales contiguas norte-sur, y eliminar del entrenamiento las parcelas cuyos puntos caigan a menos de 1 km de la franja de prueba. Asignar cada parcela completa por su centroide; nunca repartir puntos de una parcela entre folds.
3. Ejecutar sensibilidad con buffers de 0,5 km y 2 km. Registrar el número y soporte de clase en cada zona antes de modelar. El resultado descriptivo a 20–30 km vuelve a mostrar estructura espacial en este único territorio; ningún buffer dentro de O’Higgins acredita transferencia a otra región.
4. Ponderar cada punto por `1 / puntos_de_su_parcela` al entrenar para que parcelas con más muestras no dominen. Agregar probabilidades a nivel de parcela para la métrica primaria AP; conservar métricas por punto como secundarias.
5. Guardar coordenadas/bloques, fold map, predicciones OOF, semilla y manifiestos. Informar cobertura y pérdida por nodata para cada clase.
6. Revisar fechas reales de imágenes/etiquetas. Como solo hay una zona y periodo conocido, mantener el resultado como validación espacial interna; la transferencia temporal/geográfica externa requiere datos independientes.

### Fase 2 — contrato explícito, sin cambiar el modo existente

1. Mantener Sentinel-only para datasets Sentinel normales; si el dataset seleccionado tiene un manifiesto TESSERA válido, derivar automáticamente `sentinel_plus_tessera` en el servidor.
2. El modo combinado declara el contrato Sentinel base real (50 o 60 nombres ordenados) y el bloque TESSERA v1.1 dClimate (`tessera_000`–`tessera_127`, año, versión, 10 m, anual, nodata). No inferir el modo por la mera presencia de columnas.
3. Verificar exactamente las features contra el manifiesto al crear el entrenamiento; rechazar IDs/metadatos como predictores y rechazar columnas ausentes, duplicadas, nodata o no finitas.
4. Guardar el perfil completo en los parámetros JSON existentes del dataset/experimento/artefacto para evitar una migración de base de datos. Extender el contrato portable versionándolo y conservando lectura de modelos antiguos 50/60.

### Fase 3 — preparación del raster de predicción

1. Mantener GeoTessera en un worker opcional Python 3.12+; el API de GeoCrop seguirá en Python 3.11 y sin dependencia obligatoria.
2. A partir del área y periodo de la escena Sentinel, exportar la región TESSERA anual, reprojectar por nearest-neighbour a CRS, transform, dimensiones y resolución exactas del raster Sentinel y construir el stack combinado con descripciones de banda inequívocas.
3. En el modo combinado, validar versión/año, grilla, bandas y máscara antes de crear el trabajo. Si falta el stack compatible, fallar con un error explicativo; no eliminar TESSERA ni degradar silenciosamente al modelo Sentinel.
4. Procesar por ventanas y temporales para limitar memoria. Cubrir AOI que cruza zonas UTM o rechazarlas explícitamente hasta implementar un mosaico seguro. TESSERA nodata produce nodata en la predicción combinada.

### Fase 4 — interfaz y entrenamiento/inferencia opcionales

1. Identificar el contrato desde el manifiesto del dataset, sin una segunda casilla al entrenar. Un manifiesto válido activa Sentinel + TESSERA automáticamente; un dataset con solo coordenadas conserva Sentinel-only.
2. Mostrar en la ficha del modelo sus requisitos: perfil Sentinel base, TESSERA, producto y año.
3. Para inferencia, aceptar el raster combinado preparado por el worker y reutilizar la resolución de bandas por nombre. El flujo normal de 50/60 bandas y los modelos existentes siguen funcionando sin cambios.
4. Excluir Cannabis y clasificaciones no contempladas en la primera versión. No prometer uso operacional fuera del año/producto evaluado.

### Fase 5 — verificación y despliegue

1. Pruebas unitarias de contratos, selección optativa, nodata, orden de bandas, zona/CRS/transform, perfil temporal y errores fail-closed.
2. Integración sintética: CSV 50/60 + 128 embeddings → entrenar → exportar/cargar modelo → pila raster sintética → predicción con máscaras/nodata.
3. Regresión: suite de entrenamiento binario y multiclase existente, import/export portable 50/60, predicción Sentinel, API/OpenAPI, builds web y Docker.
4. Mantener el selector combinado marcado experimental hasta superar validación independiente y acordar la métrica de error prioritaria para el uso.

## Criterios de aceptación del plan mejorado

- Sentinel-only se conserva como valor por defecto y no requiere cliente, servicio ni datos TESSERA.
- El modo combinado usa los nombres y el orden del contrato Sentinel seleccionado (50 o 60) más `tessera_000` a `tessera_127`.
- Un CSV o raster que no cumpla el modo seleccionado se rechaza antes de entrenar o abrir un job de predicción.
- Cada artefacto de modelo declara su perfil de features y los parámetros TESSERA usados, incluida versión y año.
- Cannabis no recibe cambios ni dependencias.
- La ruta combinada no se anuncia como operacional validada hasta superar los gates espaciales/temporales del plan mejorado.

## Revisión preliminar del plan

El plan inicial todavía no define cómo se obtiene un stack TESSERA co-registrado para toda el área de predicción, cómo se validará fuera de la zona actual, ni cómo se mantiene la compatibilidad con el contrato actual de 50/60 bandas. Las 128 dimensiones vienen de un embedding anual, mientras que las muestras Sentinel usan una ventana estacional. No basta con concatenar columnas ni con permitir un modelo de 188 variables en el selector.

## Restricciones conocidas

- El benchmark de referencia usa 25 píxeles por parcela en O’Higgins 2024, con cinco franjas internas y purge de 1 km. Sigue limitado a una sola zona y año; no hay holdout externo.
- La casilla actual de GEE exporta IDs/coordenadas para investigación. No añade dimensiones TESSERA.
- El extractor de GeoTessera está aislado de dependencias operacionales.
- No hay una escena de predicción suministrada con un stack TESSERA ya alineado.
- Cannabis queda fuera de alcance.

## Hallazgos de agentes

- Arquitectura: mantener TESSERA en un worker separado por requisito de Python; el serving debe crear o recibir el raster de 128 bandas alineado antes de la inferencia; no limitar el contrato nuevo a 188 features, porque también existe Sentinel-2 de 50 bandas.
- Ciencia de datos: el dataset disponible alcanza para una validación espacial interna con 25 puntos por parcela; no alcanza para afirmar transferencia independiente a otra región o temporada. Un análisis descriptivo aleatorio de 1,2 millones de pares de parcelas encontró dependencia fuerte bajo 0,75 km y una similitud de etiquetas cercana al fondo desde aproximadamente 1 km hasta 15 km; se fijó 1 km como buffer primario y 0,5/2 km como sensibilidad. La propuesta de mejora AP pareada de 0,03 fue sugerida por el agente, pero queda como propuesta, no como requisito acordado.
- ECC: el cambio afecta al frontend, el contrato Pydantic/OpenAPI, entrenamiento, artefactos, serving y Docker. La implementación debe establecer primero el contrato y luego actualizar consumidores/proveedores y verificar cada ruta Sentinel/TESSERA.
- Revisión crítica del plan corregido: antes del benchmark espacial hay que registrar distancias/buffers y conteos por fold; los valores de 1 km/0,5 km/2 km y sus conteos se documentan antes de abrir los resultados del modelo. El AP de prueba no se usa para elegir el buffer.

## Implementación y evidencia técnica — 2026-12-21

- En Studio, el modo se deriva automáticamente del dataset: un paquete ZIP con manifiesto verificado activa `sentinel_plus_tessera`, incluso si un cliente antiguo envía el valor por defecto `sentinel_only`. Sin manifiesto se conserva Sentinel-only; una solicitud explícita de TESSERA sin paquete verificado se rechaza. El modo combinado se limita a clasificación binaria.
- El paquete de investigación une las 60 variables Sentinel con 128 columnas TESSERA por `sample_id`, conserva manifiestos y hashes, y excluye una parcela completa si una fila no satisface cobertura/finito/etiqueta. El ZIP de O’Higgins generado contiene 78.475 filas, 3.139 parcelas completas, 188 predictores y cero parcelas excluidas.
- El worker Python 3.12+ `export_tessera_raster` obtiene el año/versión/variante del manifiesto de entrenamiento, estima el tamaño y exporta TESSERA de 128 bandas desde el Zarr público. El constructor en el entorno GeoCrop de Python 3.11 genera un stack float32 por ventanas y un sidecar con grilla, orden de features, identidad TESSERA y SHA-256 de sus entradas. La carga de capa de Studio acepta un ZIP plano con raster+sidecar y rechaza fallos de checksum, grilla, orden o manifiesto antes de permitir la predicción.
- Smoke test real de GeoTessera para una extensión de 1 km² en O’Higgins: `export_geotiffs` estimó 5.537.792 bytes sin comprimir y exportó `tessera_2024_utm19.tif` de 4.416.832 bytes más el manifiesto nativo. Se construyó y validó un stack de prueba de 60+128 bandas; la prevalidación ZIP de Studio conservó el sidecar. Esta prueba técnica no es una predicción ni una evaluación agronómica.
- Pruebas focalizadas de la primera pasada de implementación: 48 pasaron (contratos, empaquetado/subida, construcción/alineación raster y partición espacial); `npm run build` y `compileall` pasaron. El cierre final amplió la regresión a 98 pasadas y 2 omitidas.
- Validación espacial final: 78.475/78.475 puntos TESSERA emparejados; 3.139/3.139 parcelas completas y cero excluidas. El AP parcelario medio por franja fue Sentinel 0,7949, TESSERA 0,8727 y combinado 0,8794; la diferencia combinada de +0,0845 tuvo IC 95% [+0,0479; +0,1279] en bootstrap espacial pareado de bloques de 5 km (999/1.000 réplicas válidas). Las cinco diferencias de AP por franja fueron positivas. Sigue siendo validación interna de un año y zona.
- Se añadió una prueba de entrenamiento real con el contrato Sentinel 50 + TESSERA 128, guardado/carga del artefacto y persistencia del manifiesto: 15 pruebas de contrato pasaron.
- Suite conjunta final: 98 pruebas pasaron y 2 se omitieron en los contratos, empaquetado, entrenamiento, stack raster, flujo de Studio y regresiones binarias/multiclase. Los avisos restantes son de Rasterio, LightGBM/XGBoost ya presentes en la suite.
- Docker: `docker compose build api web` y `docker compose up -d --no-deps api web` finalizaron correctamente. API y web están healthy; `/health` devuelve `healthy`, OpenAPI incluye la carga de paquete TESSERA y el bundle servido contiene `sentinel_plus_tessera`.
- Resultado reproducible y limitaciones: `docs/research/RESULTADO_TESSERA_CEREZO_OHIGGINS_2024_2026-12-21.md`. La opción continúa experimental: sin validación externa no se debe presentar como rendimiento transferible; Cannabis permanece aislado y Sentinel-only es el valor predeterminado.

## Detección automática del contrato en entrenamiento — 2026-12-22

- Al seleccionar un dataset con `tessera_manifest` válido, Studio muestra “Sentinel + TESSERA verificado · automático al entrenar”; la API deriva el contrato combinado, valida el hash del CSV y exige el orden exacto de 50/60 variables Sentinel más `tessera_000`–`tessera_127` (178/188 predictores). No se decide por el nombre del dataset.
- Un dataset que contiene `sample_id`, `longitude` y `latitude`, pero no el paquete/manifiesto con embeddings, se identifica como “TESSERA pendiente” y no entra al modelo como TESSERA. La casilla de preparación GEE agrega IDs/coordenadas; por sí sola no consulta GeoTessera ni crea los 128 valores.
- El modo Sentinel + TESSERA sigue limitado a entrenamiento binario. La API rechaza clasificación multiclase con ese contrato.
- Para predicción, el modelo combinado requiere el stack raster alineado de 178/188 bandas y su sidecar. El stack GEE normal de 50/60 bandas no basta; la generación del stack combinado sigue siendo experimental y separada.

