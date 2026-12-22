# Plan inicial v0 — experimento TESSERA para cerezo en GeoCropAI

Fecha: 2026-12-21. Estado: borrador pendiente de revisión ECC y Data Science. Alcance: flujo operacional de cerezo; el módulo Cannabis y sus contratos quedan fuera.

## Objetivo

Comprobar si TESSERA aporta una mejora reproducible a la detección de cerezo en GeoCropAI, primero como experimento aislado y después, solo si supera criterios de promoción, como contrato opcional del flujo operacional. No optimizar una métrica de una única partición aleatoria ni reemplazar el baseline por anticipado.

## Restricciones

- Preservar todos los cambios locales actuales; no reset, stash, checkout destructivo, commit ni push.
- Mantener el contrato y comportamiento por defecto del flujo operacional hasta que una prueba independiente muestre mejora.
- Alinear features, labels y ventana temporal; evitar embeddings que usen observaciones posteriores al instante de predicción.
- No inferir coordenadas o IDs de punto que el CSV no contiene.
- Distinguir pruebas de software, benchmark interno y evidencia de generalización geográfica/temporal.

## Plan inicial

### Fase 0 — baseline y guardas

- Registrar branch/commit/estado local antes de editar y tomar nota de los archivos pre-modificados.
- Confirmar entrypoints de generación CSV, entrenamiento, artefactos e inferencia mediante Graphify y trazas de arquitectura.
- Crear una referencia reproducible del CSV actual: esquema, hash, clases, grupos, filas por polígono y faltantes. No sobrescribirlo.
- Capturar baseline actual de entrenamiento y splits con el código vigente; no cambiar umbrales o defaults.

### Fase 1 — contrato de muestra/features

- Definir un contrato versionado para cada muestra: `sample_id`, `polygon_id`, región, temporada/fecha de etiqueta, `x/y` o `lon/lat`, CRS y procedencia.
- Definir nombres/orden/tipo de las 128 dimensiones TESSERA, año de embedding, resolución, cuantización/escala, fuente y nodata.
- Verificar compatibilidad del contrato en train, evaluación, guardado/carga de modelo y raster de inferencia.
- Mantener los contratos existentes de 50/60 features intactos y aceptar de forma explícita los datasets antiguos.

### Fase 2 — disponibilidad y construcción de datos

- Ampliar (sin romper el formato actual) el exportador GEE para producir un ID estable por punto y sus coordenadas/CRS.
- Obtener embeddings TESSERA precomputados con el método reproducible de `huertos_frutales`; registrar años disponibles y resolver la correspondencia temporal con Catastro.
- Unir por `sample_id` o clave espacial auditada, nunca por orden accidental de filas; comprobar duplicados, cobertura, escala, nodata y joins uno-a-uno.
- Generar los tres brazos de features sobre exactamente las mismas muestras/labels: S2+S1 actual, TESSERA sola, S2+S1+TESSERA.

### Fase 3 — evaluación espacial y temporal

- Preservar grupos completos por `polygon_id` en particiones y tuning.
- Mantener un test final congelado. Añadir validación por bloques espaciales con buffer y leave-one-region/season-out cuando exista soporte en datos; no usar el fold final para seleccionar features, hiperparámetros ni umbral.
- Usar igual algoritmo, tuning budget, semillas y target para los tres brazos.
- Elegir el umbral con train/OOF/calibración exclusivamente. Reportar matriz de confusión, precision, recall, F1, average precision/PR-AUC, ROC-AUC, Brier/ECE y métricas agregadas por parcela/huerto y por región/temporada.
- Calcular diferencias emparejadas e intervalos por parcela/bloque; analizar falsos positivos/negativos por especie y cobertura.

### Fase 4 — decisión de promoción

- Promover el contrato Tessera solo si mejora el criterio primario en pruebas independientes y no viola límites acordados de precision/recall, calibración, falsos positivos, costo y latencia.
- Si no se puede demostrar mejora, conservarlo como opción experimental, sin cambiar el flujo operacional por defecto.
- Si los datos no permiten una prueba externa, entregar código y pruebas de software con el benchmark marcado como inconcluso; no presentar la validación sintética como resultado agronómico.

### Fase 5 — pruebas y documentación

- Tests unitarios: validación de contrato, IDs duplicados, bandas faltantes, orden, nodata, cuantización/escala, join, particiones por grupo, métricas y serialización.
- Tests de integración con datos sintéticos pequeños: generar features, entrenar un estimador liviano, guardar/cargar y ejecutar inferencia con el mismo contrato.
- Ejecutar pruebas enfocadas de código tocado y después la suite pertinente completa; separar fallos preexistentes del cambio.
- Actualizar Graphify y Obsidian con decisiones, comandos, métricas y limitaciones. Dejar los artefactos grandes/datos fuera de Git.

## Hipótesis y bloqueadores que debe resolver la revisión

- El CSV O’Higgins disponible tiene 53.363 filas, 60 features, 3.139 `polygon_id` (17 puntos por parcela) y no tiene `sample_id` ni coordenadas. No permite extraer/validar embeddings por punto sin regenerar muestras o recuperar la geometría original.
- El archivo es una sola zona/temporada; sus negativos son otras especies frutales. Por sí solo no evalúa transferencia a otras regiones/fechas ni falsos positivos sobre coberturas fuera de huertos.
- El método de recuperación de TESSERA, licencias, versión y representación exacta se debe cotejar con el checkout de referencia y con fuentes primarias antes de implementar dependencias.
- Los criterios numéricos de promoción deben fijarse sin consultar el test final. El plan no presupone un valor de mejora ni una métrica de negocio acordada.

## Gate antes de editar código fuente

Revisar esta versión con ECC y Data Science, incorporar sus observaciones en una versión v1 mejorada y validar que exista una ruta factible de datos y train/serve. Solo entonces iniciar implementación.
