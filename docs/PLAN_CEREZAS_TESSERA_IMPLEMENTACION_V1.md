# Plan de implementación v1 — métricas de cerezo y experimento TESSERA

Fecha: 2026-12-21. Estado: métricas, exportación de investigación y arnés experimental implementados; benchmark preliminar con embeddings TESSERA reales completado sobre un píxel medoid por parcela. Quedan pendientes validación espacial/temporal independiente y análisis con todas las muestras por parcela. Alcance: flujo operacional de cerezo y arnés experimental aislado. El módulo Cannabis queda fuera.

## Decisiones resultantes de la revisión

- El CSV O’Higgins original sirve para una evaluación interna agrupada por parcela, pero no permite obtener embeddings porque no contiene coordenadas ni ID de muestra. La nueva exportación espacial de O’Higgins conserva esos campos y habilita la unión por `sample_id`.
- El `polygon_id` actual se genera según el índice de la colección GEE. Se conserva para compatibilidad y para separar las filas del CSV actual; no se considera durable entre regeneraciones.
- Las nuevas exportaciones de investigación podrán incluir metadatos espaciales sin cambiar el formato predeterminado: ID de parcela de origen, `sample_id`, longitud/latitud WGS84, fecha/año de referencia y estrategia de identidad.
- TESSERA se compara en un experimento separado. Los contratos operacionales actuales de 50/60 bandas, la interfaz de predicción y sus modelos guardados no cambian hasta superar validación independiente.
- No se instalará TESSERA dentro del entorno operacional. El cliente de embeddings se ejecutará después en un entorno opcional aislado; requiere Python 3.12 o posterior. La instalación no desbloquea la unión del CSV existente, porque faltan sus ubicaciones originales.
- La comparación exige el listado explícito y reproducible de variables Sentinel obtenido del perfil GEE que creó el CSV; no infiere predictores tomando todas las columnas numéricas.
- El manifiesto de TESSERA describe el año calendario completo del embedding anual; el corte de predicción debe ocurrir el 31 de diciembre de ese año o después.
- El bootstrap por parcela es condicional a las predicciones OOF, no estima incertidumbre del reajuste del modelo y no corrige autocorrelación espacial. Las métricas por fold se conservan para mostrar su variación.

## Objetivo y unidad de evaluación

Determinar si las métricas del flujo de cerezo describen mejor tanto los puntos muestreados como la decisión que interesa en terreno: detectar parcelas de cerezo. La métrica primaria para comparar variantes será average precision (AP, área bajo la curva precisión-recall) por parcela, calculada agregando las probabilidades de los puntos de cada parcela con media. Se informarán además AP y métricas de umbral por muestra, y precision/recall/F1 por parcela. El umbral se elige usando únicamente grupos de entrenamiento/calibración.

La evaluación por `polygon_id` mide separación entre parcelas del dataset. La media de probabilidades por parcela es un resumen analítico; aún no define la regla operacional de decisión parcelaria. No acredita transferencia a otras zonas, temporadas o huertos cercanos. La mejora TESSERA se valorará sobre la misma cohorte emparejada, muestras, etiquetas y grupos en las variantes comparadas; el baseline con el CSV completo se informará por separado.

## Implementación autorizada

### A. Métricas por parcela en entrenamiento actual

1. Añadir al reporte de entrenamiento una sección `group_metrics` cuando existan identificadores de grupo en el test.
2. Validar que cada grupo tenga una sola etiqueta; agregar probabilidades por parcela con media; seleccionar un umbral de parcela en la partición de calibración agrupada y medir AP, ROC-AUC y métricas en el holdout reservado.
3. Mantener todas las métricas actuales por muestra y la estructura/compatibilidad de modelos existentes.
4. Ejecutar el baseline con el CSV O’Higgins disponible y guardar el artefacto del modelo solo en una ruta temporal fuera del repositorio. Publicar el protocolo y la semilla junto con los resultados.

### B. Exportación GEE apta para unir embeddings

1. Añadir una opción desactivada por defecto: `include_spatial_metadata=false`, “Incluir metadatos espaciales para experimentos TESSERA”. Petición, parámetros persistidos del trabajo y perfil del dataset conservan este valor.
2. En modo investigación, exportar `sample_id`, `source_polygon_id`, `longitude`, `latitude` además de los campos actuales. Las coordenadas son WGS84; `sample_id` es `source_polygon_id|lon|lat`, con longitude/latitude formateadas a 10 decimales tras transformar el punto a EPSG:4326. Registrar año, escala, semilla 42, cantidad de puntos, estrategia de ID y contrato de features en el perfil.
3. Permitir el campo opcional `source_id_property`. Si se indica, exigir valores no nulos y únicos. Sin campo, las capas GeoJSON reciben un ID SHA-256 de su geometría y los assets usan `system:index` de Earth Engine; registrar la estrategia. Rechazar IDs vacíos/duplicados.
4. No incluir `sample_id`, `source_polygon_id`, `longitude` ni `latitude` como predictores: el entrenamiento binario y multiclase los reconocerá como metadata. Los CSV existentes seguirán siendo válidos.
5. No afirmar que `polygon_id` numérico actual sea estable entre ejecuciones. Para unir una exportación nueva, la tabla de embeddings debe derivarse de esa misma exportación y compartir su `sample_id`.

### C. Comparador experimental aislado

1. Crear `experiments/cherry_tessera/` con contrato de tabla y manifiesto reproducible, utilidades de validación y unión uno-a-uno por `sample_id`.
2. El embedding tiene 128 features ordenadas (`tessera_000`…`tessera_127`), valores float32 dequantizados, filas nodata/no finitas excluidas sin imputación y metadatos explícitos de producto/versión del dataset, año, fecha de inicio/fin, fuente, resolución y conteos solicitados/válidos/rechazados. El manifiesto conserva versión de GeoTessera y fuente Zarr. Para v1.1 se registra el producto `1.1-dclimate`; no mezclar versiones dentro de un experimento.
3. Rechazar IDs de muestra duplicados y vectores incompletos; excluir vectores nodata por muestra, unir por intersección exacta para los tres brazos y reportar cobertura total y por clase. No imputar ni unir por orden. El corte declarado debe cubrir tanto el año calendario de TESSERA como el fin exclusivo de las ventanas estacionales del año GEE declarado; no se verifican fechas reales de escenas/etiquetas.
4. Evaluar los tres brazos sobre las mismas muestras emparejadas con validación cruzada estratificada agrupada por parcela (hasta 5 folds; un conjunto de predicciones OOF por muestra y el mismo fold map para cada brazo). Reportar también el baseline S2+S1 sobre el CSV entero por separado. Usar mismo estimador y parámetros fijos en la comparación; no usar el test externo para tuning.
5. Producir AP, ROC-AUC y métricas al umbral fijo 0.5 por muestra y por parcela; estimar diferencias pareadas de AP por bootstrap de parcelas y declarar que parcelas vecinas aún pueden estar correlacionadas. Reportar el fold map, semilla y cohortes.
6. Añadir instrucciones para obtener vectores con `GeoTesseraZarr.sample_points` mediante un entorno aislado. La generación se ejecutará cuando exista una exportación espacial completa y se confirme la ventana temporal apropiada.
7. No añadir contratos de 128/188 variables a producción ni permitir modelos Tessera en inferencia raster hasta resolver un plan de serving/alineación que especifique producto, grilla CRS/resolución, fecha, nodata, caché y portabilidad.
8. La validación cruzada actual separa parcelas, pero no bloques geográficos; parcelas próximas pueden compartir condiciones. El informe tiene que explicitar este límite y la promoción futura necesita holdout espacial o temporal independiente.

## Pruebas y evidencia

- Unitarias: agregación por grupo, rechazo de etiquetas mezcladas, AP/ROC-AUC indefinidos cuando queda una sola clase, unión uno-a-uno por `sample_id`, claves faltantes/duplicadas, nombres y cantidad de 128 dimensiones, nodata/no finitos y control temporal.
- GEE: verificar con dobles que el modo normal conserve sus columnas y que el modo experimental solicite/expor­te los metadatos adicionales; validar serialización del perfil y compatibilidad de petición.
- Integración sintética: entrenar los tres brazos con muestras pequeñas y grupos compartidos, comprobar que las particiones OOF son idénticas y que el reporte/manifiesto se serializan. Es una prueba del arnés, no evidencia de rendimiento agronómico.
- Ejecutar primero pruebas enfocadas; después, suite de backend y compilación de frontend afectadas. Ejecutar además el baseline real del CSV disponible sin tuning costoso; no usarlo para declarar generalización.
- Actualizar Graphify y esta bóveda Obsidian después de los cambios.

## Criterio para promoción futura

Mantener el flujo operacional sin cambios mientras falte evidencia. Promover TESSERA únicamente después de una evaluación espacial o temporal independiente que no haya sido usada para seleccionar features, hiperparámetros o umbral. La comparación debe usar intervalos pareados por parcela/bloque y mostrar mejora en AP por parcela; los objetivos mínimos de precision/recall deben acordarse antes de abrir el test independiente.

## Límites y pendientes de datos

- El CSV actual tiene 53.363 filas, 60 variables, 3.139 parcelas y 17 puntos por parcela; es O’Higgins 2024 y sus negativos son otras especies frutales.
- El CSV no tiene ubicación ni ID de punto. No se puede reconstruir TESSERA ni comparar los tres brazos sin recuperar geometrías o generar un nuevo CSV espacial desde la misma fuente etiquetada.
- TESSERA debe respetar el corte temporal del uso previsto. El desfase Y−1 observado en el proyecto de referencia no se copiará sin comprobar fecha de predicción, ventana del embedding y disponibilidad real.
- El benchmark observado en `huertos_frutales` motiva la hipótesis, pero sus limitaciones de selección y validación impiden tratarlo como promesa para GeoCrop.

## Trazabilidad de revisión

Este v1 incorpora revisiones de arquitectura/contratos ECC y de Data Science. Se conserva [el borrador v0](PLAN_CEREZAS_TESSERA_IMPLEMENTACION_V0.md) como historial; el detalle del proyecto de referencia está en [la auditoría huertos_frutales]("Auditoría huertos frutales Tessera GeoCrop cerezo 2026-12-21.md").

## Resultado de implementación y baseline medido

- Implementados: métricas agregadas por parcela en los reportes; su visualización en Studio; exclusión de `sample_id`, `source_polygon_id`, longitud y latitud del entrenamiento; opción de exportación GEE con esos campos; extracción aislada de embeddings; unión estricta por ID; tres brazos RF OOF con los mismos folds; AP por fold y bootstrap pareado documentado.
- El dataset O’Higgins 2024 completo tiene 53.363 muestras, 60 predictores, 3.139 parcelas y 17 puntos por parcela. Contiene 20 especies: 675 parcelas de CEREZO (11.475 puntos) y 2.464 parcelas de otras especies (41.888 puntos), que constituyen la clase negativa del target binario.
- Baseline RF de la configuración actual, sin tuning, semilla 42. Holdout agrupado: 2.093 parcelas de entrenamiento y 1.046 de test; test = 225 parcelas de cerezo y 821 negativas, 17.782 puntos. El umbral por muestra y el umbral por parcela se calibran por separado en grupos de entrenamiento; ambos se aplican solo al test reservado.
- En test por muestra al umbral calibrado 0,46: AP 0,7958; ROC-AUC 0,9126; F1 0,7284; precisión 0,7633; recall 0,6965; exactitud 0,8883.
- Para parcela se calibró aparte un umbral 0,47 sobre 419 grupos de calibración; en test por parcela: AP 0,8554; ROC-AUC 0,9394; F1 0,7838; precisión 0,8418; recall 0,7333. Matriz: TN=790, FP=31, FN=60, TP=165.
- AP y ROC-AUC no dependen del umbral. Las métricas de decisión usan umbrales calibrados por unidad de análisis y evaluados solo en el holdout.
- La exactitud de entrenamiento informada fue 0,9999 frente a F1 de test por punto 0,7284. Esto amerita revisar sobreajuste y dependencia espacial; la métrica parcelaria más alta no equivale a mejorar generalización ni a precisión de detección en un mapa.
- El CSV actual no contiene coordenadas. No se extrajeron embeddings reales ni se comparó TESSERA: su beneficio predictivo queda sin medir hasta generar otra exportación GEE con IDs y coordenadas. El perfil de la exportación y su lista de features Sentinel deben conservarse para ejecutar el comparador.
- Verificación: 87 pruebas backend relevantes pasaron; 42 pruebas enfocadas finales también pasaron. compileall, build de TypeScript/Vite, diff-check por alcance y Graphify update completados. Earth Engine en vivo no se ejecutó; GeoTessera real queda pendiente de un CSV espacial y Python aislado 3.12+.

### Aclaración de interfaz y gestión del dataset

La interfaz distingue el perfil GEE de 60 variables Sentinel del embedding anual TESSERA de 128 dimensiones. La casilla de metadatos conserva IDs/coordenadas para extraer y unir TESSERA después; no agrega dimensiones al CSV GEE. Se añadió edición del nombre visible del dataset: conserva el archivo, checksum, etiquetas, perfil y asociaciones de modelos; el nombre también se utiliza como sugerencia para la descarga.

El extractor excluye por muestra los vectores TESSERA no finitos, registra conteos en el manifiesto y deja que el comparador informe la cobertura perdida por clase. El comparador exige el año de referencia GEE y valida el corte contra las ventanas estacionales junio–abril más la ventana anual TESSERA. Sigue siendo necesario verificar manualmente fechas reales y cronología de etiquetas. La casilla de interfaz y el README usan ahora el mismo rótulo para ayudar a encontrarla.

### Verificación runtime y límites

- GeoTessera 0.11.1 se instaló en el entorno aislado `.venv-tessera` (Python 3.14). El CLI carga y una consulta pública de prueba para una ubicación genérica de Chile en 2024 devolvió 128 valores finitos. Esto valida integración de acceso y forma del vector, no calidad del embedding para cerezo.
- En `.venv311` (Python 3.11, alineado con Docker y CatBoost 1.2.8), 77 pruebas de la suite focalizada pasaron. Una aserción heredada de tiempos V1/V2 falló en corrida conjunta por 0,07 s y pasó en repetición aislada. `pip check` no detectó conflictos. `npm run build` local y `docker compose build web` pasaron después de añadir `web/.dockerignore`; web/API se reiniciaron y ambos están saludables, y la ruta PATCH figura en OpenAPI.
- Adenda 2026-12-21: la nueva exportación espacial de O’Higgins sí contiene coordenadas y `sample_id`. Se extrajeron vectores TESSERA reales para una muestra medoid de cada una de las 3.139 parcelas y se completó una comparación OOF de los tres brazos. El baseline Sentinel previo sigue siendo distinto; ver el resultado y límites en [RESULTADO_TESSERA_CEREZO_OHIGGINS_2024_2026-12-21.md](research/RESULTADO_TESSERA_CEREZO_OHIGGINS_2024_2026-12-21.md).
- Compatibilidad adicional: `tests/test_cherry_tessera_experiment.py` pasó 13/13 también en `.venv-tessera` con GeoTessera 0.11.1 y `pip check` limpio.

### Ajustes de visibilidad y edición de modelos — 2026-12-21

La casilla de IDs/coordenadas para TESSERA se movió inmediatamente debajo del selector del perfil de imágenes y se rotuló «Incluir IDs y coordenadas para TESSERA». Es opt-in y precede a la consulta GEE; si no está visible en una pestaña abierta antes del rebuild, hacer Ctrl+F5. La pantalla conserva 60 variables Sentinel y el extractor posterior produce el vector TESSERA de 128 dimensiones.

Se añadió PATCH `projects/{project_id}/experiments/{experiment_id}` para editar el nombre visible solo de modelos entrenados con éxito. Se guarda dentro de `StudioExperiment.parameters` para evitar una migración; algoritmo, artefacto, métricas y configuración quedan intactos. El nombre se muestra en «Modelos y experimentos» y en el selector de predicción.

Comprobaciones posteriores: 7 pruebas de renombrado pasan; build local Vite y build Docker web pasan; API y web healthy; OpenAPI y bundle web confirman rutas/textos nuevos.
