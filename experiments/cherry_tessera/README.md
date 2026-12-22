# Experimento de cerezo con TESSERA

Este módulo compara, con las mismas muestras y folds agrupados por parcela:

1. Sentinel-2 + Sentinel-1 (`sentinel_matched`).
2. Solo embeddings TESSERA (`tessera_only`).
3. Sentinel-2 + Sentinel-1 + TESSERA (`sentinel_plus_tessera`).

La integración de entrenamiento e inferencia raster en Studio es experimental. La predicción real se comprobó técnicamente con Sentinel + TESSERA; aún requiere validación independiente para uso operacional.

## Uso desde Studio

El CSV GEE con la opción espacial contiene coordenadas, pero no embeddings. Para entrenar con TESSERA hay que enriquecerlo y cargar el ZIP con su manifiesto; Studio detecta automáticamente ese paquete. Para predecir, carga la imagen Sentinel de 50 o 60 bandas y selecciona el modelo combinado: GeoCrop descarga TESSERA y alinea sus 128 bandas automáticamente. El año y producto provienen del modelo. Se requiere conexión y espacio disponible; áreas que abarcan más de una zona UTM o cobertura incompleta se rechazan. La cancelación durante la descarga se aplica al terminar la preparación. La prueba real y sus límites se describen en [predicción automática](../../docs/research/TESSERA_PREDICCION_AUTOMATICA_2026-12-22.md).

## Cómo se relacionan Sentinel y TESSERA

El perfil GEE de 60 variables sigue siendo el bloque Sentinel y se usa para el baseline. TESSERA entrega un vector anual de 128 dimensiones por ubicación; no es un perfil de bandas que se seleccione en la petición GEE. Para la comparación combinada, el flujo es: exportar las variables Sentinel junto con `sample_id`/coordenadas, consultar TESSERA para esos puntos, y unir las 128 columnas por `sample_id`. El dataset Sentinel original permanece utilizable sin embeddings.

Un modelo entrenado solo con las 60 variables Sentinel no puede consumir después las 128 dimensiones TESSERA en inferencia. Para usar TESSERA, tanto el entrenamiento como la inferencia deben recibir el mismo bloque de 128 dimensiones, generado con la misma versión, variante, año y regla de nodata. Studio detecta automáticamente un paquete de entrenamiento con manifiesto válido y activa el contrato combinado; un CSV Sentinel con solo IDs/coordenadas no activa TESSERA. El experimento incluye un constructor de stack raster y carga del stack con sidecar en Studio; esta ruta sigue siendo experimental y no promueve el modelo a producción.

## CSV GEE que se necesita

En el flujo de creación de datasets, activa **“Preparar dataset para TESSERA”**. La exportación agrega `sample_id`, `source_polygon_id`, `longitude` y `latitude` en EPSG:4326; el número de variables Sentinel seguirá siendo 50 o 60. Esta opción prepara la unión, pero no obtiene por sí sola los 128 embeddings. Para enriquecer el dataset todavía se ejecutan los pasos `fetch_embeddings` y `build_dataset_package` descritos abajo. Una vez cargado el paquete CSV+manifiesto, Studio incorpora TESSERA automáticamente al entrenar. Si conoces una clave durable de parcela, indícala en **“Campo ID estable de parcela”**. Para una capa GeoJSON sin campo, GeoCrop deriva un SHA-256 de la geometría; para un asset GEE usa `system:index`. El perfil guarda la estrategia. El `polygon_id` numérico se conserva para agrupar el dataset y sigue siendo local a esa ejecución.

No se pueden recuperar ubicaciones fiables del CSV O’Higgins 2024 anterior: no contiene coordenadas ni `sample_id`.

## Obtener TESSERA

El experimento fija GeoTessera 0.11.1 y TESSERA v1.1 dClimate: 128 dimensiones anuales y cobertura global publicada para 2017–2025. TESSERA v2 ya tiene código y pesos disponibles, pero sus embeddings regionales siguen en etapa de pre-solicitud; no se mezcla con v1.1. GeoTessera requiere Python 3.12 o posterior. Comprueba primero la versión e instala el extra solo en un entorno aislado. Las dependencias operacionales de GeoCrop no cambian.

```powershell
python --version
python -m venv .venv-tessera
.\.venv-tessera\Scripts\python.exe -m pip install -r experiments/cherry_tessera/requirements-geotessera.txt
```

TESSERA v1.1 dClimate contiene embeddings anuales globales 2017–2025 de 128 dimensiones y resolución de 10 m. Los vectores leídos por GeoTessera son float32 dequantizados. El extractor excluye por fila los vectores con nodata/no finitos, no imputa y guarda en el manifiesto los conteos solicitados, válidos y rechazados. La comparación informa la cobertura total y por clase. El extractor llama `GeoTesseraZarr.sample_points` en lotes y guarda `embeddings.csv` junto a `embeddings.csv.manifest.json`. La ventana se fija al año completo del producto (1 de enero a 31 de diciembre); el usuario no puede declarar una ventana distinta de la que consulta GeoTessera.

```powershell
.\.venv-tessera\Scripts\python.exe -m experiments.cherry_tessera.fetch_embeddings `
  --samples D:\ruta\gee_cerezo_con_coordenadas.csv `
  --output D:\ruta\tessera_embeddings.csv `
  --year 2024 `
  --cache-dir D:\ruta\cache_tessera
```

El año de TESSERA y el **año de referencia GEE** son campos distintos. GeoCrop construye ventanas estacionales desde junio del año de referencia hasta abril del siguiente; el sufijo de columnas (`inv23`, por ejemplo) no es la fecha real de las escenas. El comparador exige `--gee-reference-year` y valida que el corte declarado sea igual o posterior al fin exclusivo de esa ventana GEE y al fin del año TESSERA. No verifica fechas reales de escenas o etiquetas: revisa el perfil y documenta la cronología antes de ejecutar. Por ejemplo, perfil GEE 2024 + TESSERA 2024 requiere un corte declarado no anterior a `2025-04-30`.

## Comparar los brazos

Usa CSV GEE y embeddings derivados de esa misma exportación. La unión se hace solo por `sample_id`; se informa cobertura total y por clase y se excluyen de todos los brazos las filas sin vector. No se unen filas por orden. Las variables Sentinel se entregan en un JSON con la lista exacta `feature_names` del perfil GEE que produjo el CSV; no se toman automáticamente todas las columnas numéricas.

Ejemplo de `sentinel_features.json` (la lista real debe venir del perfil que generó ese CSV):

```json
{"feature_names": ["B2_inv23", "B3_inv23", "NDVI_inv23"]}
```

```powershell
.\.venv-tessera\Scripts\python.exe -m experiments.cherry_tessera.compare `
  --samples D:\ruta\gee_cerezo_con_coordenadas.csv `
  --embeddings D:\ruta\tessera_embeddings.csv `
  --manifest D:\ruta\tessera_embeddings.csv.manifest.json `
  --sentinel-features D:\ruta\sentinel_features.json `
  --gee-reference-year 2024 `
  --prediction-cutoff 2025-04-30 `
  --output D:\ruta\comparacion_tessera.json
```

La salida crea un JSON de métricas y un CSV de asignación muestra→fold. Se reportan average precision, ROC-AUC y métricas al umbral fijo 0.5 tanto por muestra como por parcela (media de probabilidades), AP por fold y diferencias pareadas con bootstrap de parcelas. También conserva los intervalos estacionales calculados desde el año GEE declarado, sin afirmar que coinciden con todas las fechas reales. El intervalo bootstrap es condicional a las predicciones OOF: no incluye incertidumbre de reajuste del modelo ni corrige autocorrelación espacial. La métrica parcelaria y el umbral son exploratorios; no establecen la regla operativa. La evaluación OOF por parcela de un solo territorio/temporada no demuestra transferencia a otras regiones, temporadas ni parcelas cercanas.

## Contrato y pruebas

- 128 columnas ordenadas `tessera_000`…`tessera_127`.
- Metadatos laterales: schema, dataset/versión, fuente, versión de GeoTessera, año, ventana, resolución, tipo de valor, regla nodata y conteos de muestras solicitadas/válidas/rechazadas.
- Requiere IDs únicos, vectors finitos y fecha compatible; rechaza inconsistencias antes de entrenar.
- Requiere la lista exacta de features Sentinel; las etiquetas deben ser exactamente 0/1. La cobertura de muestras emparejadas se desglosa por clase.
- Tests: `python -m pytest tests/test_cherry_tessera_experiment.py tests/test_gee_studio.py`.

La librería oficial documenta el acceso Zarr, los 128 valores y la versión del dataset en [GeoTessera](https://github.com/ucam-eo/geotessera). La versión fijada de esta integración acepta Python 3.12 o posterior.

## Preparar inferencia raster experimental manualmente

El paquete ZIP de entrenamiento ya contiene `manifest.json`. Extrae ese archivo en una ruta de trabajo. El manifiesto fija producto/variante/año del embedding que debe usarse también en inferencia.

1. Con Python 3.12 o posterior y el entorno aislado GeoTessera, estima primero la exportación para la extensión del GeoTIFF Sentinel. La herramienta convierte la extensión a WGS84, lee del manifiesto el año, versión y variante, y ofrece un `--dry-run` sin descargar los embeddings:

```powershell
.\.venv-tessera\Scripts\python.exe -m experiments.cherry_tessera.export_tessera_raster `
  --sentinel-raster D:\ruta\sentinel.tif `
  --training-manifest D:\ruta\manifest.json `
  --output-dir D:\ruta\tessera_export `
  --dry-run
```

Quita `--dry-run` para exportar los 128 canales TESSERA a GeoTIFF y producir el `tessera_metadata.json` nativo. GeoTessera puede crear un archivo por zona UTM; selecciona el archivo que cubra la grilla Sentinel. Esta versión del constructor consume un GeoTIFF TESSERA de una zona por ejecución.

2. En el entorno de GeoCrop, construye el stack con grilla Sentinel exacta, vecino más cercano y orden explícito de variables:

```powershell
.\.venv\Scripts\python.exe -m experiments.cherry_tessera.build_inference_stack `
  --sentinel-raster D:\ruta\sentinel.tif `
  --tessera-raster D:\ruta\tessera_export\tessera_2024_utm19.tif `
  --training-manifest D:\ruta\manifest.json `
  --raster-metadata-manifest D:\ruta\tessera_export\tessera_metadata.json `
  --output-raster D:\ruta\sentinel_tessera_stack.tif
```

La herramienta escribe también `sentinel_tessera_stack.tif.tessera.json`. Los dos archivos deben conservarse juntos y sin editar. Para cargarlos en GeoCrop Studio, crea un ZIP plano que contenga exactamente el GeoTIFF y ese sidecar:

```powershell
Compress-Archive `
  -Path D:\ruta\sentinel_tessera_stack.tif,D:\ruta\sentinel_tessera_stack.tif.tessera.json `
  -DestinationPath D:\ruta\sentinel_tessera_stack.zip
```

Sube el ZIP con **Cargar capa**. Studio lo registra como raster y valida checksum, CRS, dimensiones, transformación affine, descripciones/orden de bandas e identidad TESSERA al iniciar la predicción. Si cualquier elemento no coincide con el modelo, la solicitud se rechaza antes de crear el trabajo.

Esta herramienta no arma automáticamente una imagen Sentinel equivalente desde el perfil GEE de puntos. El GeoTIFF Sentinel de entrada debe tener las 50 o 60 bandas base del contrato, en el mismo orden y con descripciones exactas. La evaluación espacial de O’Higgins prueba aprendizaje y separación por parcela; no equivale a una validación de inferencia sobre imágenes ni acredita rendimiento en otras zonas o temporadas.
