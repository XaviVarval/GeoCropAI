# Piloto espacial de TESSERA para cerezo

**Estado: aprobado como flujo experimental y optativo.** En la prueba espacial de 2024, los modelos con TESSERA superaron al comparador de 60 bandas en F1 y average precision (AP). El modelo puro de TESSERA tuvo la mejor precisión y la menor tasa global de falsos positivos; el modelo combinado recuperó más parcelas de cerezo, a costa de más falsos positivos. Ningún modelo pasa a ser predeterminado.

**Ejecución: 24 de noviembre de 2026.** Para este piloto, el usuario autorizó procesar localmente las coordenadas WGS84 de 40.545 muestras (15.695 de entrenamiento y 24.850 de referencia externa) para consultar embeddings TESSERA. GeoCrop las procesa localmente para leer los bloques necesarios del Zarr público; no se envía una lista de puntos como carga. El servicio público puede inferir qué bloques geográficos se leyeron a partir de las solicitudes HTTP. No se envían etiquetas, bandas espectrales, CSV ni IDs de assets. En GeoCrop cada consulta nueva requiere consentimiento explícito.

Este piloto implementa el contrato portable, la validación de metadatos, dos paquetes de modelo y la preparación de GeoTIFF en GeoCrop Studio. La API principal continúa en Python 3.11; un servicio interno aislado usa Python 3.12 para ejecutar GeoTessera, que [requiere Python 3.12 o posterior](https://github.com/ucam-eo/geotessera#installation). Los perfiles Sentinel actuales siguen siendo el flujo predeterminado.

## Resultado

La unidad de evaluación principal es la **parcela**: se promedian las probabilidades de sus 3–5 píxeles únicos. Los umbrales se fijaron usando predicciones out-of-fold de cinco particiones agrupadas por parcela, antes de puntuar el conjunto externo.

| Modelo | Variables | Umbral | Precisión | Recall | F1 | AP | Falsos positivos |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sentinel-2 + Sentinel-1 | 60 | 0,46 | 0,805 | 0,736 | 0,769 | 0,846 | 5,75 % |
| TESSERA v1.1/dClimate | 128 | 0,55 | **0,910** | 0,762 | 0,830 | **0,912** | **2,42 %** |
| Sentinel-2 + Sentinel-1 + TESSERA | 188 | 0,49 | 0,889 | **0,782** | **0,832** | 0,912 | 3,14 % |

Con remuestreo pareado de bloques espaciales de 5 km (36 bloques):

- TESSERA frente a 60 bandas: F1 **+0,061** (IC 95 %: +0,038 a +0,082), AP **+0,067** (+0,049 a +0,089) y tasa de falsos positivos **−0,033** (−0,045 a −0,022).
- Combinado frente a 60 bandas: F1 **+0,063** (+0,042 a +0,085) y AP **+0,066** (+0,048 a +0,086).
- Combinado frente a TESSERA: no se observa una diferencia clara en F1 (+0,002; −0,009 a +0,013) ni en AP (−0,000; −0,008 a +0,006). El combinado aumenta recall (+0,020; +0,008 a +0,031) y también falsos positivos (+0,007; +0,001 a +0,015), con menor precisión (−0,021; −0,045 a −0,002).

La decisión del piloto es **incorporar los dos modelos como alternativas optativas**. Para minimizar falsos positivos, empezar por TESSERA puro. Si importa más encontrar más parcelas de cerezo y se acepta una tasa mayor de falsos positivos, comparar también el modelo combinado.

Las curvas, métricas y matrices de confusión se encuentran en [la figura comparativa](results/tessera_pilot_comparison.png), [la curva precisión–recall por parcela](results/tessera_pilot_parcel_pr.png) y [el resumen JSON](results/tessera_pilot_metrics.json). Hay reportes desglosados por especie y tablas de importancia de variables en `results/`.

## Diseño del experimento

- **Entrenamiento:** asset `projects/teledeteccion-497716/assets/Cerezas/SECTOR_2`, 3.139 parcelas y 15.695 puntos originales. Cerezo es positivo; todas las otras etiquetas son negativas.
- **Referencia externa:** capa `SECTOR_OHIGGINS`, 4.970 parcelas a más de 1 km de cualquier parcela de entrenamiento: 1.214 positivas y 3.756 negativas, con 25 especies. No se usó esta referencia para ajustar los modelos.
- **Features Sentinel:** contrato Sentinel-2 + Sentinel-1 de 60 variables; año de referencia 2024, sufijo de banda `23`, filtro de nubes de 20 %, escala de 10 m.
- **TESSERA:** 128 dimensiones anuales, v1.1/dClimate, año 2024, `geotessera==0.11.1`. TESSERA genera embeddings precomputados con Sentinel-1/2 y resolución espacial de 10 m; ver [documentación del Zarr](https://geotessera.readthedocs.io/en/stable/quickstart.html) y el [artículo del modelo](https://openaccess.thecvf.com/content/CVPR2026/papers/Feng_TESSERA_Temporal_Embeddings_of_Surface_Spectra_for_Earth_Representation_and_CVPR_2026_paper.pdf).
- **Algoritmo:** XGBoost binario con los mismos hiperparámetros en los tres brazos; 500 árboles y semilla 42. Umbral por F1 sobre probabilidades out-of-fold de cinco folds `StratifiedGroupKFold`, con grupos por parcela.
- **Evaluación:** métricas externas por parcela; intervalos pareados con bootstrap de 1.000 réplicas por parcela y, como análisis más conservador, por bloque UTM de 5 km. Los intervalos individuales por modelo incluyen 1.500 réplicas por bloques.

### Limpieza y procedencia

`sampleRegions` puede ajustar puntos al centro de píxeles y producir duplicados. Antes de entrenar, se eliminaron 55 duplicados dentro de parcela y 10 filas en 5 píxeles compartidos entre parcelas de entrenamiento; en la referencia externa se eliminaron 249 duplicados dentro de parcela y 36 filas en 18 píxeles compartidos. Los píxeles que pertenecían a varias parcelas se excluyeron por completo para no darles peso doble ni cruzar grupos. No hubo píxeles compartidos con etiquetas contradictorias.

El manifiesto verificado guarda SHA-256 de cada CSV y del array de embeddings. La extracción conservó el orden de filas y cubrió todas las muestras. Las tablas crudas y los embeddings permanecen en el volumen local de Docker:

`/app/data/projects/17/gee/pilots/tessera-v1.1-dclimate-2024/`

Los artefactos del repositorio no contienen coordenadas, muestras ni polígonos crudos; solo métricas agregadas, gráficas, importancias y pesos de modelos.

La comparación con el CSV histórico `gee_SECTOR_2_2024` encontró la misma schema de features, pero **3.348 de 15.695 filas no se reprodujeron** (y 3.348 filas del muestreo nuevo no estaban en el CSV anterior). Se desconoce la causa. Por ello, los tres modelos se compararon sobre el mismo muestreo congelado y no se interpreta el score como una reproducción exacta del modelo histórico.

## Flujo completo integrado en GeoCrop Studio

1. Conecta Earth Engine y selecciona un asset o una capa vectorial con polígonos etiquetados. Un AOI dibujado solo delimita imágenes; no sustituye las etiquetas de entrenamiento.
2. En **Crear dataset con GEE**, elige **TESSERA 128** o **Sentinel‑2 + Sentinel‑1 + TESSERA 188**. El perfil puro obtiene puntos de las parcelas etiquetadas sin calcular el stack Sentinel; el combinado calcula las 60 variables Sentinel además de los embeddings. El año Tessera está fijado en 2024 y el target binario es `CEREZO` frente al resto.
3. Antes de generar el dataset, confirma la consulta pública de Tessera. GEE produce las muestras etiquetadas; GeoCrop procesa `.geo` localmente para leer los bloques públicos necesarios. Elimina puntos repetidos dentro de una parcela y puntos de píxeles compartidos por varias parcelas. El CSV final mantiene `polygon_id` y `especie_original`, pero elimina `.geo`.
4. Cuando el dataset aparezca en **Flujo de entrenamiento**, selecciona clasificación binaria y entrena. GeoCrop guarda el contrato y el orden exacto de las 128 o 188 variables en el modelo. La validación estándar agrupa por `polygon_id` para evitar que puntos de una parcela queden en train y test.
5. En **Detección**, selecciona el modelo recién entrenado y un TIFF Sentinel‑2 + Sentinel‑1 de 60 bandas. Confirma la consulta Tessera para esa imagen. GeoCrop crea y selecciona un TIFF de 128 o 188 bandas con los nombres del modelo; luego pulsa **Ejecutar predicción**.

La preparación de dataset, imagen y predicción muestra el progreso y permite cancelar. Los perfiles de 50 y 60 variables originales siguen disponibles. Esta integración repite el flujo dataset → entrenamiento → predicción, pero el entrenamiento de Studio usa su validación agrupada estándar; no vuelve a correr automáticamente el experimento científico de comparación de tres modelos, el umbral OOF por parcela ni la evaluación externa con bootstrap espacial descritos arriba. Usa la evaluación espacial con referencias independientes para medir transferencia a otra zona.

La integración añade el servicio Docker privado `tessera-worker`, sin puerto publicado. Usa Python 3.12 y `geotessera==0.11.1`; lee los datos y el modelo desde volúmenes compartidos y escribe la salida en el volumen de datos. API y worker autentican sus llamadas internas con `API_KEY`; no se necesita modificar `.env`.

```bash
docker compose build api tessera-worker web
docker compose up -d api tessera-worker web
```

El piloto comparó modelos binarios; la integración de Studio también admite entrenar modelos multiclase TESSERA con `especie_original` como objetivo. `clase` sigue indicando CEREZO=1/resto=0. La preparación de imagen acepta ambos modos con el contrato TESSERA v1.1/dClimate 2024. El área debe quedar dentro de una sola zona UTM; se rechazan salidas con tamaño estimado sin comprimir superior a 3 GiB. Un TIFF que ya incluya las bandas y etiquetas de contrato correctas puede usarse directamente. Las métricas de este piloto no validan por sí mismas el rendimiento multiclase.

## Preparación manual de respaldo

La CLI canónica de enriquecimiento raster es `src/data/tessera_stack.py`; el script del piloto mantiene un punto de entrada compatible. Para ejecutarla fuera de Docker se necesita Python 3.12 o superior. El flag histórico `--allow-coordinate-transfer` autoriza consultar localmente los bloques públicos que cubren la imagen; las solicitudes HTTP pueden revelar la zona de esos bloques, pero no transfieren bandas ni etiquetas.

```bash
python3.12 -m venv .venv-tessera
source .venv-tessera/bin/activate
python -m pip install geotessera==0.11.1

python experiments/validation/tessera_pilot/prepare_tessera_stack.py \
  --source-tiff /ruta/stack_sentinel_60.tif \
  --model-bundle experiments/validation/tessera_pilot/results/portable/tessera_128.geocrop.zip \
  --output /ruta/stack_tessera_128.tif \
  --year 2024 \
  --allow-coordinate-transfer
```

Para el modelo combinado, cambia `--model-bundle` por `combined_188.geocrop.zip` y el nombre del TIFF de salida. La herramienta preserva la grilla del TIFF Sentinel de 60 bandas y remuestrea los embeddings a esa grilla con vecino más cercano. Solo admite una zona UTM por archivo y rechaza salidas con un tamaño estimado superior a 3 GiB. El TIFF combinado conserva las primeras 60 bandas Sentinel y añade las 128 bandas TESSERA.

El flujo manual es una alternativa de respaldo. Sube el TIFF preparado como una capa y selecciona el modelo correspondiente. La API valida los nombres de bandas y exige el contrato TESSERA, la versión `1.1-dclimate` y el año `2024`. Un TIFF común de 60 bandas no satisface el contrato.

Los paquetes listos para subir están en:

- [Modelo TESSERA 128](results/portable/tessera_128.geocrop.zip)
- [Modelo combinado 188](results/portable/combined_188.geocrop.zip)

## Límites antes de un despliegue general

- El holdout pertenece a una región y un año. La distancia de 1 km separa parcelas, pero no valida transferencia a otra región, estación, año o tipo de imagen.
- Son puntos dentro de parcelas etiquetadas, no validación de cada píxel, límite parcelario, superficie completa o exactitud cartográfica.
- La referencia no incluye una clase explícita de casas, caminos, suelo desnudo ni otros fondos urbanos. El resultado **no demuestra** que se hayan corregido falsos positivos sobre casas.
- El promedio global oculta variación por especie: por ejemplo, la tasa de falsos positivos en ciruelo europeo es 8,5 % con 60 bandas, 23,4 % con TESSERA y 17,0 % con el combinado (47 parcelas). Las especies con pocas parcelas tienen estimaciones inestables.
- El bootstrap por bloques reduce la suposición de independencia entre parcelas cercanas, pero sigue condicionado a una sola partición y modelos entrenados. El siguiente gate científico es validar otro año y otra zona, e incluir negativos urbanos/fondos confirmados.
- El umbral maximiza F1; no representa una preferencia operacional explícita sobre costo de falsos positivos versus omisiones.
- La imagen Tessera anual debe corresponder al contrato 2024 de estos modelos. Entrenar con otro año, incorporar v2 o cambiar la fuente requiere contrato y modelo versionados nuevos.

## Archivos principales

- `extract_gee_samples.py`: prepara la separación espacial y muestrea los 60 features desde GEE.
- `extract_tessera_embeddings.py`: obtiene vectores en orden de filas y crea un manifiesto de hashes; requiere consentimiento explícito para consultar los bloques públicos asociados a coordenadas procesadas localmente.
- `compare_models.py`: limpia píxeles duplicados/compartidos, hace validación cruzada agrupada, entrena los tres brazos y calcula métricas/intervalos.
- `src/data/tessera_stack.py`: implementación canónica de preparación; `prepare_tessera_stack.py` conserva el comando experimental compatible.
- `docker/tessera_worker.py` y `docker/tessera-worker.Dockerfile`: servicio Python 3.12 aislado usado por GeoCrop Studio.
- `package_portable_models.py`: vuelve a generar los paquetes importables desde los pesos y métricas del piloto.
- `results/`: resumen agregado, gráficas, reportes por especie, importancias y modelos candidatos.
