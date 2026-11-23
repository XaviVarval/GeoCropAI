# Calidad, validación e importación de modelos

Esta guía describe el flujo vigente de cerezo en GeoCrop Studio. El contrato de predicción sigue siendo el modelo binario con las 50 variables Sentinel-2 estacionales de `cerezo_sentinel2_50_v1`.

## Cómo leer el reporte de entrenamiento

Cada experimento exitoso conserva sus métricas y el panel **Reporte y gráficas del modelo** muestra:

- métricas al umbral fijo 0,50 y al umbral ajustado;
- matriz de confusión, precisión, recall, especificidad, F1 y exactitud balanceada;
- curvas ROC, precisión-recall y métricas por umbral;
- Brier, distribución de clases e importancia de variables, cuando están disponibles.

Los CSV generados nuevamente desde GEE incluyen `polygon_id`. Entrenamiento, búsqueda de hiperparámetros y calibración mantienen todas las muestras de cada polígono en una sola partición. El reporte indica cuántas parcelas quedaron en prueba. Esto evita que puntos de una misma parcela aparezcan a ambos lados, pero parcelas cercanas pueden compartir señales y no sustituye una validación independiente en terreno.

Los CSV anteriores sin `polygon_id` siguen siendo compatibles, pero usan una partición aleatoria por filas y el reporte advierte que sus métricas pueden ser optimistas por compartir parcelas. Para evaluar los modelos existentes con menor fuga, genera de nuevo el CSV desde GEE y vuelve a entrenar. Si el identificador está presente pero un polígono tiene etiquetas mezcladas, el entrenamiento se detiene con un error de datos.

El umbral ajustado optimiza el criterio configurado dentro de los datos de entrenamiento; no significa que las probabilidades estén calibradas ni que el umbral sea adecuado para otro sector. En la sección de detección se puede cambiar el umbral por corrida. Aumentarlo suele reducir detecciones falsas, pero también puede omitir cerezas. No reemplaza la evaluación con referencias independientes.

Una clasificación positiva sobre casas o áreas urbanas no demuestra por sí sola que el vectorizador esté fallando: puede deberse a negativos incompletos, etiquetas ruidosas, diferencias entre fechas/sensores, ausencia de parcelas urbanas como negativos difíciles o a un umbral que favorezca recall. Añade polígonos de cerezo y no-cerezo confirmados que cubran huertos, casas, caminos, suelo desnudo y otros cultivos. Mantén sectores completos fuera del entrenamiento para medir transferencia espacial. No apliques una máscara urbana automática sin validarla, porque puede excluir huertos reales.

Las nuevas imágenes exportadas desde GEE convierten las zonas enmascaradas a `-9999` y declaran ese valor como NoData; la predicción las excluye incluso si la máscara GDAL no se conserva al reempaquetar un mosaico. Earth Engine documenta ese patrón para GeoTIFF en su [guía oficial de exportación](https://developers.google.com/earth-engine/guides/exporting_images). La API rechaza GeoTIFF sin CRS y, si el modelo guarda cuantiles de entrenamiento, busca un cambio de escala incompatible en las bandas Sentinel-2 antes de crear la predicción. Esto evita errores de contrato conocidos, pero no confirma qué causó una predicción histórica: para eso hay que revisar sus TIFF de entrada, sus metadatos y su referencia independiente.

### Caso investigado: falsos positivos en zona residencial (2026-11-17)

La predicción `8c37e13f` usó un LightGBM, umbral 0,57 y el dataset `SECTOR_2_MOD_XGBOOST`. El TIFF de entrada declara EPSG:4326 y 50 bandas; su metadata no declara NoData. La corrida reportó 60,35 % de píxeles válidos (39,65 % se excluyó como inválido), 11,49 % de píxeles válidos positivos y 6,94 % de píxeles totales positivos. En una muestra acotada del TIFF no se observó máscara, centinela ni píxeles completamente cero, y los valores espectrales estuvieron en una escala plausible.

El reporte de entrenamiento de ese modelo usa partición aleatoria por filas y no incluye `polygon_id`; sus métricas no prueban generalización a parcelas nuevas. El chequeo ya guardado comparó 50 variables frente a los cuantiles del entrenamiento: la fracción media fuera del rango fue 9,1 % y ninguna variable superó 50 %, así que no aparece una señal fuerte de cambio de escala. Esto reduce la probabilidad de que el caso se explique por escala o una inversión del vectorizador, pero sin polígonos residenciales etiquetados como negativos no se puede cuantificar cuántas detecciones son realmente falsas.

Para corregir el modelo hay que regenerar el dataset con `polygon_id`, añadir negativos difíciles confirmados en viviendas/caminos/suelo desnudo y separar sectores completos para la evaluación final. El umbral puede compararse en paralelo, pero no sustituye esas etiquetas: un umbral mayor disminuye falsos positivos potenciales y también puede perder cerezos.

## Validar una predicción con polígonos de referencia

1. Sube al proyecto una capa vectorial con polígonos positivos y negativos revisados en terreno o mediante una fuente independiente.
2. En **Detección de vegetación → Evaluar calidad con referencia independiente**, elige la predicción completada y su capa de referencia.
3. Selecciona el campo que contiene las etiquetas. Puedes elegir una etiqueta negativa concreta o agrupar como negativas todas las etiquetas no vacías distintas de la positiva. Por ejemplo, para “CEREZO vs otras especies”, selecciona `ESPECIE`, positivo `CEREZO` y “Todas las demás etiquetas”.
4. Confirma que esas etiquetas no se usaron para entrenar, ajustar el umbral ni elegir el modelo, y ejecuta la evaluación.

La matriz de confusión usa el umbral guardado en la predicción. Solo se cuentan los píxeles cuyo centro cae dentro de un polígono positivo o negativo. En el modo de todas las demás etiquetas, cada valor no vacío diferente de la clase positiva cuenta como negativo, incluso si agrupa varias especies; los valores vacíos, las intersecciones entre las clases y los píxeles NoData quedan fuera. Si la etiqueta no está en el campo, el error enumera los valores encontrados para ayudar a elegir la columna/valor correctos. Si el raster no contiene píxeles válidos de ambas clases, el historial indica **no evaluable** y no inventa métricas. La matriz de confusión es exacta sobre esos píxeles; ROC-AUC y AP se aproximan con 1.000 intervalos de probabilidad.

La plataforma registra la confirmación de independencia como declaración del usuario; no puede demostrar por sí sola cómo se recolectaron las etiquetas ni si los polígonos provienen de las mismas parcelas del entrenamiento. Una capa usada para crear el dataset no debe presentarse como referencia independiente. La sección explica los pasos y el alcance del cálculo; permite borrar un registro terminado del historial sin borrar la predicción ni sus capas. El F1 del antiguo `src/spatial_validation.py` debe tratarse como dato histórico: aquel flujo rasterizaba cerezo como positivo y el resto del rectángulo como negativo, aunque esa superficie no estuviera toda etiquetada.

## Herramientas del mapa

- **Medir distancia**: activa el modo con el botón o la tecla `M`, y añade vértices con clics en el mapa. La distancia acumulada es una suma geodésica aproximada de segmentos; puedes borrar el trazado desde el panel.
- **Seleccionar entidades**: activa el modo con el botón o la tecla `S`, y pulsa un polígono de una capa vectorial visible. El mapa resalta la geometría y presenta hasta diez atributos. `Esc` desactiva la herramienta; el botón de flechas del gestor sigue disponible para reordenar capas junto con el arrastre del control de agarre.

## Subir un modelo ya entrenado

La sección **Flujo de entrenamiento → Usar un modelo ya entrenado** acepta un `.zip` portable de GeoCrop o un checkpoint `.pkl` confiable de un clasificador binario compatible (Random Forest, XGBoost, LightGBM o CatBoost). El `.pkl` debe incluir los 50 nombres ordenados en el wrapper o en `feature_names_in_`; si los nombres/umbral están en sidecars, conviértelo a ZIP con el script de exportación. Ambos formatos se validan como paquete portable antes de registrarse. El formato guardado en `app_models` es el ZIP nativo; el `.pkl` original se conserva solo temporalmente durante la conversión. Si la pantalla muestra únicamente ZIP, está sirviendo un bundle web antiguo: reconstruye y recrea el servicio `web` para actualizar los archivos estáticos.

Al subir un `.pkl`, la API lo coloca en el volumen temporal `model_import_queue`. El servicio `model-importer` lo convierte sin red, con raíz de archivos de solo lectura, límites de CPU/memoria/tiempo y acceso únicamente a esa cola. No monta los volúmenes de datos, modelos ni secretos. Después, la API valida el ZIP con el cargador portable habitual y elimina el archivo temporal. Esta separación reduce el impacto de un archivo malicioso, pero no convierte pickle en un formato seguro: sube solo checkpoints propios y de confianza.

El checkpoint directo debe ser un clasificador binario compatible con los algoritmos admitidos y tener exactamente 50 nombres de variables ordenados y únicos embebidos en el objeto (por ejemplo, `feature_names_in_`) o en el wrapper GeoCropAI. Si los nombres o el umbral están en archivos sidecar, conviértelo primero a ZIP con `scripts/export_portable_model.py` y adjunta esos sidecars. En la versión actual el paquete final declara:

- formato `geocropai-portable-model`, versión de esquema 1;
- algoritmo en formato nativo: XGBoost JSON, CatBoost CBM, LightGBM texto o Random Forest JSON acotado;
- exactamente 50 nombres de variables ordenados y únicos con el contrato `cerezo_sentinel2_50_v1`;
- clases, clase positiva, umbral, checksum SHA-256 y, opcionalmente, cuantiles e informe JSON.

Para convertir localmente un checkpoint legacy de confianza que requiere sidecars o metadata adicional:

```bash
python scripts/export_portable_model.py \
  --model /ruta/confiable/model.pkl \
  --variables /ruta/confiable/variables.pkl \
  --threshold /ruta/confiable/threshold.pkl \
  --output /ruta/salida/modelo_cerezo.zip \
  --name "Cerezo 2024"
```

Los argumentos `--variables` y `--threshold` se omiten si el checkpoint GeoCrop ya los incluye. Para adjuntar métricas legibles por la plataforma, pasa un JSON con `--metrics /ruta/reporte.json`. El convertidor solo debe ejecutarse sobre pickles propios y confiables: pickle puede ejecutar código al abrirse. La carga directa en Studio aplica límites y aislamiento de contenedor; si el checkpoint no cumple el contrato, usa el conversor local para incluir metadata explícita.

Después de importar `.pkl` o `.zip`, GeoCrop valida el contenido portable, checksum, número de bandas y una probabilidad de prueba; el modelo aparece en la lista de predicción sin crear un experimento ficticio. La carga admite hasta 320 MiB por archivo y, por defecto, limita cada proyecto a 20 modelos importados y 2 GiB acumulados; el administrador puede ajustar esos topes con `GEOCROPAI_MAX_MODEL_UPLOAD_BYTES`, `GEOCROPAI_MAX_MODEL_ARTIFACTS_PER_PROJECT` y `GEOCROPAI_MAX_MODEL_PROJECT_BYTES`. La validación del formato nativo se ejecuta fuera del event loop y el chequeo acumulado serializa las importaciones del mismo proyecto.

Las bandas y aliases del GeoTIFF deben corresponder al mismo contrato de 50 variables. Los nombres se comparan sin distinguir mayúsculas; si el TIFF contiene descripciones ambiguas o dos variables terminan apuntando a una misma banda, la predicción se rechaza. No se aplica una transformación para hacer coincidir modelos con otro esquema.

Las predicciones conservan el identificador y checksum del modelo y del raster, las bandas resueltas, el umbral y el porcentaje de píxeles válidos. Un píxel con máscara o NaN/Inf en cualquiera de las bandas queda NoData; no se convierte silenciosamente en una clase negativa.
