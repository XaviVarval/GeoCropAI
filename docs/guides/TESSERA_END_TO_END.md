# Flujo completo de entrenamiento y predicción con TESSERA

Esta guía documenta cómo repetir desde GeoCrop Studio el flujo de piloto
TESSERA: generar un dataset etiquetado, entrenar un modelo y aplicar ese modelo
a una imagen. La integración es experimental y no reemplaza los perfiles
Sentinel existentes.

## Requisitos

- Proyecto activo en GeoCrop.
- Conexión funcional de Google Earth Engine y acceso a un asset etiquetado.
- Polígonos completos con un campo de especie/clase. Para clasificación
  binaria, incluye `CEREZO` y etiquetas negativas; para multiclase, incluye al
  menos dos especies y suficientes polígonos independientes de cada una.
- Para predicción, un GeoTIFF Sentinel‑2 + Sentinel‑1 de 60 bandas con CRS y
  nombres de banda correctos. Se puede solicitar en **Detección → Importar
  imagen desde GEE**, o subir el TIFF/ZIP descargado de Drive.
- Servicios Docker `api`, `web` y `tessera-worker` actualizados.

La fuente pública Tessera usa v1.1/dClimate y embeddings de 2024; ambos no son
configurables para estos modelos. Cada generación de dataset e imagen requiere
un consentimiento explícito independiente. GeoCrop procesa las coordenadas
localmente para seleccionar bloques del Zarr público. Las solicitudes HTTP
pueden revelar qué bloques geográficos se consultan; no se envían etiquetas,
valores Sentinel, archivos CSV ni identificadores de assets a esa fuente.

## 1. Crear el dataset

1. En **Flujo de entrenamiento → Crear dataset con GEE**, elige como origen un
   asset de Earth Engine o una capa vectorial cargada con sus etiquetas. Un AOI
   dibujado solo define una zona de imagen y no sirve como etiquetas de
   entrenamiento.
2. Selecciona el campo de clase, normalmente `ESPECIE`, y elige el tipo de
   dataset TESSERA:

   - **Binario:** escribe el valor positivo exactamente como aparece, por
     ejemplo `CEREZO`. GeoCrop convierte esa clase en `1` y cualquier otra
     etiqueta no vacía en `0`.
   - **Multiclase:** conserva cada valor del campo de especie como una clase
     distinta. `especie_original` conserva la etiqueta y se usa como objetivo;
     `clase` mantiene su auxiliar histórica `CEREZO=1` / resto `0`. Comprueba
     diferencias de mayúsculas, espacios y escritura: se consideran clases
     distintas.
3. Elige uno de estos perfiles:

   - **TESSERA · 128 embeddings:** solo variables TESSERA anuales. GEE genera
     los puntos y sus etiquetas, sin calcular las variables Sentinel.
   - **Sentinel‑2 + Sentinel‑1 + TESSERA · 188 variables:** añade los 60
     predictores Sentinel del perfil GeoCrop a los 128 embeddings.

4. Define puntos por polígono y confirma el consentimiento de consulta pública.
   Pulsa **Generar dataset de embeddings TESSERA**. No inicies otra operación
   GEE/TESSERA mientras esta siga activa; el panel muestra su avance y permite
   cancelarla.
5. Cuando termine, el dataset aparecerá en la lista y se podrá descargar como
   CSV para inspeccionarlo. El CSV mantiene `clase`, `especie_original` y
   `polygon_id`; las coordenadas `.geo` solo se conservan en el archivo
   temporal y se eliminan del resultado final. GeoCrop descarta puntos
   repetidos dentro de parcelas y puntos compartidos entre parcelas.

El perfil combinado requiere observaciones Sentinel válidas en las fechas
configuradas. Si no hay cobertura suficiente o el CSV temporal excede los
límites de GeoCrop, la operación falla con un estado visible. Cada descarga
individual de Earth Engine conserva el límite de 32 MiB; el CSV total ensamblado
localmente admite 256 MiB por defecto. Si el CSV total supera ese tope, puede
reducirse el número de puntos por polígono o ajustarse
`GEOCROPAI_MAX_GEE_DATASET_DOWNLOAD_BYTES` en `.env` (sin superar el espacio
disponible en `app_data`) antes de recrear el servicio `api`. El perfil 128 evita
calcular las 60 variables Sentinel en GEE y suele reducir el volumen temporal.

## 2. Entrenar el modelo

1. Selecciona el dataset TESSERA recién creado.
2. El dataset nuevo deja seleccionado el modo con que se generó. Puedes
   entrenar como **Binaria** o **Multiclase**. Para conservar todas las
   especies, elige **Multiclase**, usa `especie_original` como columna de clase
   y deja vacía la selección opcional para incluir todas. También puedes
   seleccionar explícitamente un subconjunto; las otras clases se excluyen y
   no se agrupan en «otros». El mismo dataset multiclase también permite
   entrenar el flujo binario histórico de cerezo usando `clase`.
3. Selecciona el algoritmo y las opciones de búsqueda disponibles y pulsa
   **Entrenar**. Cada clase necesita al menos tres polígonos distintos para
   permitir la validación agrupada; con menos soporte el entrenamiento se
   detiene con un error explicativo.
4. GeoCrop separa los grupos por `polygon_id`, de modo que los puntos de una
   parcela no queden repartidos entre train y test. El artefacto del modelo
   conserva el contrato TESSERA y el orden exacto de las variables.
5. Al finalizar, selecciona ese experimento en **Detección**. No es necesario
   exportarlo a ZIP ni volver a cargarlo.

Las métricas corresponden a la partición agrupada que usa el entrenamiento de
GeoCrop. Este flujo no reproduce automáticamente la comparación científica
completa del piloto (validación externa por zona, umbral OOF por parcela y
bootstrap espacial). Para decidir si el modelo generaliza, evalúalo además con
una capa de referencia independiente.

## 3. Preparar la imagen y predecir

1. Descarga o carga el GeoTIFF Sentinel‑2 + Sentinel‑1 de 60 bandas para la
   zona que quieres analizar. Para un mosaico de Drive, sube juntas sus teselas
   como ZIP. Revisa el inspector de capa para confirmar CRS y cobertura.
2. En **Detección**, selecciona el TIFF original de 60 bandas y el modelo
   TESSERA entrenado. GeoCrop detecta el contrato y muestra **Preparar GeoTIFF
   con TESSERA**.
3. Acepta el consentimiento para esa consulta. El worker usa las coordenadas
   de la imagen para consultar los bloques públicos de 2024 y genera un TIFF
   nuevo alineado a la grilla de entrada:

   - Modelo 128: TIFF de 128 variables TESSERA.
   - Modelo 188: las 60 variables Sentinel originales más 128 variables
     TESSERA.

4. Cuando aparezca **Imagen preparada y seleccionada**, pulsa **Ejecutar
   predicción**. La predicción es una operación separada. En binario genera
   probabilidad, máscara y polígonos; en multiclase genera clases por especie,
   confianza y polígonos por clase.
5. Compara el resultado en el mapa con parcelas confirmadas y ejecuta
   **Evaluar calidad con referencia independiente** antes de interpretar el
   mapa como una medición de superficie real.

El TIFF de 60 bandas también se pide para el modelo TESSERA puro porque aporta
la proyección, resolución, extensión y grilla de salida. En ese perfil sus
valores espectrales no se entregan al clasificador; el modelo recibe solo los
128 embeddings. El perfil 188 sí usa las 60 bandas como predictores.

## Qué hacer si el flujo falla

- **No se encontró el campo de etiqueta:** verifica el nombre exacto del
  atributo, que ninguna entidad tenga el campo vacío y que `CEREZO` coincida en
  mayúsculas, espacios y acentos.
- **Falta una clase binaria:** el asset/capa debe incluir polígonos de `CEREZO`
  y polígonos etiquetados de al menos otra especie. Una fuente que contiene
  únicamente parcelas de cerezo no permite construir la clase negativa. Puedes
  usar una capa de catastro multiespecie y mantener `ESPECIE` / `CEREZO`; TESSERA
  tratará todas las etiquetas restantes como negativas. Esto aplica solo al
  modo binario. El modo multiclase necesita al menos dos etiquetas originales
  distintas y mantiene cada una como clase separada.
- **Falta una clase tras limpiar:** confirma que existan polígonos positivos y
  negativos con suficientes puntos válidos y que ambas clases tengan cobertura
  TESSERA válida. El error ahora informa cuántas muestras había en GEE, cuántas
  sobrevivieron y cuántas se descartaron por embeddings o bandas Sentinel.
- **Falta soporte para una clase multiclase:** confirma que cada especie
  seleccionada conserve al menos tres polígonos distintos después de quitar
  puntos duplicados y coordenadas compartidas. La validación separa parcelas
  completas para reducir la fuga espacial.
- **Falla la consulta Tessera:** confirma conectividad del contenedor
  `tessera-worker` a `data.source.coop`; el error del job y su última etapa
  aparecen en el historial de notificaciones.
- **No coincide el TIFF:** para 188, usa el mismo contrato de 60 bandas y sus
  nombres exactos; para ambos contratos el TIFF debe tener CRS, no ser una sola
  tesela aislada si el área completa está dividida, y cubrir una zona UTM por
  archivo.
- **La preparación se detuvo:** cancela el job si sigue activo, confirma que
  los servicios estén saludables y vuelve a iniciar la operación. Un job
  interrumpido no se reanuda automáticamente.

Los contratos, las limitaciones de la validación y los resultados del piloto
están en [la documentación del piloto](../../experiments/validation/tessera_pilot/README.md).
