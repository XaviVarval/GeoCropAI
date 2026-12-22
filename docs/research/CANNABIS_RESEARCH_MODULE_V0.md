# Módulo de investigación Cannabis — V0

Fecha: 2026-12-18  
Estado: módulo experimental aislado; no forma parte del entrenamiento operacional.

## Propósito

Permitir preparar y analizar muestras de una escena multibanda para comparar
firmas satelitales por especie. El módulo conserva el raster original y separa
sus fichas de escena, anotaciones y exportaciones del flujo operacional de
cerezos.

## Flujo disponible

1. Elegir una capa raster ya cargada en el proyecto Cannabis.
2. Cargar un sidecar `.IMD`, `.XML` o `.DIM`. El producto declarado o el archivo
   raster referido por el DIM se coteja con la capa seleccionada. Solo si la
   correspondencia es verificable se precargan sensor, producto, fecha/nivel
   disponibles y los roles espectrales que el orden del producto permite
   deducir; el usuario revisa y guarda la ficha.
3. Revisar o asignar manualmente sensor, unidad radiométrica y roles Rojo,
   Verde, Azul, NIR, SWIR 1 y SWIR 2. Un sidecar coincidente más una firma
   `bandList` reconocida permite identificar el layout VNIR Multi-8 de WV-3;
   el `bandList` no se interpreta como orden de planos. Se usan las posiciones
   TIFF estándar 1 Coastal, 2 Blue, 3 Green, 4 Yellow, 5 Red, 6 Red Edge,
   7 NIR1 y 8 NIR2. RGB=5/3/2 y NIR1=7. FASat-Charlie requiere DIM coincidente,
   cuatro bandas y un `Band_Display_Order` RGB válido. SWIR queda vacío cuando
   el producto no lo incluye. Una unidad no se infiere de coeficientes de
   ganancia por banda.
4. Elegir una composición RGB o un índice compatible y revisar la escena.
5. Dibujar polígonos en coordenadas de píxel y asignar especie, clase y estado
   de verificación. La opción inicial es «sin confirmar»; el sistema no deduce
   que una geometría es Cannabis.
6. Exportar el CSV de resumen (una fila por polígono con número de píxeles
   válidos y estadísticas por banda) o el CSV de píxeles (una fila por píxel
   seleccionado, hasta 10.000 por polígono). Este último usa por defecto 100
   píxeles, con muestreo determinista sin reemplazo, e incluye etiqueta, clase,
   procedencia, coordenadas de píxel y valores de banda almacenados. Requiere
   clase y verificación completas; un taxón sin confirmar no invalida una
   etiqueta binaria de presencia confirmada.

## Contrato de datos y radiometría

- Las anotaciones guardan el ID del proyecto y capa, geometría en píxeles y
  SHA-256 de la imagen. Si la capa cambia, una anotación asociada a otro hash
  no se usa para la exportación.
- El CSV identifica sensor/producto/nivel, unidad radiométrica, factor y
  offset, política de ceros NoData, fecha, CRS, transformación, mapeo de bandas
  y geometría de cada polígono. Si se limita el número de píxeles, informa
  cuántos había, cuántos se usaron, el método y la semilla.
- El CSV por píxel incluye `label_scope=binary_presence`. `class_label` define
  la clase del objetivo binario; `species_name` es dato taxonómico adicional y
  conserva «Sin confirmar» cuando la especie no está identificada.
- El límite de muestreo se aplica por polígono. Si tiene menos píxeles válidos,
  se usan todos. El CSV de resumen conserva una fila por polígono; el CSV de
  píxeles produce filas de observación individuales.
- Las estadísticas de firma siguen siendo de los valores almacenados en el
  raster; los nombres terminan en `_stored`. El factor/offset se conserva como
  procedencia y solo se aplica a la visualización de índices cuando se declaró
  reflectancia.
- El factor y offset de la ficha son uniformes para todas las bandas. No deben
  usarse como calibración de WV-3 si el producto exige coeficientes por banda.
  El `.IMD` del ejemplo incluye `absCalFactor` y `effectiveBandwidth`, pero el
  TIFF continúa en DN; la conversión a radiancia también necesita GAIN/OFFSET
  de la versión de calibración aplicable. `radiometricLevel=Corrected` no
  significa que los números TIFF sean radiancia o reflectancia. La tabla
  pública de GAIN/OFFSET localizada es 2015v2 y no se aplica a una adquisición
  2026 sin confirmar su vigencia. El `panSharpenAlgorithm=UNB` de este producto
  añade cautela: Maxar advierte que el pan-sharpen puede transformar DN de
  forma no lineal. Mantener sus firmas como exploratorias y no comparables
  físicamente entre sensores.
- El interruptor «cero es NoData» es explícito y afecta a teselas y extracción;
  no se activa automáticamente porque cero también puede ser una medición.

## Índices y límites

Incluye NDVI, EVI, SAVI, MSAVI2, GNDVI, ARVI, GCI, SIPI, variantes NDWI
McFeeters/Gao, NDMI, MNDWI, MSI, BSI, NDBI, UI, NBR, NBR2, NDSI y NDGI.
EVI/SAVI/MSAVI2 requieren reflectancia declarada. La imagen de índice es una
vista exploratoria y no evidencia por sí sola la presencia de Cannabis. dNBR
queda fuera porque requiere dos fechas; CMRI se omite hasta fijar una variante
de fórmula y bandas.

Los ejemplos recibidos del usuario son referencias de formato/producto. No se
han guardado polígonos de prueba ni se ha marcado ninguna imagen como Cannabis.
La biblioteca espectral foliar o un archivo de cabecera no sustituyen etiquetas
botánicas de terreno asociadas a parcelas de la imagen.

Los roles SWIR1/SWIR2 de las fórmulas tampoco equivalen automáticamente a los
números de canal SWIR de un sensor. WV-2 tiene bandas multiespectrales visible y
NIR; FASat-Charlie/NAOMI tiene Azul, Verde, Rojo y NIR, sin SWIR. WV-3 dispone
de un instrumento SWIR con ocho canales propios. Seleccionar una banda requiere
identificar el canal y su respuesta espectral en los metadatos del producto;
si el producto no incluye SWIR, esos roles se dejan vacíos.
La cuadrícula del GeoTIFF activo es de 0,363877 m, pero no prueba que la escena tenga
esa resolución espacial nativa. Si se confirma que es WorldView-3, la resolución
nativa es 1,24 m para MS, 0,31 m para PAN y 3,70 m para SWIR al nadir. Pan-sharpen
puede mejorar la nitidez visual de bandas VNIR cuando existe el PAN compatible,
pero no recupera una medida espectral multibanda más fina; conservar el raster MS
original como fuente de extracción. Referencia: [ficha Vantor/NASA](https://science.nasa.gov/earth-science/csda/vendor-vantor/).

## Componentes

- UI: `web/src/CannabisResearchModule.tsx` y
  `web/src/CannabisResearchModule.css`.
- Cliente: `web/src/cannabisResearchApi.ts`.
- API separada: `src/api/routes/cannabis_research.py`, bajo
  `/api/v1/cannabis`.
- Persistencia aditiva: `db/migrations/008_cannabis_research.sql` y su copia de
  inicialización `db/init/008_cannabis_research.sql`.
- Decisión/continuidad: bóveda Obsidian, nota `04 - Decisiones y continuidad`.

## Próxima evidencia necesaria

Cargar el producto WV-3 real junto con su `.IMD`/XML y el producto FASat con su
`.DIM` disponible; comprobar correspondencia de bandas y calibración usando la
documentación del producto. Después, dibujar polígonos positivos con verificación
de terreno y controles cercanos de otras especies en las mismas fechas. Solo
entonces se puede decidir si la extracción ofrece separabilidad suficiente para
construir filas de un dataset de entrenamiento y qué diseño de validación usar.

## Auditoría y corrección de exportación — 2026-12-18

El CSV recibido tenía una fila, pero `pixel_count=0`, cero píxeles disponibles y `n=0` en las ocho bandas; no contenía una firma utilizable. El raster sí tiene datos y la geometría está dentro de sus dimensiones. La máscara por ventana usaba una traslación afín con signo invertido, desplazando el polígono fuera de la ventana. Se corrigió en los dos modos de exportación y el endpoint ahora rechaza una exportación si todos los polígonos producen cero píxeles válidos.

La lectura corregida de la misma anotación encontró 721.852 píxeles válidos; con el límite solicitado se tomaron 100 sin reemplazo en cada una de las ocho bandas. Repetir la lectura produjo la misma semilla y los mismos estadísticos. Se conservó el CSV original y se generó una copia corregida aparte en Descargas.

Esta copia sigue siendo un resumen por polígono, no 100 filas de píxel para entrenar. Las ocho bandas mantienen nombres genéricos, el sensor y la unidad radiométrica son desconocidos y el mapeo está vacío; los números son valores almacenados con unidad desconocida, no reflectancia atribuida a longitudes de onda. La anotación dice `class_label=cannabis` y `verification_status=field_confirmed`, pero `species_name=Sin confirmar`. La política de etiqueta se precisó en la sección siguiente: la clase binaria puede ser válida aunque no se conozca el taxón exacto.

## Correcciones de etiquetas, exportación y coordenadas — 2026-12-18

La clase Cannabis confirmada en terreno basta para el objetivo binario de presencia; `species_name=Sin confirmar` queda como resolución taxonómica pendiente y no se cambia a *Cannabis sativa* por inferencia. La exportación por píxel exige una clase (`cannabis`/`otra_especie`) y verificación (`field_confirmed`/`reference`), pero no exige taxón de especie. El CSV por píxel añade `label_scope=binary_presence`; el CSV resumen mantiene su esquema de auditoría.

El guardado de la ficha ignora roles espectrales vacíos, como SWIR en WV-2, FASat-Charlie o un producto WV-3 VNIR. El sidecar DIM puede cotejarse con el raster declarado en `DATA_FILE_PATH`. Para FASat-Charlie se asigna Rojo/Verde/Azul solo desde `Band_Display_Order` cuando el DIM coincide y el TIFF tiene cuatro bandas; NIR es la banda restante. Los coeficientes físicos por banda no se aplican ni se usan para inferir automáticamente la unidad de los valores TIFF. En WV-3, `bandList` solo ayuda a reconocer el layout Multi-8; RGB usa posiciones 5/3/2 y NIR1 la posición 7. Los valores permanecen en DN y SWIR queda sin asignar en la escena VNIR.

Ambos mapas muestran posición del cursor. Studio informa latitud/longitud WGS84 (EPSG:4326); el mapa de investigación informa X/Y locales del raster en píxeles, las mismas coordenadas usadas al dibujar polígonos y extraer firmas.

## Diseño de la prueba de concepto — 2026-12-19

Las bibliotecas Colombia (~800 firmas, 410–890 nm) y Matros (720 firmas, 350–2500 nm) complementan las muestras de parcelas satelitales, pero no se concatenan como si midieran la misma cosa. Se conservan como espectros foliares con su procedencia y se comparan o convolucionan con respuestas espectrales del sensor. Las muestras extraídas de polígonos en la imagen son el conjunto de dominio satelital (dosel, suelo, sombra, atmósfera, geometría y fenología incluidos) y requieren sus propias etiquetas. Para entrenar, las filas de píxeles deben conservar sensor/producto/unidad/fecha y el identificador de parcela; una parcela o sitio completo queda en un único particionado.

El resultado de bandas y radiometría WV-3 se mantiene en [[WV3_BAND_ORDER_AND_RADIOMETRY_2026-12-19]]. La corrección del mapeo no constituye un resultado de detección.

La evidencia publicada respalda la viabilidad como hipótesis, no valida este modelo: un estudio de Cannabis usó parcelas censadas, WV-3 y otros sensores, y evaluó con parcelas digitizadas no usadas para entrenar ([Haj Hassan, 2018](https://scholarworks.aub.edu.lb/items/40aa28c6-4f63-44d7-ab2c-a5833166f216)); un informe canadiense comparó Cannabis con vegetación, suelo e imágenes QuickBird/CASI y observó confusión con vegetación baja en la imagen satelital ([Public Safety Canada](https://publications.gc.ca/collections/collection_2007/ps-sp/PS63-2-2007-4E.pdf)). Eso confirma que se puede intentar y que los controles vegetales son esenciales.

Para un primer demostrador, reunir varios polígonos Cannabis verificados y controles de otras especies en la misma escena/fecha; separar entrenamiento y evaluación por parcela/sitio, nunca por píxel aleatorio. Como meta práctica inicial, apuntar a al menos 10 parcelas independientes por clase y reservar parcelas completas para evaluación; esto es un objetivo de piloto, no un mínimo estadístico universal. Con una sola parcela positiva y 100 píxeles se demuestra el flujo de extracción, no detección generalizable: los píxeles vecinos no equivalen a 100 observaciones independientes. Reportar matriz de confusión, precisión, sensibilidad/recall, F1 y número de parcelas de test. Una prueba de una sola escena puede ser un proof-of-concept local; para sostener transferencia se necesitarán más sitios/fechas.

Las bibliotecas foliares sirven para explorar solapamiento entre Cannabis y especies de referencia, y para derivar expectativas por banda si la escala radiométrica y la SRF son adecuadas. No reemplazan controles satelitales ni entran directamente al test independiente. La literatura describe que vegetación baja puede parecerse a Cannabis y que suelo, dosel y atmósfera mezclan la firma observada ([Public Safety Canada](https://publications.gc.ca/collections/collection_2007/ps-sp/PS63-2-2007-4E.pdf); [estudio de mezclas espectrales](https://onlinelibrary.wiley.com/doi/10.1029/2021JG006672)).
