# Compatibilidad espectral preliminar: WorldView y FASat-Charlie

**Fecha:** 2026-12-16  
**Estado:** simulación foliar exploratoria completada para WV-2, WV-3 provisional y FASat/NAOMI. No hay evaluación sobre imágenes del usuario ni detección satelital validada.

## Resultado ejecutivo

- **Matros (350–2500 nm):** las 720 firmas cubren las 31 respuestas evaluadas: 9 bandas WV-2, 17 bandas WV-3 y 5 FASat/NAOMI. La matriz sintética preserva 240 grupos biológicos de tres mediciones.
- **WorldView-2:** se usó en memoria el XLSX de Apollo Mapping, una estimación de terceros. Sus bordes de respuesta al 5 % y 50 % coinciden con la tabla publicada por DigitalGlobe con diferencias máximas de aproximadamente 0,05 nm, pero el propio XLSX advierte que puede no representar exactamente el sensor. Se acepta sólo para exploración.
- **FASat-Charlie / NAOMI:** SVO ofrece cinco respuestas numéricas normalizadas. Las longitudes originales en Å se convirtieron a nm; el servicio cita a Mattar et al. (2014). Son aptas para simular bandas, no sustituyen la calibración radiométrica del producto de imagen.
- **Biblioteca Colombia (410,029–889,856 nm):** se midió sólo la fracción de respuesta respaldada por su intervalo. Su normalización relativa no permite tratar los resultados como reflectancia absoluta.
- **WorldView-3:** se recuperó desde Apollo Mapping una planilla numérica de 17 bandas (PAN, 8 VNIR, 8 SWIR), 2.101 muestras a 1 nm. Se fijó checksum y se ejecutó convolución. Es una fuente alojada por terceros; no se verificó una licencia abierta ni una copia primaria del fabricante.

**Lectura correcta:** el artefacto generado traduce firmas de hojas de Matros a canales sintéticos. No es un conjunto de imágenes, no incluye negativos y no estima separación Cannabis–otras especies.

## Datos y método

Se leyó el CSV Matros auditado, con 720 espectros, 2.151 longitudes de onda de 350 a 2500 nm y 240 grupos `Genotype + Soil + Plant` de tres mediciones. Se aplicó [`integrate_band`](../../src/spectral/srf.py), que interpola dentro del soporte y calcula la media ponderada por respuesta sin extrapolar.

Para WorldView-2, el script descarga el XLSX a memoria, verifica SHA-256 y comprueba que los bordes estimados al 5 % y al 50 % concuerden con la nota técnica oficial. Para FASat, descarga cada ASCII de SVO a memoria, fija SHA-256, convierte Å a nm y valida ejes ordenados, valores finitos/no negativos y respuesta aproximadamente normalizada. **No se guardaron en el repositorio los archivos brutos de respuesta de terceros**, dado que no se verificó una licencia abierta específica.

La cobertura se calcula como fracción de la integral SRF que cae dentro del intervalo medido. El umbral técnico de 0,99 proviene del valor por defecto del módulo; es provisional y no constituye un criterio científico acordado.

## WorldView-2

DigitalGlobe publica centros y bordes de banda, y señala que los valores digitales de las curvas originales se entregan bajo solicitud ([nota radiométrica oficial](https://dg-cms-uploads-production.s3.amazonaws.com/uploads/document/file/104/Radiometric_Use_of_WorldView-2_Imagery.pdf)). El XLSX accesible de [Apollo Mapping](https://wp-cdn.apollomapping.com/web_assets/user_uploads/2011/10/14124816/QB02_WV01_WV02_Spectral_Response_Final_Correct_Jan292013.xlsx) contiene 751 muestras entre 350 y 1100 nm en pasos de 1 nm. Advierte expresamente que son estimaciones y pueden no coincidir exactamente con el sensor; no se encontró licencia abierta explícita.

El mayor desajuste entre los cruces calculados y los bordes publicados al 5 %/50 % fue 0,05 nm. Es una comprobación de consistencia, no una validación independiente: el XLSX se presenta como los valores empleados para generar las curvas publicadas. La respuesta se mantuvo como **WV-2 estimada** en los nombres de columnas y el manifiesto.

| Banda WV-2 | Soporte ponderado disponible en Colombia | Frente al mínimo técnico 0,99 |
| --- | ---: | --- |
| Panchromatic | 99,991 % | alcanza |
| Blue | 99,997 % | alcanza |
| Green | 99,997 % | alcanza |
| Red | 100,000 % | alcanza |
| Yellow | 99,999 % | alcanza |
| Red Edge | 99,998 % | alcanza |
| NIR1 | 96,835 % | incompleto |
| Coastal | 84,431 % | incompleto |
| NIR2 | 27,848 % | incompleto |

Matros cubre el soporte completo de todas estas respuestas. Aunque varias bandas pasan el mínimo de cobertura para Colombia, su señal no tiene escala absoluta recuperable; por eso no se generó una proyección radiométrica WV-2 desde esa biblioteca.

## FASat-Charlie / NAOMI

El [catálogo SVO](https://svo2.cab.inta-csic.es/theory/fps/index.php?asttype=&gname=SSOT&mode=browse) lista Blue, Green, Red, IRC y Pan, como respuestas normalizadas y citando Mattar et al. (2014). La publicación describe la convolución de espectros con la respuesta relativa del sensor para simular mediciones de banda ([Mattar et al.](https://doi.org/10.1016/j.isprsjprs.2014.02.017)). Cada perfil se descarga como dos columnas, longitud de onda en Å y respuesta adimensional.

| Perfil | Muestras | Dominio muestreado (nm) | Cobertura ponderada Colombia | Cobertura Matros |
| --- | ---: | ---: | ---: | ---: |
| Blue | 199 | 435,022–538,300 | 100,000 % | 100,000 % |
| Green | 196 | 512,508–604,031 | 100,000 % | 100,000 % |
| Red | 199 | 607,453–717,000 | 100,000 % | 100,000 % |
| IRC (NIR) | 197 | 731,500–901,400 | 99,579 % | 100,000 % |
| Pan | 199 | 435,366–765,300 | 100,000 % | 100,000 % |

Para las cinco bandas, la cobertura de Colombia supera el valor técnico provisional 0,99; IRC es el caso más cercano al límite porque su cola supera el máximo medido de Colombia. Esto sólo evalúa soporte espectral. Las curvas no corrigen atmósfera, geometría, BRDF, mezcla de dosel/suelo/sombra ni conversión DN–radiancia. SVO no muestra una licencia específica para cada perfil; el manifiesto conserva URL y hash y la investigación reconoce el servicio y la referencia primaria.

## WorldView-3

El fabricante publica la nota radiométrica y su [Anexo A numérico](https://dg-cms-uploads-production.s3.amazonaws.com/uploads/document/file/208/WV03_technote_raduse_AttachmentA.pdf); la petición directa de ese PDF desde este entorno respondió HTTP 403. Se localizó y descargó la planilla de [respuesta espectral WV-3 de Apollo Mapping](https://apollomapping.com/image_downloads/WV3_VNIR_SWIR_response.xlsx). La página técnica de Apollo la enumera como tabla detallada de respuesta WV-3; el [informe USGS](https://pubs.usgs.gov/of/2021/1030/i/ofr20211030i_ver1.1.pdf) sirve como referencia independiente para el sensor y sus bandas nominales.

La planilla tiene hoja `Data VNIR SWIR 20131101`, 2.101 muestras de 350 a 2.450 nm en pasos de 1 nm y 17 columnas peak-normalized: PAN, ocho VNIR y ocho SWIR. Su metadato cita como entradas `WV3_Standard_Detector+OTU Radiance Response.xlsx` y `AUX_Normalized_Total_Spectral_Output_20130926T113452.xlsx`. La grilla, encabezados, finitud y picos se verificaron; el SHA-256 fijado es `ab4b095eb8cbaa2b02436770573126cdf72cca2eec46f11b21698f42a1b29eb9`.

Cinco curvas SWIR contienen valores negativos pequeños: SWIR3 (24 muestras), SWIR4 (3), SWIR5 (18), SWIR6 (7) y SWIR7 (22). El mínimo, en SWIR5, equivale a 0,01564 % del pico. Para integrar con `integrate_band`, que exige respuestas no negativas, el script recorta a cero sólo valores negativos de hasta 0,02 % del pico, registra conteos y mínimos por banda y aborta ante una magnitud mayor. Esta corrección explícita no convierte la planilla en una SRF primaria validada. No se identificó licencia abierta explícita y el XLSX no se guardó en el repositorio.

La cobertura ponderada del soporte Matros es 100 % para las 17 bandas en la grilla recibida. En Colombia, las respuestas WV-3 Coastal y NIR1 quedan en 83,789 % y 97,389 %, NIR2 en 29,339 %, y las ocho bandas SWIR en 0 %; las restantes exceden 99,998 %. Como en el resto del informe, la escala Colombia no permite convolución en reflectancia absoluta: estos porcentajes sólo describen soporte espectral. En particular, no se deben interpretar como compatibilidad radiométrica ni como detección.

## Artefactos reproducibles

- Script: [`simulate_matros_worldview_fasat.py`](../../experiments/spectral/simulate_matros_worldview_fasat.py).
- Primera versión preservada: [`matros_worldview_fasat_leaf_bands_2026-12-16.csv`](../../experiments/spectral/audit-results/matros_worldview_fasat_leaf_bands_2026-12-16.csv), 720 × 23; SHA-256 `4b50a7591685bb09cb6a10e207ddf43600e320faf402429c78673f54611aac81`.
- Versión WV-3: [`matros_worldview_fasat_leaf_bands_2026-12-16_v2.csv`](../../experiments/spectral/audit-results/matros_worldview_fasat_leaf_bands_2026-12-16_v2.csv), 720 × 40, 31 columnas de banda y 240 grupos; SHA-256 `85a61a1118c642f6ec25af3d692432f349292e115d435d56913869aba8c09fe9`.
- Manifiesto de la versión WV-3, hashes, cobertura, ajustes numéricos y cuantiles por grupo: [`matros_worldview_fasat_leaf_bands_2026-12-16_v2.json`](../../experiments/spectral/audit-results/matros_worldview_fasat_leaf_bands_2026-12-16_v2.json).
- Inventario actualizado: [`SENSOR_SRF_INVENTORY_2026-12-13.md`](SENSOR_SRF_INVENTORY_2026-12-13.md).

Los 720 registros conservan los metadatos originales y `split_status=unassigned`. Los cuantiles se calcularon sobre las medianas de los 240 grupos, no tratando las tres mediciones de un grupo como plantas independientes. No se hizo clasificación porque el artefacto sólo contiene Cannabis y no incluye especies negativas.

## Decisión y siguiente avance

La viabilidad de simular bandas sintéticas de Matros está demostrada técnicamente para FASat/NAOMI, y es exploratoria para los perfiles Apollo de WV-2 y WV-3. La respuesta WV-3 sigue siendo provisional: la copia primaria numérica del fabricante no se obtuvo ni se contrastó punto a punto. **La fase P3 sigue parcial**: falta identificar el producto/versión de cada escena, confirmar SRF aplicables y contrastar las proyecciones foliares contra reflectancia de imagen calibrada.

El siguiente paso que no depende del CSV Dryad es procesar las imágenes originales del usuario cuando estén exportadas desde GEE o entregadas como GeoTIFF/SAFE con fecha, sensor, bandas y escala radiométrica. La búsqueda del repositorio no encontró escenas satelitales del usuario, sólo gráficos/logos de la aplicación. Sin escenas originales y parcelas con nivel de verificación de campo no se puede pasar de firmas sintéticas de hojas a evaluación satelital.

No se tocó el código operacional de cerezo ni se entrenó un modelo. La matriz sintética debe permanecer en investigación; antes de redistribuir artefactos derivados hay que aclarar las condiciones de reutilización de las curvas de Apollo y SVO.

## Referencias

- DigitalGlobe, [Radiometric Use of WorldView-2 Imagery](https://dg-cms-uploads-production.s3.amazonaws.com/uploads/document/file/104/Radiometric_Use_of_WorldView-2_Imagery.pdf).
- Apollo Mapping, [XLSX estimado WV-2](https://wp-cdn.apollomapping.com/web_assets/user_uploads/2011/10/14124816/QB02_WV01_WV02_Spectral_Response_Final_Correct_Jan292013.xlsx) y [página de documentos técnicos](https://apollomapping.com/about-us/whitepapers).
- Apollo Mapping, [respuesta espectral numérica WV-3 (XLSX)](https://apollomapping.com/image_downloads/WV3_VNIR_SWIR_response.xlsx) y [página de documentos técnicos](https://apollomapping.com/about-us/whitepapers).
- DigitalGlobe, [WV-3 Technical Note v2](https://dg-cms-uploads-production.s3.amazonaws.com/uploads/document/file/207/Radiometric_Use_of_WorldView-3_v2.pdf) y [Anexo A numérico](https://dg-cms-uploads-production.s3.amazonaws.com/uploads/document/file/208/WV03_technote_raduse_AttachmentA.pdf).
- SVO, [perfiles SSOT/NAOMI](https://svo2.cab.inta-csic.es/theory/fps/index.php?asttype=&gname=SSOT&mode=browse), [perfil Blue](https://svo2.cab.inta-csic.es/theory/fps/getdata.php?format=ascii&id=SSOT%2FNAOMI.Blue), [perfil IRC](https://svo2.cab.inta-csic.es/theory/fps/getdata.php?format=ascii&id=SSOT%2FNAOMI.IRC).
- Mattar et al. (2014), [DOI 10.1016/j.isprsjprs.2014.02.017](https://doi.org/10.1016/j.isprsjprs.2014.02.017).
- WorldView-3, [USGS System Characterization Report](https://pubs.usgs.gov/of/2021/1030/i/ofr20211030i_ver1.1.pdf).
