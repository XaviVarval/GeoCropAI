# Inventario inicial de SRF — 2026-12-13

Estado de la búsqueda de funciones de respuesta espectral (SRF) para caracterizar compatibilidad, sin descargar curvas a producción ni simular bandas todavía. Una tabla de bordes espectrales, centro de banda o una curva rasterizada no sustituye una SRF numérica trazable.

## Hallazgos

| Sensor | Evidencia localizada | Estado para el experimento |
| --- | --- | --- |
| WorldView-2 | La nota radiométrica de DigitalGlobe describe la respuesta y ofrece centros/rangos al 5% y 50%; indica que los valores digitales de las curvas están disponibles a petición. Se encontró un XLSX de un tercero con valores, pero su contenido y cadena de procedencia no se verificaron. [Nota radiométrica del fabricante](https://dg-cms-uploads-production.s3.amazonaws.com/uploads/document/file/104/Radiometric_Use_of_WorldView-2_Imagery.pdf). | No admitir el XLSX como SRF de referencia aún. Solicitar archivo al proveedor o validar XLSX frente a una fuente primaria. El CSV Colombia no cubre todos los extremos de Coastal y NIR; cuantificar masa SRF cubierta con la curva numérica aprobada. Matros cubre el intervalo nominal publicado. |
| WorldView-3 | La nota de DigitalGlobe, revisión v2 fechada 2016-02-22, identifica las curvas relativas y sus bandas VNIR/SWIR; el Anexo A adjunto contiene una tabla numérica con longitud de onda en nm y PAN+8 VNIR+8 SWIR. [Nota técnica v2](https://dg-cms-uploads-production.s3.amazonaws.com/uploads/document/file/207/Radiometric_Use_of_WorldView-3_v2.pdf) · [Anexo A con respuestas numéricas](https://dg-cms-uploads-production.s3.amazonaws.com/uploads/document/file/208/WV03_technote_raduse_AttachmentA.pdf). | Fuente primaria prometedora. Falta fijar copia, checksum, comprobar tabla completa y versión aplicable al producto adquirido. Colombia sólo permite evaluar las bandas que queden dentro de 410,029–889,856 nm; Matros puede cubrir VNIR y SWIR dentro de 350–2.500 nm. |
| FASat-Charlie / SSOT / NAOMI-1 | El estudio de Mattar et al. presenta la SRF como curvas gráficas y documenta bandas azul 455–520, verde 528–588, rojo 625–695, NIR 758–881 y pancromática 455–744 nm. [Artículo de calibración](https://doi.org/10.1016/j.isprsjprs.2014.02.017) · [PDF](https://geog.umd.edu/sites/geog.umd.edu/files/pubs/Mattar%20et%20al.%20-%20A%20first%20in-flight%20absolute%20calibration%20of%20the%20Chilean%20Earth%20Observation%20Satellite.pdf). SVO publica perfiles ASCII de las cinco bandas como respuestas normalizadas y cita ese artículo; por ejemplo, [perfil azul](https://svo2.cab.inta-csic.es/theory/fps/getdata.php?format=ascii&id=SSOT/NAOMI.Blue). El servicio enumera sus perfiles [Blue, Green, Pan, Red e IRC](https://svo2.cab.inta-csic.es/theory/fps/index.php?asttype=&gname=SSOT&mode=browse). | Hay datos numéricos utilizables para prototipo, pero son una curación secundaria. Fijar los cinco archivos y sus hashes; convertir explícitamente Å a nm; contrastar formas con la figura de Mattar; aclarar condiciones de medición/procesamiento. El perfil IRC de SVO alcanza aproximadamente 898,8 nm, algo más allá del máximo de Colombia; medir cobertura de respuesta en vez de asumir equivalencia completa. |

## Reglas previas a convolución

1. Cada perfil debe registrar sensor/instrumento, producto o generación si aplica, banda, fuente, URL/archivo exacto, fecha de consulta, unidades del eje, unidad/normalización de respuesta, versión, licencia y SHA-256.
2. Evaluar integral de respuesta dentro del soporte medido de cada biblioteca y fijar un umbral de cobertura con el usuario antes de aceptar una banda. No extrapolar extremos faltantes ni renormalizar silenciosamente lo cubierto.
3. Para FASat convertir Å a nm y comprobar la interpretación de “normalized spectral response” y de la transmisión combinada filtro+instrumento. Preservar los valores de origen.
4. Las firmas de hojas son medidas de laboratorio/campo. La convolución sólo estima una banda bajo un espectro y una respuesta conocidos; no compensa reflectancia de superficie, BRDF, dosel, atmósfera, iluminación, producto de imagen ni diferencias de calibración.
5. Obtener términos de acceso/licencia para los perfiles y las imágenes antes de incluirlos en el repositorio o distribuir datos derivados.

## Estado de compatibilidad por soporte

- Colombia: 410,029–889,856 nm, grilla no uniforme. Puede cruzar buena parte de VNIR; respuesta fuera de ese intervalo queda sin medir.
- Matros: 350–2.500 nm, grilla de 1 nm. Permite investigar la respuesta VNIR y SWIR de WV3 dentro del soporte publicado de sus firmas.
- Los rangos de cobertura no bastan para puntuar bandas. Hace falta integrar cada curva SRF contra el soporte nativo y documentar la fracción cubierta para ambas bibliotecas.
- Las curvas no contienen especies negativas y no validan por sí mismas la transferencia a imagen.

## Fuentes consultadas

- DigitalGlobe, *Radiometric Use of WorldView-2 Imagery*, revisión 1.0 (2010): [PDF primario](https://dg-cms-uploads-production.s3.amazonaws.com/uploads/document/file/104/Radiometric_Use_of_WorldView-2_Imagery.pdf).
- DigitalGlobe, *Radiometric Use of WorldView-3 Imagery*, v2 (2016) y Anexo A: [nota](https://dg-cms-uploads-production.s3.amazonaws.com/uploads/document/file/207/Radiometric_Use_of_WorldView-3_v2.pdf), [tabla numérica](https://dg-cms-uploads-production.s3.amazonaws.com/uploads/document/file/208/WV03_technote_raduse_AttachmentA.pdf).
- Mattar, C. et al. (2014), *A first in-flight absolute calibration of the Chilean Earth Observation Satellite*, *ISPRS Journal of Photogrammetry and Remote Sensing*, 92, 16–25: [DOI](https://doi.org/10.1016/j.isprsjprs.2014.02.017), [PDF](https://geog.umd.edu/sites/geog.umd.edu/files/pubs/Mattar%20et%20al.%20-%20A%20first%20in-flight%20absolute%20calibration%20of%20the%20Chilean%20Earth%20Observation%20Satellite.pdf).
- SVO Filter Profile Service: [familia SSOT/NAOMI](https://svo2.cab.inta-csic.es/theory/fps/index.php?asttype=&gname=SSOT&mode=browse). El perfil Blue declara respuesta normalizada y atribuye como referencia Mattar et al. 2014; cada archivo descargable requiere preservarse con metadatos y checksum.

## Pendientes

- Revisar integralmente y hashear los ficheros numéricos WV3 y SVO antes de adoptarlos.
- Conseguir una curva WV2 primaria numérica; verificar el XLSX de terceros si se considera como alternativa.
- Consultar versiones de SRF específicas de los productos/escenas adquiribles y condiciones vigentes de licencia y acceso a imágenes.
- Implementar la prueba de cobertura/convolución sólo después de cerrar P2 y registrar contratos de perfil y receta.

## Resultados de compatibilidad y cobertura — 2026-12-16

La nota de WV-2 oficial confirma que la tabla numérica original se entrega bajo solicitud. Un XLSX de Apollo Mapping con 751 muestras (350–1100 nm, paso 1 nm) está disponible y su respuesta normalizada coincide con los bordes oficiales 5 %/50 % con error máximo aproximado de 0,05 nm. El propio archivo lo califica como estimado y sin licencia abierta verificada: usar sólo como perfil provisional de investigación; no se guardó su contenido bruto.

Para FASat-C/NAOMI, SVO ofrece curvas ASCII Blue, Green, Red, IRC y Pan; eje en Å, respuesta relativa adimensional, cita Mattar et al. 2014. Se verificaron longitud, pasos, hashes y cobertura. No hay licencia específica del perfil identificada; se conservaron URLs y SHA-256, no los archivos de curva.

Cobertura ponderada en la biblioteca Colombia, rango 410,029–889,856 nm:
- WV-2: PAN 99,991 %, Blue 99,997 %, Green 99,997 %, Red 100 %, Yellow 99,999 %, Red Edge 99,998 %, NIR1 96,835 %, Coastal 84,431 %, NIR2 27,848 %.
- FASat: Blue, Green, Red y Pan 100 %; IRC 99,579 %.
Con el umbral técnico por defecto de 0,99, WV-2 NIR1/Coastal/NIR2 quedan truncadas. La biblioteca Colombia tiene escala relativa no recuperable, por lo que estos valores son sólo auditoría de soporte, no reflectancias sintéticas válidas.

Se convirtieron las 720 firmas Matros a nueve bandas WV-2 estimadas y cinco FASat/NAOMI. Las 14 bandas tienen cobertura completa del rango 350–2500 nm y mantienen 240 grupos biológicos de tres medidas. El CSV no tiene negativos ni particiones y no se usó para entrenamiento. Detalle, valores, limitaciones y artefactos: [informe de compatibilidad](SENSOR_SRF_COMPATIBILITY_2026-12-16.md).

WV-3 cuenta con un anexo oficial de curvas numéricas de PAN+8 VNIR+8 SWIR entre 350–2500 nm. La petición directa local respondió 403; no se extrajo ni fijó checksum, así que la convolución queda pendiente. P3 continúa parcial hasta fijar perfil/producto aplicable y contrastar con imágenes calibradas.

## Actualización WV-3 — 2026-12-16

La petición directa al Anexo A oficial continúa inaccesible desde este entorno. Se localizó y descargó en memoria la planilla numérica de [Apollo Mapping](https://apollomapping.com/image_downloads/WV3_VNIR_SWIR_response.xlsx), con 2.101 muestras de 350–2.450 nm a 1 nm y 17 respuestas normalizadas. SHA-256 fijado: `ab4b095eb8cbaa2b02436770573126cdf72cca2eec46f11b21698f42a1b29eb9`. Sus metadatos citan entradas de respuesta DigitalGlobe detector/OTU, pero no se verificó copia de fabricante ni licencia abierta; se conserva como perfil de investigación provisional y no se guardó el XLSX fuente.

La convolución con 720 firmas Matros dio cobertura de respuesta completa en las 17 bandas. Para Colombia sólo se informa soporte: Coastal 83,789 %, NIR1 97,389 %, NIR2 29,339 %; SWIR sin cobertura. Cinco SWIR contenían valores negativos menores que 0,016 % del pico, recortados a cero bajo una tolerancia explícita y registrados en el manifiesto. Detalle y artefactos en [el informe de compatibilidad](SENSOR_SRF_COMPATIBILITY_2026-12-16.md). P3 permanece parcial: faltan SRF exactas por producto/escena, evidencia radiométrica de imagen y validación con parcelas botánicas.
