# Producto FASat-Charlie de referencia: auditoría de formato

**Alcance:** ejemplo aportado por el usuario para conocer el formato. La escena no corresponde a una plantación de Cannabis y no aporta etiquetas de entrenamiento.

## Archivos observados

Paquete externo: `D:/Descargas/Req_8711_ms_1A_801816_31102026/`. Contiene `IMAGERY.TIF`, `METADATA.DIM`, `RPC_B3.XML`, `PREVIEW.JPG`, `ICON.JPG`, `STYLE.XSL`, un PDF de producto y archivos de lectura. Se inspeccionaron en lectura; no se copiaron ni modificaron.

`IMAGERY.TIF`: GeoTIFF de 24.500.610 bytes, SHA-256 `4ec74e0dd3604a8337bb209d1d9c33f798101b528c707f3026dd7a09b763613f`; 1.750 × 1.750 píxeles, cuatro bandas `uint16`. La descripción TIFF dice `B1 B2 B3 B4`. No incluye CRS, geotransformación espacial, nodata, escala ni desplazamiento radiométrico por banda; las etiquetas de banda individuales están vacías. Rasterio devuelve transformación identidad y coordenadas de píxel.

`METADATA.DIM` identifica producto `SSOT1 SCENE`, nivel `1A`, fecha de adquisición `2026-10-31`, resolución teórica 5,8 m, CRS de referencia `EPSG:4326`, puntos de amarre, offsets entre bandas y parámetros de calibración por banda. La unidad declarada en la sección de ganancia es radiancia equivalente. El archivo `RPC_B3.XML` acompaña el posicionamiento. El orden espectral de B1–B4 y la fórmula radiométrica exacta deben confirmarse en la documentación del producto antes de convertir los números digitales.

## Decisión para el módulo de investigación

La recepción debe conservar el paquete completo con sus archivos laterales. Leer sólo `IMAGERY.TIF` como ráster georreferenciado o reflectancia produciría una interpretación incorrecta. Antes de extraer firmas de una futura escena FASat con Cannabis se verificará geometría/ortorrectificación, orden de bandas, conversión a radiancia/reflectancia, máscara y nivel de verdad de terreno. Esta muestra sólo valida el formato de entrada y no permite entrenar ni evaluar detección.

El [contrato de recepción](SCENE_INTAKE_CONTRACT_V0.md) registrará cada archivo, sus hashes y el vínculo con la escena. El [informe SRF](SENSOR_SRF_COMPATIBILITY_2026-12-16.md) describe las curvas FASat usadas para simulaciones foliares.

## Dryad

El encabezado `spectra.csv` compartido en la conversación permite conocer columnas de metadatos y longitudes de onda. No contiene filas ni valores espectrales observados, así que no permite calcular separabilidad entre especies. El CSV completo sigue pendiente.
