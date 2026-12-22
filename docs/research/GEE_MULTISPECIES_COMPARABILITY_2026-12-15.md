# Resultado de comparabilidad: dataset GEE multiespecie y bibliotecas Cannabis

Fecha: 2026-12-15. Archivo original de sólo lectura en el volumen Docker: `/app/data/projects/1/gee/datasets/d258d26d579c49b1ad958b6eb01d443b.csv`. SHA-256: `0b8df77bbd367909059e64a62364dcc53b48359bcacffb08c790634ddf855a4f`.

**DQS estructural provisional: 88,6/100 — usable con caveats; no mide aptitud para detectar Cannabis.** Dimensiones: completitud 100 (sin nulos), consistencia 100 (tipos/etiquetas y 17 filas por parcela uniformes), validez 70 (rangos plausibles, pero el CSV no porta metadatos suficientes para validar cada observación), unicidad 90,83 (4.893 duplicados exactos de 53.363 filas), vigencia 60 (colecciones 2024–2025 y sin fecha por fila en el archivo). Ponderación 30/25/20/15/10. La validez objetivo y la representatividad de Cannabis requieren evaluación aparte.

## Auditoría del archivo

El CSV contiene 53.363 filas, 60 variables numéricas y tres columnas de etiqueta/identificación. Hay 3.139 parcelas con exactamente 17 filas cada una; `especie_original` es constante dentro de cada parcela. No se observaron valores faltantes ni no finitos en las 60 variables. Las variables son 35 bandas ópticas de cinco épocas, 15 índices (NDVI, NDRE, EVI) y 10 variables radar (VV/VH). `clase` es el objetivo operacional binario: 11.475 filas cerezo (`1`) y 41.888 otras especies (`0`).

**Corrección de procedencia:** el trabajo GEE exitoso asociado al archivo registra `reference_year=2024`, `feature_suffix=23`, escala 10 m, 17 puntos por parcela y colección multitemporal de cinco ventanas. Las consultas de escena abarcan junio de 2024 a abril de 2025; los sufijos `inv23`, etc. son nombres heredados y no fechas reales de captura. El código aplica mediana de la colección `COPERNICUS/S2_SR_HARMONIZED`, y el CSV no retiene satélite ni `PRODUCT_ID` por escena. Esta limitación importa para elegir SRF exacta y cualquier validación temporal.

## Reauditoría del archivo adjunto — 2026-12-19

El archivo adjunto `gee_SECTOR_2_OHIGGINS_2024.csv` tiene SHA-256 idéntico al archivo de esta auditoría, por lo que confirma que estamos revisando el mismo dataset. Su dimensión es 53.363 × 63: 60 predictores numéricos más `clase`, `especie_original` y `polygon_id`; 0 valores faltantes. Los predictores se desglosan en 35 bandas ópticas Sentinel-2 (7 × 5 épocas), 15 índices (NDVI/NDRE/EVI × 5) y 10 variables Sentinel-1 (VV/VH × 5). El código que genera el contrato usa Sentinel-2 SR Harmonized dividido por 10.000 y Sentinel-1 GRD en dB.

Las 3.139 parcelas tienen exactamente 17 observaciones. `clase=1` es exclusivamente CEREZO (11.475 filas); `clase=0` cubre 19 especies distintas (41.888 filas). No hay Cannabis. Hay 4.893 filas idénticas repetidas dentro de parcelas, y 2.557 parcelas contienen al menos un vector de predictores repetido. No se eliminan automáticamente: sin coordenadas de píxel no se puede distinguir un mismo píxel muestreado de dos píxeles con valores cuantizados iguales. `polygon_id` sí permite hacer particiones por parcela y prevenir fuga entre train/test.

**Uso recomendado:** referencia de cultivos y controles negativos candidatos en el dominio Sentinel-2/Sentinel-1, previa revisión de que las parcelas representan especies sin Cannabis. No se concatena con los CSV foliares Colombia/Matros ni con píxeles WorldView-3 DN: difieren sensor, unidad, resolución, escala y unidad de observación. Para comparar WV-3 con este CSV, primero se requieren productos WV-3 radiométricamente calibrados y perfiles SRF; además, este archivo incluye temporalidad e índices/radar que una firma foliar aislada no contiene. La ausencia de coordenadas limita el emparejamiento espacial.

La columna `especie_original` conserva 20 etiquetas: CEREZO (675 parcelas), NECTARINO (581), VID DE MESA (380), DURAZNERO TIPO CONSERVERO (278), NOGAL (274), MANZANO ROJO (206), PERAL (164), DURAZNERO CONSUMO FRESCO (122), CIRUELO JAPONES (96), CIRUELO EUROPEO (92), MANZANO VERDE (89), KIWI (55), PLUOTS (41), ALMENDRO (33), MEMBRILLO (23), MANDARINO (15), DAMASCO (7), PALTO (4), CAQUI (3) y TUNA (1). No hay Cannabis.

## Resultado científico actual

**El dataset no permite medir qué tan parecida es la firma de Cannabis a esas especies.** Los positivos Cannabis son hojas medidas por espectrómetros y los comparadores son observaciones satelitales de parcelas con ventanas 2024–2025, 17 muestras por parcela y variables ópticas, índices y radar. Los sufijos de columna `23` no representan las fechas de adquisición. Una distancia directa entre ambas tablas confundiría especie con instrumento, escala radiométrica, unidad de observación, fecha y procesamiento. Tampoco es válido entrenar Cannabis frente a las 19 especies usando el origen de datos como sustituto de la clase.

Sí aporta un resultado útil: un catálogo local de 19 especies comparadoras y un conjunto de imágenes derivadas con unidades de parcela para caracterizar confusiones **dentro del dominio satelital**. Para la pregunta Cannabis frente a otras especies se necesitan positivos Cannabis y negativos de especies comparables medidos en el mismo dominio, o una transferencia hoja→imagen validada con pares de campo e imagen. Las dos bibliotecas Cannabis forman un catálogo lógico trazable, pero Colombia tiene normalización no especificada y Matros reflectancia calibrada; tampoco se mezclan numéricamente entre sí todavía.

## Trabajo posible y puertas pendientes

1. Analizar el dataset GEE por especie con particiones por `polygon_id`, reservando además sitios/fechas cuando los metadatos lo permitan. Reportar unidades de parcela, no sólo filas; especies con 1–7 parcelas no sostienen una evaluación propia estable.
2. Fijar perfiles SRF numéricos versionados para el sensor de las bandas ópticas del CSV y, por separado, WorldView-2, WorldView-3 y FASat-Charlie. Los nombres `B2`–`B12` no identifican por sí solos una curva de respuesta exacta.
3. Aclarar calibración/normalización Colombia y la escala/producto óptico GEE. Después calcular cobertura SRF por biblioteca y banda, rechazando soporte insuficiente. Índices temporales y radar no se simulan desde una sola firma foliar.
4. Obtener negativos foliares comparables o muestras Cannabis en imagen de la misma zona/época. Sólo entonces definir un split protegido y cuantificar separabilidad interespecie. Mantener P4–P7 condicionadas a esa evidencia.

Este resultado es una evaluación de factibilidad, no una puntuación de similitud Cannabis–especie ni una validación de transferencia a satélite.
