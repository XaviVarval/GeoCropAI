# Entrada de escenas para la investigación Cannabis — v0

**Estado:** contrato de recepción experimental. Complementa `SPECTRAL_CONTRACTS_DRAFT_V0.md`; no modifica los contratos operacionales de cerezo.

## Unidad y procedencia

Cada escena conserva el archivo multibanda original y un registro con: `scene_id`, `source_uri`, `sha256`, sensor/plataforma, colección y nivel de producto, fecha y hora UTC, CRS, resolución, extensión, bandas en orden, unidades, escala y desplazamiento, valor sin datos, máscara de nubes, método de corrección atmosférica y licencia. Un valor ausente queda marcado `unknown`, sin inferirlo del nombre de archivo.

Cada parcela o sitio conserva `site_id`, `parcel_id`, geometría y CRS, `label` (`cannabis`, `other_crop`, `other_vegetation`, `non_vegetation` o `unknown`), taxón declarado, fuente de la etiqueta, fecha de verificación y nivel de evidencia (`field_confirmed`, `trusted_record`, `visual_interpretation`, `suspected`). Los positivos sin confirmación botánica se analizan aparte. Las coordenadas precisas no se publican en informes.

## Reglas de recepción

1. Aceptar GeoTIFF multibanda, mosaico con manifiesto o producto satelital original. Conservar bandas crudas y metadatos; registrar cualquier versión derivada por separado. Una captura RGB sirve para inspección visual, no para extraer reflectancia.
2. Comprobar hash, apertura del ráster, dimensiones, CRS, bandas, valores finitos, nodata, saturación, escala radiométrica y solapamiento con geometrías. Registrar cobertura y nubes por parcela y fecha.
3. Mantener identificadores de sitio/parcela/escena como grupos. Las observaciones de un mismo sitio o parcela no se reparten entre entrenamiento y evaluación; reservar un test geográfico o temporal antes de ajustar modelos.
4. Obtener controles de especies/coberturas comparables en la misma región y ventana temporal. Registrar procedencia y certeza de cada etiqueta. No usar las pruebas ya consumidas de EuroCrops para ajustar un modelo nuevo.
5. Unir tablas de firmas foliares sólo por metadatos y procedencia. Matros y Dryad permiten comparación foliar tras auditar escala y SRF; Colombia queda como señal relativa. Las firmas sintéticas no se convierten en etiquetas de píxel.

## Entregables de la primera recepción

- Manifiesto de archivos con hashes y derechos de uso.
- Informe de calidad de escenas, bandas, escala, nubes y etiquetas.
- Tabla de parcelas/escenas elegibles y excluidas con motivo.
- Especificación congelada de unidad de predicción, controles, particiones y métricas antes del entrenamiento.

## Insumos pendientes

- Dryad Andes centrales: `spectra.csv` y `README.md` íntegros; la vista previa no basta para auditar especies y valores.
- Escenas del usuario: GeoTIFF multibanda o producto original, metadatos de adquisición y geometrías de plantaciones y controles con nivel de evidencia.

Las SRF WV-2/WV-3/FASat y sus límites se documentan en [compatibilidad de sensores](SENSOR_SRF_COMPATIBILITY_2026-12-16.md). El estado de fases está en [PROJECT_STATUS](../PROJECT_STATUS.md).
