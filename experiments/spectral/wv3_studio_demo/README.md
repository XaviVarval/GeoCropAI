# Demostrador WV-3 en GeoCrop Studio

Este paquete lleva la comparación foliar Matros–Montesinho por el entrenador y
el validador raster ya existentes en GeoCrop. Usa ocho features ordenadas
`WV3_Coastal`, `WV3_Blue`, `WV3_Green`, `WV3_Yellow`, `WV3_Red`,
`WV3_RedEdge`, `WV3_NIR1`, `WV3_NIR2`.

## Repetirlo en Studio

1. Ejecuta `workflow.py` con el GeoTIFF WV-3 Multi-8, su `.IMD` y una carpeta
   de salida nueva. Produce un CSV que Studio reconoce con target `target` y
   grupos `polygon_id`, un `.pkl` entrenado por `src.models.train.train_model`
   y un raster TOA con nombres de banda idénticos a los features.
2. En un proyecto de demostración separado, sube `wv3_cannabis_other_species_vnir8_studio.csv`.
   Studio detecta `target` como columna objetivo. Importa el `.pkl` preparado
   para reproducir exactamente el modelo, su umbral 0,5 y nombres de clases;
   o entrena un Random Forest desde el CSV para recorrer la interfaz de
   entrenamiento. El split agrupa por `polygon_id`.
3. Sube `scene_prediction/wv3_toa_reflectance_for_geocrop.tif`, elige el modelo
   de ocho features y ejecuta la predicción raster normal. El GeoTIFF original
   contiene DN: no lo uses directamente con el modelo entrenado sobre
   reflectancia.

El contrato portable `worldview3_vnir_multi8_v1` admite exactamente las ocho
features anteriores en ese orden. Un checkpoint `.pkl` debe guardar ese
contrato explícito para que el conversor aislado lo exporte a `.zip`; tener
solo ocho columnas no basta para inferir que sea WV-3. La prueba local de
exportación del checkpoint y carga del paquete portable conserva el contrato,
el orden de bandas y las probabilidades.

La carga TIFF genérica de Studio todavía no incorpora un `.IMD` acompañante
para asignar nombres o convertir radiometría. El sidecar puede confirmar el
producto y ayudar a mapear canales, pero no agrega bandas ni hace por sí solo
DN→TOA/reflectancia. Hasta implementar y validar ese flujo, usa el stack TOA
producido por este experimento, con descripciones WV-3 explícitas. Si se carga
un TIFF con `Band 1`…`Band 8`, el preflight debe rechazarlo como incompatible.

Comando completo:

```powershell
python -m experiments.spectral.wv3_studio_demo.workflow `
  --raster "D:\ruta\producto_MUL_R1C1.TIF" `
  --imd "D:\ruta\producto_MUL.IMD" `
  --output-dir "D:\ruta\WV3_GeoCrop_Demo_v1"
```

El comando se niega a reemplazar una carpeta existente. Conserva el `.IMD` y
el GeoTIFF de la misma escena. La salida incluye el manifiesto, los checksums,
el reporte del entrenamiento, el modelo, el CSV listo para Studio, el stack TOA
y capas de diagnóstico.

El stack de ejemplo ocupa aproximadamente 413 MB. En GeoCrop Studio los
GeoTIFF se cargan por el endpoint de streaming `/rasters`, cuyo límite es
`GEOCROPAI_MAX_RASTER_UPLOAD_BYTES` (3 GiB por defecto); Nginx permite 3072 MiB.
El valor de 300 MiB corresponde a la ruta genérica `/layers`, que no usa el
selector para archivos TIFF. Por eso esta escena cabe sin subir ese límite.

## Qué representa la clasificación

- `target=1`: grupos de hojas de cultivares de *Cannabis sativa* de Matros.
- `target=0`: hojas de 15 especies de Montesinho.
- El artefacto persiste los nombres `Otras especies (Montesinho)` y
  `Cannabis sativa (Matros)` para que el modelo importado no aparezca como
  clasificador de cerezo.
- Una fila corresponde a un grupo biológico; `polygon_id` mantiene ese grupo
  unido durante la partición.
- El score del clasificador es un voto de Random Forest, no una probabilidad
  calibrada.

Todas las filas positivas proceden de Matros y todas las negativas de
Montesinho. El modelo puede aprender diferencias de estudio, instrumento,
protocolo, geografía o ambiente. El test interno por grupo no elimina esa
confusión. Las métricas describen esta comparación de bibliotecas y no estiman
el rendimiento de detección sobre una plantación.

La imagen local usada en el ejemplo tampoco cuenta con etiquetas de campo
independientes. No la presentamos como escena Cannabis confirmada. Las
respuestas WV-3 usadas para convolucionar las hojas son de terceros y
provisionales. La conversión del GeoTIFF usa valores públicos Maxar 2018v0,
cuya aplicabilidad al producto 2020 debe confirmar el proveedor; además, TOA
no es reflectancia de superficie.

Este flujo demuestra que GeoCrop puede cargar las ocho bandas WV-3, entrenar,
validar sus nombres y producir una capa raster con el modelo. No identifica
legalidad y no convierte las bibliotecas de hoja en etiquetas de dosel. La
integración queda aislada de los contratos de cerezo, Sentinel y TESSERA.

## Ejecución de extremo a extremo en Studio

En la sesión actual se cargó `wv3_toa_reflectance_for_geocrop.tif` (393,43 MiB, ocho bandas, EPSG:4326) en el proyecto aislado, se seleccionó el Random Forest entrenado con el CSV preparado y se completaron las 256 ventanas del TIFF. El validador reconoció las bandas canónicas y la predicción produjo probabilidad, máscara y capa vectorial sin error de features faltantes. Con el umbral aprendido por el modelo (0,24), el resultado fue 0 píxeles detectados, 0 ha y 0 polígonos; la cobertura de datos válidos fue 99,99%.

El entrenamiento nativo mostró F1 98,2% y accuracy 98,4% en su holdout agrupado, pero esas métricas siguen siendo una separación interna de las bibliotecas Matros y Montesinho, no una estimación de detección de una plantación. La salida cero en esta escena tampoco demuestra ausencia: no hay verdad terreno y las clases foliares no representan doseles locales.


## Paquete portable perfilado

El archivo `wv3_cannabis_cross_study_demo_portable_v2.zip` se generó desde el checkpoint `.pkl` perfilado mediante el mismo exportador que usa el importador aislado. La prueba cargó el bundle, comprobó las ocho features WV-3 en orden, los nombres de clase y la distribución de probabilidades. La ejecución raster observada en Studio usó el modelo nativo entrenado desde el CSV; el bundle portable aún no se cargó desde la interfaz en esta sesión.
