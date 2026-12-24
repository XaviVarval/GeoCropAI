# Comparación foliar Cannabis–Montesinho en bandas WV-3 VNIR

Actualizado: 2026-12-24. Resultado exploratorio; no es un detector satelital validado.

## Qué se preparó

Dataset reproducible: `experiments/spectral/audit-results/matros_montesinho_wv3_vnir8_leaf_dataset_2026-12-24.csv`.
Se integraron 240 grupos de plantas Cannabis de Matros y 313 especímenes foliares de 15 especies no Cannabis de Montesinho a ocho bandas WV-3 VNIR. Se promediaron las tres mediciones de cada grupo Matros y los lados disponibles de cada hoja Montesinho. Cada fila conserva grupo, taxón y fuente; la etiqueta es `is_cannabis` (1 Cannabis, 0 otra especie).

Orden de bandas: Coastal, Blue, Green, Yellow, Red, Red Edge, NIR1, NIR2. Se usaron las respuestas WV-3 de Apollo Mapping ya auditadas en el proyecto; siguen siendo curvas de terceros, provisionales y no confirmadas por el fabricante.

Las firmas Matros corresponden a cultivares de *Cannabis sativa* estudiados como cáñamo industrial. Sirven como referencia botánica de la especie, pero no etiquetan ni distinguen condición legal/ilegal. La futura clase objetivo debe definirse por presencia botánica confirmada y contexto autorizado, no por esta biblioteca.

## Separabilidad por ángulo espectral

Ángulo leave-one-plant-out Cannabis: mediana 1.17°, q95 2.71°. El q95 (2.71°) sirve aquí como umbral descriptivo de semejanza, no como umbral de probabilidad.
Fracción de hojas negativas dentro del umbral Cannabis: 21.1%.

| Especie comparadora | Hojas | Ángulo mediano | q05–q95 | Fracción dentro del umbral Cannabis |
| --- | ---: | ---: | ---: | ---: |
| Arbutus unedo | 10 | 1.65° | 0.97–2.37° | 100.0% |
| Frangula alnus | 5 | 1.81° | 1.24–1.97° | 100.0% |
| Trifolium repens | 25 | 2.13° | 0.90–6.68° | 88.0% |
| Fraxinus angustifolia | 30 | 3.35° | 2.08–4.46° | 33.3% |
| Erica arborea | 15 | 3.66° | 1.40–21.34° | 26.7% |
| Crataegus monogyna | 25 | 4.03° | 2.51–5.93° | 8.0% |
| Quercus pyrenaica | 25 | 4.29° | 3.26–5.14° | 0.0% |
| Castanea sativa | 30 | 4.56° | 1.42–6.47° | 26.7% |
| Alnus glutinosa | 25 | 4.70° | 1.28–5.98° | 20.0% |
| Acacia dealbata | 5 | 5.50° | 4.98–6.40° | 0.0% |
| Cistus ladanifer | 25 | 7.62° | 4.56–18.50° | 0.0% |
| Quercus rotundifolia | 25 | 9.89° | 4.67–14.34° | 0.0% |
| Dactylis glomerata | 30 | 11.06° | 4.34–23.56° | 0.0% |
| Cytisus multiflorus | 20 | 21.48° | 5.79–26.88° | 0.0% |
| Genista falcata | 18 | 23.61° | 12.35–27.09° | 0.0% |

## Diagnóstico de clasificador (no válido para detectar Cannabis)

Se ejecutó CV estratificada de cinco folds agrupada por espécimen con regresión logística y Random Forest. Las métricas describen cuánto separan estos dos conjuntos de laboratorio; no estiman el rendimiento botánico ni satelital, porque todas las etiquetas positivas proceden de Matros y todas las negativas de Montesinho.

| Modelo | F1 @0,5 | ROC-AUC | Average precision | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: |
| logistic_regression | 0.962 | 0.994 | 0.989 | 0.970 |
| random_forest | 0.975 | 0.998 | 0.998 | 0.978 |

**Interpretación:** aunque estas métricas fueran altas, podrían deberse al sensor de laboratorio, calibración, protocolo, geografía o ecología de cada biblioteca. No deben presentarse como F1 de un detector de Cannabis.

## Qué sí demuestra y qué falta

- Sí demuestra que las dos bibliotecas ya se pueden llevar a un espacio común de ocho bandas WV-3 VNIR y comparar por taxón, a nivel de hoja.
- No demuestra que las firmas foliares de Cannabis se distingan de forma general de otras plantas en un dosel o en una imagen WV-3.
- Se generó una capa exploratoria de ángulo espectral y una máscara de semejanza sobre una tesela WV-3 Multi-8 local. Se aplicó la fórmula Maxar DN→radiancia→reflectancia TOA con `absCalFactor`/`effectiveBandwidth` del IMD, irradiancia solar, fecha y elevación solar. Como la captura es de 2020 y se usó la versión pública 2018v0 de `GAIN/OFFSET`, esa calibración aún debe confirmarse para el producto; además TOA no elimina la atmósfera.
- En esa tesela hubo 16.776.012 píxeles válidos, cero bajo el umbral foliar de 2,71° y ángulo mínimo 9,56° (media 37,75°). No es evidencia de ausencia de Cannabis: la escena no tiene referencia botánica independiente, el umbral de hojas no está validado para dosel y la versión de calibración requiere confirmación. La capa continua permite revisar visualmente la similitud más cercana sin convertirla en una detección.
- La biblioteca Montesinho es de hojas de un parque en Portugal; sus 15 especies son comparadores, no controles locales de las escenas chilenas.
- El demostrador de integración ahora convierte este CSV al contrato genérico de GeoCrop, entrena con el entrenador nativo y genera un TIFF WV-3 de ocho features con nombres coincidentes. Esto prueba compatibilidad técnica y permite recorrer la predicción de Studio; no convierte las bibliotecas foliares en etiquetas operacionales de dosel. Para evaluar detección aún hacen falta etiquetas de parcelas de la misma escena, controles locales y una partición por parcela/sitio reservada.

El cálculo de la tesela se ejecuta con `python -m experiments.spectral.wv3_scene_similarity --raster <MUL_R1C1.TIF> --imd <MUL.IMD> --output-dir <directorio_nuevo>`. El directorio de salida incluye ángulo, máscara heurística y `manifest.json` con hashes, fórmula, versión provisional y conteos. El valor `1` de la máscara solo significa “ángulo dentro del umbral foliar”; no es probabilidad ni clase detectada.

## Reproducibilidad y fuentes

El JSON acompañante registra hashes, SRF provisional, conteos, taxones, ángulos y diagnóstico. Montesinho: Pôças et al. (2024), [DOI 10.5281/zenodo.10798148](https://doi.org/10.5281/zenodo.10798148), licencia CC BY 4.0. Matros et al. (2023), con cultivares de cáñamo industrial: [DOI 10.1002/pei3.10116](https://doi.org/10.1002/pei3.10116). Para el paso radiométrico WV-3, véase la [nota técnica de calibración de Maxar](https://dg-cms-uploads-production.s3.amazonaws.com/uploads/document/file/207/Radiometric_Use_of_WorldView-3_v2.pdf).

Para regenerar: `python -m experiments.spectral.wv3_matros_similarity`. El comando rehúsa sobrescribir resultados existentes.

## Demostrador reproducible en GeoCrop Studio

`experiments/spectral/wv3_studio_demo/` implementa la réplica técnica con los
contratos existentes, sin cambiar el perfil operacional de cerezo: el CSV
exportable tiene `target` binario y `polygon_id`; el `.pkl` se entrena usando
`src.models.train.train_model`; y `wv3_toa_reflectance_for_geocrop.tif` conserva
las ocho descripciones de banda que exige el validador de predicción. El modelo
guarda explícitamente los nombres de clase Matros/Montesinho.

El holdout nativo de GeoCrop obtuvo accuracy 0,971, precision 0,967, recall
0,967, F1 0,967 y ROC-AUC 0,997 en 138 hojas retenidas por grupo. **Ninguna de
estas cifras estima detección de Cannabis en imagen**: clase positiva y estudio
de origen son perfectamente dependientes. Sobre la escena WV-3 local se
procesaron 16.776.012 píxeles válidos y no hubo puntuaciones de clase >= 0,5.
Esto tampoco demuestra ausencia de Cannabis; la escena no tiene verdad terreno.

El stack float32 TOA ocupa 412.540.842 bytes (aprox. 393 MiB). La ruta real de
carga TIFF de Studio es `/rasters`, transmite el cuerpo por streaming y en el
contenedor comprobado permite 3 GiB (`GEOCROPAI_MAX_RASTER_UPLOAD_BYTES`);
Nginx permite 3072 MiB. El límite 300 MiB de la ruta genérica `/layers` no se
aplica a la carga TIFF desde el mapa, así que no fue necesario subirlo.

La receta para cargar el CSV, importar el modelo y predecir con el TIFF está en
`experiments/spectral/wv3_studio_demo/README.md`. El contrato del TIFF y el
modelo se verificó con el validador de Studio en una prueba de integración;
el artefacto no se ha presentado como validación de campo ni como detector
operacional.

### Importación portable y radiometría del raster

El contrato portable `worldview3_vnir_multi8_v1` ya está definido para las
ocho variables WV-3 VNIR y se verificó una exportación `.pkl`→`.zip` con una
carga de predicción de prueba. El TIFF de entrada debe conservar descripciones
`WV3_Coastal`, `WV3_Blue`, `WV3_Green`, `WV3_Yellow`, `WV3_Red`,
`WV3_RedEdge`, `WV3_NIR1`, `WV3_NIR2` y una escala radiométrica compatible con
la del entrenamiento. El TIFF subido como `prueba compatibilidad wv3` presenta
bandas genéricas, por lo que Studio informa que faltan las ocho features.

Adjuntar el `.IMD` sería una mejora útil para cotejar la identidad del
producto y sugerir el orden/nombre de sus canales. No resuelve por sí solo la
escala: DN, radiancia y reflectancia son magnitudes diferentes. La interfaz
genérica de carga/predicción aún no consume un `.IMD` acompañante; no se debe
renombrar o convertir a ciegas un TIFF DN para hacerlo pasar por el contrato.
La predicción de la demostración debe usar el stack TOA ya generado y sus
bandas descritas. Véase `experiments/spectral/wv3_studio_demo/README.md`.

En una ejecución posterior dentro del proyecto Studio aislado se cargó el stack TOA de 393,43 MiB (ocho bandas, EPSG:4326), que pasó la compatibilidad y terminó la clasificación de 256 ventanas. El Random Forest nativo, entrenado con el CSV preparado (F1 98,2%, accuracy 98,4% en holdout interno agrupado), produjo 0 píxeles y 0 polígonos sobre esa escena al umbral 0,24; los datos válidos cubrieron 99,99%. Es evidencia de que el flujo técnico de Studio completa con un raster WV-3 de ocho bandas; el cero no significa que no haya Cannabis y esas métricas no validan detección de dosel.


### Artefacto portable WV-3

El nuevo `wv3_cannabis_cross_study_demo_portable_v2.zip`, exportado desde el checkpoint perfilado, conserva el contrato, el orden de las ocho features y las etiquetas legibles de clase. Su carga local y la predicción de prueba pasaron. En Studio, la ejecución raster documentada arriba se hizo con el Random Forest entrenado nativamente desde el CSV, no con este paquete importado.
