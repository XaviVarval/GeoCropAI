# Auditoría comparativa: huertos_frutales, TESSERA y GeoCrop cerezo

Fecha: 2026-12-21. Alcance: revisión estática del checkout `D:\Fach\Cerezas\huertos_frutales` y del flujo operacional de cerezo de `D:\Fach\GeocropAI\GeoCropAI`. El código local de GeoCrop ya tenía cambios sin commit; se preservó completo. No se entrenaron modelos ni se ejecutaron pruebas.

## Hallazgo ejecutivo

TESSERA merece una prueba aislada en GeoCrop, pero la referencia no demuestra una mejora uniforme. Para cerezo, añadir TESSERA a Sentinel-1/2 elevó la F1 por huerto en dos de tres pruebas temporales y quedó prácticamente igual en la tercera. TESSERA sola quedó por debajo de la línea base en las tres. La evidencia favorece una comparación de características controlada, no reemplazar el modelo operacional.

La parte más transferible es el diseño experimental: mismas parcelas, mismos cortes, umbrales elegidos fuera del test, resultados por píxel y por huerto, intervalos bootstrap emparejados y procedencia de cada corrida.

## Qué implementa el repositorio de referencia

- Etiquetas del Catastro Frutícola, agrupación de clases de especies y clase `OTRO`; limpia geometrías, excluye plantaciones jóvenes, aplica buffer interior y tamaño mínimo antes de muestrear (`src/labels.py`, `config.yaml`).
- Muestrea puntos positivos por clase y polígono, y negativos en anillos cercanos y zonas más lejanas (`src/sampling.py`). Conserva identificadores de punto y polígono para unir imágenes, etiquetas y features.
- TESSERA se usa como modelo preentrenado: no se vuelve a entrenar la red. `src/tessera.py` lee GeoTessera v1.1 desde Zarr, recoge 128 valores anuales por punto y los une por `pid`; el código también prepara bloques para inferencia de mapas (`src/tessera.py`, `src/train.py`, `src/predict.py`).
- Sus variantes permiten evaluar Sentinel-1/2, TESSERA y la combinación, manteniendo el mismo conjunto de muestras. El baseline amplio es LightGBM `cap` con features S2+S1. El calendario de features importa: la referencia suele usar el embedding de Y−1 para etiquetas de Catastro Y.
- Evalúa folds espaciales agrupados por bloques de 10 km, pruebas leave-one-season-out y leave-one-region-out. Ajusta umbrales de cerezo usando predicciones OOF de otros folds y mide resultados por píxel y por huerto. Calcula bootstrap emparejado por bloques.

TESSERA y el producto `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL` no son el mismo embedding: el primero publica vectores anuales de 128 dimensiones a 10 m derivados de series Sentinel-1/2; el producto de Google Earth Engine es AlphaEarth, con 64 dimensiones. No se debe etiquetar AlphaEarth como TESSERA ni asumir que sus valores o esquema son intercambiables.

## Resultado de la comparación de cerezo

La métrica `test` de la tabla de comparación es F1 por huerto, no F1 por píxel. Diferencia = variante S2+S1+TESSERA menos baseline. Los intervalos son bootstrap emparejados por bloques.

| Test temporal | Baseline F1/huerto | S2+S1+TESSERA | Diferencia | IC 95 % de diferencia | Lectura |
|---|---:|---:|---:|---:|---|
| 2020/21 | 0,7208 | 0,7586 | +3,79 pp | [+2,34; +5,07] pp | Mejora clara en este fold |
| 2023/24 | 0,8350 | 0,8320 | −0,30 pp | [−1,91; +1,33] pp | Sin evidencia de mejora |
| Maule 2021/22 | 0,9009 | 0,9113 | +1,03 pp | [+0,41; +1,99] pp | Mejora pequeña |

TESSERA sola obtuvo 0,7159, 0,7639 y 0,8877, respectivamente. Frente al baseline: −0,49 pp, −7,11 pp y −1,32 pp. En 2023/24 la caída es clara; en los otros dos intervalos incluyen cero.

Conclusión: para cerezo, la hipótesis razonable es que TESSERA complemente los features actuales en algunas condiciones; no que los sustituya. El efecto depende de la temporada/región. Hay señales positivas adicionales en la tarea multiclase de especies, pero no son una garantía para el detector operacional de cerezo.

## Límites de esos resultados

El propio repositorio contiene una auditoría metodológica que identifica riesgos:

- Los mismos tres folds leave-one-season-out se usaron repetidamente para elegir variantes; por eso ya no son una estimación final independiente de la configuración seleccionada.
- Los bloques espaciales son de 10 km y el buffer está en 0 km; el informe registra autocorrelación residual a distancias mayores.
- La ponderación global de clases puede usar conteos del fold reservado; el protocolo recomienda ponderaciones calculadas solo con el entrenamiento de cada fold.
- La selección top-60 usa etiquetas 2023/24, incluida la temporada que se reporta como test. Ese resultado puede estar optimista.
- Los negativos de referencia omiten algunos cultivos anuales y viñedos, así que los falsos positivos no cubren todos los confusores posibles.
- Los resultados sobre puntos muestreados no sustituyen una validación independiente del mapa completo.

Además, los `provenance.json` revisados registran `git_dirty: true` y el commit de ejecución `32c643d`, mientras que el clon actual está limpio en `70ee8c3`. El commit histórico existe, pero el estado modificado exacto de aquellas corridas no está reconstruido. Los CSV de comparación son evidencia útil, aunque no equivalen a una reproducción independiente del experimento.

## GeoCrop y el CSV disponible

El CSV `C:\Users\andre\Downloads\gee_SECTOR_2_OHIGGINS_2024.csv` se perfiló sin entrenar:

- 53.363 filas, 60 variables predictoras, columnas `clase`, `especie_original` y `polygon_id`.
- 3.139 parcelas; 17 puntos por parcela; sin `polygon_id` nulo y sin parcelas con etiquetas mezcladas.
- 675 parcelas CEREZO (`clase=1`) y 2.464 parcelas de otras especies (`clase=0`); 11.475 y 41.888 filas, respectivamente. No hay valores nulos/no finitos en los 60 features.

GeoCrop ya tiene una defensa importante: `src/models/train.py` separa por `polygon_id` cuando existe y también pasa los grupos al tuning; si falta, cae a una división aleatoria por fila y deja una advertencia. La reserva para ajustar umbral también conserva grupos. Esto evita que los 17 puntos de una misma parcela aparezcan a ambos lados, pero no evita que parcelas vecinas se repartan entre train y test ni comprueba transferencia a otra región/temporada. El CSV actual no conserva coordenadas ni ID único por punto, así que no basta por sí solo para extraer TESSERA y unir cada vector al píxel correcto. Además, sus negativos son otras especies frutales; no representan por sí mismos suelo, bosque, infraestructura u otras coberturas fuera de huertos.

El generador `src/data/gee_studio.py` exporta `sampleRegions(... geometries=False)` y selecciona features, clase, especie y `polygon_id`; se debe ampliar de forma versionada para guardar un `sample_id` estable y coordenadas/CRS o referencia de píxel. La exportación de raster actual selecciona contratos S2 de 50 bandas o S2+S1 de 60; para predecir con TESSERA tendrá que producir también las 128 bandas correctas. El sistema ya guarda `feature_names` y `feature_contract` en modelos y verifica nombres de bandas al predecir, lo que ofrece un punto de extensión, pero no hace la extracción de embeddings automáticamente.

## Experimento recomendado para GeoCrop

1. Mantener intacto el contrato/modelo operacional vigente y crear un contrato de experimento versionado, por ejemplo `cerezo_s2s1_tessera_v1`.
2. Regenerar muestras con `sample_id`, `polygon_id`, región, temporada/fecha de etiqueta, coordenadas o índice de píxel, CRS, fuente y versión de embedding. Alinear el año de embedding con la fecha real en que el modelo estaría autorizado a predecir; no usar información posterior al instante objetivo.
3. Comparar tres brazos en el mismo conjunto de parcelas y cortes: (a) Sentinel actual; (b) TESSERA solo; (c) Sentinel + TESSERA. Usar misma familia/modelo, presupuesto de tuning, semillas y umbral seleccionado únicamente en train/OOF.
4. Separar parcelas por grupo y añadir prueba por bloques geográficos con buffer, además de leave-one-region/temporada-out cuando haya datos. Guardar al menos un test final que no se use para escoger features, hiperparámetros ni umbral.
5. Informar average precision/PR-AUC, ROC-AUC, precisión, sensibilidad, F1 por píxel y por parcela/huerto, matriz de confusión, Brier/ECE y tiempo/costo. Dar intervalos emparejados por parcela o bloque, no por fila/píxel independiente.
6. Integrar la variante en el flujo operacional solo si la mejora aparece en tests independientes y no rompe precisión/sensibilidad objetivo. Si la mejora no se repite, conservar la línea base.

## Referencias

- Checkout auditado: `D:\Fach\Cerezas\huertos_frutales` (clon limpio; solo lectura).
- Código/experimentos de referencia: `src/tessera.py`, `src/train.py`, `src/experiments.py`, `src/predict.py`, `docs/experimental_protocol.md`, `docs/methodological_audit.md`, `experiments/tessera/cherry/loso/comparison.csv`.
- GeoCrop: `src/models/train.py`, `src/models/splitting.py`, `src/data/gee_studio.py`, `src/api/routes/studio.py`, `src/models/inference.py`.
- [Paper TESSERA (CVPR 2026)](https://openaccess.thecvf.com/content/CVPR2026/papers/Feng_TESSERA_Temporal_Embeddings_of_Surface_Spectra_for_Earth_Representation_and_Analysis_CVPR_2026_paper.pdf).
- [Catálogo oficial Earth Engine: Satellite Embedding V1/ANNUAL (AlphaEarth)](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL?hl=en).

## Grafo de código persistente

El snapshot Graphify de `huertos_frutales` quedó en `Grafo de codigo/huertos_frutales_ref/` (`graph.json`, `GRAPH_REPORT.md`, `graph.html`, `README.md`). Fue generado desde `git archive HEAD` para dejar intacto el clon. Consulta futura:

```powershell
graphify query "TESSERA training metrics split" --graph "D:\Fach\GeocropAI\GeoCrop_Boveda\Grafo de codigo\huertos_frutales_ref\graph.json"
```
