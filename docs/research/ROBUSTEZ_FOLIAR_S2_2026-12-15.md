# Robustez de similitud foliar Cannabis–otras especies en bandas Sentinel-2

**Estado:** resultado exploratorio reproducible, no exactitud de detección satelital.

## Entradas y alcance

Se reutilizaron las 240 plantas Cannabis Matros, las 313 hojas de 15 especies Montesinho y las curvas oficiales Sentinel-2 SRF v4.0 para S2A/S2B/S2C. El código `experiments/spectral/robustness_s2_leaf.py` comprueba los hashes de los cuatro insumos y escribe `experiments/spectral/audit-results/s2_leaf_robustness_v2.json` sin reemplazar resultados anteriores. La unidad de remuestreo es planta o hoja completa, nunca espectro repetido o cara de hoja. Se analizaron B2, B3, B4, B5, B8, B11 y B12.

## Resultados

| Comprobación | Resultado |
| --- | --- |
| S2A frente a S2B | Las tres especies más próximas y su orden coinciden: `TrifRep` (*Trifolium repens*), `CratMon` (*Crataegus monogyna*) y `FraxAng` (*Fraxinus angustifolia*). |
| S2C | `TrifRep` y `CratMon` siguen primeras; `EriArb` (*Erica arborea*) desplaza a `FraxAng` del tercer lugar. Coinciden 2 de las 3 especies más próximas entre los tres instrumentos. |
| Ángulo de medianas S2A / S2B | `TrifRep` 4,21° / 3,87°; `CratMon` 4,89° / 4,46°; `FraxAng` 5,20° / 4,78°. |
| Retirar una banda | `TrifRep` sigue primero al retirar B2, B3, B4, B5, B8 o B11; al retirar B12 pasa primero `FranAln` (*Frangula alnus*, sólo 5 hojas). |
| Sólo VNIR (B2/B3/B4/B5/B8) | Primeras `ArbUne`, `TrifRep`, `FranAln`. |
| Sólo SWIR (B11/B12) | Primeras `GenFal`, `CytiMul`, `DactGlo`. |
| Bootstrap de 500 remuestreos por planta/hoja, semilla 20261215 | `TrifRep` queda primera en 91,2 % y entre las tres primeras en 99,4 % de las réplicas. Su intervalo percentil 2,5–97,5 del ángulo S2A es 3,73°–4,90°. |

La estabilidad S2A/S2B respalda el orden bajo esta SRF v4; S2C cambia el tercer lugar. El cambio al usar sólo VNIR, sólo SWIR o al quitar B12 muestra que **la selección de bandas es material**. El bootstrap mide variación de muestreo dentro de los dos estudios; **no mide transferencia de dominio** entre instrumento, campaña, tejido, dosel o satélite. Los intervalos no son intervalos de rendimiento de un detector.

## Hallazgo de procedencia GEE

Se consultó en modo lectura el trabajo exitoso asociado al CSV GEE. Sus parámetros son `reference_year=2024`, `feature_suffix=23`, `scale=10`, `points_per_feature=17`, `source_name=SECTOR_2_OHIGGINS`. Según `season_date_ranges`, las cinco ventanas van de junio de 2024 a abril de 2025. Por tanto, los sufijos `inv23`/`pre23`/etc. **son nombres heredados, no fechas de adquisición**. El código GEE crea medianas de `COPERNICUS/S2_SR_HARMONIZED`; cada mediana puede reunir escenas S2A/S2B/S2C y el CSV no conserva `SPACECRAFT_NAME`, `PRODUCT_ID` ni `PROCESSING_BASELINE`.

Se consultó además la colección GEE actual con el límite rectangular del asset y el mismo filtro de nubosidad (<30 %). Escenas **candidatas** por ventana: invierno 5 (A3/B2, baseline 05.10); prefloración 3 (B3, 05.11); floración 6 (A3/B3, 05.11); verano 11 (A4/B6/C1, 05.11); otoño 11 (A2/B4/C5, 05.11). Son 36 escenas elegibles a nivel de área; el enmascarado y la mediana por píxel pueden usar subconjuntos diferentes. La consulta no reconstruye exactamente la contribución de cada píxel del CSV ni prueba que el archivo original haya usado el mismo estado actual de la colección. La SRF v4.0 es temporalmente plausible, pero una curva exacta por fila requeriría trazabilidad adicional.

La [nota de ESA sobre la SRF v3.2](https://sentinels.copernicus.eu/-/errata-corrige-minor-updates-of-the-sentinel-2a-and-sentinel-2b-spectral-response-functions) es pertinente para escenas anteriores, pero el enlace histórico de descarga no respondió. La [biblioteca oficial SentiWiki](https://sentiwiki.copernicus.eu/web/s2-documents) ofrece v4.0 y v5.0. Para este CSV 2024–2025, verificar `SPACECRAFT_NAME`, `PROCESSING_BASELINE`, `PRODUCT_ID` y fecha de cada escena antes de seleccionar versión final.

## Decisión siguiente

El catálogo de 553 unidades biológicas está listo para futuros experimentos supervisados, pero todas las clases positivas son Matros y todas las negativas Montesinho. Entrenar Cannabis/resto ahora confundiría fuente con etiqueta, incluso con un split por grupo. El próximo hito crítico es conseguir positivos Cannabis y especies comparadoras medidos en un mismo dominio, idealmente parcelas verificadas en imágenes, o al menos una segunda fuente con ambas clases. Mientras tanto, se pueden medir hipótesis de sensibilidad a mezcla hoja–suelo/dosel y ampliar negativos, **sin reportar precisión de detección**.
