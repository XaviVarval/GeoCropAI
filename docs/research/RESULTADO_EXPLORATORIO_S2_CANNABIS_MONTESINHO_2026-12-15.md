# Primer resultado cuantitativo: Cannabis y otras hojas en bandas Sentinel-2

**Estado:** exploratorio, comparación foliar entre estudios; no es detección satelital validada.

## Fuentes y trazabilidad

- Cannabis: Matros et al. (2023), 720 espectros de reflectancia calibrada, 240 grupos `Genotype+Soil+Plant`; SHA-256 del CSV `f7c19c222561226442b0f9ffaecdac8a83bc3bf849349dd73dbf68b62e04e708`.
- Comparadores: [Montesinho Natural Park, Portugal, versión v2](https://zenodo.org/records/10798148), licencia CC BY 4.0. `Spectrum.zip`, 538 espectros de 15 especies agrupados en 313 hojas (caras B/F cuando existen); SHA-256 `f93a64c38c3ed8aba3712a22d48cbd5ca73c67bb468e61eaf4bac35eaf660bd2`. Citar Rodrigues de Almeida et al. y la ficha DOI 10.5281/zenodo.10798148 al reutilizar.
- Curvas: [Copernicus Sentinel-2 SRF v4.0 (2024)](https://sentiwiki.copernicus.eu/web/document-library), S2A y S2B por separado; SHA-256 del XLSX `1a9edc27d692a570911a460d589f188da0fc3e27f0b0bd1ad322059c380519b0`. Es una aproximación exploratoria para el CSV GEE de ventanas 2024–2025: falta confirmar versión SRF y procedencia S2A/S2B de cada escena. El trabajo registrado usa `reference_year=2024` y `feature_suffix=23`; los nombres de columna con `23` no indican año de captura.

El código está en `experiments/spectral/fetch_s2_srf_v4.py`, `simulate_matros_s2.py` y `compare_montesinho_s2.py`; los resultados completos en `audit-results/matros_s2_v4_exploratory.json` y `audit-results/montesinho_matros_s2a_exploratory_v2.json`. Se materializó también `audit-results/leaf_bands_s2a_v4_exploratory.csv`: **553 filas × 11 columnas**, una por planta Matros (240) o hoja Montesinho (313), con fuente, grupo, taxón, etiqueta y siete bandas; cero valores faltantes, 553 grupos únicos, SHA-256 `f096fe5c58def7a3e8bd36ec1d4e4d6ec6ff595e37a8a45e4cf1a5599e7f68e4`. Los originales no se modificaron. Entorno de investigación: `openpyxl==3.1.5` adicional, registrado en `experiments/spectral/requirements.txt`.

## Método

Se integró cada espectro sobre la respuesta numérica de B2, B3, B4, B5, B8, B11 y B12. La función exige eje creciente, valores finitos, respuesta no negativa y cobertura ≥0,99; nunca extrapola. Las siete bandas superaron ese umbral en Matros para S2A y S2B. Se promediaron tres hojas por planta Matros y las caras por hoja Montesinho. Para la comparación se tomó la mediana de cada banda entre las 240 plantas Cannabis y entre hojas de cada especie Montesinho; se calculó el ángulo espectral entre esos vectores de siete bandas. Un ángulo menor indica forma más próxima, no una probabilidad.

## Hallazgos

| Especie comparadora | Hojas | Ángulo de medianas frente a Cannabis |
| --- | ---: | ---: |
| *Trifolium repens* (`TrifRep`) | 25 | 4,21° |
| *Crataegus monogyna* (`CratMon`) | 25 | 4,89° |
| *Fraxinus angustifolia* (`FraxAng`) | 30 | 5,20° |
| *Erica arborea* (`EriArb`) | 15 | 5,36° |
| *Frangula alnus* (`FranAln`) | 5 | 6,54° |

Entre las 240 plantas Matros, el ángulo a la mediana Cannabis tiene mediana 1,54° y percentil 95 de 3,28°. En *Trifolium repens*, los ángulos individuales a esa mediana tienen percentil 5 de 3,63° y mediana 4,35°. Hay cercanía relativa en las bandas simuladas, pero comparar campañas, especies, instrumentos y geometrías diferentes introduce confusión de dominio. No se ha estimado tasa de falsos positivos ni precisión de clasificación.

Las medianas simuladas de reflectancia foliar Matros S2A son B2 0,0805, B3 0,1812, B4 0,0746, B5 0,2389, B8 0,5549, B11 0,4100 y B12 0,2448. Son valores foliares simulados; no equivalen a los píxeles de superficie del CSV GEE.

## Decisión y siguiente puerta

Este experimento alcanza un primer resultado reproducible de **similitud foliar en bandas satelitales** e identifica controles a priorizar. El CSV de 553 grupos es un catálogo experimental para futuros modelos, pero **no permite evaluar honestamente un clasificador binario Cannabis/otras especies**: las 240 filas Cannabis provienen exclusivamente de Matros y las 313 negativas exclusivamente de Montesinho. Fuente y etiqueta están perfectamente confundidas; un modelo podría reconocer la campaña o el instrumento. No se asignó split ni se entrenó un clasificador sobre él. Tampoco autoriza desplegar un detector Cannabis: el dataset GEE carece de positivos Cannabis y Montesinho incluye plantas de otro ecosistema. Para convertirlo en detección satelital se necesitan etiquetas Cannabis en imágenes o pares hoja/dosel/imagen, negativos contemporáneos, control de escena/SRF y evaluación externa por parcela y sitio. Mientras faltan esas referencias, se puede estudiar sensibilidad a mezcla de suelo/dosel y selección de bandas como hipótesis, sin atribuir rendimiento operacional.
