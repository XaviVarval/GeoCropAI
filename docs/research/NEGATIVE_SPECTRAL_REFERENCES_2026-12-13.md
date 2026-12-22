# Censo preliminar de referencias espectrales vegetales — 2026-12-13

## Alcance

Búsqueda documental de bibliotecas públicas candidatas para aportar especies distintas de Cannabis sativa. No se descargaron archivos, no se importaron muestras al repositorio y no se trataron estos conjuntos como negativos validados para el entorno agrícola chileno.

## Candidatos

| Fuente | Contenido y dominio informado | Derechos | Uso posible y límite |
| --- | --- | --- | --- |
| ReWetSpecs, turberas del noreste de Alemania (2023–2025; Zenodo 2026) | asd_species.gpkg: 327 espectros medios de 16 especies, asociados a 21 parcelas y días de campo, más agua y vegetación no fotosintética. asd_hyplant.gpkg: 80 firmas de campo y 80 píxeles correspondientes de HyPlant. enmap.gpkg: 100 píxeles de cinco especies dominantes y varias fechas. El rango de longitudes de onda debe verificarse leyendo los README. | La ficha consultada no mostraba una licencia seleccionada; tratar como **derechos sin resolver**. Zenodo indica que cada registro tiene sus propios términos. | Candidato de mayor interés para estudiar la transición hoja/parcela/píxel. No incorporar ni redistribuir hasta aclarar licencia, e inspeccionar grupos, soportes espectrales y método antes de usarlo. [Zenodo 10.5281/zenodo.20932472](https://zenodo.org/records/20932472). |
| Salko et al., plantas de turbera de Finlandia y Estonia | 16 especies vasculares, nueve hojas por especie (144 hojas); reflectancia y transmitancia a 350–2500 nm; además, 12 muestras de litter. | CC BY 4.0 declarado en la ficha institucional de Aalto. | Buen candidato foliar de amplio rango. Usar sólo reflectancia y separar lados de hoja; no mezclar transmitancia ni litter con hojas. No representa cultivos ni vegetación chilena. [Ficha Aalto / DOI 10.17632/kg7627wgp6.1](https://research.aalto.fi/en/datasets/spectral-properties-of-16-peatland-plant-species-and-litter/). |
| Spectral Library of Arctic Plants (SLAP), Cambridge | 356 espectros de reflectancia absoluta, mayoritariamente material vegetal, 350–2500 nm; metadatos de tipo/condición/género y, a veces, especie. Incluye mediciones de 2002–2017. | CC BY 4.0, excepto que una entrada indique algo distinto. | Puede ampliar diversidad exploratoria. Filtrar estrictamente hojas y etiquetas taxonómicas; evitar aproximadamente 1350–1410, 1810–1950 y 2475–2500 nm cuando estén afectados por ruido. [Repositorio Cambridge, DOI 10.17863/CAM.117810](https://www.repository.cam.ac.uk/items/680cdb10-f5c6-4a0f-b6e5-03c659afc88d). |
| Montesinho Natural Park, Portugal | 15 especies vasculares; 313 hojas y 538 espectros medios de hojas/lados/cuadrículas; VIS–NIR–SWIR publicado hasta 2500 nm. Los espectros medios no equivalen a 538 plantas independientes. | **Actualización 2026-12-15:** el registro Zenodo v2 declara CC BY 4.0; `Spectrum.zip` fue descargado y hasheado para investigación, con atribución requerida. | Comparación foliar exploratoria ejecutada, agrupando caras por hoja; no son negativos locales ni validación satelital. [Resultado](RESULTADO_EXPLORATORIO_S2_CANNABIS_MONTESINHO_2026-12-15.md), [registro DOI 10.5281/zenodo.10798148](https://doi.org/10.5281/zenodo.10798148). |
| USGS Spectral Library v7 | Colección multidominio de laboratorio, campo y aéreo; la biblioteca completa cubre 0,2–200 μm e incluye componentes de plantas y parcelas de vegetación, además de minerales, suelos y mezclas. | CC0 1.0 en el release oficial. | Fuente amplia y bien documentada, pero hay que seleccionar muestras vegetales y revisar instrumento, muestra, nivel de mezcla y rango individual. [Release USGS, DOI 10.5066/F7RR1WDJ](https://www.usgs.gov/data/usgs-spectral-library-version-7-data). |
| ECOSTRESS Spectral Library v1.0 | La categoría Vegetation ofrece archivos de varias fuentes e instrumentos; el portal también incluye vegetación no fotosintética. | La página de JPL indica copyright de Caltech y “All rights reserved”. | No incluir ni redistribuir sin confirmar términos aplicables, procedencia de cada espectro y derechos de las bibliotecas contribuyentes. [Portal oficial](https://speclib.jpl.nasa.gov/). |

## Interpretación para el módulo Cannabis

Las dos bibliotecas locales contienen firmas positivas de Cannabis, no negativos de otras especies. Deben mantenerse dos fuentes independientes en el catálogo: sus filas y valores no se concatenan como si compartieran escala, muestreo o procedencia.

Se puede plantear un análisis común sólo en bandas que ambas midan, después de confirmar que los valores de Colombia representan una magnitud comparable a la reflectancia calibrada de Matros. La normalización declarada para Colombia aún no tiene fórmula verificada. El tramo común aproximado de 410–890 nm es una intersección de ejes, no prueba de equivalencia radiométrica. El SWIR de Matros se analiza por separado, especialmente para compatibilidad con WV3.

Los candidatos externos sirven primero para ampliar pruebas de dominio y diseñar controles. No reemplazan negativos locales medidos con protocolo, tejido, geometría, estación y sensor comparables. Tampoco se debe usar la columna fuente como feature: se conserva en procedencia y se evalúa explícitamente el efecto de dominio.

## Próximos pasos recomendados

1. Pedir al titular de ReWetSpecs y comprobar la licencia registrada de Montesinho antes de incorporar datos.
2. Si se aprueban las licencias, descargar versiones exactas, registrar URL, fecha, licencia, checksum y README; mantener cada colección bajo su propio source_id.
3. Filtrar órganos y cantidades medidas; separar reflectancia, transmitancia, litter, hoja, parcela y píxel.
4. Definir el conjunto negativo prioritario con especies locales y protocolo de medición comparable.
5. Recién después, congelar el contrato de SpectralMeasurement, probar respuesta de banda y estimar separabilidad agrupando por planta, fuente y campaña.

## Fuentes verificadas

- [Aalto: licencia y registro de 16 especies](https://research.aalto.fi/en/datasets/spectral-properties-of-16-peatland-plant-species-and-litter/)
- [Cambridge: metadatos, eje y licencia SLAP](https://www.repository.cam.ac.uk/items/680cdb10-f5c6-4a0f-b6e5-03c659afc88d)
- [USGS: cobertura, vegetación, DOI y CC0](https://www.usgs.gov/data/usgs-spectral-library-version-7-data)
- [Zenodo: registro ReWetSpecs](https://zenodo.org/records/20932472)
- [MDPI: artículo Montesinho](https://www.mdpi.com/2306-5729/9/5/65)
- [JPL: ECOSTRESS, datos y derechos](https://speclib.jpl.nasa.gov/)
- [Zenodo: cómo identificar licencia por registro](https://support.zenodo.org/help/en-gb/2-content/21-can-i-get-permission-to-use-a-specific-record)
