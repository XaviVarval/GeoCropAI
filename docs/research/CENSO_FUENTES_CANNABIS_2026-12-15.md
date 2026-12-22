# Censo priorizado de fuentes para Cannabis y vegetación comparadora

**Fecha:** 2026-12-15  
**Estado:** investigación documental completada; no se incorporaron datos nuevos ni se modificó el modelo ni el baseline operacional.  
**Alcance:** firmas foliares de Cannabis, referencias de otras especies, datos de dosel/UAV y estudios satelitales que aportan una ruta hacia validación con las imágenes del usuario.

## Resumen ejecutivo

Hay tres tipos de evidencia útiles y no deben confundirse:

1. **Firmas foliares de Cannabis/cáñamo:** Colombia (800 firmas, aproximadamente 410–890 nm) y Matros et al. (720 firmas, 350–2500 nm) ya auditadas localmente. Permiten estudiar variación entre plantas, cultivares, tratamientos y sensores. Por sí solas no son datos de entrenamiento satelital.
2. **Especies comparadoras:** la biblioteca de los Andes centrales en Dryad es especialmente pertinente como referencia ecológica chilena. El usuario pudo ver el encabezado de `spectra.csv`: metadatos de muestra/especie/sitio y columnas espectrales desde 402.2 nm hasta el infrarrojo de onda corta. La ficha describe tejido foliar fresco. No contiene Cannabis y la vista previa no permite auditar filas, valores ni calidad.
3. **Evidencia de dosel e imagen:** existen estudios de cáñamo en UAV y detección satelital en otros países, pero los datos etiquetados descargables son escasos, restringidos o de acceso bajo solicitud. La colección del usuario de imágenes de sitios conocidos puede convertirse en la evidencia de mayor relevancia local si conserva el raster multibanda original, metadatos y etiquetas de campo.

**Conclusión científica:** la armonización no debe consistir en concatenar todos los CSV crudos. Se mantienen las fuentes separadas, se registra su escala y procedencia y se deriva una vista comparable mediante la función de respuesta espectral (SRF) de cada sensor. La pregunta de detección se valida con observaciones de dosel/píxeles y sitios retenidos; no se resuelve entrenando un clasificador sólo con firmas foliares.

## Evidencia local ya disponible

| Fuente | Evidencia auditada | Uso y límite |
| --- | --- | --- |
| Biblioteca Colombia, 800 firmas | 410–890 nm, 100 grupos biológicos; las curvas son señal relativa y su escala absoluta no se pudo reconstruir. | Comparación de forma en VIS–NIR y cobertura de especies/cultivares. No combinar numéricamente como reflectancia absoluta ni extender fuera del rango medido. |
| Matros et al. (2023), 720 firmas | 350–2500 nm y 240 grupos `Genotype + Soil + Plant`; tres hojas por grupo. Hay condiciones de suelo y genotipo. | Principal fuente Cannabis para VIS–NIR–SWIR. Mantener tratamientos y grupo de planta en el diseño de particiones. |
| Montesinho v2, ya descargado | 538 espectros, 15 especies y 313 hojas; licencia CC BY 4.0. | Referencia foliar comparadora ya usada en el análisis exploratorio Sentinel-2; no es una muestra local chilena. |
| Dataset GEE multiespecie, ya local | 53.363 registros, 3.139 parcelas y 20 etiquetas originales; no hay clase Cannabis. | Referencia de dominio satelital y controles agrícolas; sus variables por parcela no equivalen a espectros foliares. |
| Piloto EuroCrops de cáñamo, ya local | 2.400 parcelas en dataset v2, con cuatro tests protegidos. Transferencia internacional débil: AUC 0,691 RF y 0,662 XGBoost en Eslovenia; sensibilidad 40 %/36 % y falsos positivos 13,6 %/15,2 % al umbral 0,5. | Factibilidad para cáñamo agrícola europeo, no validación de Cannabis medicinal ni del territorio chileno. No reutilizar los tests consumidos para ajustar. |

Los detalles y artefactos locales se conservan en [piloto satelital](HEMP_SATELLITE_PILOT_2026-12-15.md), [referencias espectrales negativas](NEGATIVE_SPECTRAL_REFERENCES_2026-12-13.md), [auditoría de escala Colombia](COLOMBIA_NORMALIZATION_EVIDENCE_2026-12-15.md) y [estado P0–P7](../PROJECT_STATUS.md). El módulo de convolución SRF existe en [módulo SRF](../../src/spectral/srf.py).

## Fuentes externas priorizadas

### A. Bibliotecas y firmas de Cannabis

| Fuente | Contenido / cobertura | Recomendación y límites |
| --- | --- | --- |
| [Biblioteca Colombia en Mendeley](https://data.mendeley.com/datasets/ctbys33fzh/1) y [artículo de datos](https://pmc.ncbi.nlm.nih.gov/articles/PMC12595002/) | 800 firmas, cuatro variedades y VIS–NIR hasta unos 890 nm. | Ya está local. Usar para forma espectral y variación entre grupos, conservando la advertencia de normalización sin parámetros recuperables. |
| [Matros et al. (2023)](https://onlinelibrary.wiley.com/doi/10.1002/pei3.10116) | Reflectancia de Cannabis entre 350 y 2500 nm, con variación por genotipo y suelo. El suplemento citado en el artículo corresponde a los 720 registros locales. | Ya está local. Es la base Cannabis más amplia en cobertura espectral. No tratar tres hojas del mismo grupo como tres plantas independientes. |
| [Lu et al. (2022), imágenes hiperespectrales de cáñamo](https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2021.810113/full) | Cinco cultivares industriales; órganos y etapas de crecimiento. El artículo indica que los datos pueden solicitarse a los autores. | Candidato para ampliar cultivar/órgano/fenología; no es una descarga abierta confirmada y las firmas siguen siendo de escala de planta/laboratorio. |
| [USDA, estudio de Cannabis con FieldSpec](https://www.ars.usda.gov/research/publications/publication/?seqNo115=264661) | Resumen de mediciones de hojas/flores entre 350 y 2500 nm. | Útil como antecedente y cautela: no se afirma una característica foliar gruesa que separe universalmente Cannabis de cáñamo. El resumen no entrega una biblioteca reutilizable. |
| [Piloto Kyrgyzstan–UNODC (2025)](https://link.springer.com/article/10.1007/s42452-025-07693-9) | 220 puntos con comprobación de terreno; comparación de Cannabis con ortiga, hierbas y otras coberturas. | Buen precedente para diseño de verdad de terreno y controles. El artículo describe acceso restringido a datos y sujeto a autorización; no tratarlo como dataset público descargable. |

### B. Referencias de vegetación de Chile y Sudamérica

| Fuente | Contenido / cobertura | Recomendación y límites |
| --- | --- | --- |
| [Andes centrales de Chile, Dryad (2024)](https://datadryad.org/dataset/doi:10.5061/dryad.2ngf1vhtt) | Cinco sitios entre 2400–3500 m cerca de 33°S. El README define `spectra.csv` como reflectancia hiperespectral de tejido foliar fresco; la ficha informa longitudes de onda de 402.2–2399.4 nm. Incluye `sample_name`, transecto, sitio, elevación y nombre de especie. | Prioridad 1 como biblioteca de especies nativas comparadoras. No contiene Cannabis y no representa dosel agrícola. El encabezado que compartió el usuario confirma la estructura, pero no permite contar muestras ni revisar valores. |
| [Cultivos de hoja de Valparaíso, artículo](https://pmc.ncbi.nlm.nih.gov/articles/PMC11757718/) y [datos Figshare](https://doi.org/10.6084/m9.figshare.26950660.v2) | Hojas de palto, olivo y vid con medidas espectrales/rasgos bajo condiciones controladas. | Prioridad 2 para controles agrícolas chilenos. Confirmar la licencia del elemento Figshare antes de reutilizar para entrenamiento o redistribuir; la licencia del artículo no sustituye automáticamente la del archivo. Son hojas individuales, no píxeles satelitales. |
| [Espectros de objetos naturales del noroeste argentino, artículo](https://www.nature.com/articles/s41597-025-04675-9) y [Figshare](https://doi.org/10.6084/m9.figshare.25705380.v4) | 532 espectros de varios objetos; 302 son muestras de plantas y hay hojas, corteza, flores/frutos y otras clases. Rango aproximado 400–1000 nm. | Referencia regional complementaria. Filtrar sólo las muestras foliares comparables y verificar unidad, protocolo y licencia del archivo antes de análisis cuantitativo. |
| [California flora, Zenodo](https://zenodo.org/records/7537164) | Medias por región y especie para 631 combinaciones, con hojas de 380–2500 nm; licencia CC BY 4.0. | Útil para cribado amplio de especies y generación de hipótesis. Las medias no son 631 réplicas biológicas y la flora/geografía no representa Chile. |
| [Montesinho v2, Zenodo](https://doi.org/10.5281/zenodo.10798148) | 538 espectros en 15 especies y 313 hojas; ya descargado localmente, CC BY 4.0. | Mantenerlo como control foliar internacional existente; no duplicar la descarga. |

El encabezado compartido por el usuario aumenta la confianza de que Dryad puede entrar al inventario de referencias: las columnas de longitud de onda identifican un vector espectral y las primeras cinco columnas describen muestra, transecto, sitio, elevación y especie. **No** confirma número de filas, valores, unidades numéricas, valores perdidos, duplicación ni distribución por especie; esas comprobaciones quedan pendientes del archivo íntegro y README.

Dryad muestra el depósito como dominio público, pero en la sesión de descarga redirigió a autenticación ORCID. La petición anónima de descarga de archivo respondió 401, en línea con la [documentación oficial de la API de Dryad](https://github.com/datadryad/dryad-app/blob/main/documentation/apis/README.md), que requiere autenticación para descargar archivos. El archivo local `experiments/spectral/external_sources/chile_central_andes_dryad/download_blocked.html` es la página de bloqueo/autenticación, no un CSV; no se analizó ni se debe cargar como dato. En la ficha, seleccionar `spectra.csv` y `README.md` (más `Transect_species.csv` para contexto) o el paquete completo. Si la autenticación sigue impidiendo la descarga, el siguiente recurso es solicitar el archivo a los autores por el canal indicado en el artículo. La biblioteca aún no está incorporada.

**Reintento de acceso — 2026-12-16:** la ficha de Dryad indica que se debe iniciar sesión para descargar. La petición automatizada de `spectra.csv` volvió a entregar una página HTML de verificación anti-bot, no los datos; por ello el usuario debe descargar `spectra.csv` y `README.md` desde una sesión autenticada y adjuntarlos al chat o copiarlos a `experiments/spectral/external_sources/chile_central_andes_dryad/`. La autorización del usuario para acceder a su equipo no transfiere la sesión de Dryad al entorno de análisis. No se generó ni guardó ningún CSV a partir de esa página de bloqueo.

### C. Datos de dosel, UAV e imágenes satelitales

| Fuente | Qué aporta | Recomendación y límite |
| --- | --- | --- |
| [Bicakli et al. (2022), PlanetScope](https://www.mdpi.com/2077-0472/12/6/842) | Imágenes de 3,7 m y puntos de Cannabis/cultivos en una zona de Turquía; datos disponibles bajo solicitud. | Precedente directo de detección satelital. El rendimiento publicado depende de una región/campaña y partición por puntos; no es una promesa transferible ni demuestra generalización espacial independiente. |
| [Estudio de fusión Sentinel-1/2 en Líbano](https://scholarworks.aub.edu.lb/server/api/core/bitstreams/f609fba7-c840-4205-a0e6-9277270f103b/content) y [tesis multisensor](https://scholarworks.aub.edu.lb/items/40aa28c6-4f63-44d7-ab2c-a5833166f216) | Metodologías con parcelas de terreno y escenas Sentinel, Landsat y otros sensores. | Útiles para diseñar uso de fenología, radar y comparación multisensor; no se encontró un paquete público listo para reutilizar como entrenamiento. |
| [Sistema MAUI de cáñamo con UAV](https://link.springer.com/article/10.1186/s13007-025-01376-7), [código](https://github.com/cu-cairlab/MAUI) | Ortoimágenes multiespectrales de muy alta resolución, mosaicos/calibración y máscaras por planta; parte de los datos se ofrece bajo solicitud. | Es el puente experimental más cercano entre planta/dosel y clasificación espacial. Diferencia de escala extrema respecto a Sentinel/WorldView; el código abierto no convierte automáticamente las imágenes en datos abiertos. |
| [AMS-YOLO para plantas de Cannabis en UAV](https://www.mdpi.com/2504-446X/9/9/629), [repositorio](https://github.com/lx0106/AMS-YOLO) | Detección de plantas visibles en imágenes UAV de centímetros. | Referencia para una etapa futura de visión. No valida bandas satelitales ni transferencia a píxeles de 10–30 m; verificar licencia y disponibilidad del conjunto antes de reutilizar. |

## Fuentes no mezclables con reflectancia solar

Se localizaron conjuntos de Cannabis basados en ATR-FTIR y Raman, por ejemplo [ATR-FTIR de cáñamo en Paraguay](https://pmc.ncbi.nlm.nih.gov/articles/PMC12950482/) y [Raman en Zenodo](https://zenodo.org/records/18881885). Pueden ser valiosos para composición química, sexo o tratamientos, pero sus ejes espectrales, mecanismos de interacción y unidades no son la reflectancia solar VNIR–SWIR. No se concatenan ni se transforman a bandas satelitales. La segmentación YOLO/U-Net también queda para después de disponer de imágenes con máscaras/objetos y una escala compatible.

## Plan de uso y estandarización

### 1. Conservar las fuentes originales

No fusionar los CSV en bruto. Guardar una copia inmutable por fuente con DOI/URL, fecha de descarga, licencia, hash, instrumento, protocolo de calibración, eje en nm, definición/unidad de reflectancia, taxón, órgano, etapa, planta/grupo y tratamiento. Una misma planta medida varias veces conserva un identificador de grupo común.

### 2. Construir tablas armonizadas derivadas

- Una tabla espectral de alta resolución con el eje original de cada fuente.
- Una vista por sensor mediante integración ponderada por la SRF (no por selección del centro de banda ni una interpolación sin límites).
- Una banda sólo se calcula cuando la firma cubre el soporte suficiente de su SRF; registrar cobertura y rechazar bandas incompletas.
- Mantener separadas `leaf`, `canopy` y `satellite_pixel`, y no igualar una firma de laboratorio a la reflectancia de superficie sin un puente medido.
- No convertir la biblioteca Colombia a reflectancia absoluta inventando la ecuación de normalización. Se puede comparar la forma en el rango común con una transformación declarada, y presentar esa comparación como relativa.

La simulación no uniformiza causalmente diferencias de iluminación, instrumento, geometría, agua, fenología o mezcla de píxeles; sólo expresa una medición espectral en las bandas de un sensor.

### 3. Crear controles pareados a los sitios del usuario

Para cada área Cannabis, seleccionar negativos de la misma escena, fecha, sensor y ecosistema: cultivos vecinos y vegetación espontánea. Dryad puede aportar candidatas foliares altoandinas; no debe asumirse que cubre el mosaico agrícola ni la fenología de los sitios del usuario. Mantener también suelo desnudo, sombra y mezcla de borde como clases/condiciones de confusión, no como especies.

### 4. Preparar la colección de imágenes del usuario

Para medir espectro y entrenar/evaluar un clasificador hacen falta los productos ráster multibanda originales (GeoTIFF/SAFE u ortomosaico calibrado), no una captura de pantalla, mapa renderizado o JPEG RGB. Por cada escena registrar: sensor/producto y nivel, ID/fecha, CRS y GSD, bandas y respuesta espectral, escala/unidades radiométricas, corrección atmosférica, máscara de nube/sombra, geometría de parcela, etapa del cultivo y fuente/confianza de la identificación de campo. Las coordenadas sensibles pueden permanecer en almacenamiento local controlado.

La etiqueta “zona que conozco” es un punto de partida de alta utilidad; se debe marcar el nivel de verificación botánica, fecha de observación y si coincide con la fecha de imagen. Para evitar una fuga entre píxeles vecinos, asignar particiones por parcela/sitio/fecha, no aleatoriamente por píxel.

### 5. Puertas de evaluación

1. Auditar cada fuente completa y la licencia de cada archivo.
2. Comparar Colombia, Matros y controles foliares sólo dentro de rangos compatibles; resumir variación entre plantas, no sólo medias.
3. Simular WorldView-2, WorldView-3, FASat-Charlie y Sentinel-2 únicamente con SRF versionadas y el soporte real de la firma.
4. Extraer distribuciones por polígono desde imágenes de reflectancia; comparar positivos y controles pareados en el mismo dominio.
5. Entrenar modelos experimentales sólo después de tener etiquetas por campo y grupos independientes; reservar sitios/campañas completos para la prueba.
6. Mantener resultados fuera de GeoCrop Studio hasta que la validación prospectiva cumpla criterios de aceptación. La puerta operacional continúa cerrada según el estado P0–P7.

## Prioridad recomendada

**Primero:** recibir y auditar los ráster originales del usuario y su metadato, sin publicar coordenadas precisas. Eso permite saber si son multiespectrales y qué sensores/bandas se pueden usar.

**En paralelo:** recuperar el archivo Dryad mediante el inicio ORCID indicado por la propia ficha; descargar `spectra.csv` y `README.md`. La vista previa del encabezado ya sirve para preparar el esquema y seleccionar este recurso como referencia, pero no sustituye el CSV.

**Después:** completar el inventario de SRF para WorldView-2/3 y FASat-Charlie; conseguir licencias/archivos de Valparaíso; solicitar los datos UAV/satelitales que los estudios indiquen “available on reasonable request” cuando sean necesarios. No enviar solicitudes de datos ni contactar autores desde este trabajo.

## Fuentes metodológicas principales

- Schroeder et al. (2024), [datos Dryad](https://doi.org/10.5061/dryad.2ngf1vhtt) y [artículo](https://pmc.ncbi.nlm.nih.gov/articles/PMC10857943/).
- Matros et al. (2023), [artículo y suplemento](https://onlinelibrary.wiley.com/doi/10.1002/pei3.10116).
- Lu et al. (2022), [hiperespectral de cáñamo](https://doi.org/10.3389/fpls.2021.810113).
- Bicakli et al. (2022), [detección con PlanetScope](https://doi.org/10.3390/agriculture12060842).



