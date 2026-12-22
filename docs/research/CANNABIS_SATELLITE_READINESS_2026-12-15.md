# Cannabis desde satélite: estado verificable y ruta de validación

## Resultado disponible

Se creó `src/spectral/srf.py`, dominio independiente del cerezo. Integra una firma de reflectancia calibrada con una curva de respuesta espectral (SRF) numérica, calcula la masa de respuesta cubierta y rechaza bandas incompletas. Usa el eje nativo en nm, interpola sin extrapolar y no recorta valores. Tres pruebas de señal constante, soporte truncado y eje inválido pasan. El umbral 0,99 es un valor técnico provisional, no criterio científico aprobado.

La biblioteca Matros tiene reflectancia calibrada, 720 firmas foliares y 240 grupos de planta. Colombia tiene 800 firmas y 100 grupos. El artículo original confirma normalización por escalado lineal, pero no da ecuación ni parámetros para invertirla: las 800 filas alcanzan máximo 1 y 133 incluyen valores negativos. Ver [evidencia de normalización](COLOMBIA_NORMALIZATION_EVIDENCE_2026-12-15.md). No se admite Colombia como reflectancia absoluta para simular bandas. El CSV GEE contiene 19 especies comparadoras más cerezo, sin Cannabis: 53.363 filas de 3.139 parcelas, 17 muestras por parcela. Sus 60 variables son 35 bandas ópticas, 15 índices temporales y 10 variables radar. El generador local emplea `COPERNICUS/S2_SR_HARMONIZED` para las bandas ópticas. Estas variables no son un espectro foliar ni una imagen Cannabis etiquetada.

## Contrato experimental mínimo

1. **SRF de Sentinel-2 aplicable a las escenas 2024–2025.** El trabajo GEE completado tiene `reference_year=2024` y ventanas desde junio de 2024 a abril de 2025; `feature_suffix=23` sólo nombra columnas. Obtener las curvas S2A/S2B/S2C correspondientes a esas escenas y comprobar versión de producto/procesamiento. Una consulta de la colección actual halló escenas candidatas S2C en verano y otoño de 2025. La SRF v4.0 de 2024 es una referencia exploratoria razonable; v5.0 de 2026 no debe adoptarse automáticamente. Registrar archivo, URL, fecha, licencia, hash y unidades. Las SRF WorldView-2, WorldView-3 y FASat-Charlie se versionan por separado; no sustituyen la SRF Sentinel-2 del CSV GEE.
2. **Simulación foliar.** Aplicar SRF aprobadas sólo a Matros por ahora; reportar cobertura por banda/firma y rechazos. Guardar resultado derivado con hash de fuente, perfil, receta y código. No fabricar NDVI temporal o radar desde la firma de una hoja.
3. **Referencias satelitales Cannabis.** Conseguir parcelas o puntos Cannabis con identidad botánica, fecha, geometría, permiso y correspondencia a escena. Registrar negativos de especies comparables en la misma campaña/sensor/producto. Sin positivos Cannabis en imagen no puede medirse sensibilidad, especificidad ni probabilidad de detección Cannabis desde satélite.
4. **Evaluación protegida.** Separar train/validation/test por planta en bibliotecas foliares y por parcela y, si es posible, sitio/campaña en imagen. Congelar un conjunto externo antes de ajustar bandas/umbral. Reportar métricas por especie, dominio y cobertura de abstención; las especies con 1–7 parcelas del CSV GEE no sustentan una evaluación independiente estable.
5. **Puente hoja–dosel–píxel.** Medir/calibrar reflectancia de superficie y mezcla de dosel/suelo; comparar firmas simuladas con parcelas Cannabis observadas y controles del mismo dominio. Si se pretende usar WorldView o FASat, obtener imágenes y validación separadas.

## Puerta de decisión

**Estado: preparación técnica, detección satelital no validada.** El módulo de integración permite ejecutar P3 cuando las SRF queden fijadas. No se entrena un modelo Cannabis frente a las otras especies ni se integra en Studio hasta reunir positivos Cannabis en imagen y negativos comparables, completar el puente radiométrico y pasar la evaluación externa. El dataset multiespecie es útil para controles y confusores, no como prueba de separación Cannabis.

**Avance 2026-12-15:** se fijó SRF Sentinel-2 v4.0 como fuente exploratoria y se simuló Matros en siete bandas; la comparación con 15 especies foliares de Montesinho está en [primer resultado cuantitativo](RESULTADO_EXPLORATORIO_S2_CANNABIS_MONTESINHO_2026-12-15.md). La SRF y procedencia exactas de cada escena 2024–2025, y la validación hoja→imagen, siguen pendientes. El compositor GEE toma medianas de escenas y el CSV no guarda `SPACECRAFT_NAME`, `PRODUCT_ID` ni `PROCESSING_BASELINE` por muestra.

## Referencias de SRF

- [Copernicus: actualización SRF v5.0 (2026)](https://sentinels.copernicus.eu/-/sentinel-2-spectral-response-functions-update).
- [Copernicus: actualización SRF v3.1](https://sentinels.copernicus.eu/web/sentinel/-/minor-updates-of-the-sentinel-2a-and-sentinel-2b-spectral-response-functions).
- [SentiWiki: biblioteca de documentos Sentinel-2](https://sentiwiki.copernicus.eu/web/s2-documents).
