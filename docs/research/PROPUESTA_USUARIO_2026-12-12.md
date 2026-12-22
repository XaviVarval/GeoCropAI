# GEOCROPAI — INVESTIGACIÓN Y DESARROLLO DE UN SISTEMA DE IDENTIFICACIÓN ESPECTRAL DE CANNABIS SATIVA

## 1. CONTEXTO GENERAL

Estamos retomando el desarrollo del proyecto GeoCropAI, una plataforma de inteligencia artificial originalmente desarrollada para identificar cultivos de cerezos mediante firmas espectrales obtenidas de imágenes satelitales.

**Repositorio GitHub:** https://github.com/XaviVarval/GeoCropAI

**Directorio local:** `D:\Fach\GeocropAI`

El proyecto debe evolucionar desde un sistema especializado en cerezos hacia una arquitectura de clasificación espectral multiespecie y multisensor, manteniendo las capacidades existentes.

La primera nueva línea de investigación estará orientada a estudiar la viabilidad de identificar Cannabis sativa mediante sus características espectrales en imágenes satelitales.

El proyecto tiene una finalidad científico-tecnológica de apoyo al análisis geoespacial y a la investigación mediante teledetección.

Nuestro objetivo no es simplemente entrenar un modelo, sino desarrollar una metodología científicamente validada, reproducible y técnicamente sólida.

---

## 2. OBJETIVO PRINCIPAL

Investigar, desarrollar y validar un sistema de inteligencia artificial capaz de identificar y discriminar espectralmente Cannabis sativa respecto de otras especies vegetales utilizando imágenes satelitales multiespectrales.

El sistema deberá:

1. Aprovechar bibliotecas científicas de firmas espectrales.
2. Comparar firmas de cannabis con las de otras especies vegetales.
3. Identificar características espectrales potencialmente discriminantes.
4. Adaptar la información espectral a diferentes sensores satelitales.
5. Entrenar y evaluar modelos supervisados de Machine Learning.
6. Procesar imágenes satelitales reales.
7. Generar mapas de clasificación e incertidumbre.
8. Evaluar las limitaciones y fiabilidad de los resultados.
9. Mantener compatibilidad con la arquitectura original de GeoCropAI.

No se debe asumir anticipadamente que Cannabis sativa posee una firma espectral única que permita identificarla inequívocamente. Esa será una de las principales hipótesis que deberemos investigar.

---

## 3. SITUACIÓN ACTUAL DE GEOCROPAI

El proyecto original fue desarrollado para identificar cerezos utilizando principalmente Random Forest y XGBoost.

En etapas anteriores desarrollamos componentes como:

- TrainingPipeline v2.
- InferenceEngine.
- OperationalPipeline.
- SpatialProcessingEngine.
- GeometryMetricsEngine.
- PolygonQualityEngine.
- PredictionVectorizerV2.
- ExportEngine.
- ReportingEngine.

Entre sus capacidades previamente desarrolladas se encuentran la predicción, procesamiento espacial, limpieza de máscaras, generación de polígonos, cálculo de métricas geométricas, evaluación de calidad, exportación GIS y generación de reportes.

Se debe auditar el repositorio para verificar qué componentes están realmente implementados y disponibles.

La nueva investigación deberá aprovechar las capacidades existentes, evitando reconstruir funcionalidades que ya están desarrolladas.

**Importante:** conservar los componentes originales y mantener la compatibilidad con la detección de cerezos.

---

## 4. BIBLIOTECAS ESPECTRALES DE CANNABIS DISPONIBLES

Hemos identificado y descargado dos bases de datos científicas.

### Dataset A — Colombia

Base de datos de reflectancia espectral de Cannabis sativa obtenida en condiciones controladas.

Características identificadas previamente:

- 800 firmas espectrales.
- 100 plantas.
- 4 variedades.
- Rango aproximado: 410–890 nm.
- 2.442 variables espectrales.
- Datos de mediciones de hojas.
- Reflectancias normalizadas.

Uno de los archivos utilizados es `db_aver_norm.csv`.

Debemos verificar la estructura original, los identificadores, los metadatos y el procedimiento de normalización.

### Dataset B — Matros et al. (2023)

Publicación: *Non-invasive assessment of cultivar and sex of Cannabis sativa L. by means of hyperspectral measurement.*

DOI: https://doi.org/10.1002/pei3.10116

Características del archivo analizado previamente:

- 720 firmas espectrales.
- 240 plantas identificadas.
- 8 variedades.
- Rango: 350–2.500 nm.
- 2.151 variables espectrales.
- Resolución espectral aproximada de 1 nm.
- Mediciones con ASD FieldSpec3 Hi-Res.
- Valores de reflectancia sin normalización aparente al máximo unitario.

El archivo se encuentra en el material suplementario de la publicación.

### Consideraciones importantes

Las dos bases reúnen 1.520 registros espectrales, pero no debemos interpretarlos como 1.520 muestras biológicas independientes.

Los datos provienen de distintas metodologías e instrumentos.

Antes de combinarlos, debemos estudiar:

- Calibración y unidades radiométricas.
- Normalización de reflectancia.
- Compatibilidad entre instrumentos.
- Longitudes de onda disponibles.
- Calidad de las mediciones.
- Valores anómalos.
- Condiciones de adquisición.
- Variedad y estado fenológico.
- Repeticiones sobre una misma planta.
- Posibles diferencias sistemáticas entre ambas bases.

No mezclar automáticamente los registros sin resolver estos aspectos.

Los archivos serán proporcionados en el entorno local del proyecto.

---

## 5. INCORPORACIÓN DE OTRAS ESPECIES VEGETALES

Dispongo de registros espectrales obtenidos durante investigaciones anteriores, incluyendo cerezos y otras especies presentes en huertos agrícolas.

Queremos aprovechar estos registros para construir una biblioteca espectral comparativa.

El propósito es investigar si las firmas de Cannabis sativa presentan diferencias estadísticamente significativas respecto de otras especies vegetales.

Para ello, debemos considerar que los registros podrían provenir de diferentes sensores o condiciones de observación.

Una diferencia espectral entre datasets no necesariamente representa una diferencia botánica.

Por lo tanto, la investigación deberá controlar los efectos de:

- Sensor e instrumento.
- Condiciones atmosféricas.
- Resolución espacial.
- Estado fenológico.
- Humedad.
- Suelo y sombras.
- Condiciones de iluminación.
- Diferencias entre reflectancia de hojas y del dosel vegetal.

Una prioridad fundamental será desarrollar un conjunto de muestras negativas representativo y comparable para entrenar y validar los clasificadores.

---

## 6. COMPATIBILIDAD CON DISTINTOS SATÉLITES

Una de las características fundamentales del sistema será su capacidad de trabajar con imágenes obtenidas por diferentes sensores.

Inicialmente consideraremos:

**FASat-Charlie**
- 4 bandas multiespectrales.
- Azul, verde, rojo y NIR.

**WorldView-2**
- 8 bandas multiespectrales VNIR.
- Incluye Coastal, Yellow, Red Edge y dos bandas NIR.

**WorldView-3**
- 8 bandas VNIR.
- Bandas SWIR cuando estén disponibles.

**Sentinel-2**
- Bandas del visible, Red Edge, NIR y SWIR.

Otros sensores podrán añadirse posteriormente.

### Problema técnico principal

Las bibliotecas científicas contienen cientos o miles de longitudes de onda, mientras que las imágenes satelitales contienen un número limitado de bandas.

Por ejemplo, no podemos aplicar directamente un modelo entrenado con 2.151 variables espectrales a una imagen de FASat-Charlie de cuatro bandas.

Necesitamos resolver la correspondencia entre los datos de entrenamiento y las observaciones del sensor.

### Solución que queremos investigar

Desarrollar un módulo independiente denominado provisionalmente:

**Spectral Harmonization Engine**

Este componente deberá:

1. Identificar el sensor y sus bandas.
2. Consultar sus funciones de respuesta espectral (SRF).
3. Remuestrear las firmas espectrales utilizando dichas funciones.
4. Gestionar longitudes de onda parcialmente cubiertas o ausentes.
5. Mantener un orden de variables consistente.
6. Validar unidades y procesamiento radiométrico.
7. Generar conjuntos de características compatibles con cada sensor.
8. Aplicar la misma transformación durante entrenamiento e inferencia.
9. Registrar la trazabilidad completa de las transformaciones.

El remuestreo espectral debe ser físicamente justificado, evitando sustituir las SRF reales por simples promedios cuando exista información instrumental más precisa.

No debemos asumir que la equivalencia espectral elimina las diferencias entre observaciones de laboratorio e imágenes satelitales.

---

## 7. INVESTIGACIÓN DE MACHINE LEARNING

Queremos aprovechar los algoritmos ya utilizados en GeoCropAI:

- Random Forest.
- XGBoost.

Se podrán estudiar otros clasificadores tradicionales cuando exista una justificación científica y resultados comparables.

### Experimentos previstos

**Experimento A:**

Caracterización y análisis estadístico de las firmas espectrales de cannabis.

**Experimento B:**

Comparación de las firmas de distintas variedades de Cannabis sativa.

**Experimento C:**

Separabilidad espectral entre cannabis y otras especies vegetales.

**Experimento D:**

Evaluación de diferentes subconjuntos de longitudes de onda.

**Experimento E:**

Entrenamiento utilizando firmas remuestreadas a las bandas de WorldView-2.

**Experimento F:**

Entrenamiento utilizando firmas remuestreadas a las bandas de WorldView-3.

**Experimento G:**

Evaluación de la información discriminante disponible en las cuatro bandas del FASat-Charlie.

**Experimento H:**

Evaluación de transferibilidad entre sensores y condiciones de adquisición.

Cada experimento deberá tener sus hipótesis, metodología, métricas y criterios de validación.

### Evaluación científica

Utilizar métricas como:

- Precision.
- Recall.
- F1-Score.
- Matriz de confusión.
- Balanced Accuracy.
- ROC-AUC y PR-AUC cuando corresponda.
- Análisis de falsos positivos y falsos negativos.
- Calibración e incertidumbre de las probabilidades.

Debemos evitar fugas de información entre entrenamiento y prueba.

Cuando varias firmas correspondan a una misma planta, sus mediciones no deben distribuirse arbitrariamente entre ambos conjuntos.

También debemos considerar validaciones independientes por variedad, fecha, sitio e instrumento, según la disponibilidad de datos.

No aceptar resultados artificialmente elevados provocados por registros correlacionados o diferencias entre datasets.

---

## 8. INVESTIGACIÓN DE UN POSIBLE ÍNDICE ESPECTRAL

Existe una línea de investigación adicional.

Queremos estudiar si es posible desarrollar una combinación matemática de bandas que permita discriminar mejor al cannabis de otras especies.

Provisionalmente podemos denominarlo:

**Cannabis Spectral Index (CSI)**

No debe asumirse que dicho índice existe o que necesariamente será viable.

El objetivo es evaluar si una combinación de bandas, razones espectrales, diferencias normalizadas u otras transformaciones ofrece un poder discriminante superior a los índices de vegetación convencionales.

El estudio debe comparar cualquier índice candidato con modelos supervisados y con métodos espectrales tradicionales.

Su utilidad deberá verificarse sobre otras especies y observaciones independientes, evitando sobreajuste a las bibliotecas originales.

---

## 9. INFERENCIA SOBRE IMÁGENES SATELITALES REALES

El objetivo final es poder cargar una imagen satelital y analizar la respuesta del modelo.

El sistema debe contar con una secuencia reproducible:

**Imagen satelital → Identificación de sensor → Validación de bandas → Preprocesamiento radiométrico → Armonización de características → Inferencia → Resultados georreferenciados.**

Requisitos:

- Reconocer los metadatos del sensor.
- Verificar bandas y su orden.
- Validar que la imagen tenga las variables esperadas por el modelo.
- Aplicar exactamente el preprocesamiento utilizado en entrenamiento.
- Mantener coherencia radiométrica.
- Gestionar píxeles inválidos.
- Procesar imágenes de grandes dimensiones por bloques cuando corresponda.
- Generar mapas de probabilidades e incertidumbre.
- Mantener la georreferenciación de los resultados.
- Aprovechar los módulos GIS existentes en GeoCropAI.

El modelo no deberá ejecutar inferencias sobre sensores incompatibles o entradas que incumplan su contrato espectral.

La detección resultante deberá tratarse como una hipótesis de clasificación sujeta a validación, no como una identificación botánica concluyente.

---

## 10. PRINCIPAL DESAFÍO CIENTÍFICO

Debemos prestar especial atención a la diferencia entre los datos de laboratorio y las observaciones satelitales.

Las bibliotecas espectrales representan mediciones relativamente controladas sobre hojas.

En cambio, una imagen satelital registra una mezcla de:

- Vegetación.
- Suelo.
- Sombras.
- Humedad.
- Geometría de observación.
- Condiciones atmosféricas.
- Variabilidad espacial y fenológica.

Un modelo que clasifique correctamente firmas de laboratorio no necesariamente funcionará sobre una imagen real.

Por lo tanto, es imprescindible diseñar una estrategia de validación con muestras georreferenciadas y verificadas.

No considerar un modelo operacional hasta demostrar su capacidad de generalización fuera de las bibliotecas utilizadas para entrenarlo.

---

## 11. ARQUITECTURA DE SOFTWARE PROPUESTA

Queremos evolucionar GeoCropAI de manera modular.

Investigar la conveniencia de incorporar los siguientes componentes:

**SpectralLibraryManager**

Administración de bibliotecas espectrales, especies, metadatos y trazabilidad.

**SpectralQualityEngine**

Validación y control de calidad de firmas.

**SpectralHarmonizationEngine**

Correspondencia entre bibliotecas y sensores satelitales.

**SpectralAnalysisEngine**

Estadística, visualización, separabilidad y selección de características.

**SpeciesTrainingEngine**

Entrenamiento y evaluación de clasificadores por especie y sensor.

**MultiSensorInferenceEngine**

Aplicación de modelos compatibles sobre imágenes satelitales reales.

**ExperimentRegistry**

Registro de datasets, configuraciones, versiones, resultados y experimentos.

Estos nombres son propuestas conceptuales.

Antes de implementarlos, revisar si sus responsabilidades ya están cubiertas por componentes existentes de GeoCropAI.

No duplicar funcionalidades innecesariamente.

La arquitectura debe permitir incorporar otras especies vegetales en el futuro.

---

## 12. METODOLOGÍA DE DESARROLLO

Trabajaremos de forma incremental, rigurosa y reproducible.

**Fase 0 — Recuperación y auditoría**

- Verificar repositorio local y remoto.
- Identificar arquitectura actual.
- Inspeccionar código, pruebas y documentación.
- Determinar el estado funcional del sistema.
- Establecer el baseline real.

**Fase 1 — Gestión de bibliotecas espectrales**

- Inspeccionar los dos datasets.
- Verificar metadatos y estructura.
- Diseñar formato interno común.
- Implementar trazabilidad y controles de calidad.

**Fase 2 — Caracterización espectral**

- Visualizar firmas.
- Analizar variabilidad.
- Evaluar las diferentes variedades.
- Identificar limitaciones de los datos.

**Fase 3 — Armonización multisensor**

- Investigar y obtener las SRF oficiales.
- Evaluar compatibilidad espectral.
- Diseñar y validar el remuestreo.
- Construir conjuntos de características por sensor.

**Fase 4 — Separabilidad entre especies**

- Incorporar los registros de otras especies.
- Validar comparabilidad de las fuentes.
- Evaluar diferencias espectrales.
- Definir las clases y el esquema de experimentación.

**Fase 5 — Entrenamiento experimental**

- Reutilizar los algoritmos existentes.
- Entrenar y comparar modelos.
- Validar resultados con particiones independientes.
- Documentar limitaciones y errores.

**Fase 6 — Evaluación sobre imágenes reales**

- Comprobar compatibilidad radiométrica.
- Aplicar modelos en imágenes.
- Analizar resultados y falsas detecciones.
- Validar con observaciones independientes.

**Fase 7 — Integración operacional**

Solo cuando existan evidencias suficientes:

- Integrar las capacidades validadas en GeoCropAI.
- Reutilizar la vectorización y exportación GIS.
- Mantener la compatibilidad con los cultivos originales.
- Documentar y probar la implementación.

---

## 13. REGLAS DE TRABAJO

1. No desarrollar componentes nuevos antes de revisar el código existente.
2. No modificar ni eliminar las funcionalidades originales de cerezos.
3. Mantener los experimentos separados del entorno operacional.
4. No modificar los datasets originales.
5. Priorizar soluciones científicamente justificadas.
6. No inventar resultados ni métricas.
7. Verificar siempre la procedencia y calidad de los datos.
8. Utilizar pruebas automatizadas.
9. Documentar decisiones y resultados.
10. No crear commits ni ejecutar push sin autorización.
11. No asumir que un modelo entrenado funcionará con cualquier sensor.
12. Ante limitaciones científicas importantes, explicarlas y proponer alternativas.
13. Trabajar por etapas y validar cada una antes de avanzar.

---

## 14. INSTRUCCIONES PARA COMENZAR

Antes de escribir código nuevo:

1. Examina el repositorio GeoCropAI.
2. Identifica todos los componentes existentes relevantes.
3. Evalúa qué capacidades podemos reutilizar.
4. Identifica limitaciones técnicas y científicas.
5. Propón la arquitectura de investigación más apropiada.
6. Establece un plan de implementación dividido en etapas.
7. Define qué información adicional necesitaremos y qué pruebas demostrarán que el enfoque es viable.

No comiences todavía el entrenamiento ni realices modificaciones estructurales.

Primero quiero una evaluación técnica del estado actual y un plan científico y tecnológico de desarrollo.

**OBJETIVO FINAL:**

Convertir GeoCropAI en un sistema de investigación y clasificación espectral multiespecie y multisensor, científicamente validado, reproducible y preparado para trabajar con imágenes satelitales reales.

La identificación de Cannabis sativa será nuestra primera nueva línea de investigación, aprovechando los conocimientos y componentes desarrollados anteriormente para la detección de cerezos.
