# GeoCropAI — plan científico y tecnológico v1

Fecha de propuesta: 2026-12-12. **Estado: la ejecución de investigación fue autorizada posteriormente y avanza por fases.** El estado vigente está en [PROJECT_STATUS.md](../PROJECT_STATUS.md); este documento conserva el diseño aprobado.

Este documento convierte la [propuesta del usuario](PROPUESTA_USUARIO_2026-12-12.md) y el [plan inicial v0](PLAN_INICIAL_V0.md) en trabajo verificable. Se acompaña de `REVISION_CRITICA.md`. La autorización posterior cubre la investigación por etapas; no autoriza integrar modelos al flujo de cerezo ni desplegarlos operacionalmente.

## 1. Qué debe demostrar el proyecto

La pregunta principal es: **¿bajo qué condiciones, sensores y unidades de observación puede discriminarse Cannabis sativa de alternativas vegetales plausibles con un error útil y cuantificado?** La salida esperada es evidencia de viabilidad y sus límites; una decisión fundamentada de no continuar también cumple la etapa científica.

Separar tres afirmaciones que necesitan evidencia distinta:

1. **Hoja:** separabilidad entre especies en mediciones comparables e individuos independientes.
2. **Bandas simuladas:** conservación de información tras integrar las firmas con SRF y declarar cobertura/supuestos radiométricos.
3. **Imagen real:** generalización en otros lugares/fechas, con referencia georreferenciada e incertidumbre. Sólo esta evidencia puede sustentar una integración operacional dentro de un dominio definido.

La clasificación de variedades o sexo dentro de Cannabis es una tarea auxiliar; su éxito no demuestra discriminación de especie. El estudio de Matros trata rasgos dentro de Cannabis, con mediciones foliares; no valida detección satelital multiespecie. [Artículo de Matros et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC10564378/).

## 2. Punto de partida y límite de esta evaluación

Checkout revisado: `D:\Fach\GeocropAI\GeoCropAI`, rama `main`, HEAD `9b1d342`, remoto `https://github.com/XaviVarval/GeoCropAI`. Hay modificaciones locales y archivos sin seguimiento: la referencia reproducible futura deberá incluir el árbol de trabajo mediante un manifiesto, además del commit. No se asume sincronización con GitHub; no se hizo fetch/pull.

Se consultó Graphify (5.386 nodos, 13.476 relaciones) y se leyeron fuentes localizadas para comprobar contratos. Esto constituye una revisión estática focalizada, no una nueva certificación funcional. Los reportes de pruebas y salud de noviembre son evidencia histórica; deben repetirse las comprobaciones pertinentes al comenzar la ejecución acordada.

| Capacidad | Evidencia actual | Decisión de planificación |
| --- | --- | --- |
| Entrenamiento CLI | `src/training_pipeline.py:59`, clase `TrainingPipeline`, denominada v2 en el flujo | Reutilizar orquestación y componentes; no crear un segundo framework |
| Partición del CLI | `src/dataset_loader.py:188`, `train_test_split` estratificado por etiqueta | No usar ese reparto por filas para evaluación con medidas repetidas; diseñar particiones agrupadas en investigación |
| Seguimiento | `src/experiment_tracker.py:94`, `src/model_registry.py:75`; MLflow documentado | Extender trazabilidad existente antes de proponer `ExperimentRegistry` nuevo |
| Contratos de modelos | `src/models/portable.py:29` y `src/data/gee_common.py:28`: cerezo 50 variables y Sentinel-2/Sentinel-1 60 | Conservar ambos. Crear perfiles espectrales nuevos sólo cuando se apruebe integración |
| Clases y raster | `src/models/portable.py`, `src/models/multiclass_raster.py`, `src/inference_engine.py` | Hay soporte multiclase y validación de features; auditar su alcance antes de reutilizarlo |
| GIS | `OperationalPipeline`, `PredictionVectorizerV2`, motores espaciales, métricas, calidad, exportación y reportes en `src/` | Reutilizar después de verificar semántica de clases, nodata, CRS y probabilidades |
| Copias históricas/vendor | `legacy/`, `geocropai_vendor/` | Mapear consumidores; no asumir que modificar `src/` actualiza sus copias |

El inventario de archivos confirma dos CSV, un README y el suplemento Matros. Los conteos del documento son **informados**, no resultados de una auditoría numérica de esta sesión: Colombia 800 registros/100 plantas; Matros 720/240; en total 1.520 registros nominales. No sumar individuos como si representaran una población única comparable.

El README local de Colombia describe IDs por variedad, hojas y etapas fenológicas; informa normalización, pero no su fórmula. Este punto bloquea afirmar reflectancia absoluta o equivalencia radiométrica con satélite. La procedencia, los conteos y las unidades de ambos CSV se verificarán en P1.

### Uso conjunto de las dos bibliotecas

La respuesta es: **sí, formarán una biblioteca maestra del módulo espectral, pero no se concatenarán al inicio como si todas sus columnas fueran mediciones equivalentes**. La unificación será primero lógica y trazable: un catálogo común con cada muestra, su fuente y sus metadatos, mientras los CSV originales permanecen intactos.

La estandarización tendrá estos niveles:

| Nivel | Decisión |
| --- | --- |
| Esquema y metadatos | Sí: mismos nombres/tipos para identificador de muestra, especie, fuente, planta, variedad, fenología, hoja, repetición, instrumento, fecha, longitud de onda, valor, unidad, calibración y preprocesamiento. Los IDs de planta llevarán prefijo de fuente para evitar colisiones. |
| Eje de longitud de onda | Registrar en nm y conservar los ejes nativos. Para comparar curvas se elegirá una grilla común dentro de 410–890 nm, sin aparentar una resolución superior a la fuente más gruesa. Esta alineación numérica no iguala por sí sola la respuesta instrumental. Para simular una banda se integrará cada fuente nativa contra la SRF correspondiente y se cuantificará cobertura/incertidumbre. |
| Valores originales | No normalizarlos juntos ni sobrescribirlos. Guardar checksum y procedencia de cada fila/medición. |
| Escala radiométrica | Esperar a P1 para conocer unidades y procesos. El README de Colombia informa normalización, pero no su fórmula; por ahora no equiparar esos valores con reflectancia absoluta de Matros. |
| Variables para modelos | Generar perfiles derivados por sensor y pregunta. Si el algoritmo requiere escalado estadístico, ajustar sus parámetros sólo dentro de cada fold de entrenamiento. |

El catálogo conservará la identidad de origen como metadato, no como predictor. Se analizará cada fuente por separado, luego el soporte que ambas comparten y, sólo si las unidades/protocolos lo permiten, una evaluación combinada con resultados estratificados por fuente.

El solapamiento espectral informado es 410–890 nm: será la base para comparar de manera justa la señal que ambas bibliotecas observan. Matros conserva datos hasta 2500 nm, que podrán aportar bandas SWIR en un análisis separado; Colombia no se extrapolará a ese rango. Los perfiles de sensor y sus SRF decidirán las variables derivadas válidas.

Ambas bibliotecas son de Cannabis. Unidas aportan diversidad de positivos, pero **no bastan para entrenar ni validar Cannabis frente a otras especies**: esa pregunta requiere negativos vegetales comparables. Una evaluación entrenando con Colombia y comprobando Matros sólo mide consistencia de los positivos entre fuentes; no demuestra clasificación interespecie.

## 3. Alcance propuesto para acordar

**Primer resultado:** informe de viabilidad de datos y diseño experimental reproducible. **Primer piloto:** una tarea binaria Cannabis/resto, conservando las etiquetas de cada especie negativa para medir errores por especie. La arquitectura debe permitir multiclase; no hace falta exigir todos los sensores y especies en la primera entrega.

Candidatos: FASat-Charlie, WorldView-2, WorldView-3 y Sentinel-2. El sensor piloto se elegirá por disponibilidad conjunta de imagen, SRF, producto radiométrico y verdad de terreno; no por el número de bandas. Sentinel-2 es candidato por la integración existente, pero su utilidad espacial debe demostrarse para la unidad y tamaño de objetivo acordados.

CSI queda como hipótesis exploratoria, sin compromiso de producir un índice. YOLO/U-Net se estudian después si existen imágenes, anotaciones y un problema espacial que lo justifique. Ninguno de estos componentes reemplaza la necesidad de referencias independientes.

## 4. Fases, entregables y puertas de decisión

Las fases organizan la ejecución de la investigación por etapas. El usuario autorizó avanzar con el trabajo; cada puerta requiere evidencia suficiente y esa autorización no implica integrar ni desplegar el modelo operacionalmente.

| Fase | Trabajo y dependencia | Entregable verificable | Puerta para avanzar |
| --- | --- | --- | --- |
| **P0. Acuerdo de investigación** | Precisar región, época, unidad (píxel/parcela), uso previsto, gobernanza de ubicaciones, errores tolerables y recursos | Ficha de alcance y decisiones D1–D5 | Usuario confirma alcance, permisos y primer tramo |
| **P1. Evidencia y factibilidad** | A partir de P0: reconciliar baseline, auditar originales/metadatos, revisión bibliográfica dirigida y censo de negativos, imágenes y referencias. Inventario científico y técnico pueden avanzar en paralelo | Manifiesto con hashes, diccionario, catálogo de recursos, bibliografía crítica, informe baseline y matriz especie×fuente×instrumento×sitio | IDs trazables; derechos/procedencia y permisos documentados; conocer qué comparación es identificable. Si faltan negativos comparables, limitarse a caracterización y diseñar adquisición |
| **P2. Protocolo y calidad** | Con datos admitidos en P1: criterios de exclusión, duplicados, agrupación, particiones protegidas y metadatos de normalización | Protocolo versionado, manifiesto de grupos/splits y bitácora QC | Repeticiones sin cruces, transformaciones justificadas; si no hay IDs fiables, reducir conclusiones o conseguir metadatos |
| **P3. Viabilidad por sensor** | Con P1 y reglas de P2: conseguir SRF/versiones, medir cobertura, ruido y diferencias radiométricas | Matriz biblioteca×banda×sensor; especificación del contrato y pruebas futuras de remuestreo | Perfiles con soporte y unidades suficientes; bandas no cubiertas rechazadas. No inferir en un sensor cuya correspondencia no pueda justificarse |
| **P4. Evidencia foliar y bandas** | P2 y, para bandas, P3; exige negativos comparables | Experimentos A–G, controles de confusión, RF/XGBoost y CSI opcional; informe con intervalos | Mejora sobre controles y baselines bajo particiones válidas. Si especie y fuente están confundidas, no atribuir la separación a botánica |
| **P5. Puente hoja–dosel–imagen** | Su diseño empieza en P1; su ejecución usa P3/P4 y referencias de campo | Protocolo de adquisición/pareamiento, análisis de mezcla, ensayo controlado de transferencia | Datos positivos y negativos comparables en imagen; correspondencia de fecha/localización y calidad radiométrica suficiente. Una simulación no sustituye la validación real |
| **P6. Evaluación externa protegida** | Candidato congelado, P5 y conjunto externo reservado desde P2 | Métricas por dominio, calibración, errores espaciales, coste y cobertura de abstención | Cumplir criterios acordados antes de abrir el test; si se usa el test para mejorar el modelo, pasa a desarrollo y se necesita otro test externo |
| **P7. Integración y reproducibilidad** | Sólo tras P6 y decisión del usuario | Adaptadores mínimos, perfiles versionados, regresión de cerezo, entorno reproducible y manual | Compatibilidad verificada y límites visibles; despliegue acordado por separado |

La caracterización de variedades puede continuar como estudio auxiliar si no hay negativos, pero no desbloquea por sí sola P4 interespecie. Si no hay imágenes/referencias externas, el proyecto puede terminar válidamente en viabilidad espectral y no declararse operacional.

### Dependencias

```mermaid
flowchart LR
 P0[Acuerdo] --> P1[Baseline y recursos]
 P1 --> P2[Calidad y protocolo]
 P1 --> F[Diseño de referencias de campo]
 P2 --> P3[Perfiles de sensor]
 P2 --> A[Caracterización foliar]
 P3 --> P4[Comparación por sensor]
 A --> P4
 N[Negativos comparables] --> P4
 P1 --> N
 F --> P5[Puente a imagen]
 P4 --> P5
 P5 --> P6[Evaluación externa]
 P6 --> P7[Integración acordada]
```

Cada paquete futuro tendrá responsable, entradas, hipótesis, presupuesto de pruebas, evidencia de salida y decisión continuar/replantear/detener. Roles propuestos: usuario como responsable de objetivos/recursos; responsable científico para protocolo y conclusiones; responsable técnico para ejecución reproducible; revisor para liberar el test. Una persona puede ocupar varios roles, pero la selección del modelo debe quedar cerrada antes de la evaluación externa.

## 5. Contrato de datos y armonización: diseño, no implementación

La unidad primaria será la planta en los ensayos foliares y la unidad espacial acordada en imágenes. Un identificador debe incluir el ámbito real de unicidad: fuente, ensayo/sitio, variedad cuando corresponda y planta. Registrar hoja, repetición, fecha, instrumento, geometría, fenología, tratamiento, especie, nivel de producto y calidad de etiqueta. El total de espectros nunca sustituye el número de grupos independientes.

Mantener originales inmutables y derivados trazables. Investigar si Colombia normaliza por máximo u otro factor y si esos factores/raw existen. Si se perdió escala, el carril inicial será comparación de forma espectral bajo transformaciones compatibles; no recuperar reflectancia absoluta mediante un factor inventado. Mantener fuentes separadas hasta demostrar comparabilidad.

Para cada banda registrar procedencia, versión y unidad de la SRF, soporte espectral y fracción cubierta:

`cobertura_b = integral(SRF_b sobre longitudes observadas válidas) / integral(SRF_b sobre soporte completo)`.

El umbral aceptable se fijará antes del experimento y se someterá a sensibilidad; no adoptar un porcentaje universal sin justificarlo. No rellenar SWIR ausente ni recortar una banda parcialmente cubierta y seguir llamándola equivalente a la original. Los promedios rectangulares o SRF digitalizadas, si se exploran, se etiquetarán como aproximaciones y no habilitarán inferencia operacional.

La integración espectral ponderada debe declarar si opera sobre reflectancia/radiancia y cómo trata irradiancia y la respuesta instrumental. La simulación básica de bandas no es por sí misma un modelo de atmósfera o dosel. Para imágenes, distinguir DN, radiancia, TOA y reflectancia de superficie; documentar su preprocesamiento y geometría. También controlar resolución/PSF, registro entre bandas y pansharpening: detalle espacial aparente no garantiza fidelidad espectral.

**Cada módulo espectral tendrá contratos propios.** Una firma hiperespectral se integra con la SRF para simular bandas. Una imagen de ese sensor ya contiene bandas: validar/calibrar su producto, no volver a convolucionarlo como si fuera un espectro continuo. Las transformaciones aprendidas posteriores (selección, escalado, etc.) sí se ajustan sólo con entrenamiento y se aplican de manera idéntica. No se adaptará una firma foliar al contrato de features del cerezo.

El contrato futuro debe incluir sensor/plataforma, versión/hash de SRF, bandas ordenadas, unidades, producto radiométrico, soporte espacial y temporal, política nodata, transformaciones, etiqueta positiva/clases, dominio de validez y versión del modelo. Los stacks de cerezo de 50/60 variables incorporan temporalidad y otros atributos; una firma de una fecha no produce esos stacks.

ESA publica SRF versionadas: la versión del perfil debe persistir con el experimento. [Fuente oficial Sentinel-2](https://sentinels.copernicus.eu/-/sentinel-2-spectral-response-functions-update). La nota técnica [Radiometric Use of WorldView-3](https://csda-maxar-pdfs.s3.amazonaws.com/Radiometric_Use_of_WorldView-3_v1.pdf) es una fuente a incorporar a la auditoría instrumental; no se han extraído aquí tablas SRF. Para FASat-Charlie y WorldView-2 queda pendiente localizar y validar las curvas oficiales y los productos disponibles.

## 6. Experimentos y controles

| Experimento del documento | Hipótesis y comparación | Resultado requerido |
| --- | --- | --- |
| A. Caracterización | Variación por planta, hoja, etapa, fuente y tratamiento | Distribuciones y anomalías por grupo, sin clasificación interespecie |
| B. Variedades | Hay señal intraespecie que generaliza a plantas nuevas | Validación por planta y análisis de tratamientos; tarea auxiliar |
| C. Especies | La separación persiste al controlar origen/instrumento | Negativos comparables, errores por especie, prueba de explicación por fuente |
| D. Longitudes | Un subconjunto aporta utilidad sin sobreajuste | Selección dentro de folds, estabilidad y comparación con espectro disponible completo |
| E/F/G. WV2/WV3/FASat | Las bandas soportadas retienen señal útil | Mismos grupos de evaluación; perfiles propios y común comparable; sensibilidad a ruido/cobertura |
| Extensión Sentinel-2 | Viabilidad bajo el producto y resolución de interés | Perfil independiente, sin reutilizar por nombre el contrato temporal de cerezo |
| H. Transferencia | El rendimiento persiste fuera del dominio de desarrollo | Evaluación por fuente, sitio, fecha o instrumento; sin confundir transferencia con cambio de etiquetas |
| CSI opcional | Un índice simple añade utilidad frente a baselines | Búsqueda limitada a desarrollo, comparación con índices convencionales compatibles y RF/XGBoost; validación independiente |

La matriz especie×dominio debe permitir distinguir especie de procedencia. Si todas las firmas de Cannabis provienen de un instrumento y todos los negativos de otro, un buen clasificador puede identificar el instrumento. Reescalar, normalizar o aplicar corrección de lote no resuelve por sí solo esa falta de diseño cruzado. Solicitar mediciones comparables antes de aceptar la hipótesis botánica. Un clasificador de fuente y permutaciones respetando grupos serán diagnósticos, nunca una prueba suficiente de ausencia de confusión.

Baselines propuestos: clasificador trivial/prior, modelo lineal regularizado y método espectral simple cuando las unidades lo permitan, junto con RF y XGBoost. Reservar hiperparámetros, selección espectral, CSI, umbral y calibración a validación interna agrupada. Usar validación anidada si el tamaño de grupos lo sostiene; elegir número de folds después de P1 y documentar clases ausentes. La comparación entre sensores usará los mismos grupos donde sea posible y distinguirá cobertura común de capacidad total de cada sensor.

## 7. Criterios y tamaño de validación

Antes de ver resultados, acordar métrica primaria, mínimo de utilidad y coste de errores. Para detección poco frecuente, combinar recall con precision y falsos avisos por unidad de área/parcela; acompañar PR-AUC de la prevalencia de evaluación. ROC-AUC y balanced accuracy serán complementarias, no una autorización aislada de uso. Reportar rendimiento por especie negativa, lugar, fecha y sensor, con soporte muestral.

No fijar un umbral numérico de éxito arbitrario ahora. P0/P2 deben definir: recall mínimo a un máximo de falsos avisos, intervalo aceptable, unidad de cómputo y prevalencia objetivo. Diseñar el tamaño de muestra para precisión de esos intervalos y número de grupos externos; miles de píxeles de una parcela no son miles de ensayos independientes. Si la evaluación enriquece artificialmente positivos, distinguir métricas observadas de estimaciones ajustadas al despliegue.

Repetir/resamplear a nivel de planta, parcela o sitio según diseño; ajustar correlación espacial y evitar que parches vecinos aparezcan en desarrollo y test. No bootstrappear píxeles como si fueran independientes. Documentar buffer espacial cuando proceda y su elección por escala/correlación. El bloqueo debe corresponder al tipo de generalización y a la dependencia observada; bloquear sin revisar la cobertura de dominios también puede producir extrapolación. Referencia metodológica inicial: [Roberts et al. (2017)](https://doi.org/10.1111/ecog.02881).

Separar incertidumbre de muestreo, calibración de probabilidades y detección fuera de dominio. Evaluar Brier/log-loss, curvas de fiabilidad y cobertura/riesgo de la abstención donde sean estimables. No presentar la dispersión de árboles como incertidumbre total. Definir entradas rechazadas por contrato y resultados indeterminados por evidencia insuficiente.

La salida real se evalúa tanto antes como después de limpieza/vectorización. Cambiar área mínima, umbral o morfología con el test externo produciría fuga. Congelar también ese posprocesamiento; reportar errores a nivel de píxel y de objeto/parcela sólo si hay referencia apropiada.

La cohorte externa debe representar la generalización elegida en P0. Definir su jerarquía de independencia (planta/hoja/adquisición o sitio/parcela/fecha), verificar ambas clases y obtener la referencia botánica sin conocer las predicciones. Fijar tolerancias de fecha, geolocalización y etiquetado antes de medir rendimiento. Un sitio distinto no basta si comparte otras unidades que invalidan el objetivo de generalización.

Regla de decisión propuesta, con valores aún por acordar: límite inferior del intervalo de recall ≥ mínimo requerido y límite superior de falsos avisos ≤ máximo tolerable, además de mejora útil respecto del baseline. **No aprobar integración** si falla un criterio. Distinguir: (a) candidato rechazado bajo el dominio probado, (b) resultado inconcluso por falta de datos/precisión, (c) hipótesis concreta sin apoyo bajo el diseño ensayado. Ninguno autoriza concluir que toda detección espectral es imposible.

## 8. Módulo espectral separado dentro de GeoCropAI

El destino arquitectónico es un módulo autónomo dentro de GeoCropAI, con responsabilidad, contratos, datos y rutas de ejecución propios. La separación es de dominio y de dependencias; puede compartir la aplicación y servicios de infraestructura, pero no depender de la lógica específica del cerezo. Nuevos contratos son esperados cuando describan correctamente firmas, sensores y modelos espectrales.

| Responsabilidad | Tratamiento dentro del módulo |
| --- | --- |
| Biblioteca espectral | Contratos nuevos para catálogo, muestra y medición; IDs, fuente, unidades, calibración y versiones explícitos |
| Calidad espectral | Validación de rangos, unidades, cobertura, valores y exclusiones con trazabilidad |
| Armonización | Perfiles de sensor y recetas versionadas de SRF, cobertura y transformación |
| Análisis y entrenamiento | Pipeline espectral propio con particiones agrupadas y manifests de experimento |
| Inferencia multisensor | Contrato de entrada/salida espectral propio; validar primero, y conectar GIS mediante adaptador cuando corresponda |
| Experimentos | Registro propio o adaptador fino a MLflow; conserva splits, hashes, fuente, perfil de sensor y resultados |

Contratos candidatos para diseñar en P2: manifiesto de biblioteca, muestra/planta, medición espectral, perfil de sensor, receta de armonización, especificación de experimento y manifiesto de modelo. Sus campos y versiones se decidirán con los datos auditados; esta lista no es una decisión de API final.

El código del módulo se planifica como dominio separado en `src/spectral/`, con pruebas propias; los análisis exploratorios y resultados permanecerán en `experiments/spectral/`. El módulo no altera ni reemplaza las rutas del cerezo. Los motores GIS, almacenamiento y tracking existentes se pueden conectar mediante interfaces/adaptadores acotados después de comprobar que sus contratos encajan. Los perfiles y clases del cerezo (50/60 variables) no se importan como contratos espectrales.

Docker podrá ejecutar este módulo como servicio o superficie independiente dentro del sistema, según P0/P2. La decisión se toma al conocer uso, dependencias y requisitos; el contenedor no demuestra validez científica. La integración visible para usuarios sigue detrás de la puerta P7.

## 9. Gestión del trabajo y reproducibilidad

Tras acordar el primer tramo, convertir cada fase en tareas pequeñas con estas entradas mínimas: pregunta, datos/hash, dominio, componentes a reutilizar, configuración, pruebas previstas, criterio de salida y ruta de evidencia. Capturar semillas, versiones del código y árbol local, dependencias, filtros, orden de features, particiones, SRF, decisiones de exclusión y costes.

Verificaciones futuras propuestas, aún no ejecutadas: conteos/IDs y hashes; pruebas analíticas de integración espectral (señal constante, respuesta sintética, unidades y cobertura); ausencia de grupos compartidos; exclusión de metadatos que revelan etiquetas; invariancia al orden accidental de columnas mediante contrato; rechazo de sensor/unidades incompatibles; nodata/CRS/bordes de bloques; regresión de cerezo y de GIS. No escribir tests que sólo reproduzcan la implementación.

No fijar calendario cerrado hasta conocer disponibilidad de negativos e imágenes. El primer tramo sugerido para aprobar comprende P1 y el diseño de P2/P3, con límite de esfuerzo acordado. Las adquisiciones de campo/imágenes son dependencias externas y deben tener responsable y fecha antes de programar P5/P6.

## 10. Decisiones para nuestra revisión conjunta

| ID | Decisión | Propuesta inicial para discutir |
| --- | --- | --- |
| D1 | Primer resultado y alcance | Informe de viabilidad; luego un piloto binario conservando etiquetas negativas, antes de multisensor completo |
| D2 | Unidad, región y época | Acordar parcela o píxel, área de estudio, ventana temporal y tamaño de objetivos |
| D3 | Datos y sensor piloto | Elegir según negativos comparables, imágenes, referencias y SRF realmente disponibles |
| D4 | Utilidad y errores | Acordar recall, falsos avisos, incertidumbre y esfuerzo de revisión aceptable antes de experimentar |
| D5 | Recursos y primer tramo | Disponibilidad de especialista/datos/imágenes, presupuesto de esfuerzo y autorización explícita de la fase que se ejecutará |

## 11. Gobernanza de investigación

Antes de recopilar referencias georreferenciadas, P0/P1 debe comprobar la normativa aplicable, permisos de investigación y condiciones de licencia de imágenes/datos en la jurisdicción acordada. Definir finalidad, acceso, conservación y publicación de coordenadas de cultivos sensibles; usar precisión espacial mínima necesaria y no publicar ubicaciones identificables sin autorización. Estas reglas no alteran la pregunta científica, pero condicionan qué datos se pueden adquirir, evaluar y compartir.

**Siguiente acción acordable:** discutir D1–D5 y cerrar P0. Hasta entonces este documento permanece como propuesta, sin ejecución técnica ni experimental.
