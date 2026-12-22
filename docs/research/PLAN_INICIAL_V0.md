# GeoCropAI — plan inicial de investigación (v0)

Fecha: 2026-12-12. Estado: propuesta para revisión; no autoriza ejecución.

Fuente: documento del usuario «GEOCROPAI — Investigación y desarrollo de un sistema de identificación espectral de Cannabis sativa». Este plan organiza la propuesta para someterla a crítica antes de acordar trabajo. La versión mejorada será `PLAN_TRABAJO_V1.md`.

## Propósito y límites

Evaluar si una señal espectral permite discriminar Cannabis sativa de otras especies y si conserva utilidad al pasar de mediciones foliares a bandas e imágenes satelitales. Mantener el sistema de cerezo y reutilizar su entrenamiento, inferencia y procesamiento GIS. Un resultado negativo bien sustentado también es un resultado válido de investigación.

Los sensores candidatos son FASat-Charlie, WorldView-2, WorldView-3 y Sentinel-2. Los nombres de siete engines del documento son responsabilidades conceptuales, pendientes de una decisión de arquitectura. YOLO/U-Net se mantienen como extensión posterior.

En esta sesión sólo se realizan lecturas, planificación, revisión y documentación. No se entrenan modelos, transforman datos, implementan módulos, cambian servicios ni hacen commits/push.

## Evidencia disponible

- Checkout: `D:\Fach\GeocropAI\GeoCropAI`, rama `main`, HEAD `9b1d342`; remoto `XaviVarval/GeoCropAI`. Hay cambios locales previos, por lo que HEAD no representa todo el estado del árbol de trabajo.
- Grafo AST existente: 5.386 nodos y 13.476 aristas, usado para localizar módulos. No es prueba de que las funciones estén validadas científicamente.
- `src/training_pipeline.py:59` contiene `TrainingPipeline`; el nombre histórico «v2» aparece en el flujo, sin clase llamada `TrainingPipelineV2`.
- `DatasetLoader.split` usa `train_test_split(..., stratify=y)` (`src/dataset_loader.py:188`): no basta para separar mediciones de una misma planta.
- `ExperimentTracker` y `ModelRegistry` ya existen. `src/models/portable.py:29` admite contratos de cerezo de 50 y 60 variables; también hay soporte de clasificación multiclase. La documentación de noviembre que describe sólo 50 variables no recoge todo el código actual.
- Hay bibliotecas CSV y metadatos locales; no se ha auditado aquí su contenido numérico. El README de Colombia informa 800 firmas, 100 plantas, cuatro variedades, 410–890 nm y normalización sin fórmula explícita.
- Matros estudia cultivar, nutrición y sexo dentro de Cannabis. Ese alcance no demuestra separación frente a otras especies ni detección satelital: [artículo](https://pmc.ncbi.nlm.nih.gov/articles/PMC10564378/).

## Secuencia inicial

| Fase | Trabajo previsto | Entregable y salida |
| --- | --- | --- |
| 0. Baseline | Inventario, contratos, dependencias y pruebas existentes | Informe de reproducibilidad y mapa de reutilización |
| 1. Bibliotecas | Procedencia, IDs, normalización, unidades, rangos y calidad | Diccionario de datos, manifiesto y decisiones de admisión |
| 2. Caracterización | Variación entre plantas, variedades, hojas y estados | Informe de estructura y limitaciones; sin afirmar detección de especie |
| 3. Sensores | SRF, cobertura y remuestreo físicamente documentado | Tabla de bandas utilizables y perfiles por sensor |
| 4. Otras especies | Inventariar negativos; estudiar comparabilidad | Cohorte multiespecie con clases y particiones defendibles |
| 5. Modelos | Baselines, RF, XGBoost, selección e índice CSI exploratorio | Comparación agrupada con métricas e incertidumbre |
| 6. Imágenes reales | Preparación radiométrica, inferencia y verdad de terreno | Validación espacial externa y análisis de errores |
| 7. Integración | Contratos nuevos, regresiones de cerezo y runtime | Candidato operacional sólo tras superar validación externa |

## Diseño experimental inicial

Las 1.520 firmas informadas no equivalen a 1.520 individuos independientes. Crear IDs globales de fuente/planta y mantener juntas sus repeticiones. Usar validación agrupada; reservar evaluación externa por sitio, fecha o instrumento si existen datos suficientes. Toda selección de características, ajuste y calibración se realizan dentro del desarrollo; el test externo queda protegido.

Comparar modelos e índices sobre las mismas particiones. Reportar precision, recall, F1, balanced accuracy, PR-AUC cuando sea definida, matriz de confusión y calibración; incluir intervalos compatibles con la unidad de muestreo. Las probabilidades y las máscaras no son una identificación botánica concluyente.

No fusionar automáticamente Colombia y Matros. La normalización de Colombia podría impedir recuperar reflectancia absoluta. La ausencia de SWIR no se resuelve interpolando. Una SRF permite construir una respuesta de banda equivalente bajo supuestos declarados; no elimina diferencias de hoja, dosel, atmósfera o píxel mezclado.

## Arquitectura conceptual

La investigación conservaría un catálogo de muestras, controles de calidad, perfiles de sensor y transformaciones trazables. `TrainingPipeline`, algoritmos existentes, `ExperimentTracker` y `ModelRegistry` son candidatos a reutilización mediante configuración o adaptadores. La nueva evaluación debe sustituir el reparto por filas en el ámbito experimental. Las rutas de inferencia, vectorización y GIS se reutilizarían tras verificar contratos.

No construir siete frameworks nuevos por anticipado. Primero definir entradas, salidas y responsabilidades; decidir si basta con funciones y manifiestos. Los contratos de cerezo de 50/60 variables son temporales y específicos: no equivalen a una firma foliar remuestreada a cuatro u ocho bandas.

## Dependencias y decisiones abiertas

Dependencias principales: metadatos de plantas; negativos comparables; SRF trazables; imágenes y referencias georreferenciadas; objetivos de error aceptable. La fase 6 depende de datos externos que aún no están confirmados. No es responsable fijar fecha de entrega operacional sin conocerlos.

Por acordar: unidad de salida (píxel o parcela), región/época, sensor piloto, clases negativas, disponibilidad de imágenes y verdad de terreno, recursos y criterio para aceptar o rechazar un candidato. Esta versión se revisará antes de proponer el orden de ejecución definitivo.
