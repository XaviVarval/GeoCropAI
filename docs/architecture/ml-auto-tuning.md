# Entrenamiento ML automático en GeoCrop Studio

## Contrato de entrenamiento

El flujo de entrenamiento supervisado de GeoCrop Studio recibe un CSV con
features numéricas y un target binario codificado como `0/1`. El backend
detecta `target`, `label`, `clase`, `class` o `especie` al cargar el archivo,
pero conserva la posibilidad de indicar la columna explícitamente.

Antes de entrenar se valida que:

- existan las dos clases;
- no haya valores nulos o infinitos en las features;
- no haya columnas predictoras de texto sin una transformación declarada;
- la clase minoritaria alcance para el número de folds solicitado.

El holdout se separa una sola vez con `stratify=y`, `random_state=42` y el
`test_size` del request. Ese conjunto no se usa para elegir hiperparámetros ni
umbral.

## Búsqueda reproducible

Cada algoritmo usa `RandomizedSearchCV` con `StratifiedKFold(shuffle=True,
random_state=42)`. El valor por defecto del Studio es 5 folds y 20
configuraciones por corrida. La búsqueda es acotada: el resultado es el mejor
configurado medido, no una afirmación de óptimo global.

| Algoritmo | Variables que se exploran |
|---|---|
| Random Forest | árboles, profundidad, tamaño mínimo de hojas/splits, features por split, bootstrap y pesos de clase |
| XGBoost | árboles, profundidad, learning rate, subsampling, columnas, `min_child_weight`, `gamma`, regularización y balance de clase |
| CatBoost | iteraciones, profundidad, learning rate, `l2_leaf_reg`, `random_strength` y pesos de clase |
| LightGBM | árboles, hojas, profundidad, learning rate, subsampling, `min_child_samples` y regularización |

La métrica primaria por defecto es F1. El experimento también guarda ROC-AUC,
PR-AUC, precisión, recall, matriz de confusión, distribución de clases,
configuración ganadora, media/desviación de CV y las 10 mejores configuraciones.

## Umbral y evaluación

Después de elegir hiperparámetros se separa un 20% del train como calibración,
se entrena una copia del estimador y se barre el umbral entre 0.05 y 0.95.
El umbral seleccionado maximiza F1 en esa calibración. Luego el estimador final
se reentrena con todo el train y se reporta el holdout intocable con el umbral
aprendido. El artefacto guarda `decision_threshold` y el endpoint de predicción
lo utiliza automáticamente salvo que el usuario fuerce otro valor.

Esto evita repetir el error histórico de optimizar el umbral sobre el mismo
test que se presenta como métrica final. Por eso un F1 nuevo puede ser algo
menor que un resultado antiguo aunque sea más confiable.

## Gates de calidad

Una corrida no debe promoverse por accuracy sola. Para comparar candidatos se
revisan:

1. F1 de holdout y media/desviación de F1 en CV.
2. Precisión y recall, especialmente la clase positiva `cerezo`.
3. PR-AUC y ROC-AUC cuando el dataset está desbalanceado.
4. Brecha entre score de train y validación; una brecha grande es señal de
   sobreajuste.
5. Consistencia del umbral y de la cobertura espacial en la predicción raster.

Los valores históricos de Sector 2 sirven como baseline, no como garantía:
XGBoost obtuvo F1=0.9184 en un test con umbral 0.37 y F1 medio de CV=0.9216 en
los artefactos de `resultados/`. El pipeline nuevo preserva la búsqueda y
separa la calibración para que futuras cifras sean comparables y reproducibles.

## Operación desde la interfaz

El botón **Entrenar** de GeoCrop Studio envía por defecto:

```json
{
  "auto_tune": true,
  "cv_folds": 5,
  "search_iterations": 20,
  "optimize_threshold": true,
  "tuning_metric": "f1"
}
```

Se puede usar `auto_tune=false` para una corrida rápida de diagnóstico, pero
esa opción queda explícita en los parámetros del experimento y no sustituye el
flujo recomendado para comparar modelos.
