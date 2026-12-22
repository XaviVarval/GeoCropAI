# P2: manifiesto de grupos biológicos, versión preliminar — 2026-12-15

## Alcance y resultado reproducible

Se creó [`build_group_manifest.py`](../../experiments/spectral/build_group_manifest.py), que lee los dos CSV originales sin modificarlos y produce [`plant_groups_v0.json`](../../experiments/spectral/audit-results/plant_groups_v0.json). Antes de procesar filas exige que el SHA-256 de cada archivo coincida con la [auditoría P1](../../experiments/spectral/audit-results/library_audit_2026-12-13.json). Verifica columnas, filas, cantidad de grupos, longitud de fila e identificadores biológicos no vacíos.

El manifiesto registra 800 mediciones Colombia en 100 grupos (`variety`, `plant_id`) y 720 Matros en 240 grupos (`Genotype`, `Soil`, `Plant`). Cada grupo contiene las posiciones de sus filas en el CSV, empezando en 1 después del encabezado, y un identificador con espacio de nombres de fuente. `split_status=unassigned`: todavía no hay train, validation ni test.

Para reproducirlo desde la raíz del repositorio:

```powershell
.\.venv311\Scripts\python.exe experiments/spectral/build_group_manifest.py
.\.venv311\Scripts\python.exe -m pytest tests/test_spectral_group_manifest.py -q
```

## Reglas provisionales de calidad y evaluación

1. Una planta completa debe quedar en una sola partición. Colombia repite mediciones de fecha y posición foliar; Matros repite hojas y reutiliza etiquetas de planta entre cohortes de suelo.
2. La fuente es procedencia y no una variable predictora. Tampoco se usarán como predictores identificadores de fila, planta, fecha, cohorte, instrumento o etiquetas auxiliares sin justificar la pregunta experimental.
3. Los valores negativos de Colombia se conservan y se señalan para aclaración de calibración. No hay regla autorizada de recorte, imputación o transformación numérica conjunta.
4. `Gender=Dead` en Matros es un estado original, no un sexo inferido; la política de inclusión dependerá de la pregunta.
5. Un split externo no se genera hasta definir unidad de predicción, dominio objetivo y negativos comparables. Cuando exista, se guardará como artefacto aparte con hash del manifiesto, semilla y reglas de exclusión.

## Límites actuales

El manifiesto asegura trazabilidad de grupos sobre los archivos auditados; no certifica identidad botánica, independencia entre plantas de distintas fuentes, licencia, calibración ni comparabilidad radiométrica. Los dos archivos contienen sólo Cannabis. Por eso esta preparación P2 no habilita métricas de discriminación de especies ni simulación de bandas satelitales.

Para cerrar P1/P2 faltan: fórmula y fechas de Colombia, derechos y metadatos de negativos, objetivo y unidad de predicción, política de exclusión de mediciones y estrategia de partición por dominio. Para P3 faltan perfiles SRF versionados y una regla cuantitativa de cobertura.
