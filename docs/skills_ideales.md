codebase-onboarding
Te sirve mucho para mapear el proyecto completo: dataset, entrenamiento, predicción raster y validación espacial.

senior-computer-vision
Aunque aquí no hay visión clásica, sí hay procesamiento geoespacial/raster, máscaras, polygonize y limpieza morfológica; encaja muy bien con esa parte.

senior-data-scientist
Ideal para revisar el dataset, selección de variables, split, métricas y decisiones de umbral del modelo.

data-quality-auditor
Muy útil para detectar nulos, sesgos de clases, columnas descartables y problemas antes de entrenar o exportar resultados.

review
Buena para revisar cambios con foco en bugs, regresiones y riesgos en el pipeline productivo.

fix
La usaría cuando quieras corregir una parte puntual sin abrir un rediseño grande.

coverage
Te ayuda si queremos fortalecer tests en partes sensibles como carga de dataset, predictor y validación espacial.

performance-profiler
Tiene sentido porque hay pasos costosos: lectura raster, reshape, vectorización y operaciones geométricas.

observability-designer
Encaja bastante bien con tu vectorizer nuevo, que ya tiene timings, summary y logs; puede ayudarte a dejar el pipeline más monitoreable.

benchmark-engine no existe como skill, pero la más cercana para ese objetivo sería senior-data-scientist junto con review
   Lo menciono porque tu repo ya tiene benchmarking y comparación de experimentos.

Si tuviera que priorizar solo 5 para este proyecto, elegiría:
codebase-onboarding
senior-data-scientist
senior-computer-vision
review
fix
Y si quieres un set más operativo para el día a día:
fix para cambios puntuales
review para validar PRs o refactors
coverage para tests
performance-profiler para cuellos de botella