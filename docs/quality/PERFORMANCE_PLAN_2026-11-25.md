# Plan de rendimiento — 25 de noviembre de 2026

## Diagnóstico y prioridades

La capa de predicción más grande tiene 334.803 geometrías y 158 MiB. El visor
completo sobrecarga transferencia, parseo y dibujo. TESSERA también construye
estructuras de coordenadas en memoria; los registros históricos no permiten
atribuir duraciones a etapas individuales de entrenamiento y predicción.

## Plan y revisión

1. Implementar consulta espacial indexada de capas vectoriales de predicción
   grandes, con cache derivada, autorización de capa, límites explícitos,
   invalidación y control de solicitudes concurrentes. El original completo
   permanece disponible para descarga y análisis.
2. Integrar el visor con solicitudes por extensión y cancelar respuestas
   obsoletas. En vistas demasiado extensas pedir acercarse, nunca presentar una
   muestra parcial como si fuera completa. Conservar estilo, etiquetas, filtros
   y selección sobre el área consultada e indicar el alcance de los recuentos.
3. Medir y optimizar el índice de coordenadas TESSERA sin cambiar sus reglas de
   duplicados o etiquetas; comparar resultados binarios y multiclase.
4. Instrumentar duraciones de etapas de trabajos, incluyendo cancelación y
   errores, sin alterar contratos ni resultados. Medir con datos disponibles;
   no interpretar un tiempo total histórico como tiempo por etapa.
5. Probar autenticación, geometrías, cambios de extensión, grandes capas,
   compatibilidad de modelos y operaciones existentes. Comparar recursos antes
   y después, reconstruir contenedores solo cuando no haya operaciones activas,
   y actualizar documentación, Graphify y Obsidian.

La revisión descarta simplificar geometrías o limitar silenciosamente polígonos:
ambas acciones podrían cambiar la interpretación visual. El índice es una
copia descartable; solo una consulta completa de la extensión se muestra como
completa. La evaluación científica sigue usando el archivo original.
