# V1 Legacy Archive

Fecha: 2026-07-14

## 1. Que era V1

V1 corresponde a `PredictionVectorizer`, la implementacion historica de
vectorizacion raster a productos GIS, metricas, quality score, exportacion y
reporting.

Antes del cierre de Sprint 5, V1 permanecia disponible como fallback operacional
mediante `VECTORIZER_RUNTIME = "v1"`.

## 2. Ubicacion final

El contenido funcional de V1 quedo archivado en:

```text
legacy/vectorization/prediction_vectorizer_v1.py
```

`src/prediction_vectorizer.py` queda solo como shim historico de compatibilidad
para imports existentes y pruebas de caracterizacion. La ruta operacional activa
no depende de ese shim.

## 3. Motivo del archivado

V1 se archivo porque `PredictionVectorizerV2` quedo validado como runtime
operacional y fue observado en uso real con resultados correctos.

La decision evita mantener un fallback operacional vivo que ya no representa el
contrato activo del proyecto.

## 4. Fecha de retiro operacional

Desde el cierre de Sprint 5, el 2026-07-14, `PredictionVectorizer` V1 deja de
ser ruta operacional activa.

## 5. Evidencia que respaldo la decision

Evidencia disponible:

* shadow validation V1/V2 compatible;
* `VECTORIZER_RUNTIME = "v2"` operando como default;
* ejecuciones reales repetidas con `v2`;
* validacion visual positiva en QGIS reportada por el usuario;
* poligonos equivalentes a los resultados previos;
* suite activa actualizada para el contrato V2-only.

## 6. Consulta historica

V1 puede consultarse como referencia historica en:

```text
legacy/vectorization/prediction_vectorizer_v1.py
```

Tambien se conserva documentacion de contexto en los documentos de Sprint 4 y
Sprint 5.

## 7. Estado operacional

```text
PredictionVectorizer V1 ya no es fallback operativo.
```

Si se configura `VECTORIZER_RUNTIME = "v1"`, `OperationalPipeline` falla temprano
con un mensaje explicito indicando que V1 fue archivado a legacy y que el runtime
activo debe ser `v2`.
