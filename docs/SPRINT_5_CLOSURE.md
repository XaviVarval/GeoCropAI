# Sprint 5 Closure

Fecha: 2026-07-14

## 1. Resumen ejecutivo

Sprint 5 cierra la estabilizacion post-cutover de GeoCropAI y ejecuta el
archivado controlado de `PredictionVectorizer` V1.

Estado final:

* `PredictionVectorizerV2` queda como unica ruta operacional activa.
* `PredictionVectorizer` V1 queda archivado en `legacy/`.
* No queda fallback operacional activo a V1.
* No se modificaron modelos, thresholds ni logica ML.

## 2. Objetivo cumplido del sprint

Sprint 5 tenia como objetivo estabilizar el cutover a V2, observar corridas
reales y preparar el archivado controlado de V1.

El objetivo queda cumplido con:

* observacion post-cutover realizada;
* validacion visual positiva en QGIS reportada por el usuario;
* V1 archivado sin borrarlo;
* runtime operacional simplificado a V2-only;
* documentacion de cierre y archivo legacy.

## 3. Observacion post-cutover realizada

Durante Sprint 5 el usuario ejecuto varias veces el flujo real con `v2` por
defecto y reviso visualmente los productos en QGIS.

Resultado observado:

* los poligonos se ven correctos;
* los resultados son equivalentes a los previos;
* no se reportaron incidencias bloqueantes que obligaran a mantener fallback V1.

## 4. Decision de archivado de V1

Por decision del owner, V1 deja de ser fallback operacional activo y se conserva
como referencia historica en:

```text
legacy/vectorization/prediction_vectorizer_v1.py
```

```text
PredictionVectorizer V1 fue archivado a legacy y ya no forma parte del runtime operacional activo.
```

## 5. Estado final del runtime

Runtime activo:

```text
VECTORIZER_RUNTIME = "v2"
```

Contrato final:

* `v2` es la unica ruta operacional activa.
* `v1` falla temprano con mensaje claro.
* no existe fallback silencioso a V1.

## 6. Riesgos remanentes

Riesgos abiertos:

* documentacion historica anterior a Sprint 5 puede seguir mencionando V1 como
  ruta oficial de su epoca;
* tests de caracterizacion pueden seguir consultando V1 a traves del shim
  historico;
* nuevas incidencias V2 deben tratarse como mantenimiento post-migracion, no
  como razon automatica para reactivar V1.

## 7. Trabajo fuera de alcance

Quedo fuera de este cierre:

* cambios ML;
* cambios de modelos o thresholds;
* cambios en engines existentes;
* cambios en `PredictionVectorizerV2`;
* nuevas capacidades GIS;
* API, Docker o dashboard;
* benchmarks masivos.

## 8. Siguiente foco recomendado

Siguiente foco:

* estabilizacion ligera post-migracion;
* limpieza documental gradual de menciones historicas;
* reduccion de shims cuando los tests historicos se migren;
* mejoras no criticas sobre V2.

## 9. Decision final

```text
Sprint 5 se considera cerrado.
```

```text
PredictionVectorizer V1 fue archivado a legacy y ya no forma parte del runtime operacional activo.
```
