# Estado inicial de Python y pruebas — 2026-12-13

## Entorno comprobado

- Entorno existente: `.venv`, Python 3.14.6, pytest 9.1.1.
- `pip check`: sin dependencias rotas entre paquetes instalados.
- `requirements.txt` fija `catboost==1.2.8`; ese paquete no está instalado. La instalación sólo con wheel compatible no encontró CatBoost 1.2.8 para este Python y anunció versiones 1.2.9/1.2.10. No se instaló otra versión porque rompería el pin declarado.
- Dockerfile usa `python:3.11-slim`; este host no tiene Python 3.11 instalado. El resultado local no sustituye una ejecución en el entorno de Docker previsto.

## Ejecución segura

Se ejecutó la suite con `DATABASE_URL=sqlite:///unused-isolated-audit.db` sólo en el proceso de pytest, `--basetemp` apuntando a una carpeta temporal nueva y `-p no:cacheprovider`. Se excluyó `tests/test_api.py`: su `TestClient` inicia la API, cuyo evento de inicio consulta y actualiza trabajos persistidos en PostgreSQL. Como no hay una base de prueba dedicada, conectarla al `.env` local habría podido tocar la base del usuario.

Resultado del primer recorrido: **453 passed, 10 skipped, 3 xfailed, 2 failed**, en 174,85 s, con 973 advertencias.

1. `tests/test_auto_tuning.py::test_auto_tuning_supports_every_registered_algorithm[catboost]` falla porque falta `catboost` en `.venv`.
2. `test_prediction_vectorizer_v2_export_reporting_structural_determinism` comparaba datos de ejecución (`processing_date` y tiempos) entre dos ejecuciones. Se normalizaron esos campos de prueba, sin cambiar comportamiento operacional. Su ejecución focalizada posterior terminó **1 passed**.

No se repitió la suite completa después de ese ajuste. La prueba API requiere un PostgreSQL desechable con migraciones y datos de fixture; queda para correr en entorno de prueba aislado. El `.env` del usuario no se leyó ni modificó.

## Siguiente verificación

Ejecutar la suite completa con las dependencias fijadas bajo Python 3.11, y `test_api.py` contra un PostgreSQL desechable, sin montar los volúmenes persistentes del usuario. Confirmar además que los skips/xfails son los esperados antes de usar el resultado como baseline.

## Verificación actualizada — 2026-12-13

La evaluación inicial anterior es histórica y queda supersedida para el estado operativo actual por [ENVIRONMENT_AND_TEST_AUDIT_2026-12-13.md](ENVIRONMENT_AND_TEST_AUDIT_2026-12-13.md).

Se instaló un entorno independiente CPython 3.11.18 (.venv311), se resolvieron los 176 requisitos fijados y CatBoost 1.2.8 quedó disponible. pip check terminó sin dependencias rotas. Se ejecutaron las pruebas activas de tests/ contra PostGIS temporal:

**473 passed, 6 skipped, 3 xfailed; 974 advertencias, 79,30 s.**

tests/test_api.py quedó incluida. La colección completa desde raíz aún tropieza con un script de pruebas archivado en legacy/tests; se usó pytest tests para ejecutar la suite mantenida, sin modificar legacy. El contenedor temporal se detuvo después; los servicios y volúmenes activos no se tocaron.
