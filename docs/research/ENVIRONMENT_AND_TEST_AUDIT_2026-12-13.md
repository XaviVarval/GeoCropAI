# Verificación del entorno, dependencias y ejecución — 2026-12-13

## Resultado

- Se instaló CPython 3.11.18 con uv en D:\Fach\GeocropAI\python-runtimes. Es la versión alineada con el Dockerfile Python del proyecto y el contenedor API activo.
- Se creó .venv311 en el repositorio. El entorno anterior .venv de Python 3.14.6 se conservó intacto. .venv311 quedó excluido sólo mediante .git/info/exclude, sin cambiar .gitignore.
- Se instalaron los 176 paquetes resueltos desde requirements.txt y pip 26.3.1 como herramienta del entorno.
- python -m pip check: No broken requirements found.
- Imports verificados en Windows: NumPy 2.4.6, pandas 2.3.3, scikit-learn 1.9.0, CatBoost 1.2.8, Rasterio 1.4.4, GeoPandas 1.1.4, Shapely 2.1.2, PyProj 3.7.2, SQLAlchemy 2.0.51 y FastAPI 0.139.2.
- El contenedor geocropai-api-1 usa Python 3.11.18 y las versiones centrales concuerdan; su pip check tampoco reporta dependencias rotas.
- No se cambiaron requirements.txt, Dockerfiles ni el lockfile web. No se encontró incompatibilidad que justifique mover los pines declarados.

Activación:

    .\.venv311\Scripts\Activate.ps1
    python --version
    python -m pip check

## Suite operacional

Comando usado:

    # Configurar DATABASE_URL en el entorno de pruebas antes de ejecutar pytest
    python -m pytest tests -q -p no:cacheprovider --basetemp "$env:TEMP\geocropai-pytest-tests-20261213"

Resultado: **473 passed, 6 skipped, 3 xfailed**, 974 advertencias, 79,30 segundos. Incluye tests/test_api.py.

La base fue un contenedor temporal PostGIS 15, inicializado exclusivamente con los SQL de db/init, montados de sólo lectura; sus datos se guardaron en tmpfs. No se montaron volúmenes persistentes del proyecto ni se leyó/escribió el .env. Al terminar, se detuvo el contenedor temporal. Los seis servicios Docker que ya estaban activos siguen en ejecución.

Una ejecución de pytest desde la raíz intenta importar legacy/tests/test_evaluation_legacy.py, un script archivado que no es una prueba pytest autónoma y referencia GeoCropAI.src.dataset, paquete que no existe en esta estructura. Se detuvo durante colección. La suite mantenida está en tests/; no se alteró el archivo legacy ni se añadió configuración que ocultara el problema.

El único ajuste de código realizado en esta etapa fue en un test: normaliza fecha y tiempos en la comparación de determinismo estructural. Esos campos varían entre ejecuciones y no son la estructura evaluada. No se cambió el comportamiento operacional.

## Seguridad y licencias

- pip-audit sobre los paquetes instalados: **no se conocen vulnerabilidades**.
- npm audit --package-lock-only en web/: **0 vulnerabilidades**.
- El build de la etapa Docker web pasó con node:22-alpine, npm ci y npm run build. BuildKit reutilizó las capas verificadas en caché. Se dejó localmente la imagen auxiliar geocropai-web-build-audit:20261213; no se ejecutó ni sustituyó el servicio web activo.
- El escáner estático de la skill marcó Express 4.17.25 dentro de package-lock.json incluidos en streamlit_folium/frontend/ bajo ambos entornos virtuales. No existe Express en web/package-lock.json; al limitar el análisis al entorno Python, pip-audit no encontró CVEs. El resultado amplio era un hallazgo de archivos de build anidados dentro de .venv, no de una dependencia de ejecución de la aplicación web.
- pip-licenses encontró metadatos de licencia para 174 distribuciones. Tres wheels no declaran licencia en sus metadatos: Huey 3.5.5, skops 0.16.0 y streamlit-folium 0.27.2. Se contrastaron sus repositorios oficiales, que declaran MIT: [Huey](https://github.com/coleifer/huey/blob/master/huey/__init__.py), [skops](https://github.com/skops-dev/skops/blob/main/LICENSE) y [streamlit-folium](https://github.com/randyzwitch/streamlit-folium). Conservar avisos/notices al redistribuir dependencias.

## Estado y límites

El entorno local ahora coincide con la versión mayor/menor y las versiones centrales del API Docker. El antiguo .venv no se eliminó. Los paquetes de la aplicación permanecen fijados por requirements.txt; pip sólo se agregó al entorno de desarrollo.

La suite activa de Python y el build web ya están verificados. La ejecución de la suite legacy sigue bloqueada por su import de paquete obsoleto. No se crearon commits ni se hizo push.
