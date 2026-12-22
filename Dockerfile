FROM python:3.12-slim AS tessera-runtime
RUN pip install --no-cache-dir geotessera==0.11.1 rasterio==1.4.3

FROM python:3.11-slim AS builder

WORKDIR /app

# ── Dependencias del sistema (solo en esta etapa: incluye compiladores) ─────
RUN apt-get update && apt-get install -y --no-install-recommends \
    # Herramientas GDAL/Geoespaciales
    gdal-bin \
    libgdal-dev \
    libgeos-dev \
    libproj-dev \
    libspatialindex-dev \
    # Compiladores para extensiones C (rasterio/fiona/geopandas/xgboost)
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Variables de entorno para que GDAL compile correctamente vía pip
ENV CPLUS_INCLUDE_PATH=/usr/include/gdal \
    C_INCLUDE_PATH=/usr/include/gdal

RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# ── Dependencias del proyecto ────────────────────────────────────────────────
# Se instalan en un prefix aislado (/install) para copiar a la imagen final
# SOLO los paquetes Python ya compilados — sin arrastrar gcc/g++ (varios
# cientos de MB que la imagen de producción no necesita). Ver etapa "final".
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ── Etapa final: imagen de runtime (sin compiladores) ───────────────────────
FROM python:3.11-slim

WORKDIR /app

# Solo las librerías de runtime GDAL/GEOS/PROJ que los paquetes Python ya
# compilados (copiados desde "builder") necesitan enlazar dinámicamente;
# curl para los healthchecks internos de docker-compose. Sin gcc/g++.
RUN apt-get update && apt-get install -y --no-install-recommends \
    gdal-bin \
    libgdal-dev \
    libgeos-dev \
    libproj-dev \
    libspatialindex-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Paquetes Python ya compilados en la etapa "builder" (mismo tag base
# python:3.11-slim en ambas etapas ⇒ mismo layout de /usr/local, misma ABI).
COPY --from=builder /install /usr/local
COPY --from=tessera-runtime /usr/local /opt/tessera-python
ENV GEOCROPAI_TESSERA_PYTHON=/opt/tessera-python/bin/python3.12

# ── Código fuente ────────────────────────────────────────────────────────────
COPY . .

# Directorios de trabajo en tiempo de ejecución
RUN mkdir -p data/raw data/processed models/checkpoints model_import_queue && chmod 700 model_import_queue

# ── Usuario sin privilegios ──────────────────────────────────────────────────
# Sin esto, uvicorn/streamlit corrían como root dentro del contenedor: un RCE
# (ej. deserialización insegura, ver src/models/safe_pickle.py) tenía impacto
# máximo dentro del contenedor. El chown aquí solo afecta el contenido de la
# imagen; los volúmenes NOMBRADOS (app_data, app_models) creados por versiones
# previas de este proyecto (que corrían como root) pueden requerir un ajuste
# de permisos una única vez tras actualizar:
#   docker compose run --rm -u root api chown -R appuser:appuser /app/data /app/models
RUN useradd --create-home --uid 1000 appuser && chown -R appuser:appuser /app
USER appuser

# ── Puertos expuestos ────────────────────────────────────────────────────────
EXPOSE 8000 8501

# Comando por defecto: API (puede sobreescribirse en docker-compose)
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

