-- Esquema inicial del proyecto Detección de Cerezos (Fase 3).
--
-- SQL crudo idempotente en vez de Alembic: no hay migraciones históricas que
-- reconciliar, y Postgres ejecuta automáticamente los scripts montados en
-- /docker-entrypoint-initdb.d/ en el primer arranque del contenedor (volumen
-- `pgdata` vacío). Si el esquema crece significativamente (varias tablas
-- relacionadas, necesidad de versionar cambios contra datos ya en producción),
-- migrar a Alembic en ese momento.

CREATE EXTENSION IF NOT EXISTS postgis;

CREATE TABLE IF NOT EXISTS parcelas (
    id              SERIAL PRIMARY KEY,
    region          VARCHAR NOT NULL DEFAULT 'Sin región',
    comuna          VARCHAR,
    latitude        DOUBLE PRECISION NOT NULL,
    longitude       DOUBLE PRECISION NOT NULL,
    area_ha         DOUBLE PRECISION NOT NULL,
    is_cherry       BOOLEAN NOT NULL DEFAULT FALSE,
    confidence      DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    detection_date  TIMESTAMP NOT NULL DEFAULT NOW(),
    ndvi_mean       DOUBLE PRECISION,
    ndre_mean       DOUBLE PRECISION,
    model_version   VARCHAR NOT NULL DEFAULT 'rf_gee_v1',
    features_gee    JSONB,
    geom            GEOMETRY(GEOMETRY, 4326)
);

CREATE INDEX IF NOT EXISTS idx_parcelas_geom ON parcelas USING GIST (geom);
CREATE INDEX IF NOT EXISTS idx_parcelas_region ON parcelas (region);
CREATE INDEX IF NOT EXISTS idx_parcelas_is_cherry ON parcelas (is_cherry);
