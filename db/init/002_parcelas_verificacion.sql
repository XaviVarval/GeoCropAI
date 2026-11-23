-- "Capa de verificación": geometrías originales de los shapefiles subidos
-- (ground truth de catastro, p.ej. columna ESPECIE con "CEREZO"/"VID DE MESA"),
-- almacenadas aparte de `parcelas` (que guarda los polígonos inferidos por el
-- Random Forest) para poder comparar inferencia vs. dato declarado en el mapa.

CREATE TABLE IF NOT EXISTS parcelas_verificacion (
    id               SERIAL PRIMARY KEY,
    region           VARCHAR NOT NULL DEFAULT 'Sin región',
    comuna           VARCHAR,
    especie          VARCHAR,
    is_cherry        BOOLEAN NOT NULL DEFAULT FALSE,
    area_ha          DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    source_filename  VARCHAR,
    uploaded_at      TIMESTAMP NOT NULL DEFAULT NOW(),
    geom             GEOMETRY(GEOMETRY, 4326)
);

CREATE INDEX IF NOT EXISTS idx_parcelas_verificacion_geom ON parcelas_verificacion USING GIST (geom);
CREATE INDEX IF NOT EXISTS idx_parcelas_verificacion_region ON parcelas_verificacion (region);
CREATE INDEX IF NOT EXISTS idx_parcelas_verificacion_is_cherry ON parcelas_verificacion (is_cherry);
