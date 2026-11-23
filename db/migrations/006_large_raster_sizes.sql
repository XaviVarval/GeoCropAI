-- Aditiva para el volumen existente; no modifica archivos ni filas.
ALTER TABLE studio_layers ALTER COLUMN size_bytes TYPE BIGINT;
ALTER TABLE studio_artifacts ALTER COLUMN size_bytes TYPE BIGINT;
