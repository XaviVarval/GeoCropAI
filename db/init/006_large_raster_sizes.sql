-- 2 GiB supera el límite de INTEGER; las capas y artefactos usan BIGINT.
ALTER TABLE studio_layers ALTER COLUMN size_bytes TYPE BIGINT;
ALTER TABLE studio_artifacts ALTER COLUMN size_bytes TYPE BIGINT;
