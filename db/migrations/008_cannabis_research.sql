-- Cannabis research polygons and scene provenance are isolated from the
-- operational training and inference tables. Apply manually during deployment.
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'uq_studio_layers_project_id_id'
          AND conrelid = 'studio_layers'::regclass
    ) THEN
        ALTER TABLE studio_layers
            ADD CONSTRAINT uq_studio_layers_project_id_id UNIQUE (project_id, id);
    END IF;
END
$$;

CREATE TABLE IF NOT EXISTS cannabis_research_samples (
    id SERIAL PRIMARY KEY,
    project_id INTEGER NOT NULL REFERENCES studio_projects(id) ON DELETE CASCADE,
    layer_id INTEGER NOT NULL,
    created_by INTEGER REFERENCES studio_users(id) ON DELETE SET NULL,
    class_label VARCHAR(24) NOT NULL
        CHECK (class_label IN ('cannabis', 'otra_especie', 'sin_confirmar')),
    species_name VARCHAR(180) NOT NULL,
    verification_status VARCHAR(24) NOT NULL DEFAULT 'unverified'
        CHECK (verification_status IN ('unverified', 'field_confirmed', 'reference')),
    notes TEXT NOT NULL DEFAULT '',
    geometry_pixel JSONB NOT NULL CHECK (jsonb_typeof(geometry_pixel) = 'array'),
    source_checksum_sha256 VARCHAR(64) NOT NULL,
    source_metadata_manifest JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT fk_cannabis_sample_project_layer
        FOREIGN KEY (project_id, layer_id)
        REFERENCES studio_layers(project_id, id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS ix_cannabis_samples_project_layer
    ON cannabis_research_samples(project_id, layer_id, id);
CREATE INDEX IF NOT EXISTS ix_cannabis_samples_source_checksum
    ON cannabis_research_samples(source_checksum_sha256);

CREATE TABLE IF NOT EXISTS cannabis_research_scenes (
    project_id INTEGER NOT NULL REFERENCES studio_projects(id) ON DELETE CASCADE,
    layer_id INTEGER NOT NULL,
    sensor VARCHAR(40) NOT NULL DEFAULT 'unknown'
        CHECK (sensor IN ('unknown', 'worldview2', 'worldview3', 'fasat_charlie', 'other')),
    product_identifier VARCHAR(255),
    acquisition_date DATE,
    processing_level VARCHAR(80),
    radiometric_unit VARCHAR(32) NOT NULL DEFAULT 'unknown'
        CHECK (radiometric_unit IN ('unknown', 'dn', 'radiance', 'toa_reflectance', 'surface_reflectance')),
    scale_factor DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    additive_offset DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    zero_is_nodata BOOLEAN NOT NULL DEFAULT FALSE,
    band_mapping JSONB NOT NULL DEFAULT '{}'::jsonb
        CHECK (jsonb_typeof(band_mapping) = 'object'),
    notes TEXT NOT NULL DEFAULT '',
    source_checksum_sha256 VARCHAR(64) NOT NULL,
    updated_by INTEGER REFERENCES studio_users(id) ON DELETE SET NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (project_id, layer_id),
    CONSTRAINT fk_cannabis_scene_project_layer
        FOREIGN KEY (project_id, layer_id)
        REFERENCES studio_layers(project_id, id) ON DELETE CASCADE
);

ALTER TABLE cannabis_research_scenes
    ADD COLUMN IF NOT EXISTS scale_factor DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    ADD COLUMN IF NOT EXISTS additive_offset DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    ADD COLUMN IF NOT EXISTS zero_is_nodata BOOLEAN NOT NULL DEFAULT FALSE;
