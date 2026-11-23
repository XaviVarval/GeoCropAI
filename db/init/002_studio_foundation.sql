-- Fundaciones de GeoCrop Studio.
-- Sólo contiene CREATE IF NOT EXISTS: no modifica ni borra las tablas legacy.

CREATE TABLE IF NOT EXISTS studio_users (
    id            SERIAL PRIMARY KEY,
    email         VARCHAR(320) NOT NULL UNIQUE,
    display_name  VARCHAR(160) NOT NULL,
    password_hash VARCHAR(512) NOT NULL,
    role          VARCHAR(24) NOT NULL DEFAULT 'usuario' CHECK (role IN ('admin', 'usuario')),
    is_active     BOOLEAN NOT NULL DEFAULT TRUE,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS studio_sessions (
    token_hash  VARCHAR(64) PRIMARY KEY,
    user_id     INTEGER NOT NULL REFERENCES studio_users(id) ON DELETE CASCADE,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at  TIMESTAMPTZ NOT NULL,
    revoked_at  TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_studio_sessions_user ON studio_sessions(user_id);
CREATE INDEX IF NOT EXISTS idx_studio_sessions_expiry ON studio_sessions(expires_at);

CREATE TABLE IF NOT EXISTS studio_projects (
    id          SERIAL PRIMARY KEY,
    name        VARCHAR(160) NOT NULL,
    slug        VARCHAR(180) NOT NULL UNIQUE,
    description TEXT,
    owner_id    INTEGER NOT NULL REFERENCES studio_users(id) ON DELETE RESTRICT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_studio_projects_owner ON studio_projects(owner_id);

CREATE TABLE IF NOT EXISTS studio_project_members (
    project_id INTEGER NOT NULL REFERENCES studio_projects(id) ON DELETE CASCADE,
    user_id    INTEGER NOT NULL REFERENCES studio_users(id) ON DELETE CASCADE,
    role       VARCHAR(32) NOT NULL DEFAULT 'member',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (project_id, user_id)
);

CREATE INDEX IF NOT EXISTS idx_studio_members_user ON studio_project_members(user_id);

CREATE TABLE IF NOT EXISTS studio_artifacts (
    id              VARCHAR(64) PRIMARY KEY,
    project_id      INTEGER NOT NULL REFERENCES studio_projects(id) ON DELETE CASCADE,
    owner_id        INTEGER NOT NULL REFERENCES studio_users(id) ON DELETE RESTRICT,
    artifact_type   VARCHAR(32) NOT NULL,
    storage_path    TEXT NOT NULL,
    mime_type       VARCHAR(160) NOT NULL,
    checksum_sha256 VARCHAR(64) NOT NULL,
    size_bytes      INTEGER NOT NULL DEFAULT 0 CHECK (size_bytes >= 0),
    metadata        JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_studio_artifacts_project ON studio_artifacts(project_id);
CREATE INDEX IF NOT EXISTS idx_studio_artifacts_checksum ON studio_artifacts(checksum_sha256);

CREATE TABLE IF NOT EXISTS studio_layers (
    id              SERIAL PRIMARY KEY,
    project_id      INTEGER NOT NULL REFERENCES studio_projects(id) ON DELETE CASCADE,
    owner_id        INTEGER NOT NULL REFERENCES studio_users(id) ON DELETE RESTRICT,
    name            VARCHAR(180) NOT NULL,
    layer_type      VARCHAR(24) NOT NULL CHECK (layer_type IN ('vector', 'raster')),
    source_filename VARCHAR(255) NOT NULL,
    storage_path    TEXT NOT NULL,
    preview_path    TEXT,
    checksum_sha256 VARCHAR(64) NOT NULL,
    size_bytes      INTEGER NOT NULL DEFAULT 0 CHECK (size_bytes >= 0),
    metadata        JSONB NOT NULL DEFAULT '{}'::jsonb,
    visible         BOOLEAN NOT NULL DEFAULT TRUE,
    opacity         DOUBLE PRECISION NOT NULL DEFAULT 0.85 CHECK (opacity >= 0 AND opacity <= 1),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_studio_layers_project ON studio_layers(project_id);
CREATE INDEX IF NOT EXISTS idx_studio_layers_owner ON studio_layers(owner_id);
CREATE INDEX IF NOT EXISTS idx_studio_layers_checksum ON studio_layers(checksum_sha256);
ALTER TABLE studio_layers ADD COLUMN IF NOT EXISTS artifact_id VARCHAR(64) REFERENCES studio_artifacts(id) ON DELETE RESTRICT;
CREATE INDEX IF NOT EXISTS idx_studio_layers_artifact ON studio_layers(artifact_id);

CREATE TABLE IF NOT EXISTS studio_datasets (
    id              SERIAL PRIMARY KEY,
    project_id      INTEGER NOT NULL REFERENCES studio_projects(id) ON DELETE CASCADE,
    owner_id        INTEGER NOT NULL REFERENCES studio_users(id) ON DELETE RESTRICT,
    name            VARCHAR(180) NOT NULL,
    storage_path    TEXT NOT NULL,
    checksum_sha256 VARCHAR(64) NOT NULL,
    size_bytes      INTEGER NOT NULL DEFAULT 0 CHECK (size_bytes >= 0),
    schema          JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_studio_datasets_project ON studio_datasets(project_id);

CREATE TABLE IF NOT EXISTS studio_jobs (
    id            VARCHAR(64) PRIMARY KEY,
    project_id    INTEGER NOT NULL REFERENCES studio_projects(id) ON DELETE CASCADE,
    owner_id      INTEGER NOT NULL REFERENCES studio_users(id) ON DELETE RESTRICT,
    job_type      VARCHAR(64) NOT NULL,
    status        VARCHAR(24) NOT NULL DEFAULT 'queued',
    progress      DOUBLE PRECISION NOT NULL DEFAULT 0 CHECK (progress >= 0 AND progress <= 1),
    parameters    JSONB NOT NULL DEFAULT '{}'::jsonb,
    error_code    VARCHAR(64),
    error_message TEXT,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_studio_jobs_project ON studio_jobs(project_id);
CREATE INDEX IF NOT EXISTS idx_studio_jobs_status ON studio_jobs(status);

CREATE TABLE IF NOT EXISTS studio_experiments (
    id            VARCHAR(64) PRIMARY KEY,
    project_id    INTEGER NOT NULL REFERENCES studio_projects(id) ON DELETE CASCADE,
    owner_id      INTEGER NOT NULL REFERENCES studio_users(id) ON DELETE RESTRICT,
    dataset_id    INTEGER NOT NULL REFERENCES studio_datasets(id) ON DELETE RESTRICT,
    job_id        VARCHAR(64) NOT NULL UNIQUE REFERENCES studio_jobs(id) ON DELETE RESTRICT,
    algorithm_id  VARCHAR(64) NOT NULL,
    status        VARCHAR(24) NOT NULL DEFAULT 'queued',
    parameters    JSONB NOT NULL DEFAULT '{}'::jsonb,
    metrics       JSONB NOT NULL DEFAULT '{}'::jsonb,
    model_artifact_id VARCHAR(64) REFERENCES studio_artifacts(id) ON DELETE SET NULL,
    promoted      BOOLEAN NOT NULL DEFAULT FALSE,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_studio_experiments_project ON studio_experiments(project_id);
CREATE INDEX IF NOT EXISTS idx_studio_experiments_dataset ON studio_experiments(dataset_id);
CREATE INDEX IF NOT EXISTS idx_studio_experiments_status ON studio_experiments(status);

CREATE TABLE IF NOT EXISTS studio_predictions (
    id VARCHAR(64) PRIMARY KEY,
    project_id INTEGER NOT NULL REFERENCES studio_projects(id) ON DELETE CASCADE,
    owner_id INTEGER NOT NULL REFERENCES studio_users(id) ON DELETE RESTRICT,
    job_id VARCHAR(64) NOT NULL UNIQUE REFERENCES studio_jobs(id) ON DELETE RESTRICT,
    model_artifact_id VARCHAR(64) NOT NULL REFERENCES studio_artifacts(id) ON DELETE RESTRICT,
    input_layer_id INTEGER NOT NULL REFERENCES studio_layers(id) ON DELETE RESTRICT,
    threshold DOUBLE PRECISION NOT NULL DEFAULT 0.5 CHECK (threshold >= 0 AND threshold <= 1),
    status VARCHAR(24) NOT NULL DEFAULT 'queued',
    summary JSONB NOT NULL DEFAULT '{}'::jsonb,
    probability_layer_id INTEGER REFERENCES studio_layers(id) ON DELETE SET NULL,
    binary_layer_id INTEGER REFERENCES studio_layers(id) ON DELETE SET NULL,
    vector_layer_id INTEGER REFERENCES studio_layers(id) ON DELETE SET NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_studio_predictions_project ON studio_predictions(project_id);
CREATE INDEX IF NOT EXISTS idx_studio_predictions_status ON studio_predictions(status);
