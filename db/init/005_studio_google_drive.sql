-- Authorizaciones OAuth separadas por usuario y proyecto. Los tokens se cifran
-- en la aplicación antes de llegar a PostgreSQL.
CREATE TABLE IF NOT EXISTS studio_google_connections (
    id SERIAL PRIMARY KEY,
    project_id INTEGER NOT NULL REFERENCES studio_projects(id) ON DELETE CASCADE,
    user_id INTEGER NOT NULL REFERENCES studio_users(id) ON DELETE CASCADE,
    google_subject VARCHAR(255) NOT NULL,
    google_email VARCHAR(320) NOT NULL,
    gee_project_id VARCHAR(64) NOT NULL,
    refresh_token_ciphertext TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_studio_google_connection_owner UNIQUE (project_id, user_id)
);
CREATE INDEX IF NOT EXISTS ix_studio_google_connections_project_id ON studio_google_connections(project_id);
CREATE INDEX IF NOT EXISTS ix_studio_google_connections_user_id ON studio_google_connections(user_id);

CREATE TABLE IF NOT EXISTS studio_google_oauth_states (
    state_hash VARCHAR(64) PRIMARY KEY,
    project_id INTEGER NOT NULL REFERENCES studio_projects(id) ON DELETE CASCADE,
    user_id INTEGER NOT NULL REFERENCES studio_users(id) ON DELETE CASCADE,
    gee_project_id VARCHAR(64) NOT NULL,
    code_verifier VARCHAR(128) NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL,
    consumed_at TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS ix_studio_google_oauth_states_project_id ON studio_google_oauth_states(project_id);
CREATE INDEX IF NOT EXISTS ix_studio_google_oauth_states_user_id ON studio_google_oauth_states(user_id);
CREATE INDEX IF NOT EXISTS ix_studio_google_oauth_states_expires_at ON studio_google_oauth_states(expires_at);
