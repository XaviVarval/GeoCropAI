-- Cliente OAuth Web opcional y aislado por usuario/proyecto Studio.
-- El secreto se cifra en la API antes de persistirlo; no se almacena el JSON.
CREATE TABLE IF NOT EXISTS studio_google_oauth_clients (
    id SERIAL PRIMARY KEY,
    project_id INTEGER NOT NULL REFERENCES studio_projects(id) ON DELETE CASCADE,
    user_id INTEGER NOT NULL REFERENCES studio_users(id) ON DELETE CASCADE,
    client_id VARCHAR(512) NOT NULL,
    client_secret_ciphertext TEXT NOT NULL,
    redirect_uri TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_studio_google_oauth_client_owner UNIQUE (project_id, user_id)
);
CREATE INDEX IF NOT EXISTS ix_studio_google_oauth_clients_project_id ON studio_google_oauth_clients(project_id);
CREATE INDEX IF NOT EXISTS ix_studio_google_oauth_clients_user_id ON studio_google_oauth_clients(user_id);

-- Identifica el cliente con el que se inició cada autorización; nullable para
-- conservar estados efímeros creados por una versión anterior al despliegue.
ALTER TABLE studio_google_oauth_states
    ADD COLUMN IF NOT EXISTS oauth_client_id VARCHAR(512);

ALTER TABLE studio_google_oauth_states
    ADD COLUMN IF NOT EXISTS oauth_client_fingerprint VARCHAR(64);

ALTER TABLE studio_google_connections
    ADD COLUMN IF NOT EXISTS oauth_client_id VARCHAR(512);
ALTER TABLE studio_google_connections
    ADD COLUMN IF NOT EXISTS oauth_client_source VARCHAR(24);
ALTER TABLE studio_google_connections
    ADD COLUMN IF NOT EXISTS oauth_client_fingerprint VARCHAR(64);
