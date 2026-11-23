-- Roles de identidad para GeoCrop Studio.
ALTER TABLE studio_users ADD COLUMN IF NOT EXISTS role VARCHAR(24) NOT NULL DEFAULT 'usuario';
UPDATE studio_users SET role = 'usuario' WHERE role IS NULL OR role NOT IN ('admin', 'usuario');
ALTER TABLE studio_users DROP CONSTRAINT IF EXISTS ck_studio_users_role;
ALTER TABLE studio_users ADD CONSTRAINT ck_studio_users_role CHECK (role IN ('admin', 'usuario'));
