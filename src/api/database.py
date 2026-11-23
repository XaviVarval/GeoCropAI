"""
Conexión PostGIS (SQLAlchemy + GeoAlchemy2).

Lee `DATABASE_URL` si está definida; si no, la construye a partir de
`DB_HOST`/`DB_PORT`/`DB_NAME`/`DB_USER`/`DB_PASS` (ya inyectadas por
docker-compose.yml al servicio `api`).
"""

import os
from urllib.parse import quote_plus

from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker


def _build_database_url() -> str:
    url = os.environ.get("DATABASE_URL")
    if url:
        return url

    host = os.environ.get("DB_HOST", "localhost")
    port = os.environ.get("DB_PORT", "5432")
    name = os.environ.get("DB_NAME", "cerezos_db")

    raw_user = os.environ.get("DB_USER")
    raw_password = os.environ.get("DB_PASS")
    if not raw_user or not raw_password:
        # Sin esto, un despliegue mal configurado se conectaba en silencio
        # con las credenciales por defecto de postgres/postgres en vez de
        # fallar de forma visible.
        raise RuntimeError(
            "DB_USER y DB_PASS deben estar definidas (ver .env / docker-compose.yml); "
            "no hay credenciales de base de datos por defecto."
        )
    # quote_plus: la contraseña puede traer caracteres especiales (@, %, etc.)
    # que rompen el parseo de la URL si se insertan sin escapar.
    user = quote_plus(raw_user)
    password = quote_plus(raw_password)
    return f"postgresql://{user}:{password}@{host}:{port}/{name}"


DATABASE_URL = _build_database_url()

engine = create_engine(DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()


def get_db():
    """Dependency de FastAPI: una sesión por request, cerrada al final."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
