"""
Modelos ORM (SQLAlchemy + GeoAlchemy2).

Separado de src/models/ (modelos de Machine Learning) para no mezclar ambos
significados de "modelo" en el mismo paquete.
"""

from datetime import datetime, timezone

from geoalchemy2 import Geometry
from sqlalchemy import BigInteger, Boolean, CheckConstraint, Column, Date, DateTime, Float, ForeignKey, ForeignKeyConstraint, Integer, String, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB

from src.api.database import Base


class Parcela(Base):
    __tablename__ = "parcelas"

    id = Column(Integer, primary_key=True, autoincrement=True)
    region = Column(String, nullable=False, default="Sin región")
    comuna = Column(String, nullable=True)
    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)
    area_ha = Column(Float, nullable=False)
    is_cherry = Column(Boolean, nullable=False, default=False)
    confidence = Column(Float, nullable=False, default=0.0)
    detection_date = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))
    ndvi_mean = Column(Float, nullable=True)
    ndre_mean = Column(Float, nullable=True)
    model_version = Column(String, nullable=False, default="rf_gee_v1")
    # Vector completo de 50 features multitemporales GEE (Fase 0), cuando
    # la parcela proviene de /enrich/submit. Permite re-inferencia/auditoría
    # sin perder fidelidad respecto a ndvi_mean/ndre_mean (que son promedios).
    features_gee = Column(JSONB, nullable=True)
    # Geometría completa del polígono (no solo el centroide), SRID 4326.
    # Tipo genérico para tolerar POLYGON/MULTIPOLYGON sin rechazos de inserción.
    geom = Column(Geometry(geometry_type="GEOMETRY", srid=4326), nullable=True)


class ParcelaVerificacion(Base):
    """
    "Capa de verificación": geometrías ORIGINALES tal como vienen en los
    shapefiles subidos por el usuario (ground truth de catastro), sin pasar
    por el Random Forest. Se guarda aparte de `parcelas` (que contiene los
    polígonos inferidos por el modelo) para poder comparar visualmente
    inferencia vs. dato declarado en el mapa.
    """

    __tablename__ = "parcelas_verificacion"

    id = Column(Integer, primary_key=True, autoincrement=True)
    region = Column(String, nullable=False, default="Sin región")
    comuna = Column(String, nullable=True)
    especie = Column(String, nullable=True)
    is_cherry = Column(Boolean, nullable=False, default=False)
    area_ha = Column(Float, nullable=False, default=0.0)
    source_filename = Column(String, nullable=True)
    uploaded_at = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))
    geom = Column(Geometry(geometry_type="GEOMETRY", srid=4326), nullable=True)


class StudioUser(Base):
    """Usuario humano del workspace GeoCrop Studio."""

    __tablename__ = "studio_users"

    id = Column(Integer, primary_key=True, autoincrement=True)
    email = Column(String(320), nullable=False, unique=True, index=True)
    display_name = Column(String(160), nullable=False)
    password_hash = Column(String(512), nullable=False)
    role = Column(String(24), nullable=False, default="usuario")
    is_active = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))
    __table_args__ = (CheckConstraint("role IN ('admin', 'usuario')", name="ck_studio_users_role"),)


class StudioSession(Base):
    """Sesión server-side; sólo se persiste el hash del token opaco."""

    __tablename__ = "studio_sessions"

    token_hash = Column(String(64), primary_key=True)
    user_id = Column(Integer, ForeignKey("studio_users.id", ondelete="CASCADE"), nullable=False, index=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))
    expires_at = Column(DateTime(timezone=True), nullable=False, index=True)
    revoked_at = Column(DateTime(timezone=True), nullable=True)


class StudioProject(Base):
    """Contenedor de trabajo y frontera de autorización."""

    __tablename__ = "studio_projects"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(160), nullable=False)
    slug = Column(String(180), nullable=False, unique=True, index=True)
    description = Column(Text, nullable=True)
    owner_id = Column(Integer, ForeignKey("studio_users.id", ondelete="RESTRICT"), nullable=False, index=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))


class StudioProjectMember(Base):
    __tablename__ = "studio_project_members"
    __table_args__ = (UniqueConstraint("project_id", "user_id", name="uq_studio_project_member"),)

    project_id = Column(Integer, ForeignKey("studio_projects.id", ondelete="CASCADE"), primary_key=True)
    user_id = Column(Integer, ForeignKey("studio_users.id", ondelete="CASCADE"), primary_key=True)
    role = Column(String(32), nullable=False, default="member")
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))


class StudioLayer(Base):
    """Catálogo de capas GIS; el binario vive en el volumen de assets."""

    __tablename__ = "studio_layers"
    __table_args__ = (UniqueConstraint("project_id", "id", name="uq_studio_layers_project_id_id"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    project_id = Column(Integer, ForeignKey("studio_projects.id", ondelete="CASCADE"), nullable=False, index=True)
    owner_id = Column(Integer, ForeignKey("studio_users.id", ondelete="RESTRICT"), nullable=False, index=True)
    artifact_id = Column(String(64), ForeignKey("studio_artifacts.id", ondelete="RESTRICT"), nullable=True, index=True)
    name = Column(String(180), nullable=False)
    layer_type = Column(String(24), nullable=False)
    source_filename = Column(String(255), nullable=False)
    storage_path = Column(Text, nullable=False)
    preview_path = Column(Text, nullable=True)
    checksum_sha256 = Column(String(64), nullable=False, index=True)
    size_bytes = Column(BigInteger, nullable=False, default=0)
    layer_metadata = Column("metadata", JSONB, nullable=False, default=dict)
    visible = Column(Boolean, nullable=False, default=True)
    opacity = Column(Float, nullable=False, default=0.85)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))


class StudioDataset(Base):
    """Metadata de datasets CSV versionados; el archivo queda fuera de Postgres."""

    __tablename__ = "studio_datasets"

    id = Column(Integer, primary_key=True, autoincrement=True)
    project_id = Column(Integer, ForeignKey("studio_projects.id", ondelete="CASCADE"), nullable=False, index=True)
    owner_id = Column(Integer, ForeignKey("studio_users.id", ondelete="RESTRICT"), nullable=False, index=True)
    name = Column(String(180), nullable=False)
    storage_path = Column(Text, nullable=False)
    checksum_sha256 = Column(String(64), nullable=False, index=True)
    size_bytes = Column(Integer, nullable=False, default=0)
    schema = Column(JSONB, nullable=False, default=dict)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))


class StudioJob(Base):
    """Estado durable mínimo para cargas y operaciones ML futuras."""

    __tablename__ = "studio_jobs"

    id = Column(String(64), primary_key=True)
    project_id = Column(Integer, ForeignKey("studio_projects.id", ondelete="CASCADE"), nullable=False, index=True)
    owner_id = Column(Integer, ForeignKey("studio_users.id", ondelete="RESTRICT"), nullable=False, index=True)
    job_type = Column(String(64), nullable=False)
    status = Column(String(24), nullable=False, default="queued", index=True)
    progress = Column(Float, nullable=False, default=0.0)
    parameters = Column(JSONB, nullable=False, default=dict)
    error_code = Column(String(64), nullable=True)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))


class StudioGoogleConnection(Base):
    """Autorización Google individual; el token nunca sale de la API."""

    __tablename__ = "studio_google_connections"
    __table_args__ = (UniqueConstraint("project_id", "user_id", name="uq_studio_google_connection_owner"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    project_id = Column(Integer, ForeignKey("studio_projects.id", ondelete="CASCADE"), nullable=False, index=True)
    user_id = Column(Integer, ForeignKey("studio_users.id", ondelete="CASCADE"), nullable=False, index=True)
    google_subject = Column(String(255), nullable=False)
    google_email = Column(String(320), nullable=False)
    gee_project_id = Column(String(64), nullable=False)
    oauth_client_id = Column(String(512), nullable=True)
    oauth_client_source = Column(String(24), nullable=True)
    oauth_client_fingerprint = Column(String(64), nullable=True)
    refresh_token_ciphertext = Column(Text, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))


class StudioGoogleOAuthState(Base):
    """Solicitud OAuth de un solo uso, ligada a usuario/proyecto y PKCE."""

    __tablename__ = "studio_google_oauth_states"

    state_hash = Column(String(64), primary_key=True)
    project_id = Column(Integer, ForeignKey("studio_projects.id", ondelete="CASCADE"), nullable=False, index=True)
    user_id = Column(Integer, ForeignKey("studio_users.id", ondelete="CASCADE"), nullable=False, index=True)
    gee_project_id = Column(String(64), nullable=False)
    oauth_client_id = Column(String(512), nullable=True)
    oauth_client_fingerprint = Column(String(64), nullable=True)
    code_verifier = Column(String(128), nullable=False)
    expires_at = Column(DateTime(timezone=True), nullable=False)
    consumed_at = Column(DateTime(timezone=True), nullable=True)


class StudioGoogleOAuthClient(Base):
    """Cliente OAuth web opcional configurado por el usuario para el proyecto."""

    __tablename__ = "studio_google_oauth_clients"
    __table_args__ = (UniqueConstraint("project_id", "user_id", name="uq_studio_google_oauth_client_owner"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    project_id = Column(Integer, ForeignKey("studio_projects.id", ondelete="CASCADE"), nullable=False, index=True)
    user_id = Column(Integer, ForeignKey("studio_users.id", ondelete="CASCADE"), nullable=False, index=True)
    client_id = Column(String(512), nullable=False)
    client_secret_ciphertext = Column(Text, nullable=False)
    redirect_uri = Column(Text, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))


class StudioArtifact(Base):
    """Objeto inmutable privado separado de su publicación como capa."""

    __tablename__ = "studio_artifacts"

    id = Column(String(64), primary_key=True)
    project_id = Column(Integer, ForeignKey("studio_projects.id", ondelete="CASCADE"), nullable=False, index=True)
    owner_id = Column(Integer, ForeignKey("studio_users.id", ondelete="RESTRICT"), nullable=False, index=True)
    artifact_type = Column(String(32), nullable=False)
    storage_path = Column(Text, nullable=False)
    mime_type = Column(String(160), nullable=False)
    checksum_sha256 = Column(String(64), nullable=False, index=True)
    size_bytes = Column(BigInteger, nullable=False, default=0)
    artifact_metadata = Column("metadata", JSONB, nullable=False, default=dict)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))


class StudioExperiment(Base):
    """Ejecución reproducible de entrenamiento y su candidato de modelo."""

    __tablename__ = "studio_experiments"

    id = Column(String(64), primary_key=True)
    project_id = Column(Integer, ForeignKey("studio_projects.id", ondelete="CASCADE"), nullable=False, index=True)
    owner_id = Column(Integer, ForeignKey("studio_users.id", ondelete="RESTRICT"), nullable=False, index=True)
    dataset_id = Column(Integer, ForeignKey("studio_datasets.id", ondelete="RESTRICT"), nullable=False, index=True)
    job_id = Column(String(64), ForeignKey("studio_jobs.id", ondelete="RESTRICT"), nullable=False, unique=True)
    algorithm_id = Column(String(64), nullable=False)
    status = Column(String(24), nullable=False, default="queued", index=True)
    parameters = Column(JSONB, nullable=False, default=dict)
    metrics = Column(JSONB, nullable=False, default=dict)
    model_artifact_id = Column(String(64), ForeignKey("studio_artifacts.id", ondelete="SET NULL"), nullable=True)
    promoted = Column(Boolean, nullable=False, default=False)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))


class CannabisResearchSample(Base):
    """Polígono de investigación en coordenadas pixel, ligado a una capa y checksum."""

    __tablename__ = "cannabis_research_samples"
    __table_args__ = (
        ForeignKeyConstraint(
            ["project_id", "layer_id"],
            ["studio_layers.project_id", "studio_layers.id"],
            ondelete="CASCADE",
            name="fk_cannabis_sample_project_layer",
        ),
        CheckConstraint(
            "class_label IN ('cannabis', 'otra_especie', 'sin_confirmar')",
            name="ck_cannabis_sample_class_label",
        ),
        CheckConstraint(
            "verification_status IN ('unverified', 'field_confirmed', 'reference')",
            name="ck_cannabis_sample_verification_status",
        ),
        UniqueConstraint("project_id", "id", name="uq_cannabis_sample_project_id_id"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    project_id = Column(Integer, ForeignKey("studio_projects.id", ondelete="CASCADE"), nullable=False, index=True)
    layer_id = Column(Integer, nullable=False, index=True)
    created_by = Column(Integer, ForeignKey("studio_users.id", ondelete="SET NULL"), nullable=True)
    class_label = Column(String(24), nullable=False)
    species_name = Column(String(180), nullable=False)
    verification_status = Column(String(24), nullable=False, default="unverified")
    notes = Column(Text, nullable=False, default="")
    geometry_pixel = Column(JSONB, nullable=False)
    source_checksum_sha256 = Column(String(64), nullable=False, index=True)
    source_metadata_manifest = Column(JSONB, nullable=False, default=dict)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))


class CannabisResearchScene(Base):
    """Ficha de procedencia manual por proyecto y capa; no altera el TIFF fuente."""

    __tablename__ = "cannabis_research_scenes"
    __table_args__ = (
        ForeignKeyConstraint(
            ["project_id", "layer_id"],
            ["studio_layers.project_id", "studio_layers.id"],
            ondelete="CASCADE",
            name="fk_cannabis_scene_project_layer",
        ),
    )

    project_id = Column(Integer, ForeignKey("studio_projects.id", ondelete="CASCADE"), primary_key=True)
    layer_id = Column(Integer, primary_key=True)
    sensor = Column(String(40), nullable=False, default="unknown")
    product_identifier = Column(String(255), nullable=True)
    acquisition_date = Column(Date, nullable=True)
    processing_level = Column(String(80), nullable=True)
    radiometric_unit = Column(String(32), nullable=False, default="unknown")
    scale_factor = Column(Float, nullable=False, default=1.0)
    additive_offset = Column(Float, nullable=False, default=0.0)
    zero_is_nodata = Column(Boolean, nullable=False, default=False)
    band_mapping = Column(JSONB, nullable=False, default=dict)
    notes = Column(Text, nullable=False, default="")
    source_checksum_sha256 = Column(String(64), nullable=False)
    updated_by = Column(Integer, ForeignKey("studio_users.id", ondelete="SET NULL"), nullable=True)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))


class StudioPrediction(Base):
    """Corrida de inferencia raster y sus capas publicadas."""

    __tablename__ = "studio_predictions"

    id = Column(String(64), primary_key=True)
    project_id = Column(Integer, ForeignKey("studio_projects.id", ondelete="CASCADE"), nullable=False, index=True)
    owner_id = Column(Integer, ForeignKey("studio_users.id", ondelete="RESTRICT"), nullable=False, index=True)
    job_id = Column(String(64), ForeignKey("studio_jobs.id", ondelete="RESTRICT"), nullable=False, unique=True)
    model_artifact_id = Column(String(64), ForeignKey("studio_artifacts.id", ondelete="RESTRICT"), nullable=False)
    input_layer_id = Column(Integer, ForeignKey("studio_layers.id", ondelete="RESTRICT"), nullable=False)
    threshold = Column(Float, nullable=False, default=0.5)
    status = Column(String(24), nullable=False, default="queued", index=True)
    summary = Column(JSONB, nullable=False, default=dict)
    probability_layer_id = Column(Integer, ForeignKey("studio_layers.id", ondelete="SET NULL"), nullable=True)
    binary_layer_id = Column(Integer, ForeignKey("studio_layers.id", ondelete="SET NULL"), nullable=True)
    vector_layer_id = Column(Integer, ForeignKey("studio_layers.id", ondelete="SET NULL"), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))
