"""API v1 del workspace GeoCrop Studio.

Este módulo expone el primer vertical: identidad, proyectos y catálogo de
capas vectoriales/raster. Las operaciones ML largas se conectarán a `jobs` en
las siguientes fases.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import math
import multiprocessing
import os
import re
import signal
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from queue import Empty
from urllib.parse import unquote

import numpy as np
import rasterio
from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, Header, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse, Response
from pyproj import CRS
from rasterio.features import shapes
from rasterio.warp import transform_geom
from rasterio.warp import transform_bounds
from rasterio.windows import Window, transform as window_transform
from starlette.concurrency import run_in_threadpool
from sqlalchemy import text
from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from src.api.database import SessionLocal, get_db
from src.api.auth_throttle import clear_auth_rate_limit, enforce_auth_rate_limit
from src.api.models_orm import (
    StudioArtifact,
    StudioDataset,
    StudioExperiment,
    StudioGoogleConnection,
    StudioGoogleOAuthClient,
    StudioGoogleOAuthState,
    StudioJob,
    StudioLayer,
    StudioPrediction,
    StudioProject,
    StudioProjectMember,
    StudioUser,
)
from src.api.studio_auth import (
    admin_user,
    create_session,
    current_user,
    hash_password,
    normalize_email,
    revoke_session,
    verify_password,
)
from src.api.v1_schemas import (
    AdminUserCreate,
    AdminUserUpdate,
    AuthResponse,
    AlgorithmView,
    BulkLayerDeleteRequest,
    BulkLayerDeleteView,
    DatasetView,
    DatasetRenameRequest,
    GeeAssetInspectRequest,
    GeeAssetView,
    GeeDatasetRequest,
    GeeDriveAuthorizationRequest,
    GeeDriveAuthorizationView,
    GeeDriveCompleteRequest,
    GeeDriveExportRequest,
    GeeDriveStatusView,
    GeeStackRequest,
    GeeStatusView,
    JobCreate,
    JobView,
    LayerView,
    LayerRenameRequest,
    LoginRequest,
    ModelArtifactView,
    ModelEvaluationRequest,
    ProjectCreate,
    ProjectView,
    RegisterRequest,
    ServiceStatus,
    ExperimentView,
    PredictionRequest,
    PredictionView,
    TrainingRequest,
    TesseraPreparationRequest,
    TesseraDatasetRequest,
    UserView,
)
from src.data import gee_oauth, gee_studio
from src.data.raster_mosaic import build_raster_mosaic
from src.api.raster_tiles import RasterTileError, RasterTileService
from src.api import vector_overview, vector_viewport

router = APIRouter(prefix="/api/v1", tags=["GeoCrop Studio"])
logger = logging.getLogger(__name__)
_DUMMY_PASSWORD_HASH = hash_password(uuid.uuid4().hex)
DATA_ROOT = Path(os.environ.get("GEOCROPAI_DATA_DIR", "/app/data"))
_viewport_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="viewport-index")
_viewport_lock = threading.Lock()
_viewport_pending: set[str] = set()
_viewport_errors: dict[str, tuple[float, str]] = {}
_vector_overview_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vector-overview")
_vector_overview_lock = threading.Lock()
_vector_overview_pending: set[str] = set()
_vector_overview_errors: dict[str, tuple[float, str]] = {}
_raster_tile_service: RasterTileService | None = None
_raster_tile_service_lock = threading.Lock()
MAX_LAYER_BYTES = int(os.environ.get("GEOCROPAI_MAX_LAYER_BYTES", str(300 * 1024 * 1024)))
MAX_RASTER_UPLOAD_BYTES = int(os.environ.get("GEOCROPAI_MAX_RASTER_UPLOAD_BYTES", str(3 * 1024 * 1024 * 1024)))
MAX_MOSAIC_UPLOAD_BYTES = int(os.environ.get("GEOCROPAI_MAX_MOSAIC_UPLOAD_BYTES", str(2 * 1024 * 1024 * 1024)))
MAX_MOSAIC_UNCOMPRESSED_BYTES = int(os.environ.get("GEOCROPAI_MAX_MOSAIC_UNCOMPRESSED_BYTES", str(16 * 1024 * 1024 * 1024)))
MAX_DATASET_BYTES = int(os.environ.get("GEOCROPAI_MAX_DATASET_BYTES", str(300 * 1024 * 1024)))
DATASET_PROFILE_MAX_ROWS = 200_000
MAX_MODEL_UPLOAD_BYTES = int(os.environ.get("GEOCROPAI_MAX_MODEL_UPLOAD_BYTES", str(320 * 1024 * 1024)))
MAX_MODEL_ARTIFACTS_PER_PROJECT = int(os.environ.get("GEOCROPAI_MAX_MODEL_ARTIFACTS_PER_PROJECT", "20"))
MAX_MODEL_PROJECT_BYTES = int(os.environ.get("GEOCROPAI_MAX_MODEL_PROJECT_BYTES", str(2 * 1024 * 1024 * 1024)))
MODEL_ROOT = Path(os.environ.get("GEOCROPAI_MODEL_DIR", "/app/models"))
MODEL_IMPORT_QUEUE_ROOT = Path(os.environ.get("GEOCROPAI_MODEL_IMPORT_QUEUE_DIR", "/app/model_import_queue"))
MODEL_IMPORT_WAIT_SECONDS = 205
TESSERA_WORKER_URL = os.environ.get("TESSERA_WORKER_URL", "http://tessera-worker:8010").rstrip("/")
TESSERA_WORKER_TOKEN = os.environ.get("TESSERA_WORKER_TOKEN") or os.environ.get("API_KEY", "")
TESSERA_COORDINATE_CONSENT_VERSION = "tessera-public-chunk-lookup-v2"
# Serialize admission across API processes because the isolated worker has one slot.
TESSERA_ADVISORY_LOCK_NAMESPACE = 18243  # "GC"
TESSERA_ADVISORY_LOCK_KEY = 21573  # "TE"
SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")
GEE_JOB_TYPES = ("gee_stack_download", "gee_dataset_download", "gee_stack_drive_export", "tessera_dataset_generation")
ACTIVE_GEE_JOB_STATUSES = ("queued", "running", "cancelling")
_training_launch_lock = threading.Lock()
GEE_NODATA_SENTINEL = -9999.0


def _valid_prediction_pixel_mask(block: np.ma.MaskedArray) -> np.ndarray:
    """A pixel is usable only when every band is valid, including GEE's fill value."""

    values = np.asarray(block.data)
    masked = np.ma.getmaskarray(block)
    sentinel = np.any(np.isclose(values, GEE_NODATA_SENTINEL, atol=0.01), axis=0)
    return ~np.any(masked, axis=0) & ~sentinel & np.all(np.isfinite(values), axis=0)


def _slugify(value: str) -> str:
    slug = SAFE_NAME.sub("-", value.strip().lower()).strip("-") or "project"
    return f"{slug}-{uuid.uuid4().hex[:8]}"


def _project_for_user(db: Session, project_id: int, user: StudioUser) -> StudioProject:
    project = (
        db.query(StudioProject)
        .join(StudioProjectMember, StudioProjectMember.project_id == StudioProject.id)
        .filter(StudioProject.id == project_id, StudioProjectMember.user_id == user.id)
        .first()
    )
    if project is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Proyecto no encontrado")
    return project


def _lock_gee_project_and_check_slot(db: Session, project_id: int, user: StudioUser) -> None:
    """Atomically reserve this project's single GEE operation slot."""

    _project_for_user(db, project_id, user)
    project = db.query(StudioProject).filter(StudioProject.id == project_id).with_for_update().first()
    if project is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Proyecto no encontrado")
    active = (
        db.query(StudioJob)
        .filter(
            StudioJob.project_id == project_id,
            StudioJob.job_type.in_(GEE_JOB_TYPES),
            StudioJob.status.in_(ACTIVE_GEE_JOB_STATUSES),
        )
        .order_by(StudioJob.created_at.desc())
        .first()
    )
    if active is not None:
        title = "creación del dataset CSV" if active.job_type in {"gee_dataset_download", "tessera_dataset_generation"} else "exportación del stack a Drive"
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "GEE_OPERATION_IN_PROGRESS",
                "message": f"Ya hay una {title} activa en este proyecto. Espera a que termine o cancélala antes de iniciar otra operación GEE.",
                "job_id": active.id,
            },
        )


def _reserve_tessera_worker_slot(db: Session) -> None:
    """Serialize admissions to the one-slot worker across API replicas."""
    db.execute(
        text("SELECT pg_advisory_xact_lock(:namespace, :lock_key)"),
        {"namespace": TESSERA_ADVISORY_LOCK_NAMESPACE, "lock_key": TESSERA_ADVISORY_LOCK_KEY},
    )
    active = db.query(StudioJob).filter(
        StudioJob.job_type.in_(("tessera_preparation", "tessera_dataset_generation")),
        StudioJob.status.in_(ACTIVE_GEE_JOB_STATUSES),
    ).first()
    if active is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Ya hay una tarea TESSERA en curso. Espera a que termine o cancélala antes de iniciar otra.",
        )


def _managed_file_for_removal(raw_path: str, allowed_root: Path) -> Path | None:
    """Return a registered file only when it resolves safely below its managed root."""
    candidate = Path(raw_path)
    if candidate.is_symlink():
        return None
    try:
        root = allowed_root.resolve(strict=False)
        resolved = candidate.resolve(strict=False)
        relative = resolved.relative_to(root)
    except (OSError, ValueError):
        return None
    if len(relative.parts) < 2 or not candidate.is_file():
        return None
    return candidate


def _layer_view(layer: StudioLayer) -> LayerView:
    return LayerView(
        id=layer.id,
        project_id=layer.project_id,
        name=layer.name,
        layer_type=layer.layer_type,
        source_filename=layer.source_filename,
        size_bytes=layer.size_bytes,
        checksum_sha256=layer.checksum_sha256,
        metadata=layer.layer_metadata or {},
        visible=layer.visible,
        opacity=layer.opacity,
        created_at=layer.created_at,
        content_url=f"/api/v1/layers/{layer.id}/content",
        preview_url=f"/api/v1/layers/{layer.id}/preview" if layer.preview_path else None,
    )


def _dataset_view(dataset) -> DatasetView:
    return DatasetView(
        id=dataset.id,
        project_id=dataset.project_id,
        name=dataset.name,
        size_bytes=dataset.size_bytes,
        checksum_sha256=dataset.checksum_sha256,
        dataset_schema=dataset.schema or {},
        created_at=dataset.created_at,
    )


def _experiment_view(experiment: StudioExperiment) -> ExperimentView:
    return ExperimentView(
        id=experiment.id,
        project_id=experiment.project_id,
        dataset_id=experiment.dataset_id,
        job_id=experiment.job_id,
        algorithm_id=experiment.algorithm_id,
        status=experiment.status,
        parameters=experiment.parameters or {},
        metrics=experiment.metrics or {},
        model_artifact_id=experiment.model_artifact_id,
        promoted=experiment.promoted,
        created_at=experiment.created_at,
        updated_at=experiment.updated_at,
    )


def _model_artifact_view(artifact: StudioArtifact) -> ModelArtifactView:
    metadata = artifact.artifact_metadata or {}
    metrics = metadata.get("metrics") if isinstance(metadata.get("metrics"), dict) else {}
    return ModelArtifactView(
        id=artifact.id,
        project_id=artifact.project_id,
        display_name=str(metadata.get("display_name") or "Modelo importado"),
        algorithm_id=str(metadata.get("algorithm_id") or "unknown"),
        feature_names=list(metadata.get("feature_names") or []),
        feature_contract=str(metadata.get("feature_contract") or ""),
        classification_mode=metadata.get("classification_mode", "binary"),
        class_names=list(metadata.get("class_names") or metrics.get("class_names") or []),
        positive_class_label=metadata.get("positive_class_label", 1),
        threshold=float(metadata.get("threshold", 0.5)),
        checksum_sha256=artifact.checksum_sha256,
        size_bytes=int(artifact.size_bytes or 0),
        reported_metrics=metadata.get("reported_metrics") or {},
        reported_metrics_source=metadata.get("reported_metrics_source"),
        created_at=artifact.created_at,
    )


def _prediction_view(prediction: StudioPrediction, *, status_override: str | None = None) -> PredictionView:
    is_multiclass = (prediction.summary or {}).get("classification_mode") == "multiclass"
    return PredictionView(
        id=prediction.id,
        project_id=prediction.project_id,
        job_id=prediction.job_id,
        input_layer_id=prediction.input_layer_id,
        model_artifact_id=prediction.model_artifact_id,
        threshold=prediction.threshold,
        status=status_override or prediction.status,
        summary=prediction.summary or {},
        probability_layer_id=prediction.probability_layer_id,
        binary_layer_id=None if is_multiclass else prediction.binary_layer_id,
        class_layer_id=prediction.binary_layer_id if is_multiclass else None,
        vector_layer_id=prediction.vector_layer_id,
        created_at=prediction.created_at,
        updated_at=prediction.updated_at,
    )


@router.post("/auth/register", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
def register(payload: RegisterRequest, http_request: Request, db: Session = Depends(get_db)):
    email = normalize_email(payload.email)
    enforce_auth_rate_limit(
        http_request, action="register", principal=email, limit=5, window_seconds=3600,
    )
    if db.query(StudioUser).filter(StudioUser.email == email).first() is not None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="El email ya está registrado")
    user = StudioUser(email=email, display_name=payload.display_name.strip(), password_hash=hash_password(payload.password), role="usuario")
    db.add(user)
    db.commit()
    db.refresh(user)
    token, expires_at = create_session(db, user)
    return AuthResponse(access_token=token, expires_at=expires_at, user=UserView.model_validate(user))


@router.post("/auth/login", response_model=AuthResponse)
def login(payload: LoginRequest, http_request: Request, db: Session = Depends(get_db)):
    email = normalize_email(payload.email)
    enforce_auth_rate_limit(
        http_request, action="login", principal=email, limit=10, window_seconds=600,
    )
    user = db.query(StudioUser).filter(StudioUser.email == email).first()
    password_hash = user.password_hash if user is not None else _DUMMY_PASSWORD_HASH
    password_matches = verify_password(payload.password, password_hash)
    if user is None or not password_matches or not user.is_active:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Email o contraseña inválidos")
    clear_auth_rate_limit(http_request, action="login", principal=email)
    token, expires_at = create_session(db, user)
    return AuthResponse(access_token=token, expires_at=expires_at, user=UserView.model_validate(user))


@router.post("/auth/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
):
    revoke_session(db, authorization)
    return None


@router.get("/auth/me", response_model=UserView)
def me(user: StudioUser = Depends(current_user)):
    return UserView.model_validate(user)


@router.get("/status", response_model=ServiceStatus)
def studio_status(user: StudioUser = Depends(current_user)):
    return ServiceStatus(status="ready", api_version="v1", user=UserView.model_validate(user))


@router.get("/admin/users", response_model=list[UserView])
def admin_list_users(_: StudioUser = Depends(admin_user), db: Session = Depends(get_db)):
    return db.query(StudioUser).order_by(StudioUser.created_at.desc()).all()


@router.post("/admin/users", response_model=UserView, status_code=status.HTTP_201_CREATED)
def admin_create_user(request: AdminUserCreate, _: StudioUser = Depends(admin_user), db: Session = Depends(get_db)):
    email = normalize_email(request.email)
    if db.query(StudioUser).filter(StudioUser.email == email).first() is not None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="El email ya está registrado")
    user = StudioUser(email=email, display_name=request.display_name.strip(), password_hash=hash_password(request.password), role=request.role)
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


@router.patch("/admin/users/{user_id}", response_model=UserView)
def admin_update_user(user_id: int, request: AdminUserUpdate, admin: StudioUser = Depends(admin_user), db: Session = Depends(get_db)):
    user = db.query(StudioUser).filter(StudioUser.id == user_id).first()
    if user is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Usuario no encontrado")
    if user.id == admin.id and (request.role == "usuario" or request.is_active is False):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No puedes quitarte tus propios permisos de administrador")
    if request.display_name is not None:
        user.display_name = request.display_name.strip()
    if request.password is not None:
        user.password_hash = hash_password(request.password)
    if request.role is not None:
        user.role = request.role
    if request.is_active is not None:
        user.is_active = request.is_active
    db.commit()
    db.refresh(user)
    return user


def _gee_connection(db: Session, project_id: int, user: StudioUser, mode: str = "auto") -> gee_studio.GeeConnection:
    """Resuelve la credencial del proyecto sin devolver su contenido."""

    _project_for_user(db, project_id, user)
    if mode in {"auto", "google"}:
        google_connection = _google_connection(db, project_id, user.id)
        if google_connection is not None:
            try:
                return _drive_connection(db, project_id, user.id, google_connection)
            except gee_studio.GeeStudioError:
                # Una llave Fernet rotada no debe bloquear el CSV por cuenta
                # de servicio; la UI de Drive pedirá reconectar Google.
                if mode == "google":
                    raise
    if mode == "google":
        raise gee_studio.GeeStudioError("GEE_OAUTH_NOT_CONNECTED", "Conecta tu cuenta Google para usarla con este asset o dataset.")
    credential_artifact = (
        db.query(StudioArtifact)
        .filter(
            StudioArtifact.project_id == project_id,
            StudioArtifact.owner_id == user.id,
            StudioArtifact.artifact_type == "gee_credentials",
        )
        .order_by(StudioArtifact.created_at.desc())
        .first()
    )
    metadata = {**(credential_artifact.artifact_metadata or {}), "credential_path": credential_artifact.storage_path} if credential_artifact is not None else None
    return gee_studio.resolve_connection(data_root=DATA_ROOT, project_id=project_id, metadata=metadata)


def _google_connection(db: Session, project_id: int, user_id: int) -> StudioGoogleConnection | None:
    return db.query(StudioGoogleConnection).filter(
        StudioGoogleConnection.project_id == project_id,
        StudioGoogleConnection.user_id == user_id,
    ).first()


def _user_oauth_client(db: Session, project_id: int, user_id: int) -> StudioGoogleOAuthClient | None:
    return db.query(StudioGoogleOAuthClient).filter(
        StudioGoogleOAuthClient.project_id == project_id,
        StudioGoogleOAuthClient.user_id == user_id,
    ).first()


def _effective_oauth_client(db: Session, project_id: int, user_id: int) -> gee_oauth.OAuthClientConfiguration:
    saved = _user_oauth_client(db, project_id, user_id)
    current_redirect_uri = gee_oauth.configured_redirect_uri()
    if saved is None:
        return gee_oauth.platform_client_configuration()
    if saved.redirect_uri != current_redirect_uri:
        raise gee_studio.GeeStudioError(
            "GEE_OAUTH_REDIRECT_CHANGED",
            f"La URL del sistema cambió. Vuelve a cargar un cliente OAuth Web que autorice esta dirección: {current_redirect_uri}",
        )
    secret = gee_oauth.decrypt_client_secret(saved.client_secret_ciphertext)
    return gee_oauth.user_client_configuration(saved.client_id, secret, saved.redirect_uri)


def _drive_connection(db: Session, project_id: int, user_id: int, saved: StudioGoogleConnection) -> gee_studio.GeeConnection:
    oauth_client = _effective_oauth_client(db, project_id, user_id)
    fingerprint = gee_oauth.client_fingerprint(oauth_client)
    if (
        (saved.oauth_client_id and saved.oauth_client_id != oauth_client.client_id)
        or (saved.oauth_client_source and saved.oauth_client_source != oauth_client.source)
        or (saved.oauth_client_fingerprint and saved.oauth_client_fingerprint != fingerprint)
    ):
        raise gee_studio.GeeStudioError(
            "GEE_OAUTH_CLIENT_CHANGED",
            "Cambió el cliente OAuth asociado a esta autorización. Vuelve a conectar tu cuenta Google.",
        )
    return gee_studio.GeeConnection(
        project_id=saved.gee_project_id,
        service_account_email=None,
        key_path=None,
        source="user_oauth",
        oauth_refresh_token=gee_oauth.decrypt_refresh_token(saved.refresh_token_ciphertext),
        oauth_client_id=oauth_client.client_id,
        oauth_client_secret=oauth_client.client_secret,
    )


def _drive_identity_matches(saved: StudioGoogleConnection, parameters: dict) -> bool:
    subject_hash = hashlib.sha256(saved.google_subject.encode("utf-8")).hexdigest()
    return parameters.get("google_subject_sha256") == subject_hash and parameters.get("gee_project_id") == saved.gee_project_id


def _gee_status_view(connection: gee_studio.GeeConnection, *, status_value: str | None = None, message: str | None = None) -> GeeStatusView:
    return GeeStatusView(
        status=status_value or ("configured" if connection.configured else "unconfigured"),
        project_id=connection.project_id or None,
        source=connection.source,
        service_account_email=connection.service_account_email,
        message=message,
    )


@router.get("/projects/{project_id}/gee/status", response_model=GeeStatusView)
def gee_status(project_id: int, user: StudioUser = Depends(current_user), db: Session = Depends(get_db)):
    connection = _gee_connection(db, project_id, user)
    return _gee_status_view(connection)


def _drive_status(db: Session, project_id: int, user: StudioUser) -> GeeDriveStatusView:
    _project_for_user(db, project_id, user)
    config_message = None
    redirect_uri = None
    oauth_client_source = None
    try:
        redirect_uri = gee_oauth.configured_redirect_uri()
        oauth_client = _effective_oauth_client(db, project_id, user.id)
        configured = True
        oauth_client_source = oauth_client.source
    except gee_studio.GeeStudioError as exc:
        configured = False
        config_message = exc.message
        try:
            redirect_uri = gee_oauth.configured_redirect_uri()
        except gee_studio.GeeStudioError:
            pass
    saved = _google_connection(db, project_id, user.id)
    readable = False
    if configured and saved is not None:
        try:
            _drive_connection(db, project_id, user.id, saved)
            readable = True
        except gee_studio.GeeStudioError:
            pass
    return GeeDriveStatusView(
        configured=configured,
        connected=readable,
        google_email=saved.google_email if saved is not None else None,
        gee_project_id=saved.gee_project_id if saved is not None else None,
        oauth_client_source=oauth_client_source,
        has_custom_oauth_client=_user_oauth_client(db, project_id, user.id) is not None,
        redirect_uri=redirect_uri,
        message=(config_message if not configured else "La autorización guardada no se puede leer; vuelve a conectar tu cuenta Google." if saved is not None and not readable else None),
    )


@router.get("/projects/{project_id}/gee/drive", response_model=GeeDriveStatusView)
def gee_drive_status(project_id: int, user: StudioUser = Depends(current_user), db: Session = Depends(get_db)):
    return _drive_status(db, project_id, user)


@router.post("/projects/{project_id}/gee/drive/authorization", response_model=GeeDriveAuthorizationView)
def start_gee_drive_authorization(
    project_id: int,
    request: GeeDriveAuthorizationRequest,
    user: StudioUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    _project_for_user(db, project_id, user)
    try:
        gee_project_id = gee_studio.validate_project_id(request.gee_project_id)
        oauth_client = _effective_oauth_client(db, project_id, user.id)
        state, verifier, url = gee_oauth.new_authorization(gee_project_id, oauth_client)
    except gee_studio.GeeStudioError as exc:
        raise HTTPException(status_code=409, detail={"code": exc.code, "message": exc.message}) from exc
    # Los states son de un solo uso y duran diez minutos. Purgar entradas
    # antiguas evita crecimiento indefinido sin alterar autorizaciones activas.
    db.query(StudioGoogleOAuthState).filter(
        StudioGoogleOAuthState.expires_at < datetime.now(timezone.utc) - timedelta(days=1),
    ).delete(synchronize_session=False)
    db.add(StudioGoogleOAuthState(
        state_hash=gee_oauth.state_hash(state),
        project_id=project_id,
        user_id=user.id,
        gee_project_id=gee_project_id,
        oauth_client_id=oauth_client.client_id,
        oauth_client_fingerprint=gee_oauth.client_fingerprint(oauth_client),
        code_verifier=verifier,
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=10),
    ))
    db.commit()
    return GeeDriveAuthorizationView(authorization_url=url)


@router.post("/projects/{project_id}/gee/drive/complete", response_model=GeeDriveStatusView)
def complete_gee_drive_authorization(
    project_id: int,
    request: GeeDriveCompleteRequest,
    user: StudioUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    _project_for_user(db, project_id, user)
    pending = db.query(StudioGoogleOAuthState).filter(
        StudioGoogleOAuthState.state_hash == gee_oauth.state_hash(request.state),
    ).with_for_update().first()
    now = datetime.now(timezone.utc)
    if pending is None or pending.project_id != project_id or pending.user_id != user.id or pending.consumed_at is not None or pending.expires_at <= now:
        raise HTTPException(status_code=400, detail={"code": "GEE_OAUTH_STATE_INVALID", "message": "La autorización expiró, ya se usó o pertenece a otro usuario/proyecto."})
    code_verifier = pending.code_verifier
    pending.consumed_at = now
    pending.code_verifier = ""
    db.commit()  # consume antes de la llamada externa: ni un reintento puede reutilizar el código
    try:
        oauth_client = _effective_oauth_client(db, project_id, user.id)
        fingerprint = gee_oauth.client_fingerprint(oauth_client)
        if (
            (pending.oauth_client_id and pending.oauth_client_id != oauth_client.client_id)
            or (pending.oauth_client_fingerprint and pending.oauth_client_fingerprint != fingerprint)
        ):
            raise gee_studio.GeeStudioError("GEE_OAUTH_CLIENT_CHANGED", "El cliente OAuth cambió desde que se inició la autorización. Inicia la conexión Google nuevamente.")
        subject, email, refresh_token = gee_oauth.exchange_code(request.code, code_verifier, oauth_client)
        encrypted = gee_oauth.encrypt_refresh_token(refresh_token)
    except gee_studio.GeeStudioError as exc:
        response_status = 409 if exc.code in {"GEE_OAUTH_REDIRECT_CHANGED", "GEE_OAUTH_CLIENT_CHANGED"} else 502
        raise HTTPException(status_code=response_status, detail={"code": exc.code, "message": exc.message}) from exc
    saved = _google_connection(db, project_id, user.id)
    if saved is None:
        saved = StudioGoogleConnection(project_id=project_id, user_id=user.id)
        db.add(saved)
    saved.google_subject = subject
    saved.google_email = email
    saved.gee_project_id = pending.gee_project_id
    saved.oauth_client_id = oauth_client.client_id
    saved.oauth_client_source = oauth_client.source
    saved.oauth_client_fingerprint = fingerprint
    saved.refresh_token_ciphertext = encrypted
    db.commit()
    return _drive_status(db, project_id, user)


@router.delete("/projects/{project_id}/gee/drive", status_code=204)
def disconnect_gee_drive(project_id: int, user: StudioUser = Depends(current_user), db: Session = Depends(get_db)):
    _project_for_user(db, project_id, user)
    saved = _google_connection(db, project_id, user.id)
    if saved is not None:
        db.delete(saved)
        db.commit()
    return None


@router.post("/projects/{project_id}/gee/drive/oauth-client", response_model=GeeDriveStatusView)
async def upload_gee_oauth_client(
    project_id: int,
    file: UploadFile = File(...),
    user: StudioUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    """Guarda un cliente OAuth Web cifrado y sólo para el usuario/proyecto."""

    _project_for_user(db, project_id, user)
    if Path(file.filename or "").suffix.lower() != ".json":
        await file.close()
        raise HTTPException(status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail="Sube el JSON de un cliente OAuth Web de Google")
    try:
        raw = await file.read(gee_oauth.MAX_OAUTH_CLIENT_BYTES + 1)
        oauth_client = gee_oauth.parse_user_client_json(raw)
        secret_ciphertext = gee_oauth.encrypt_client_secret(oauth_client.client_secret)
    except gee_studio.GeeStudioError as exc:
        response_status = status.HTTP_413_REQUEST_ENTITY_TOO_LARGE if exc.code == "GEE_OAUTH_CLIENT_TOO_LARGE" else status.HTTP_422_UNPROCESSABLE_ENTITY
        raise HTTPException(status_code=response_status, detail={"code": exc.code, "message": exc.message}) from exc
    finally:
        await file.close()

    saved = _user_oauth_client(db, project_id, user.id)
    if saved is None:
        saved = StudioGoogleOAuthClient(project_id=project_id, user_id=user.id)
        db.add(saved)
    saved.client_id = oauth_client.client_id
    saved.client_secret_ciphertext = secret_ciphertext
    saved.redirect_uri = oauth_client.redirect_uri
    # El refresh token está ligado al client_id que lo emitió. Reautorizar es
    # obligatorio al reemplazar credenciales; sólo afecta a este usuario/proyecto.
    db.query(StudioGoogleConnection).filter(
        StudioGoogleConnection.project_id == project_id,
        StudioGoogleConnection.user_id == user.id,
    ).delete(synchronize_session=False)
    db.query(StudioGoogleOAuthState).filter(
        StudioGoogleOAuthState.project_id == project_id,
        StudioGoogleOAuthState.user_id == user.id,
    ).delete(synchronize_session=False)
    db.commit()
    return _drive_status(db, project_id, user)


@router.delete("/projects/{project_id}/gee/drive/oauth-client", response_model=GeeDriveStatusView)
def delete_gee_oauth_client(project_id: int, user: StudioUser = Depends(current_user), db: Session = Depends(get_db)):
    """Elimina el cliente aportado por el usuario sin tocar el cliente de plataforma."""

    _project_for_user(db, project_id, user)
    saved = _user_oauth_client(db, project_id, user.id)
    if saved is not None:
        db.delete(saved)
        db.query(StudioGoogleConnection).filter(
            StudioGoogleConnection.project_id == project_id,
            StudioGoogleConnection.user_id == user.id,
        ).delete(synchronize_session=False)
        db.query(StudioGoogleOAuthState).filter(
            StudioGoogleOAuthState.project_id == project_id,
            StudioGoogleOAuthState.user_id == user.id,
        ).delete(synchronize_session=False)
        db.commit()
    return _drive_status(db, project_id, user)


@router.post("/projects/{project_id}/gee/credentials", response_model=GeeStatusView)
async def upload_gee_credentials(
    project_id: int,
    gee_project_id: str = Form(..., min_length=1, max_length=64),
    file: UploadFile = File(...),
    user: StudioUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    """Guarda un JSON de servicio localmente; nunca lo retorna ni lo persiste en JSONB."""

    _project_for_user(db, project_id, user)
    filename = Path(file.filename or "").name
    if Path(filename).suffix.lower() != ".json":
        raise HTTPException(status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail="La credencial debe ser un archivo JSON")
    raw = await file.read(gee_studio.MAX_CREDENTIAL_BYTES + 1)
    try:
        payload = gee_studio.parse_service_account(raw)
        configured_project = gee_studio.validate_project_id(gee_project_id.strip() or payload["project_id"])
        path, _, digest = gee_studio.save_service_account(DATA_ROOT, project_id, raw, owner_id=user.id)
    except gee_studio.GeeStudioError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail={"code": exc.code, "message": exc.message}) from exc
    finally:
        await file.close()

    # Se conserva sólo metadata operativa; la clave privada queda en el volumen
    # local y el endpoint no ofrece una ruta para leerla.
    db.add(StudioArtifact(
        id=uuid.uuid4().hex,
        project_id=project_id,
        owner_id=user.id,
        artifact_type="gee_credentials",
        storage_path=str(path),
        mime_type="application/json",
        checksum_sha256=digest,
        size_bytes=len(raw),
        artifact_metadata={
            "project_id": configured_project,
            "service_account_email": payload["client_email"],
            "credential_kind": "service_account",
        },
    ))
    db.commit()
    connection = _gee_connection(db, project_id, user, mode="service")
    try:
        result = gee_studio.test_connection(connection)
    except gee_studio.GeeStudioError as exc:
        return _gee_status_view(connection, status_value="configured", message=f"Credenciales guardadas; la prueba falló: {exc.message}")
    return _gee_status_view(connection, status_value=str(result["status"]), message="Conexión GEE validada correctamente.")


@router.post("/projects/{project_id}/gee/test", response_model=GeeStatusView)
def test_gee_connection(project_id: int, mode: str = Query(default="auto", pattern="^(auto|google|service)$"), user: StudioUser = Depends(current_user), db: Session = Depends(get_db)):
    try:
        connection = _gee_connection(db, project_id, user, mode=mode)
    except gee_studio.GeeStudioError as exc:
        raise HTTPException(status_code=409, detail={"code": exc.code, "message": exc.message}) from exc
    if not connection.configured:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail={"code": "GEE_NOT_CONFIGURED", "message": "Configura las credenciales GEE antes de probar la conexión."})
    try:
        result = gee_studio.test_connection(connection)
    except gee_studio.GeeStudioError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail={"code": exc.code, "message": exc.message}) from exc
    return _gee_status_view(connection, status_value=str(result["status"]), message="Conexión GEE validada correctamente.")


@router.post("/projects/{project_id}/gee/asset", response_model=GeeAssetView)
def inspect_gee_asset(
    project_id: int,
    request: GeeAssetInspectRequest,
    user: StudioUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    try:
        connection = _gee_connection(db, project_id, user, mode=request.credential_mode)
    except gee_studio.GeeStudioError as exc:
        raise HTTPException(status_code=409, detail={"code": exc.code, "message": exc.message}) from exc
    if not connection.configured:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail={"code": "GEE_NOT_CONFIGURED", "message": "Configura las credenciales GEE antes de consultar assets."})
    try:
        result = gee_studio.inspect_asset(connection, request.asset_id)
    except gee_studio.GeeStudioError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail={"code": exc.code, "message": exc.message}) from exc
    return GeeAssetView.model_validate(result)


@router.get("/projects", response_model=list[ProjectView])
def list_projects(user: StudioUser = Depends(current_user), db: Session = Depends(get_db)):
    return (
        db.query(StudioProject)
        .join(StudioProjectMember, StudioProjectMember.project_id == StudioProject.id)
        .filter(StudioProjectMember.user_id == user.id)
        .order_by(StudioProject.updated_at.desc())
        .all()
    )


@router.post("/projects", response_model=ProjectView, status_code=status.HTTP_201_CREATED)
def create_project(
    request: ProjectCreate,
    user: StudioUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    project = StudioProject(
        name=request.name.strip(),
        slug=_slugify(request.name),
        description=request.description.strip() if request.description else None,
        owner_id=user.id,
    )
    db.add(project)
    db.flush()
    db.add(StudioProjectMember(project_id=project.id, user_id=user.id, role="owner"))
    db.commit()
    db.refresh(project)
    return project


@router.get("/projects/{project_id}/layers", response_model=list[LayerView])
def list_layers(
    project_id: int,
    user: StudioUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    _project_for_user(db, project_id, user)
    layers = db.query(StudioLayer).filter(StudioLayer.project_id == project_id).order_by(StudioLayer.created_at.desc()).all()
    return [_layer_view(layer) for layer in layers]


@router.post("/projects/{project_id}/jobs", response_model=JobView, status_code=status.HTTP_202_ACCEPTED)
def create_job(project_id: int, request: JobCreate, user: StudioUser = Depends(current_user), db: Session = Depends(get_db)):
    _project_for_user(db, project_id, user)
    job = StudioJob(id=uuid.uuid4().hex, project_id=project_id, owner_id=user.id, job_type=request.job_type,
                    status="queued", progress=0.0, parameters=request.parameters)
    db.add(job)
    db.commit()
    db.refresh(job)
    return job


@router.get("/jobs/{job_id}", response_model=JobView)
def get_job(job_id: str, user: StudioUser = Depends(current_user), db: Session = Depends(get_db)):
    job = db.query(StudioJob).filter(StudioJob.id == job_id, StudioJob.owner_id == user.id).first()
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job no encontrado")
    if job.job_type == "gee_stack_drive_export" and job.status in ACTIVE_GEE_JOB_STATUSES:
        _reconcile_gee_drive_job(db, job)
    return job


@router.post("/jobs/{job_id}/cancel", response_model=JobView, status_code=status.HTTP_202_ACCEPTED)
def cancel_gee_job(
    job_id: str,
    background_tasks: BackgroundTasks,
    user: StudioUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    """Solicita la cancelación de una tarea de generación GEE del usuario."""

    job = db.query(StudioJob).filter(StudioJob.id == job_id).with_for_update().first()
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Operación no encontrada")
    _project_for_user(db, job.project_id, user)
    if job.owner_id != user.id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Solo quien inició la operación puede cancelarla")
    if job.job_type not in {"gee_dataset_download", "gee_stack_drive_export", "tessera_preparation", "tessera_dataset_generation"}:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Esta operación no admite cancelación desde GeoCrop")
    if job.status == "cancelled":
        return job
    if job.status in {"succeeded", "failed"}:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="La operación ya terminó")
    if job.status == "queued":
        job.status = "cancelled"
        job.progress = 1.0
        job.error_code = None
        job.error_message = None
        job.parameters = {**(job.parameters or {}), "cancel_requested": True, "stage": "Operación GEE cancelada antes de iniciar"}
    elif job.status == "running":
        job.status = "cancelling"
        job.parameters = {**(job.parameters or {}), "cancel_requested": True, "stage": "Cancelación solicitada; esperando confirmación de Earth Engine"}
    db.commit()
    db.refresh(job)
    if job.status == "cancelling" and job.job_type == "gee_stack_drive_export":
        background_tasks.add_task(_cancel_gee_drive_job, job_id=job.id, owner_id=user.id)
    elif job.status == "cancelling" and job.job_type in {"tessera_preparation", "tessera_dataset_generation"}:
        background_tasks.add_task(_cancel_tessera_worker_task, job_id=job.id)
    return job


@router.get("/projects/{project_id}/gee/jobs", response_model=list[JobView])
def list_gee_jobs(project_id: int, user: StudioUser = Depends(current_user), db: Session = Depends(get_db)):
    """Lista las operaciones GEE recientes del usuario para recuperar su estado."""

    _project_for_user(db, project_id, user)
    jobs = (
        db.query(StudioJob)
        .filter(
            StudioJob.project_id == project_id,
            StudioJob.owner_id == user.id,
            StudioJob.job_type.in_(GEE_JOB_TYPES),
        )
        .order_by(StudioJob.created_at.desc())
        .limit(10)
        .all()
    )
    for job in jobs:
        if job.job_type == "gee_stack_drive_export" and job.status in ACTIVE_GEE_JOB_STATUSES:
            _reconcile_gee_drive_job(db, job)
    return jobs


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def _reconcile_gee_drive_job(db: Session, job: StudioJob) -> None:
    """Lee el estado remoto bajo la identidad del dueño, aun tras reiniciar API."""
    job_id, owner_id, project_id = job.id, job.owner_id, job.project_id

    def lock_current() -> StudioJob | None:
        return (
            db.query(StudioJob)
            .filter(StudioJob.id == job_id, StudioJob.owner_id == owner_id)
            .populate_existing()
            .with_for_update()
            .first()
        )

    def save_updates(updates: dict, *, status_value: str | None = None, progress: float | None = None,
                     error_code: str | None = None, error_message: str | None = None,
                     clear_error: bool = False) -> StudioJob | None:
        current = lock_current()
        if current is None or current.status not in ACTIVE_GEE_JOB_STATUSES:
            db.rollback()
            return None
        current.parameters = {**(current.parameters or {}), **updates}
        if status_value is not None:
            current.status = status_value
        if progress is not None:
            current.progress = progress
        if clear_error:
            current.error_code = None
            current.error_message = None
        elif error_code is not None:
            current.error_code = error_code
            current.error_message = error_message
        db.commit()
        return current

    current = lock_current()
    if current is None or current.status not in ACTIVE_GEE_JOB_STATUSES:
        db.rollback()
        return
    job_parameters = dict(current.parameters or {})
    created_at = current.created_at
    updated_at = current.updated_at
    task_id = str(job_parameters.get("gee_task_id") or "")
    prefix = str(job_parameters.get("file_name_prefix") or "")
    db.commit()

    if not task_id:
        saved = _google_connection(db, project_id, owner_id) if prefix else None
        if prefix and saved is None:
            save_updates({"monitoring_status": "authorization_required", "stage": "Conexión Google desconectada; vuelve a conectarla para localizar la tarea"})
            return
        if saved is not None:
            if not _drive_identity_matches(saved, job_parameters):
                save_updates({"monitoring_status": "authorization_required", "stage": "Conecta la misma cuenta Google y proyecto GEE con que solicitaste esta exportación"})
                return
            try:
                task_id = gee_studio.find_drive_task_by_description(_drive_connection(db, project_id, owner_id, saved), prefix) or ""
            except gee_studio.GeeStudioError as exc:
                save_updates({"monitoring_status": "unavailable", "stage": f"No se pudo consultar GEE: {exc.message}"})
                return
            if task_id:
                current = save_updates({"gee_task_id": task_id, "stage": "Tarea recuperada de Earth Engine tras reinicio"})
                if current is None:
                    return
        if not task_id:
            if (datetime.now(timezone.utc) - _utc(created_at)).total_seconds() > 600:
                current = lock_current()
                if current is None or current.status not in ACTIVE_GEE_JOB_STATUSES:
                    db.rollback()
                    return
                cancelled = current.status == "cancelling" or bool((current.parameters or {}).get("cancel_requested"))
                current.status = "cancelled" if cancelled else "failed"
                current.progress = 1.0
                if cancelled:
                    current.error_code = None
                    current.error_message = None
                    stage = "Operación GEE cancelada; no se encontró una tarea activa en Earth Engine"
                else:
                    current.error_code = "GEE_JOB_NOT_FOUND"
                    current.error_message = "No se encontró una tarea GEE para esta solicitud. Puedes iniciarla de nuevo."
                    stage = "No se encontró la exportación en GEE"
                current.parameters = {**(current.parameters or {}), "stage": stage}
                db.commit()
            return

    if updated_at is not None and (datetime.now(timezone.utc) - _utc(updated_at)).total_seconds() < 5:
        return
    saved = _google_connection(db, project_id, owner_id)
    if saved is None:
        save_updates({"monitoring_status": "authorization_required", "stage": "Conexión Google desconectada; vuelve a conectarla para consultar la tarea"})
        return
    if not _drive_identity_matches(saved, job_parameters):
        save_updates({"monitoring_status": "authorization_required", "stage": "Conecta la misma cuenta Google y proyecto GEE con que solicitaste esta exportación"})
        return
    connection = _drive_connection(db, project_id, owner_id, saved)
    try:
        remote = gee_studio.drive_task_status(connection, task_id)
    except gee_studio.GeeStudioError as exc:
        save_updates({"monitoring_status": "unavailable", "stage": f"No se pudo consultar GEE: {exc.message}"})
        return

    remote_state = str(remote.get("state") or "UNKNOWN").upper()
    current = lock_current()
    if current is None or current.status not in ACTIVE_GEE_JOB_STATUSES:
        db.rollback()
        return
    cancel_requested = current.status == "cancelling" or bool((current.parameters or {}).get("cancel_requested"))
    if cancel_requested and remote_state in {"READY", "PENDING", "RUNNING"}:
        db.commit()  # Release the row lock before waiting on the remote cancel request.
        try:
            remote_state = gee_studio.cancel_drive_task(connection, task_id)
        except gee_studio.GeeStudioError as exc:
            save_updates({
                "gee_task_state": str(remote.get("state") or "UNKNOWN").upper(),
                "monitoring_status": "cancel_pending",
                "stage": f"Cancelación pendiente; se reintentará con Earth Engine: {exc.message}",
            })
            return
        current = lock_current()
        if current is None or current.status not in ACTIVE_GEE_JOB_STATUSES:
            db.rollback()
            return

    parameters = {**(current.parameters or {}), "gee_task_state": remote_state}
    parameters.pop("monitoring_status", None)
    cancel_requested = current.status == "cancelling" or bool(parameters.get("cancel_requested"))
    if remote_state in {"COMPLETED", "SUCCEEDED"}:
        status_value, progress = "succeeded", 1.0
        current.error_code = None
        current.error_message = None
        parameters["stage"] = "GEE completó la exportación; busca el GeoTIFF en la carpeta EarthEngine de tu Drive"
    elif remote_state in {"FAILED", "CANCELLED", "CANCELED"}:
        status_value, progress = "cancelled" if remote_state in {"CANCELLED", "CANCELED"} and cancel_requested else "failed", 1.0
        if status_value == "cancelled":
            current.error_code = None
            current.error_message = None
            parameters["stage"] = "Operación GEE cancelada"
        else:
            current.error_code = "GEE_DRIVE_TASK_" + remote_state
            current.error_message = str(remote.get("error_message") or f"La tarea Earth Engine terminó en {remote_state}.")[:500]
            parameters["stage"] = "La exportación falló en Earth Engine"
    elif remote_state in {"CANCELLING", "CANCEL_REQUESTED"}:
        status_value, progress = "cancelling", None
        parameters["stage"] = "Earth Engine está cancelando la exportación"
    elif remote_state == "RUNNING":
        status_value, progress = ("cancelling" if cancel_requested else "running"), 0.6
        parameters["stage"] = "Earth Engine está cancelando la exportación" if cancel_requested else "Earth Engine está construyendo y exportando el composite a Drive"
    elif remote_state in {"READY", "PENDING"}:
        status_value, progress = ("cancelling" if cancel_requested else "running"), 0.3
        parameters["stage"] = "Cancelación enviada; esperando confirmación de Earth Engine" if cancel_requested else "En cola de procesamiento de Earth Engine"
    elif remote_state == "UNSUBMITTED" and (datetime.now(timezone.utc) - _utc(current.created_at)).total_seconds() > 120:
        status_value, progress = ("cancelled" if cancel_requested else "failed"), 1.0
        if cancel_requested:
            current.error_code = None
            current.error_message = None
            parameters["stage"] = "Operación GEE cancelada antes de iniciar la exportación"
        else:
            current.error_code = "GEE_JOB_INTERRUPTED"
            current.error_message = "La API se interrumpió antes de iniciar la tarea en Earth Engine. Puedes solicitarla de nuevo."
            parameters["stage"] = "No se inició en GEE"
    else:
        status_value, progress = current.status, None
        parameters["monitoring_status"] = "unknown"
        parameters["stage"] = "Earth Engine aún no entrega un estado verificable; se volverá a consultar"

    current.parameters = parameters
    current.status = status_value
    if progress is not None:
        current.progress = progress
    db.commit()


@router.get("/ml/algorithms", response_model=list[AlgorithmView])
def list_algorithms(user: StudioUser = Depends(current_user)):
    algorithms = [
        AlgorithmView(id="random_forest", display_name="Random Forest", available=True,
                      capabilities=["classification", "probability", "feature_importance"]),
        AlgorithmView(id="xgboost", display_name="XGBoost", available=True,
                      capabilities=["classification", "probability", "feature_importance"]),
    ]
    for module_name, algorithm_id, display_name in (
        ("catboost", "catboost", "CatBoost"),
        ("lightgbm", "lightgbm", "LightGBM"),
    ):
        try:
            __import__(module_name)
        except ImportError:
            algorithms.append(AlgorithmView(
                id=algorithm_id,
                display_name=display_name,
                available=False,
                reason=f"Dependencia opcional '{module_name}' no instalada en este runtime",
                capabilities=["classification", "probability"],
            ))
        else:
            algorithms.append(AlgorithmView(
                id=algorithm_id,
                display_name=display_name,
                available=True,
                capabilities=["classification", "probability", "feature_importance"],
            ))
    return algorithms


@router.get("/projects/{project_id}/datasets", response_model=list[DatasetView])
def list_datasets(project_id: int, user: StudioUser = Depends(current_user), db: Session = Depends(get_db)):
    _project_for_user(db, project_id, user)
    rows = db.query(StudioDataset).filter(StudioDataset.project_id == project_id).order_by(StudioDataset.created_at.desc()).all()
    return [_dataset_view(row) for row in rows]


@router.patch("/projects/{project_id}/datasets/{dataset_id}", response_model=DatasetView)
def rename_dataset(
    project_id: int,
    dataset_id: int,
    request: DatasetRenameRequest,
    user: StudioUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    _project_for_user(db, project_id, user)
    name = request.name.strip()
    if not name:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="El nombre del dataset no puede quedar vacío.")
    dataset = db.query(StudioDataset).filter(
        StudioDataset.id == dataset_id,
        StudioDataset.project_id == project_id,
    ).first()
    if dataset is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset no encontrado en el proyecto")
    dataset.name = name
    db.commit()
    db.refresh(dataset)
    return _dataset_view(dataset)


@router.get("/projects/{project_id}/datasets/{dataset_id}/download")
def download_dataset(project_id: int, dataset_id: int, user: StudioUser = Depends(current_user), db: Session = Depends(get_db)):
    _project_for_user(db, project_id, user)
    dataset = db.query(StudioDataset).filter(
        StudioDataset.id == dataset_id,
        StudioDataset.project_id == project_id,
    ).first()
    if dataset is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset no encontrado en el proyecto")

    project_root = DATA_ROOT / "projects" / str(project_id)
    managed_file = _managed_file_for_removal(dataset.storage_path, project_root)
    if managed_file is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="El archivo CSV del dataset no está disponible")

    download_name = SAFE_NAME.sub("_", dataset.name).strip("._") or f"dataset-{dataset.id}"
    if not download_name.lower().endswith(".csv"):
        download_name = f"{download_name}.csv"
    return FileResponse(managed_file, media_type="text/csv; charset=utf-8", filename=download_name)


@router.delete("/projects/{project_id}/datasets/{dataset_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_dataset(project_id: int, dataset_id: int, user: StudioUser = Depends(current_user), db: Session = Depends(get_db)):
    _project_for_user(db, project_id, user)
    dataset = (
        db.query(StudioDataset)
        .filter(StudioDataset.id == dataset_id, StudioDataset.project_id == project_id)
        .with_for_update()
        .first()
    )
    if dataset is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset no encontrado en el proyecto")

    linked_experiments = db.query(StudioExperiment.id).filter(StudioExperiment.dataset_id == dataset.id).count()
    if linked_experiments:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"No se puede eliminar: {linked_experiments} experimento(s)/modelo(s) dependen de este dataset. Elimínalos primero.",
        )

    other_dataset_uses_path = db.query(StudioDataset.id).filter(
        StudioDataset.id != dataset.id,
        StudioDataset.storage_path == dataset.storage_path,
    ).first() is not None
    paths_to_remove: set[str] = set()
    artifact_keeps_file = False

    artifacts = db.query(StudioArtifact).filter(
        StudioArtifact.project_id == project_id,
        StudioArtifact.artifact_type.in_(("dataset_csv", "gee_dataset_csv")),
        StudioArtifact.storage_path == dataset.storage_path,
    ).all()
    for artifact in artifacts:
        artifact_is_referenced = (
            db.query(StudioLayer.id).filter(StudioLayer.artifact_id == artifact.id).first() is not None
            or db.query(StudioExperiment.id).filter(StudioExperiment.model_artifact_id == artifact.id).first() is not None
            or db.query(StudioPrediction.id).filter(StudioPrediction.model_artifact_id == artifact.id).first() is not None
        )
        if artifact_is_referenced:
            artifact_keeps_file = True
            continue
        db.delete(artifact)
        if not other_dataset_uses_path:
            paths_to_remove.add(artifact.storage_path)

    if not other_dataset_uses_path and not artifact_keeps_file:
        paths_to_remove.add(dataset.storage_path)

    db.delete(dataset)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="No se pudo eliminar el dataset porque otro proceso lo está utilizando. Actualiza la lista e inténtalo de nuevo.",
        ) from exc
    logger.info("dataset_deleted project_id=%s dataset_id=%s user_id=%s", project_id, dataset_id, user.id)

    project_root = DATA_ROOT / "projects" / str(project_id)
    for raw_path in paths_to_remove:
        managed_file = _managed_file_for_removal(raw_path, project_root)
        if managed_file is None:
            logger.warning("Se omitió limpiar un archivo de dataset fuera de su ruta administrada (proyecto %s)", project_id)
            continue
        try:
            managed_file.unlink(missing_ok=True)
        except OSError:
            logger.exception("No se pudo limpiar un archivo del dataset eliminado (proyecto %s)", project_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/projects/{project_id}/datasets", response_model=DatasetView, status_code=status.HTTP_201_CREATED)
async def upload_dataset(
    project_id: int,
    file: UploadFile = File(...),
    target_column: str | None = Form(default=None),
    user: StudioUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    _project_for_user(db, project_id, user)
    filename = Path(file.filename or "").name
    if Path(filename).suffix.lower() != ".csv":
        raise HTTPException(status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail="En esta versión se acepta CSV")

    dataset_id = uuid.uuid4().hex
    dataset_dir = DATA_ROOT / "projects" / str(project_id) / "datasets"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    storage_path = dataset_dir / f"{dataset_id}_{SAFE_NAME.sub('_', filename)}"
    digest = hashlib.sha256()
    size = 0
    try:
        with storage_path.open("wb") as target:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_DATASET_BYTES:
                    raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail="El dataset supera el límite permitido")
                digest.update(chunk)
                target.write(chunk)

        import pandas as pd

        try:
            frame = pd.read_csv(storage_path, nrows=DATASET_PROFILE_MAX_ROWS)
        except Exception as exc:
            logger.info(
                "No se pudo leer el CSV del proyecto %s (%s)",
                project_id,
                type(exc).__name__,
            )
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="CSV inválido o no compatible. Revisa el delimitador, la codificación y los encabezados.",
            ) from exc
        if frame.empty or len(frame.columns) == 0:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="El CSV no contiene filas o columnas")

        resolved_target = target_column.strip() if target_column else next(
            (candidate for candidate in ("target", "label", "clase", "class", "especie") if candidate in frame.columns), None
        )
        if resolved_target and resolved_target not in frame.columns:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=f"La columna target '{resolved_target}' no existe")
        dataset_group_columns = {"polygon_id"}
        dataset_metadata_columns = {"system:index", "especie_original", ".geo"}
        numeric_features = [
            column for column in frame.select_dtypes(include="number").columns
            if column != resolved_target and column not in (dataset_group_columns | dataset_metadata_columns)
        ]
        profile = {
            "columns": [{"name": str(column), "dtype": str(frame[column].dtype), "nulls": int(frame[column].isna().sum())} for column in frame.columns],
            "row_count_sample": int(len(frame)),
            "profile_sampled": len(frame) >= DATASET_PROFILE_MAX_ROWS,
            "column_count": int(len(frame.columns)),
            "numeric_features": [str(column) for column in numeric_features],
            "feature_count": int(len(numeric_features)),
            "target_column": resolved_target,
            "duplicate_rows_sample": int(frame.duplicated().sum()),
        }
        if "polygon_id" in frame.columns:
            profile["group_column"] = "polygon_id"
            profile["group_count_sample"] = int(frame["polygon_id"].nunique(dropna=True))
            profile["grouped_validation_ready"] = bool(frame["polygon_id"].notna().all())
        if "especie_original" in frame.columns:
            profile["source_label_distribution"] = {str(key): int(value) for key, value in frame["especie_original"].value_counts().head(255).items()}
        if resolved_target:
            distribution = frame[resolved_target].value_counts(dropna=False).to_dict()
            profile["class_distribution"] = {str(key): int(value) for key, value in distribution.items()}
        artifact_id = uuid.uuid4().hex
        db.add(StudioArtifact(
            id=artifact_id,
            project_id=project_id,
            owner_id=user.id,
            artifact_type="dataset_csv",
            storage_path=str(storage_path),
            mime_type="text/csv",
            checksum_sha256=digest.hexdigest(),
            size_bytes=size,
            artifact_metadata=profile,
        ))
        dataset = StudioDataset(
            project_id=project_id,
            owner_id=user.id,
            name=Path(filename).stem,
            storage_path=str(storage_path),
            checksum_sha256=digest.hexdigest(),
            size_bytes=size,
            schema=profile,
        )
        db.add(dataset)
        db.commit()
        db.refresh(dataset)
        return _dataset_view(dataset)
    except HTTPException:
        storage_path.unlink(missing_ok=True)
        raise
    except Exception:
        storage_path.unlink(missing_ok=True)
        raise
    finally:
        await file.close()


class _TrainingCancelled(Exception):
    """The owner requested cancellation before a model was published."""


def _stop_training_process(process: multiprocessing.Process) -> None:
    if not process.is_alive():
        process.join(timeout=1)
        return
    try:
        if process.pid and os.getpgid(process.pid) == process.pid:
            os.killpg(process.pid, signal.SIGTERM)
        else:
            process.terminate()
    except ProcessLookupError:
        pass
    process.join(timeout=5)
    if process.is_alive():
        try:
            if process.pid and os.getpgid(process.pid) == process.pid:
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
        except ProcessLookupError:
            pass
        process.join(timeout=2)


def _training_status(job_id: str) -> str | None:
    with SessionLocal() as status_db:
        return status_db.query(StudioJob.status).filter(StudioJob.id == job_id).scalar()


def _run_training_job(
    *,
    project_id: int,
    experiment_id: str,
    job_id: str,
    dataset_path: str,
    algorithm_id: str,
    target_column: str,
    test_size: float,
    auto_tune: bool,
    cv_folds: int,
    search_iterations: int,
    optimize_threshold: bool,
    tuning_metric: str,
    hyperparams: dict,
    classification_mode: str = "binary",
    feature_contract: str | None = None,
    selected_classes: list[str] | None = None,
) -> None:
    """Supervise an isolated fit so cancellation can stop a long native fit."""
    db = SessionLocal()
    heartbeat_stop = threading.Event()
    heartbeat_thread: threading.Thread | None = None
    worker: multiprocessing.Process | None = None
    events = None
    completed = False
    started_at = time.monotonic()
    fit_started_at = None
    model_path = MODEL_ROOT / "projects" / str(project_id) / "experiments" / experiment_id / "model.pkl"
    try:
        job = db.query(StudioJob).filter(StudioJob.id == job_id).with_for_update().first()
        experiment = db.query(StudioExperiment).filter(StudioExperiment.id == experiment_id).first()
        if job is None or experiment is None:
            return
        if job.status == "cancelled" or (job.parameters or {}).get("cancel_requested"):
            raise _TrainingCancelled()
        if job.status != "queued":
            return
        job.status = "running"
        job.progress = 0.03
        job.parameters = {**(job.parameters or {}), "stage": "Iniciando entrenamiento"}
        experiment.status = "running"
        db.commit()
        heartbeat_thread = threading.Thread(
            target=_training_job_heartbeat,
            args=(job_id, heartbeat_stop),
            name=f"training-heartbeat-{job_id[:8]}",
            daemon=True,
        )
        heartbeat_thread.start()

        # Keep public tuning controls separate from algorithm overrides.
        model_overrides = dict(hyperparams or {})
        for control_key in (
            "auto_tune",
            "cv_folds",
            "search_iterations",
            "optimize_threshold",
            "tuning_metric",
            "feature_contract",
            "classification_mode",
            "selected_classes",
        ):
            model_overrides.pop(control_key, None)

        model_path.parent.mkdir(parents=True, exist_ok=True)
        context = multiprocessing.get_context("spawn")
        events = context.Queue()
        from src.models.training_worker import run_training_process
        worker = context.Process(
            target=run_training_process,
            args=(events, {
                "algorithm_id": algorithm_id,
                "config_path": "/app/config/model_config.yaml",
                "dataset_path": dataset_path,
                "model_output": str(model_path),
                "target_column": target_column,
                "test_size": test_size,
                "auto_tune": auto_tune,
                "cv_folds": cv_folds,
                "search_iterations": search_iterations,
                "optimize_threshold": optimize_threshold,
                "tuning_metric": tuning_metric,
                "feature_contract": feature_contract,
                "classification_mode": classification_mode,
                "selected_classes": selected_classes,
                "hyperparams": model_overrides,
            }),
            name=f"training-{job_id[:8]}",
        )
        worker.start()
        fit_started_at = time.monotonic()
        metrics = None
        worker_error = None
        while True:
            if _training_status(job_id) in {None, "cancelling", "cancelled"}:
                raise _TrainingCancelled()
            try:
                message = events.get(timeout=1)
            except Empty:
                if not worker.is_alive():
                    break
                continue
            if message[0] == "progress":
                _persist_training_progress(job_id, message[1], message[2])
            elif message[0] == "result":
                metrics = message[1]
            elif message[0] == "error":
                worker_error = message[1]
            if not worker.is_alive() and (metrics is not None or worker_error is not None):
                break
        worker.join(timeout=2)
        logger.info("training_worker_elapsed job_id=%s seconds=%.3f", job_id, time.monotonic() - fit_started_at)
        if worker_error or metrics is None or worker.exitcode != 0:
            raise RuntimeError(worker_error or f"El proceso de entrenamiento terminó sin resultado (código {worker.exitcode}).")
        from src.models.registry import load_model

        persisted_model = load_model(model_path)
        trained_feature_names = [str(name) for name in getattr(persisted_model, "feature_names", [])]
        digest = hashlib.sha256()
        size = 0
        with model_path.open("rb") as model_file:
            while chunk := model_file.read(1024 * 1024):
                digest.update(chunk)
                size += len(chunk)

        db.expire_all()
        job = db.query(StudioJob).filter(StudioJob.id == job_id).populate_existing().with_for_update().first()
        experiment = db.query(StudioExperiment).filter(StudioExperiment.id == experiment_id).first()
        if job is None or experiment is None or job.status in {"cancelling", "cancelled"}:
            raise _TrainingCancelled()
        artifact_id = uuid.uuid4().hex
        db.add(StudioArtifact(
            id=artifact_id,
            project_id=project_id,
            owner_id=job.owner_id,
            artifact_type="model_checkpoint",
            storage_path=str(model_path),
            mime_type="application/octet-stream",
            checksum_sha256=digest.hexdigest(),
            size_bytes=size,
            artifact_metadata={
                "algorithm_id": algorithm_id,
                "experiment_id": experiment_id,
                "classification_mode": classification_mode,
                "class_names": list(getattr(persisted_model, "class_names", []) or []),
                "feature_contract": feature_contract,
                "feature_names": trained_feature_names,
                "metrics": metrics,
            },
        ))
        job.status = "succeeded"
        job.progress = 1.0
        job.parameters = {**(job.parameters or {}), "stage": "Entrenamiento completado"}
        experiment.status = "succeeded"
        experiment.metrics = metrics
        experiment.model_artifact_id = artifact_id
        db.commit()
        completed = True
    except _TrainingCancelled:
        db.rollback()
        if worker is not None:
            _stop_training_process(worker)
        job = db.query(StudioJob).filter(StudioJob.id == job_id).with_for_update().first()
        experiment = db.query(StudioExperiment).filter(StudioExperiment.id == experiment_id).first()
        if job is not None and job.status not in {"succeeded", "failed"}:
            job.status = "cancelled"
            job.parameters = {**(job.parameters or {}), "cancel_requested": True, "stage": "Entrenamiento cancelado"}
            job.error_code = None
            job.error_message = None
        if experiment is not None and experiment.status not in {"succeeded", "failed"}:
            experiment.status = "cancelled"
            experiment.metrics = {"interruption_reason": "Entrenamiento cancelado por el usuario."}
        db.commit()
    except Exception as exc:  # el estado visible debe cerrarse también en error
        db.rollback()
        if worker is not None:
            _stop_training_process(worker)
        job = db.query(StudioJob).filter(StudioJob.id == job_id).first()
        experiment = db.query(StudioExperiment).filter(StudioExperiment.id == experiment_id).first()
        cancelled = job is not None and (job.status in {"cancelling", "cancelled"} or (job.parameters or {}).get("cancel_requested"))
        if job is not None and cancelled:
            job.status = "cancelled"
            job.parameters = {**(job.parameters or {}), "stage": "Entrenamiento cancelado"}
        elif job is not None:
            job.status = "failed"
            job.error_code = "TRAINING_FAILED"
            job.error_message = str(exc)[:1000]
            job.parameters = {**(job.parameters or {}), "stage": "Entrenamiento fallido"}
        if experiment is not None:
            experiment.status = "cancelled" if cancelled else "failed"
            experiment.metrics = {"interruption_reason": "Entrenamiento cancelado por el usuario."} if cancelled else {"error": str(exc)[:1000]}
        db.commit()
    finally:
        logger.info("training_total_timing job_id=%s seconds=%.3f completed=%s", job_id, time.monotonic() - started_at, completed)
        if worker is not None:
            _stop_training_process(worker)
        if events is not None:
            events.cancel_join_thread()
            events.close()
        if not completed:
            model_path.unlink(missing_ok=True)
        heartbeat_stop.set()
        if heartbeat_thread is not None:
            heartbeat_thread.join(timeout=2)
        db.close()


def _persist_training_progress(job_id: str, progress: float, stage: str) -> None:
    """Persist real training progress without coupling the model code to SQLAlchemy."""

    progress_db = SessionLocal()
    try:
        job = progress_db.query(StudioJob).filter(StudioJob.id == job_id).first()
        if job is None or job.status != "running":
            return
        job.progress = max(float(job.progress or 0.0), min(max(float(progress), 0.0), 0.99))
        job.parameters = {**(job.parameters or {}), "stage": stage}
        progress_db.commit()
    except Exception:
        progress_db.rollback()
        logger.exception("No se pudo guardar el progreso del entrenamiento %s", job_id)
    finally:
        progress_db.close()


def _training_job_heartbeat(job_id: str, stop_event: threading.Event) -> None:
    """Refresh the job timestamp during long model fits, without faking progress."""

    while not stop_event.wait(30):
        heartbeat_db = SessionLocal()
        try:
            job = heartbeat_db.query(StudioJob).filter(StudioJob.id == job_id).first()
            if job is None or job.status != "running":
                return
            job.updated_at = datetime.now(timezone.utc)
            heartbeat_db.commit()
        except Exception:
            heartbeat_db.rollback()
            logger.exception("No se pudo actualizar la señal del entrenamiento %s", job_id)
        finally:
            heartbeat_db.close()


@router.get("/projects/{project_id}/experiments", response_model=list[ExperimentView])
def list_experiments(project_id: int, user: StudioUser = Depends(current_user), db: Session = Depends(get_db)):
    _project_for_user(db, project_id, user)
    rows = db.query(StudioExperiment).filter(StudioExperiment.project_id == project_id).order_by(StudioExperiment.created_at.desc()).all()
    return [_experiment_view(row) for row in rows]


@router.get("/projects/{project_id}/model-artifacts", response_model=list[ModelArtifactView])
def list_imported_models(project_id: int, user: StudioUser = Depends(current_user), db: Session = Depends(get_db)):
    _project_for_user(db, project_id, user)
    artifacts = (
        db.query(StudioArtifact)
        .filter(
            StudioArtifact.project_id == project_id,
            StudioArtifact.artifact_type == "model_checkpoint",
        )
        .order_by(StudioArtifact.created_at.desc())
        .all()
    )
    return [
        _model_artifact_view(artifact)
        for artifact in artifacts
        if (artifact.artifact_metadata or {}).get("origin") == "uploaded_portable_bundle"
    ]


@router.post("/projects/{project_id}/model-artifacts", response_model=ModelArtifactView, status_code=status.HTTP_201_CREATED)
async def upload_model_artifact(
    project_id: int,
    file: UploadFile = File(...),
    user: StudioUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    _project_for_user(db, project_id, user)
    filename = Path(file.filename or "").name
    source_format = Path(filename).suffix.lower()
    if source_format not in {".zip", ".pkl"}:
        raise HTTPException(status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail="Sube un modelo portable .zip o un checkpoint GeoCropAI .pkl de confianza")

    artifact_id = uuid.uuid4().hex
    target_path = MODEL_ROOT / "projects" / str(project_id) / "imports" / artifact_id / "model.zip"
    target_path.parent.mkdir(parents=True, exist_ok=True)
    queue_dir: Path | None = None
    source_digest = hashlib.sha256()
    source_size = 0
    try:
        # Release the authorization read transaction before a potentially long
        # file transfer or isolated pickle conversion.
        db.commit()
        if source_format == ".pkl":
            MODEL_IMPORT_QUEUE_ROOT.mkdir(parents=True, exist_ok=True)
            os.chmod(MODEL_IMPORT_QUEUE_ROOT, 0o700)
            import_job_id = uuid.uuid4().hex
            queue_dir = MODEL_IMPORT_QUEUE_ROOT / import_job_id
            queue_dir.mkdir(mode=0o700)
            upload_path = queue_dir / "model.pkl"
        else:
            upload_path = target_path

        with upload_path.open("xb") as target:
            os.chmod(upload_path, 0o600)
            while chunk := await file.read(1024 * 1024):
                source_size += len(chunk)
                if source_size > MAX_MODEL_UPLOAD_BYTES:
                    maximum_mib = MAX_MODEL_UPLOAD_BYTES // (1024 * 1024)
                    raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail=f"El archivo de modelo supera el límite de {maximum_mib} MiB")
                source_digest.update(chunk)
                target.write(chunk)

        checksum = source_digest.hexdigest()
        size = source_size
        if source_format == ".pkl":
            assert queue_dir is not None
            request_path = queue_dir / "request.json"
            request_path.write_text(json.dumps({"display_name": Path(filename).stem[:180]}), encoding="utf-8")
            os.chmod(request_path, 0o600)
            queued_status = queue_dir / ".status.tmp"
            queued_status.write_text(json.dumps({"state": "queued"}), encoding="utf-8")
            os.chmod(queued_status, 0o600)
            os.replace(queued_status, queue_dir / "status.json")

            deadline = time.monotonic() + MODEL_IMPORT_WAIT_SECONDS
            converted_path = queue_dir / "converted.zip"
            while time.monotonic() < deadline:
                try:
                    status_payload = json.loads((queue_dir / "status.json").read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    status_payload = {}
                conversion_state = status_payload.get("state") if isinstance(status_payload, dict) else None
                if conversion_state == "failed":
                    detail = status_payload.get("message")
                    raise HTTPException(
                        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                        detail=detail if isinstance(detail, str) else "No se pudo convertir el checkpoint .pkl.",
                    )
                if conversion_state == "succeeded":
                    if converted_path.is_symlink() or not converted_path.is_file():
                        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="El conversor no entregó un paquete portable válido.")
                    expected_size = int(status_payload.get("size_bytes", 0))
                    size = converted_path.stat().st_size
                    if size <= 0 or size > MAX_MODEL_UPLOAD_BYTES or size != expected_size:
                        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="El paquete convertido no cumple el tamaño esperado.")
                    digest = hashlib.sha256()
                    with converted_path.open("rb") as source, target_path.open("xb") as target:
                        os.chmod(target_path, 0o600)
                        while chunk := source.read(1024 * 1024):
                            digest.update(chunk)
                            target.write(chunk)
                    checksum = digest.hexdigest()
                    break
                await asyncio.sleep(0.5)
            else:
                raise HTTPException(
                    status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                    detail="La conversión del .pkl no respondió dentro del tiempo límite. Puedes volver a intentarlo.",
                )

        from src.models.portable import load_portable_model

        # Native model parsing can be CPU intensive; keep it off the asyncio event loop.
        model = await run_in_threadpool(load_portable_model, target_path)
        checksum = digest.hexdigest()

        # Serialize the quota check and insert across API workers. The uploaded
        # bundle is already validated, so the project-row lock stays brief.
        locked_project = db.query(StudioProject.id).filter(
            StudioProject.id == project_id,
        ).with_for_update().first()
        if locked_project is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Proyecto no encontrado")
        imports = [
            existing for existing in db.query(StudioArtifact).filter(
                StudioArtifact.project_id == project_id,
                StudioArtifact.artifact_type == "model_checkpoint",
            ).all()
            if (existing.artifact_metadata or {}).get("origin") == "uploaded_portable_bundle"
        ]
        if len(imports) >= MAX_MODEL_ARTIFACTS_PER_PROJECT:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"El proyecto alcanzó el límite de {MAX_MODEL_ARTIFACTS_PER_PROJECT} modelos importados.",
            )
        total_imported_bytes = sum(max(0, int(existing.size_bytes or 0)) for existing in imports)
        if total_imported_bytes + size > MAX_MODEL_PROJECT_BYTES:
            limit_gib = MAX_MODEL_PROJECT_BYTES / (1024 ** 3)
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"La cuota de modelos del proyecto ({limit_gib:g} GiB) está completa; elimina un modelo no utilizado antes de importar otro.",
            )
        if any(existing.checksum_sha256 == checksum for existing in imports):
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Este modelo ya está cargado en el proyecto")

        metadata = {
            "origin": "uploaded_portable_bundle",
            "display_name": model.display_name,
            "algorithm_id": model.model_type,
            "model_format": model.model_type,
            "feature_names": model.feature_names,
            "feature_contract": model.feature_contract,
            "classification_mode": model.classification_mode,
            "class_names": model.class_names or [],
            "positive_class_label": model.positive_class_label,
            "threshold": float(model.decision_threshold),
            "training_feature_quantiles": model.training_feature_quantiles,
            "reported_metrics": model.reported_metrics,
            "reported_metrics_source": model.reported_metrics_source,
            "source_filename": filename[:255],
            "source_format": source_format.lstrip("."),
            "source_checksum_sha256": source_digest.hexdigest(),
            "source_size_bytes": source_size,
            "validation_status": "ready",
        }
        artifact = StudioArtifact(
            id=artifact_id,
            project_id=project_id,
            owner_id=user.id,
            artifact_type="model_checkpoint",
            storage_path=str(target_path),
            mime_type="application/vnd.geocropai.model+zip",
            checksum_sha256=checksum,
            size_bytes=size,
            artifact_metadata=metadata,
        )
        db.add(artifact)
        db.commit()
        db.refresh(artifact)
        logger.info("model_imported project_id=%s artifact_id=%s user_id=%s checksum=%s", project_id, artifact_id, user.id, checksum)
        return _model_artifact_view(artifact)
    except HTTPException:
        db.rollback()
        target_path.unlink(missing_ok=True)
        try:
            target_path.parent.rmdir()
        except OSError:
            pass
        raise
    except ValueError as exc:
        db.rollback()
        target_path.unlink(missing_ok=True)
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=f"El modelo portable no es válido: {str(exc)[:400]}") from exc
    except Exception as exc:
        db.rollback()
        target_path.unlink(missing_ok=True)
        logger.exception("model_import_failed project_id=%s user_id=%s", project_id, user.id)
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="No se pudo validar el paquete portable del modelo") from exc
    finally:
        if queue_dir is not None:
            shutil.rmtree(queue_dir, ignore_errors=True)
        await file.close()


@router.delete("/projects/{project_id}/model-artifacts/{artifact_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_imported_model(
    project_id: int,
    artifact_id: str,
    user: StudioUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    _project_for_user(db, project_id, user)
    artifact = db.query(StudioArtifact).filter(
        StudioArtifact.id == artifact_id,
        StudioArtifact.project_id == project_id,
        StudioArtifact.artifact_type == "model_checkpoint",
    ).with_for_update().first()
    if artifact is None or (artifact.artifact_metadata or {}).get("origin") != "uploaded_portable_bundle":
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Modelo importado no encontrado")
    if db.query(StudioPrediction.id).filter(StudioPrediction.model_artifact_id == artifact_id).first() is not None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Este modelo está vinculado a predicciones guardadas y se conserva para mantener la trazabilidad")
    storage_path = artifact.storage_path
    db.delete(artifact)
    db.commit()
    managed_file = _managed_file_for_removal(storage_path, MODEL_ROOT / "projects" / str(project_id))
    if managed_file is not None:
        try:
            managed_file.unlink(missing_ok=True)
            managed_file.parent.rmdir()
        except OSError:
            logger.exception("No se pudo limpiar el bundle importado %s", artifact_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.delete("/projects/{project_id}/experiments/{experiment_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_experiment(
    project_id: int,
    experiment_id: str,
    user: StudioUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    _project_for_user(db, project_id, user)
    experiment = (
        db.query(StudioExperiment)
        .filter(StudioExperiment.id == experiment_id, StudioExperiment.project_id == project_id)
        .with_for_update()
        .first()
    )
    if experiment is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Experimento/modelo no encontrado en el proyecto")

    job = db.query(StudioJob).filter(StudioJob.id == experiment.job_id).with_for_update().first()
    if experiment.status in {"queued", "running", "cancelling"} or (job is not None and job.status in {"queued", "running", "cancelling"}):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="No se puede eliminar un entrenamiento que está en curso.")

    artifact = None
    if experiment.model_artifact_id:
        artifact = db.query(StudioArtifact).filter(
            StudioArtifact.id == experiment.model_artifact_id,
            StudioArtifact.project_id == project_id,
        ).with_for_update().first()
        if db.query(StudioPrediction.id).filter(
            StudioPrediction.project_id == project_id,
            StudioPrediction.model_artifact_id == experiment.model_artifact_id,
        ).first() is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Este modelo está asociado a predicciones guardadas. Se conserva para mantener su trazabilidad.",
            )

    job_id = experiment.job_id
    db.delete(experiment)
    db.flush()

    artifact_path: str | None = None
    if artifact is not None:
        artifact_is_referenced = (
            db.query(StudioLayer.id).filter(StudioLayer.artifact_id == artifact.id).first() is not None
            or db.query(StudioExperiment.id).filter(StudioExperiment.model_artifact_id == artifact.id).first() is not None
            or db.query(StudioPrediction.id).filter(StudioPrediction.model_artifact_id == artifact.id).first() is not None
        )
        if not artifact_is_referenced:
            artifact_path = artifact.storage_path
            db.delete(artifact)

    if job is not None:
        job_is_referenced = (
            db.query(StudioExperiment.id).filter(StudioExperiment.job_id == job_id).first() is not None
            or db.query(StudioPrediction.id).filter(StudioPrediction.job_id == job_id).first() is not None
        )
        if not job_is_referenced:
            db.delete(job)

    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="No se pudo eliminar porque el modelo quedó asociado a otro recurso. Actualiza la lista e inténtalo de nuevo.",
        ) from exc
    logger.info("experiment_deleted project_id=%s experiment_id=%s user_id=%s", project_id, experiment_id, user.id)

    if artifact_path:
        model_project_root = MODEL_ROOT / "projects" / str(project_id)
        managed_file = _managed_file_for_removal(artifact_path, model_project_root)
        if managed_file is None:
            logger.warning("Se omitió limpiar el artefacto del modelo fuera de su ruta administrada (proyecto %s)", project_id)
        else:
            try:
                managed_file.unlink(missing_ok=True)
            except OSError:
                logger.exception("No se pudo limpiar el artefacto del experimento eliminado (proyecto %s)", project_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/projects/{project_id}/training", response_model=ExperimentView, status_code=status.HTTP_202_ACCEPTED)
def create_training(
    project_id: int,
    request: TrainingRequest,
    background_tasks: BackgroundTasks,
    user: StudioUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    _project_for_user(db, project_id, user)
    dataset = db.query(StudioDataset).filter(
        StudioDataset.id == request.dataset_id,
        StudioDataset.project_id == project_id,
    ).first()
    if dataset is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset no encontrado en el proyecto")

    if request.selected_classes is not None and request.classification_mode != "multiclass":
        raise HTTPException(status_code=422, detail="La selección de especies solo está disponible en clasificación multiclase.")
    if request.classification_mode == "multiclass" and request.tuning_metric != "f1":
        raise HTTPException(status_code=422, detail="La búsqueda multiclase usa F1 macro; elige tuning_metric='f1'.")
    if request.selected_classes is not None and (any(not value.strip() for value in request.selected_classes) or len({value.strip() for value in request.selected_classes}) != len(request.selected_classes)):
        raise HTTPException(status_code=422, detail="Las especies seleccionadas deben ser nombres distintos y no vacíos.")

    target_column = request.target_column or ("especie_original" if request.classification_mode == "multiclass" else (dataset.schema or {}).get("target_column"))
    if not target_column:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="El dataset no tiene target. Indica la columna objetivo al cargar el CSV.",
        )
    if target_column not in (dataset.schema or {}).get("columns", []) and target_column not in {
        item.get("name") for item in (dataset.schema or {}).get("columns", []) if isinstance(item, dict)
    }:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"La columna target '{target_column}' no existe en el dataset",
        )
    available_algorithms = {item.id for item in list_algorithms(user) if item.available}
    if request.algorithm_id not in available_algorithms:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"El algoritmo '{request.algorithm_id}' no está disponible en este runtime",
        )

    job_id = uuid.uuid4().hex
    experiment_id = uuid.uuid4().hex
    parameters = {
        "classification_mode": request.classification_mode,
        "selected_classes": request.selected_classes,
        "feature_contract": (dataset.schema or {}).get("feature_contract"),
        "test_size": request.test_size,
        "target_column": target_column,
        "auto_tune": request.auto_tune,
        "cv_folds": request.cv_folds,
        "search_iterations": request.search_iterations,
        "optimize_threshold": request.optimize_threshold,
        "tuning_metric": request.tuning_metric,
        "hyperparams": request.hyperparams,
        "dataset_checksum": dataset.checksum_sha256,
    }
    job = StudioJob(
        id=job_id,
        project_id=project_id,
        owner_id=user.id,
        job_type="model_training",
        status="queued",
        progress=0.0,
        parameters={"experiment_id": experiment_id, **parameters},
    )
    experiment = StudioExperiment(
        id=experiment_id,
        project_id=project_id,
        owner_id=user.id,
        dataset_id=dataset.id,
        job_id=job_id,
        algorithm_id=request.algorithm_id,
        status="queued",
        parameters=parameters,
    )
    # The fit runs in an isolated child process but still shares this host's
    # CPU with all projects. Admit only one active search at a time.
    with _training_launch_lock:
        active_training = (
            db.query(StudioJob)
            .filter(
                StudioJob.job_type == "model_training",
                StudioJob.status.in_(("queued", "running", "cancelling")),
            )
            .first()
        )
        if active_training is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Ya hay un entrenamiento ejecutándose en el servidor. Espera a que termine antes de iniciar otro.",
            )
        db.add(job)
        db.flush()
        db.add(experiment)
        db.commit()
    db.refresh(experiment)
    background_tasks.add_task(
        _run_training_job,
        project_id=project_id,
        experiment_id=experiment_id,
        job_id=job_id,
        dataset_path=dataset.storage_path,
        algorithm_id=request.algorithm_id,
        target_column=target_column,
        test_size=request.test_size,
        auto_tune=request.auto_tune,
        cv_folds=request.cv_folds,
        search_iterations=request.search_iterations,
        optimize_threshold=request.optimize_threshold,
        tuning_metric=request.tuning_metric,
        hyperparams=request.hyperparams,
        classification_mode=request.classification_mode,
        selected_classes=request.selected_classes,
        feature_contract=(dataset.schema or {}).get("feature_contract"),
    )
    return _experiment_view(experiment)


@router.post("/projects/{project_id}/experiments/{experiment_id}/cancel", response_model=ExperimentView)
def cancel_training(
    project_id: int,
    experiment_id: str,
    user: StudioUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    _project_for_user(db, project_id, user)
    experiment = db.query(StudioExperiment).filter(
        StudioExperiment.id == experiment_id,
        StudioExperiment.project_id == project_id,
    ).first()
    if experiment is None:
        raise HTTPException(status_code=404, detail="Entrenamiento no encontrado en el proyecto")
    job = db.query(StudioJob).filter(
        StudioJob.id == experiment.job_id,
        StudioJob.project_id == project_id,
        StudioJob.owner_id == user.id,
        StudioJob.job_type == "model_training",
    ).with_for_update().first()
    if job is None:
        raise HTTPException(status_code=404, detail="Trabajo de entrenamiento no encontrado")
    db.refresh(experiment)
    if job.status == "queued":
        job.status = "cancelled"
        experiment.status = "cancelled"
        experiment.metrics = {"interruption_reason": "Entrenamiento cancelado por el usuario."}
        job.parameters = {**(job.parameters or {}), "cancel_requested": True, "stage": "Entrenamiento cancelado antes de iniciar"}
    elif job.status == "running":
        job.status = "cancelling"
        experiment.status = "cancelling"
        job.parameters = {**(job.parameters or {}), "cancel_requested": True, "stage": "Cancelando entrenamiento"}
    db.commit()
    db.refresh(experiment)
    return _experiment_view(experiment)


@router.get("/experiments/{experiment_id}", response_model=ExperimentView)
def get_experiment(experiment_id: str, user: StudioUser = Depends(current_user), db: Session = Depends(get_db)):
    experiment = db.query(StudioExperiment).filter(StudioExperiment.id == experiment_id).first()
    if experiment is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Experimento no encontrado")
    _project_for_user(db, experiment.project_id, user)
    return _experiment_view(experiment)


def _json_bounds(value: object) -> list[float] | None:
    """Calcula bounds de GeoJSON sin asumir un CRS externo."""
    coords: list[tuple[float, float]] = []

    def visit(node: object):
        if isinstance(node, dict):
            for key in ("coordinates", "geometry", "features"):
                if key in node:
                    visit(node[key])
        elif isinstance(node, (list, tuple)):
            if len(node) >= 2 and all(isinstance(v, (int, float)) for v in node[:2]):
                coords.append((float(node[0]), float(node[1])))
            else:
                for item in node:
                    visit(item)

    visit(value)
    if not coords:
        return None
    xs, ys = zip(*coords)
    return [min(xs), min(ys), max(xs), max(ys)]


def _prediction_area_m2(
    crs_value: object,
    transform,
    positive_pixels_by_row: np.ndarray,
    *,
    width: int,
) -> tuple[float | None, bool]:
    """Estimate detected area from positive pixels, respecting the raster CRS."""
    if crs_value is None:
        return None, True

    crs = CRS.from_user_input(crs_value)
    pixel_count = int(positive_pixels_by_row.sum())
    if pixel_count == 0:
        return 0.0, False

    pixel_area = abs(transform.a * transform.e - transform.b * transform.d)
    if crs.is_projected:
        axes = crs.axis_info
        if len(axes) < 2:
            return None, True
        x_to_m = axes[0].unit_conversion_factor
        y_to_m = axes[1].unit_conversion_factor
        if not x_to_m or not y_to_m:
            return None, True
        return float(pixel_count * pixel_area * x_to_m * y_to_m), False

    if crs.is_geographic:
        geod = crs.get_geod()
        rotated = not np.isclose(transform.b, 0.0) or not np.isclose(transform.d, 0.0)
        sample_col = width / 2 if rotated else 0
        total_area = 0.0
        for row, positive_count in enumerate(positive_pixels_by_row):
            if positive_count <= 0:
                continue
            corners = [
                transform * (sample_col, row),
                transform * (sample_col + 1, row),
                transform * (sample_col + 1, row + 1),
                transform * (sample_col, row + 1),
            ]
            area, _ = geod.polygon_area_perimeter(
                [point[0] for point in corners],
                [point[1] for point in corners],
            )
            total_area += int(positive_count) * abs(area)
        return float(total_area), rotated

    return None, True


def _write_prediction_geojson(
    binary_path: Path,
    vector_path: Path,
    threshold: float,
    progress_callback: Callable[[float], None] | None = None,
    cancellation_check: Callable[[], None] | None = None,
) -> tuple[int, list[float] | None]:
    """Stream every detected polygon to GeoJSON without truncating large results."""
    feature_count = 0
    with rasterio.open(binary_path) as source:
        bounds = (
            list(transform_bounds(source.crs, "EPSG:4326", *source.bounds))
            if source.crs
            else list(source.bounds)
        )
        with vector_path.open("w", encoding="utf-8") as destination:
            destination.write('{"type":"FeatureCollection","features":[')
            block_height, block_width = source.block_shapes[0]
            total_blocks = max(
                1,
                ((source.width + block_width - 1) // block_width)
                * ((source.height + block_height - 1) // block_height),
            )
            for block_number, (_, window) in enumerate(source.block_windows(1), start=1):
                if cancellation_check is not None:
                    cancellation_check()
                block = source.read(1, window=window)
                mask = block == 1
                if mask.any():
                    affine = window_transform(window, source.transform)
                    for geometry, _value in shapes(block, mask=mask, transform=affine):
                        if cancellation_check is not None and feature_count % 256 == 0:
                            cancellation_check()
                        feature = {
                            "type": "Feature",
                            "geometry": (
                                transform_geom(source.crs, "EPSG:4326", geometry)
                                if source.crs
                                else geometry
                            ),
                            "properties": {"class_id": 1, "threshold": threshold},
                        }
                        if feature_count:
                            destination.write(",")
                        json.dump(feature, destination, ensure_ascii=False, separators=(",", ":"))
                        feature_count += 1
                if progress_callback is not None:
                    progress_callback(block_number / total_blocks)
            destination.write("]}")
    return feature_count, bounds


def _normalize_raster_metadata(
    path: Path,
    cancellation_check: Callable[[], None] | None = None,
) -> tuple[dict, str | None]:
    preview_path: str | None = None
    with rasterio.open(path) as dataset:
        bounds = list(dataset.bounds)
        crs = dataset.crs.to_string() if dataset.crs else None
        bounds_wgs84 = list(transform_bounds(dataset.crs, "EPSG:4326", *dataset.bounds)) if dataset.crs else bounds
        nodata = dataset.nodata
        # Rasterio supports NaN as a GeoTIFF nodata marker, but JSONB does not
        # accept non-finite JSON numbers. The TIFF retains its nodata mask; the
        # catalog stores a JSON null for this metadata field.
        json_nodata = nodata if nodata is None or np.isfinite(nodata) else None
        metadata = {
            "width": dataset.width,
            "height": dataset.height,
            "count": dataset.count,
            "dtype": dataset.dtypes[0] if dataset.dtypes else None,
            "crs": crs,
            "bounds": bounds_wgs84,
            "nodata": json_nodata,
            "resolution": list(dataset.res),
            "bands": _raster_band_names(dataset),
        }
        raster_tags = {str(key).strip().upper(): str(value).strip() for key, value in dataset.tags().items()}
        if raster_tags.get("GEOCROP_FEATURE_CONTRACT"):
            metadata["feature_contract"] = raster_tags["GEOCROP_FEATURE_CONTRACT"]
        if raster_tags.get("TESSERA_DATASET_VERSION"):
            metadata["tessera_dataset_version"] = raster_tags["TESSERA_DATASET_VERSION"]
        if raster_tags.get("TESSERA_YEAR"):
            metadata["tessera_year"] = raster_tags["TESSERA_YEAR"]
        preview_indexes = _default_preview_band_indexes(dataset)
        preview_names = [metadata["bands"][index - 1] for index in preview_indexes]
        if cancellation_check is not None:
            cancellation_check()
        image = _render_raster_preview(dataset, preview_indexes, cancellation_check=cancellation_check)
        metadata["preview_mode"] = "rgb" if len(preview_indexes) == 3 else "grayscale"
        metadata["preview_band_indexes"] = preview_indexes
        metadata["preview_bands"] = preview_names
        preview = path.with_suffix(".preview.png")
        from PIL import Image

        Image.fromarray(image, mode="RGB" if len(preview_indexes) == 3 else "L").save(preview)
        preview_path = str(preview)
    return metadata, preview_path


def _shapefile_zip_to_geojson(path: Path) -> dict:
    from src.data.shapefile_processor import ShapefileProcessor

    frame = ShapefileProcessor().load_from_zip_path(path)
    if frame.crs is None:
        raise ValueError("El shapefile no declara su sistema de coordenadas (.prj)")
    if frame.empty:
        raise ValueError("El shapefile no contiene entidades")
    frame = frame[frame.geometry.notna() & ~frame.geometry.is_empty].copy()
    if frame.empty:
        raise ValueError("El shapefile no contiene geometrías válidas")
    frame = frame.set_geometry(frame.geometry.make_valid()).to_crs(epsg=4326)
    return json.loads(frame.to_json(drop_id=True, to_wgs84=True))


def _raster_band_names(dataset) -> list[str]:
    """Return useful labels from descriptions or per-band GeoTIFF tags."""
    names = []
    for index, description in enumerate(dataset.descriptions, start=1):
        label = str(description or "").strip()
        if not label:
            tags = {str(key).casefold(): str(value).strip() for key, value in dataset.tags(index).items()}
            label = next((tags[key] for key in ("band_name", "name", "long_name", "description") if tags.get(key)), "")
        names.append(label or f"Banda {index}")
    return names


def _default_preview_band_indexes(dataset) -> list[int]:
    """Choose RGB channels from color interpretation or common Sentinel names."""
    if dataset.count < 3:
        return [1]

    color_indexes = {}
    for index, color in enumerate(dataset.colorinterp, start=1):
        color_name = str(getattr(color, "name", color)).casefold().split(".")[-1]
        if color_name in {"red", "green", "blue"}:
            color_indexes[color_name] = index
    if all(channel in color_indexes for channel in ("red", "green", "blue")):
        return [color_indexes["red"], color_indexes["green"], color_indexes["blue"]]

    patterns = {
        "red": re.compile(r"(?<![A-Z0-9])B0*4(?![0-9])", re.IGNORECASE),
        "green": re.compile(r"(?<![A-Z0-9])B0*3(?![0-9])", re.IGNORECASE),
        "blue": re.compile(r"(?<![A-Z0-9])B0*2(?![0-9])", re.IGNORECASE),
    }
    names = _raster_band_names(dataset)
    selected = {}
    for index, name in enumerate(names, start=1):
        for channel, pattern in patterns.items():
            if channel not in selected and pattern.search(name):
                selected[channel] = index
    if all(channel in selected for channel in ("red", "green", "blue")):
        return [selected["red"], selected["green"], selected["blue"]]

    # The project's GEE stack starts with Sentinel-2 B2, B3, B4. When names
    # are absent, this RGB order provides a natural-color default while still
    # letting users change channels in the layer inspector.
    return [3, 2, 1]


def _render_raster_preview(
    dataset,
    band_indexes: list[int],
    cancellation_check: Callable[[], None] | None = None,
) -> np.ndarray:
    max_side = 900
    scale = min(1.0, max_side / max(dataset.width, dataset.height))
    out_width = max(1, int(dataset.width * scale))
    out_height = max(1, int(dataset.height * scale))
    preview_data = dataset.read(
        band_indexes,
        out_shape=(len(band_indexes), out_height, out_width),
        masked=True,
    ).astype("float32")
    if cancellation_check is not None:
        cancellation_check()
    channels: list[np.ndarray] = []
    for array in preview_data:
        valid = array.compressed()
        valid = valid[np.isfinite(valid)]
        if valid.size:
            low, high = np.percentile(valid, [2, 98])
            values = np.nan_to_num(array.filled(low), nan=low, posinf=high, neginf=low)
            normalized = np.clip((values - low) / max(high - low, 1e-9), 0, 1)
            channels.append((normalized * 255).astype("uint8"))
        else:
            channels.append(np.zeros((out_height, out_width), dtype="uint8"))
    return channels[0] if len(channels) == 1 else np.stack(channels, axis=-1)


def _resolve_raster_band_indexes(required_features: list[str], descriptions: tuple[str | None, ...]) -> tuple[list[int], list[str], dict[str, str]]:
    """Resuelve bandas exactas y nombres con sufijo temporal de adquisición.

    Los datasets históricos del proyecto entrenan con nombres canónicos como
    ``B11_flor`` mientras algunos stacks Sentinel-2 conservan el año en la
    descripción de la banda (por ejemplo ``B11_flor23``). Ese sufijo no cambia
    la feature y se acepta sólo cuando la coincidencia canónica es única; no se
    relajan otras diferencias para evitar predicciones con bandas equivocadas.
    """
    exact: dict[str, list[int]] = {}
    canonical: dict[str, list[tuple[int, str]]] = {}
    for index, description in enumerate(descriptions, start=1):
        name = str(description or "").strip()
        if not name:
            continue
        exact.setdefault(name.casefold(), []).append(index)
        base = re.sub(r"(?:[_-]?(?:19|20)?\d{2,4})$", "", name).rstrip("_- ")
        canonical.setdefault(base.casefold(), []).append((index, name))

    indexes: list[int] = []
    resolved: list[tuple[str, int]] = []
    missing: list[str] = []
    aliases: dict[str, str] = {}
    feature_counts: dict[str, int] = {}
    for feature in required_features:
        key = str(feature).strip().casefold()
        feature_counts[key] = feature_counts.get(key, 0) + 1
    for feature in required_features:
        key = str(feature).strip().casefold()
        if feature_counts[key] > 1:
            missing.append(str(feature))
            continue
        exact_candidates = exact.get(key, [])
        if len(exact_candidates) == 1:
            resolved.append((str(feature), exact_candidates[0]))
            continue
        if len(exact_candidates) > 1:
            missing.append(str(feature))
            continue
        candidates = canonical.get(key, [])
        if len(candidates) == 1:
            resolved.append((str(feature), candidates[0][0]))
            aliases[str(feature)] = candidates[0][1]
        else:
            missing.append(str(feature))
    index_counts: dict[int, int] = {}
    for _, index in resolved:
        index_counts[index] = index_counts.get(index, 0) + 1
    duplicated_indexes = {index for index, count in index_counts.items() if count > 1}
    if duplicated_indexes:
        for feature, index in resolved:
            if index in duplicated_indexes:
                missing.append(feature)
                aliases.pop(feature, None)
        resolved = [(feature, index) for feature, index in resolved if index not in duplicated_indexes]
    indexes = [index for _, index in resolved]
    return indexes, missing, aliases


def _validate_prediction_raster(input_path: Path, model_path: Path) -> dict[str, object]:
    """Valida la compatibilidad modelo/GeoTIFF antes de crear un job."""
    from src.models.registry import load_model

    model = load_model(model_path)
    required_features = [str(feature) for feature in model.feature_names]
    if not required_features:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "MODEL_FEATURES_MISSING",
                "message": "El modelo no contiene nombres de features para validar el GeoTIFF.",
            },
        )
    with rasterio.open(input_path) as source:
        if source.crs is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail={
                    "code": "RASTER_CRS_MISSING",
                    "message": "El GeoTIFF no declara un CRS. Asígnale su sistema de coordenadas antes de predecir para evitar resultados mal ubicados en el mapa.",
                },
            )
        feature_contract = getattr(model, "feature_contract", None)
        from src.models.portable import TESSERA_RASTER_CONTRACTS

        tessera_contract = TESSERA_RASTER_CONTRACTS.get(feature_contract)
        if tessera_contract is not None:
            tags = {str(key).strip().upper(): str(value).strip() for key, value in source.tags().items()}
            expected_tags = {
                "GEOCROP_FEATURE_CONTRACT": str(feature_contract),
                "TESSERA_DATASET_VERSION": tessera_contract["dataset_version"],
                "TESSERA_YEAR": tessera_contract["year"],
            }
            missing_or_different = [
                name for name, expected in expected_tags.items() if tags.get(name) != expected
            ]
            if missing_or_different:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail={
                        "code": "RASTER_TESSERA_CONTRACT_MISMATCH",
                        "message": (
                            "El modelo requiere una imagen Tessera compatible con el contrato "
                            f"{feature_contract}. Falta o no coincide: {', '.join(missing_or_different)}. "
                            "Prepara el GeoTIFF con la herramienta Tessera de GeoCropAI."
                        ),
                        "required_tags": expected_tags,
                        "available_tags": tags,
                    },
                )
        indexes, missing, aliases = _resolve_raster_band_indexes(required_features, tuple(_raster_band_names(source)))
        if missing:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail={
                    "code": "RASTER_FEATURE_MISMATCH",
                    "message": (
                        f"El GeoTIFF no es compatible con el modelo: faltan {len(missing)} "
                        f"features ({', '.join(missing[:5])})."
                    ),
                    "missing_features": missing,
                    "available_bands": _raster_band_names(source),
                },
            )
        quantiles = getattr(model, "training_feature_quantiles", {}) or {}
        spectral_features = [
            (feature, index, quantiles.get(feature))
            for feature, index in zip(required_features, indexes)
            if re.match(r"^B(?:2|3|4|5|6|7|8)_", feature)
            and isinstance(quantiles.get(feature), dict)
            and quantiles[feature].get("q01") is not None
            and quantiles[feature].get("q99") is not None
        ]
        scale_check = "unavailable"
        if len(spectral_features) >= 8:
            # Sample a bounded grid before creating a job. This catches the
            # common 10,000x Sentinel-2 DN vs. [0,1] reflectance mismatch
            # without scanning a multi-gigabyte raster twice.
            samples_by_feature: dict[str, list[np.ndarray]] = {name: [] for name, _, _ in spectral_features}
            rows = sorted({int(round(i * max(source.height - 1, 0) / 3)) for i in range(4)})
            cols = sorted({int(round(i * max(source.width - 1, 0) / 3)) for i in range(4)})
            sample_indexes = [index for _, index, _ in spectral_features]
            for row in rows:
                for col in cols:
                    height = min(32, source.height - row)
                    width = min(32, source.width - col)
                    if height <= 0 or width <= 0:
                        continue
                    sample = source.read(
                        sample_indexes,
                        window=Window(col, row, width, height),
                        masked=True,
                        out_shape=(len(sample_indexes), min(32, height), min(32, width)),
                    )
                    values = np.asarray(sample.data, dtype="float32")
                    masks = np.ma.getmaskarray(sample)
                    for offset, (name, _band_index, _limits) in enumerate(spectral_features):
                        band_values = values[offset]
                        valid = ~masks[offset] & np.isfinite(band_values)
                        valid &= ~np.isclose(band_values, GEE_NODATA_SENTINEL, atol=0.01)
                        if valid.any():
                            samples_by_feature[name].append(np.abs(band_values[valid]))
            scale_ratios = []
            for name, _band_index, limits in spectral_features:
                if not samples_by_feature[name]:
                    continue
                observed = float(np.percentile(np.concatenate(samples_by_feature[name]), 95))
                expected = max(abs(float(limits["q01"])), abs(float(limits["q99"])))
                if expected > 1e-3 and observed > 1e-8:
                    scale_ratios.append(observed / expected)
            if len(scale_ratios) >= 8:
                median_ratio = float(np.median(scale_ratios))
                if median_ratio > 100 or median_ratio < 0.01:
                    raise HTTPException(
                        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                        detail={
                            "code": "RASTER_REFLECTANCE_SCALE_MISMATCH",
                            "message": "La escala de reflectancia del GeoTIFF no coincide con la escala usada para entrenar este modelo. Revisa si la imagen está en reflectancia [0,1] o en DN enteros antes de predecir.",
                        },
                    )
                scale_check = "compatible_with_training_quantiles"
        return {
            "band_indexes": indexes,
            "aliases": aliases,
            "raster_crs": str(source.crs),
            "scale_check": scale_check,
            "classification_mode": getattr(model, "classification_mode", "binary"),
        }


def _write_class_preview(path: Path, classes: list[str]) -> str:
    """Render class IDs with the same categorical palette used by the map."""
    import colorsys
    from PIL import Image
    from rasterio.enums import Resampling

    with rasterio.open(path) as source:
        scale = min(1.0, 900 / max(source.width, source.height))
        width, height = max(1, int(source.width * scale)), max(1, int(source.height * scale))
        data = source.read(1, out_shape=(height, width), masked=True, resampling=Resampling.nearest)
        valid = ~np.ma.getmaskarray(data)
        values = np.asarray(data.data)
        rgba = np.zeros((height, width, 4), dtype="uint8")
        for class_id in np.unique(values[valid]):
            class_id = int(class_id)
            if not 0 <= class_id < len(classes):
                continue
            hue = ((class_id * 137.508 + 150) % 360) / 360
            rgb = colorsys.hls_to_rgb(hue, 0.55, 0.72)
            rgba[valid & (values == class_id)] = [*(round(channel * 255) for channel in rgb), 255]
    preview = path.with_suffix(".preview.png")
    Image.fromarray(rgba, mode="RGBA").save(preview)
    return str(preview)


def _register_prediction_layer(
    db: Session,
    *,
    project_id: int,
    owner_id: int,
    path: Path,
    name: str,
    layer_type: str,
    artifact_type: str,
    mime_type: str,
    metadata: dict,
    progress_callback: Callable[[float], None] | None = None,
    cancellation_check: Callable[[], None] | None = None,
) -> StudioLayer:
    digest = hashlib.sha256()
    size = 0
    total_size = path.stat().st_size
    reported_size = 0
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            if cancellation_check is not None:
                cancellation_check()
            digest.update(chunk)
            size += len(chunk)
            if progress_callback is not None and (
                size - reported_size >= 16 * 1024 * 1024 or size == total_size
            ):
                progress_callback(size / total_size if total_size else 1.0)
                reported_size = size
    if progress_callback is not None and total_size == 0:
        progress_callback(1.0)
    preview_path = None
    if layer_type == "raster":
        if cancellation_check is not None:
            cancellation_check()
        raster_metadata, preview_path = _normalize_raster_metadata(path, cancellation_check=cancellation_check)
        metadata = {**raster_metadata, **metadata}
        if metadata.get("kind") == "classes" and isinstance(metadata.get("classes"), list):
            preview_path = _write_class_preview(path, metadata["classes"])
            metadata["preview_mode"] = "classes"
    artifact_id = uuid.uuid4().hex
    db.add(StudioArtifact(
        id=artifact_id,
        project_id=project_id,
        owner_id=owner_id,
        artifact_type=artifact_type,
        storage_path=str(path),
        mime_type=mime_type,
        checksum_sha256=digest.hexdigest(),
        size_bytes=size,
        artifact_metadata=metadata,
    ))
    layer = StudioLayer(
        project_id=project_id,
        owner_id=owner_id,
        artifact_id=artifact_id,
        name=name,
        layer_type=layer_type,
        source_filename=path.name,
        storage_path=str(path),
        preview_path=preview_path,
        checksum_sha256=digest.hexdigest(),
        size_bytes=size,
        layer_metadata=metadata,
        opacity=0.72 if layer_type == "raster" else 0.85,
    )
    db.add(layer)
    db.flush()
    return layer


class TesseraPreparationCancelled(Exception):
    """Raised when the user cancels an in-progress TESSERA preparation."""


def _tessera_worker_request(method: str, endpoint: str, payload: dict | None = None, *, timeout: float = 12) -> dict:
    if not TESSERA_WORKER_TOKEN:
        raise RuntimeError("El servicio interno de preparación TESSERA no tiene credenciales configuradas.")
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        f"{TESSERA_WORKER_URL}{endpoint}",
        data=body,
        method=method,
        headers={
            "X-Worker-Token": TESSERA_WORKER_TOKEN,
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            detail = json.loads(exc.read().decode("utf-8")).get("detail")
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, AttributeError):
            detail = None
        message = detail if isinstance(detail, str) else f"El servicio TESSERA respondió con HTTP {exc.code}."
        raise RuntimeError(message) from exc
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise RuntimeError("No se pudo contactar el servicio interno de preparación TESSERA.") from exc
    if not isinstance(result, dict):
        raise RuntimeError("El servicio interno TESSERA devolvió una respuesta inválida.")
    return result


def _tessera_job_snapshot(job_id: str) -> tuple[str | None, dict]:
    db = SessionLocal()
    try:
        job = db.query(StudioJob).filter(StudioJob.id == job_id).first()
        return (job.status, dict(job.parameters or {})) if job else (None, {})
    finally:
        db.close()


def _persist_tessera_progress(job_id: str, progress: float, stage: str) -> None:
    db = SessionLocal()
    try:
        job = db.query(StudioJob).filter(StudioJob.id == job_id).with_for_update().first()
        if job is None or job.status not in {"queued", "running"}:
            return
        job.status = "running"
        job.progress = max(job.progress, min(0.97, max(0.0, progress)))
        job.parameters = {**(job.parameters or {}), "stage": stage[:180]}
        db.commit()
    finally:
        db.close()


def _finish_tessera_job(
    job_id: str,
    *,
    status_value: str,
    stage: str,
    error_code: str | None = None,
    error_message: str | None = None,
) -> None:
    db = SessionLocal()
    try:
        job = db.query(StudioJob).filter(StudioJob.id == job_id).with_for_update().first()
        if job is None:
            return
        if job.status in {"cancelling", "cancelled"}:
            status_value = "cancelled"
            error_code = None
            error_message = None
            stage = "Preparación TESSERA cancelada"
        job.status = status_value
        job.progress = 1.0
        job.error_code = error_code
        job.error_message = error_message
        job.parameters = {**(job.parameters or {}), "stage": stage[:180]}
        db.commit()
    finally:
        db.close()


def _cancel_tessera_worker_task(job_id: str) -> None:
    try:
        _tessera_worker_request("POST", f"/tasks/{job_id}/cancel")
    except RuntimeError:
        # The worker may not have received the queued job yet; its API-side
        # runner checks the durable cancellation flag before/after submission.
        return


def _run_tessera_preparation_job(
    *,
    job_id: str,
    project_id: int,
    owner_id: int,
    source_path: str,
    source_layer_id: int,
    source_checksum: str,
    model_path: str,
    model_artifact_id: str,
    model_checksum: str,
    model_name: str,
    feature_contract: str,
    feature_names: list[str],
    classification_mode: str,
    class_names: list[str],
    output_path: str,
    consent_recorded_at: str,
) -> None:
    output = Path(output_path)

    def check_cancelled() -> None:
        job_status, _ = _tessera_job_snapshot(job_id)
        if job_status in {None, "cancelling", "cancelled"}:
            raise TesseraPreparationCancelled

    try:
        check_cancelled()
        _persist_tessera_progress(job_id, 0.01, "Enviando tarea al worker aislado")
        _tessera_worker_request("POST", "/tasks", {
            "job_id": job_id,
            "project_id": project_id,
            "task_type": "prepare_stack",
            "source_path": source_path,
            "model_path": model_path,
            "output_path": output_path,
            "feature_contract": feature_contract,
            "feature_names": feature_names,
            "classification_mode": classification_mode,
            "year": 2024,
            "allow_coordinate_transfer": True,
        })
        while True:
            check_cancelled()
            task = _tessera_worker_request("GET", f"/tasks/{job_id}")
            worker_status = str(task.get("status", "unknown"))
            if worker_status == "succeeded":
                check_cancelled()
                break
            if worker_status == "cancelled":
                _finish_tessera_job(job_id, status_value="cancelled", stage="Preparación TESSERA cancelada")
                output.unlink(missing_ok=True)
                return
            if worker_status == "failed":
                output.unlink(missing_ok=True)
                _finish_tessera_job(
                    job_id,
                    status_value="failed",
                    stage="Falló la preparación TESSERA",
                    error_code=str(task.get("error_code") or "TESSERA_PREPARATION_FAILED"),
                    error_message=str(task.get("error_message") or "No se pudo preparar la imagen TESSERA."),
                )
                return
            fraction = float(task.get("progress") or 0.0)
            stage = str(task.get("stage") or "Preparando imagen TESSERA")
            _persist_tessera_progress(job_id, 0.02 + 0.90 * fraction, stage)
            time.sleep(2)

        if output.is_symlink() or not output.is_file() or output.stat().st_size <= 0:
            raise RuntimeError("El worker finalizó sin entregar un GeoTIFF de salida válido.")
        try:
            _validate_prediction_raster(output, Path(model_path))
        except HTTPException as exc:
            detail = exc.detail
            message = detail.get("message") if isinstance(detail, dict) else detail
            raise RuntimeError(str(message or "El GeoTIFF TESSERA generado no cumple el contrato del modelo.")) from exc

        registration_db = SessionLocal()
        try:
            metadata = {
                "kind": "tessera_prepared_raster",
                "feature_contract": feature_contract,
                "classification_mode": classification_mode,
                "class_names": class_names,
                "tessera_dataset_version": "1.1-dclimate",
                "tessera_year": 2024,
                "geotessera_version": "0.11.1",
                "resampling": "nearest",
                "source_layer_id": source_layer_id,
                "source_checksum_sha256": source_checksum,
                "model_artifact_id": model_artifact_id,
                "model_checksum_sha256": model_checksum,
                "coordinate_transfer_authorized": True,
                "coordinate_transfer_consent_version": TESSERA_COORDINATE_CONSENT_VERSION,
                "coordinate_transfer_consent_recorded_at": consent_recorded_at,
                "coordinate_transfer_scope": "Coordinates are processed within GeoCrop to select public Zarr chunks. HTTP requests may reveal accessed geographic chunks; raster pixels, labels, CSV contents, and file names are not uploaded.",
            }

            def report_registration_progress(fraction: float) -> None:
                check_cancelled()
                _persist_tessera_progress(
                    job_id,
                    0.92 + 0.07 * fraction,
                    f"Registrando GeoTIFF en el proyecto · {round(fraction * 100)}%",
                )

            layer = _register_prediction_layer(
                registration_db,
                project_id=project_id,
                owner_id=owner_id,
                path=output,
                name=f"TESSERA 2024 · {model_name}"[:180],
                layer_type="raster",
                artifact_type="source_layer",
                mime_type="image/tiff",
                metadata=metadata,
                progress_callback=report_registration_progress,
                cancellation_check=check_cancelled,
            )
            job = registration_db.query(StudioJob).filter(StudioJob.id == job_id).with_for_update().first()
            if job is None or job.status in {"cancelling", "cancelled"}:
                registration_db.rollback()
                raise TesseraPreparationCancelled
            job.status = "succeeded"
            job.progress = 1.0
            job.error_code = None
            job.error_message = None
            job.parameters = {
                **(job.parameters or {}),
                "stage": "GeoTIFF TESSERA listo",
                "result_layer_id": layer.id,
            }
            registration_db.commit()
        finally:
            registration_db.close()
    except TesseraPreparationCancelled:
        _cancel_tessera_worker_task(job_id)
        output.unlink(missing_ok=True)
        output.with_suffix(".preview.png").unlink(missing_ok=True)
        _finish_tessera_job(job_id, status_value="cancelled", stage="Preparación TESSERA cancelada")
    except Exception as exc:
        logger.exception("TESSERA preparation job failed", extra={"job_id": job_id})
        output.unlink(missing_ok=True)
        output.with_suffix(".preview.png").unlink(missing_ok=True)
        database_failure = isinstance(exc, SQLAlchemyError)
        _finish_tessera_job(
            job_id,
            status_value="failed",
            stage="Falló la preparación TESSERA",
            error_code="TESSERA_REGISTRATION_FAILED" if database_failure else "TESSERA_PREPARATION_FAILED",
            error_message=(
                "TESSERA generó la imagen, pero GeoCrop no pudo registrarla en el proyecto. Revisa los registros técnicos."
                if database_failure
                else str(exc)[:1000]
            ),
        )


class PredictionCancelled(Exception):
    """Cooperative stop requested by the user for a raster prediction."""


def _persist_prediction_progress(job_id: str, prediction_id: str, progress: float, stage: str) -> None:
    """Persist prediction progress independently from the output-layer transaction."""
    progress_db = SessionLocal()
    try:
        # Serialize progress writes with cancellation requests so a stale
        # progress transaction cannot overwrite the `cancelling` state.
        job = (
            progress_db.query(StudioJob)
            .filter(StudioJob.id == job_id)
            .with_for_update()
            .first()
        )
        prediction = progress_db.query(StudioPrediction).filter(StudioPrediction.id == prediction_id).first()
        if job is None or job.status not in {"queued", "running"}:
            if job is not None and (job.status == "cancelling" or (job.parameters or {}).get("cancel_requested")):
                raise PredictionCancelled("El usuario solicitó cancelar la predicción.")
            return
        job.status = "running"
        job.progress = max(float(job.progress or 0.0), min(max(float(progress), 0.0), 0.99))
        job.parameters = {**(job.parameters or {}), "stage": stage}
        if prediction is not None and prediction.status in {"queued", "running"}:
            prediction.status = "running"
        progress_db.commit()
    except PredictionCancelled:
        progress_db.rollback()
        raise
    except Exception:
        progress_db.rollback()
        logger.exception("No se pudo guardar el avance de la predicción %s", job_id)
    finally:
        progress_db.close()


def _persist_evaluation_progress(job_id: str, progress: float, stage: str) -> None:
    progress_db = SessionLocal()
    try:
        job = progress_db.query(StudioJob).filter(StudioJob.id == job_id).first()
        if job is None or job.status not in {"queued", "running"}:
            return
        job.status = "running"
        job.progress = max(float(job.progress or 0.0), min(max(float(progress), 0.0), 0.99))
        job.parameters = {**(job.parameters or {}), "stage": stage}
        progress_db.commit()
    except Exception:
        progress_db.rollback()
        logger.exception("No se pudo guardar el avance de la evaluación espacial %s", job_id)
    finally:
        progress_db.close()


def _run_model_evaluation_job(
    *,
    project_id: int,
    job_id: str,
    owner_id: int,
    prediction_id: str,
    probability_path: str,
    reference_path: str,
    label_field: str,
    positive_label: str,
    negative_label: str | None,
    all_other_labels_negative: bool,
    threshold: float,
) -> None:
    db = SessionLocal()
    try:
        job = db.query(StudioJob).filter(StudioJob.id == job_id, StudioJob.owner_id == owner_id).first()
        if job is None or job.status not in {"queued", "running"}:
            return
        job.status = "running"
        job.progress = max(float(job.progress or 0.0), 0.01)
        job.parameters = {**(job.parameters or {}), "stage": "Leyendo referencia espacial"}
        db.commit()
        from src.models.spatial_evaluation import evaluate_probability_raster

        report = evaluate_probability_raster(
            probability_path,
            reference_path,
            label_field=label_field,
            positive_label=positive_label,
            negative_label=negative_label,
            all_other_labels_negative=all_other_labels_negative,
            threshold=threshold,
            progress=lambda fraction, stage: _persist_evaluation_progress(job_id, 0.05 + 0.9 * fraction, stage),
        )
        job = db.query(StudioJob).filter(StudioJob.id == job_id).first()
        if job is not None:
            job.status = "succeeded"
            job.progress = 1.0
            job.parameters = {**(job.parameters or {}), "stage": "Evaluación finalizada", "report": report}
            db.commit()
        logger.info("model_evaluation_finished project_id=%s job_id=%s prediction_id=%s status=%s", project_id, job_id, prediction_id, report["status"])
    except Exception as exc:
        db.rollback()
        job = db.query(StudioJob).filter(StudioJob.id == job_id).first()
        if job is not None:
            job.status = "failed"
            job.progress = 1.0
            job.error_code = "model_evaluation_failed"
            job.error_message = str(exc)[:1000]
            job.parameters = {**(job.parameters or {}), "stage": "Falló la evaluación"}
            db.commit()
        logger.exception("Falló la evaluación espacial %s", job_id)
    finally:
        db.close()


def _run_multiclass_prediction(
    db: Session, *, project_id: int, owner_id: int, prediction_id: str, job_id: str,
    input_path: str, model, output_root: Path, report_progress, check_cancellation,
) -> None:
    """Publish categorical results while reusing the existing prediction lifecycle."""
    from src.models.multiclass_raster import run_multiclass_raster

    result = run_multiclass_raster(
        input_path, output_root, model,
        resolve_band_indexes=_resolve_raster_band_indexes,
        valid_pixel_mask=_valid_prediction_pixel_mask,
        progress_callback=lambda fraction, stage: report_progress(0.04 + 0.84 * fraction, stage),
        cancellation_check=check_cancellation,
    )
    logger.info("prediction_multiclass_timing job_id=%s windows=%s valid_pixels=%s durations=%s", job_id, result.get("windows"), result["valid_pixels"], result.get("performance_seconds", {}))
    classes_path = Path(result["classes_path"])
    class_areas = []
    with rasterio.open(classes_path) as raster:
        for index, label in enumerate(result["classes"]):
            row_counts = np.zeros(raster.height, dtype="int64")
            for row, count in result["pixels_by_row"][index].items():
                row_counts[int(row)] = int(count)
            area, approximate = _prediction_area_m2(raster.crs, raster.transform, row_counts, width=raster.width)
            class_areas.append({
                "class_id": index, "label": label,
                "pixels": int(result["class_counts"][index]),
                "area_m2": area,
                "area_ha": float(area / 10_000) if area is not None else None,
                "area_is_approximate": approximate,
            })
    summary = {
        "classification_mode": "multiclass", "threshold_applies": False,
        "classes": result["classes"], "class_areas": class_areas,
        "valid_pixels": result["valid_pixels"], "invalid_pixels": result["invalid_pixels"],
        "total_pixels": result["total_pixels"], "polygon_count": result["polygon_count"],
        "vectorization_complete": True,
        "confidence_description": "Máximo puntaje del modelo; no garantiza certeza ni calibración.",
        "feature_contract": getattr(model, "feature_contract", None),
        "feature_names": list(model.feature_names),
    }
    common = {"prediction_id": prediction_id, **summary}
    check_cancellation(force=True)
    report_progress(0.90, "Guardando capas multiclase", force=True)
    confidence = _register_prediction_layer(
        db, project_id=project_id, owner_id=owner_id, path=Path(result["confidence_path"]),
        name=f"Confianza máxima · {prediction_id[:8]}", layer_type="raster",
        artifact_type="prediction_probability", mime_type="image/tiff",
        metadata={**common, "kind": "confidence"}, cancellation_check=check_cancellation,
    )
    categorical = _register_prediction_layer(
        db, project_id=project_id, owner_id=owner_id, path=classes_path,
        name=f"Clases · {prediction_id[:8]}", layer_type="raster",
        artifact_type="prediction_class", mime_type="image/tiff",
        metadata={**common, "kind": "classes"}, cancellation_check=check_cancellation,
    )
    vector = _register_prediction_layer(
        db, project_id=project_id, owner_id=owner_id, path=Path(result["vector_path"]),
        name=f"Polígonos por especie · {prediction_id[:8]}", layer_type="vector",
        artifact_type="prediction_vector", mime_type="application/geo+json",
        metadata={**common, "kind": "polygons", "feature_count": result["polygon_count"],
                  "crs": "EPSG:4326", "bounds": result["bounds"]},
        cancellation_check=check_cancellation,
    )
    job = db.query(StudioJob).filter(StudioJob.id == job_id).populate_existing().with_for_update().first()
    prediction = db.query(StudioPrediction).filter(StudioPrediction.id == prediction_id).first()
    if job is None or prediction is None or job.status == "cancelling" or (job.parameters or {}).get("cancel_requested"):
        raise PredictionCancelled("El usuario solicitó cancelar la predicción.")
    job.status = "succeeded"
    job.progress = 1.0
    job.parameters = {**(job.parameters or {}), "stage": "Clasificación multiclase completada"}
    prediction.status = "succeeded"
    prediction.summary = summary
    prediction.probability_layer_id = confidence.id
    # Reuse the legacy storage column without changing the existing DB schema;
    # the API exposes this as class_layer_id for multiclass predictions.
    prediction.binary_layer_id = categorical.id
    prediction.vector_layer_id = vector.id
    db.commit()


def _run_prediction_job(
    *,
    project_id: int,
    prediction_id: str,
    job_id: str,
    owner_id: int,
    input_path: str,
    model_path: str,
    threshold: float,
    output_dir: str,
) -> None:
    """Predicción raster por ventanas y publicación de tres capas derivadas."""
    db = SessionLocal()
    output_root = Path(output_dir)
    probability_path = output_root / "probability.tif"
    binary_path = output_root / "binary.tif"
    vector_path = output_root / "polygons.geojson"
    started_at = time.monotonic()
    timing_stage = "inicio"
    timing_started_at = started_at
    try:
        job = db.query(StudioJob).filter(StudioJob.id == job_id).first()
        prediction = db.query(StudioPrediction).filter(StudioPrediction.id == prediction_id).first()
        if job is None or prediction is None:
            return
        input_layer_record = db.query(StudioLayer).filter(StudioLayer.id == prediction.input_layer_id).first()
        model_artifact_record = db.query(StudioArtifact).filter(StudioArtifact.id == prediction.model_artifact_id).first()

        last_progress = 0.0
        last_cancel_check = 0.0
        operation_times = {"read_seconds": 0.0, "model_seconds": 0.0, "write_seconds": 0.0, "vector_seconds": 0.0}

        def check_cancellation(*, force: bool = False) -> None:
            nonlocal last_cancel_check
            now = time.monotonic()
            if not force and now - last_cancel_check < 1.0:
                return
            last_cancel_check = now
            cancel_db = SessionLocal()
            try:
                current_job = cancel_db.query(StudioJob).filter(StudioJob.id == job_id).first()
                if current_job is None:
                    raise PredictionCancelled("La tarea de predicción ya no está disponible.")
                if current_job.status in {"cancelling", "cancelled"} or (current_job.parameters or {}).get("cancel_requested"):
                    raise PredictionCancelled("El usuario solicitó cancelar la predicción.")
            finally:
                cancel_db.close()

        def report_progress(progress: float, stage: str, *, force: bool = False) -> None:
            nonlocal last_progress, timing_stage, timing_started_at
            check_cancellation()
            normalized = min(max(float(progress), last_progress), 0.99)
            if not force and normalized - last_progress < 0.005:
                return
            if force and stage != timing_stage:
                now = time.monotonic()
                logger.info("prediction_progress_interval job_id=%s stage=%s seconds=%.3f", job_id, timing_stage, now - timing_started_at)
                timing_stage, timing_started_at = stage, now
            _persist_prediction_progress(job_id, prediction_id, normalized, stage)
            last_progress = normalized

        check_cancellation(force=True)
        job.status = "running"
        prediction.status = "running"
        # Release both rows before raster processing. Progress is persisted by
        # a separate short-lived session; keeping this transaction open would
        # make that writer wait on its own row locks and also block cancel.
        db.commit()
        report_progress(0.02, "Preparando el modelo y el raster", force=True)

        from src.models.registry import load_model

        model = load_model(model_path)
        if getattr(model, "classification_mode", "binary") == "multiclass":
            _run_multiclass_prediction(
                db, project_id=project_id, owner_id=owner_id, prediction_id=prediction_id,
                job_id=job_id, input_path=input_path, model=model, output_root=output_root,
                report_progress=report_progress, check_cancellation=check_cancellation,
            )
            return
        required_features = [str(feature) for feature in model.feature_names]
        if not required_features:
            raise ValueError("El modelo no contiene nombres de features para validar el raster")
        output_root.mkdir(parents=True, exist_ok=True)
        positive_pixels = 0
        valid_pixels = 0
        invalid_pixels = 0
        positive_pixels_by_row = np.zeros(0, dtype="int64")
        probability_sum = 0.0
        probability_min = None
        probability_max = None
        drift_sample_count = 0
        drift_outside_counts = np.zeros(len(required_features), dtype="int64")
        training_quantiles = getattr(model, "training_feature_quantiles", {}) or {}
        drift_features = [
            (index, training_quantiles.get(name))
            for index, name in enumerate(required_features)
            if isinstance(training_quantiles.get(name), dict)
            and training_quantiles[name].get("q01") is not None
            and training_quantiles[name].get("q99") is not None
        ]
        report_progress(0.04, "Validando bandas de entrada", force=True)

        with rasterio.open(input_path) as source:
            raster_width = int(source.width)
            raster_height = int(source.height)
            raster_crs = source.crs.to_string() if source.crs else None
            raster_transform = source.transform
            positive_pixels_by_row = np.zeros(raster_height, dtype="int64")
            descriptions = [str(description).strip() if description else "" for description in source.descriptions]
            ordered_indexes, missing, _aliases = _resolve_raster_band_indexes(required_features, tuple(_raster_band_names(source)))
            if missing:
                raise ValueError(
                    f"El GeoTIFF no contiene {len(missing)} features requeridas; "
                    f"faltan: {missing[:5]}"
                )
            # A mosaic is read through GDAL's VRT driver, but prediction
            # products are always materialized as independent GeoTIFFs.
            output_profile = {
                "driver": "GTiff",
                "width": raster_width,
                "height": raster_height,
                "count": 1,
                "crs": source.crs,
                "transform": raster_transform,
                "compress": "deflate",
                "tiled": True,
                "blockxsize": 256,
                "blockysize": 256,
                "BIGTIFF": "IF_SAFER",
            }
            probability_profile = {**output_profile, "dtype": "float32", "nodata": -9999.0}
            binary_profile = {**output_profile, "dtype": "uint8", "nodata": 255}
            with rasterio.open(probability_path, "w", **probability_profile) as probability_dst, rasterio.open(binary_path, "w", **binary_profile) as binary_dst:
                # A VRT may advertise very small source blocks. Use bounded
                # 256px windows to avoid thousands of tiny model calls while
                # keeping the 50-band working set modest and covering edges.
                window_side = 256
                total_windows = ((raster_width + window_side - 1) // window_side) * ((raster_height + window_side - 1) // window_side)
                progress_stride = max(1, total_windows // 100)
                window_number = 0
                report_progress(0.05, "Clasificando ventanas del GeoTIFF", force=True)
                for row_off in range(0, raster_height, window_side):
                    for col_off in range(0, raster_width, window_side):
                        check_cancellation()
                        window_number += 1
                        window = Window(
                            col_off, row_off,
                            min(window_side, raster_width - col_off),
                            min(window_side, raster_height - row_off),
                        )
                        measured_at = time.monotonic()
                        block = source.read(ordered_indexes, window=window, masked=True)
                        operation_times["read_seconds"] += time.monotonic() - measured_at
                        valid_mask = _valid_prediction_pixel_mask(block)
                        pixel_count = int(window.height * window.width)
                        matrix = np.moveaxis(np.asarray(block.data, dtype="float32"), 0, -1).reshape(pixel_count, len(required_features))
                        valid_flat = valid_mask.reshape(pixel_count)
                        invalid_pixels += int(pixel_count - np.count_nonzero(valid_flat))
                        probabilities = np.full(pixel_count, -9999.0, dtype="float32")
                        binary = np.full(pixel_count, 255, dtype="uint8")
                        if valid_flat.any():
                            valid_matrix = matrix[valid_flat]
                            measured_at = time.monotonic()
                            scores = np.asarray(model.predict_proba(valid_matrix), dtype="float32").reshape(-1)
                            operation_times["model_seconds"] += time.monotonic() - measured_at
                            if scores.size != valid_matrix.shape[0] or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
                                raise ValueError("El modelo devolvió probabilidades no finitas o fuera del rango 0–1")
                            probabilities[valid_flat] = scores
                            binary[valid_flat] = (scores >= threshold).astype("uint8")
                            valid_scores = scores[np.isfinite(scores)]
                            valid_pixels += int(valid_scores.size)
                            positive_pixels += int(np.count_nonzero(valid_scores >= threshold))
                            probability_sum += float(valid_scores.sum())
                            current_min = float(valid_scores.min()) if valid_scores.size else None
                            current_max = float(valid_scores.max()) if valid_scores.size else None
                            probability_min = current_min if probability_min is None else min(probability_min, current_min)
                            probability_max = current_max if probability_max is None else max(probability_max, current_max)
                            if drift_features:
                                sample_stride = max(1, int(np.ceil((raster_width * raster_height) / 200_000)))
                                sample = valid_matrix[::sample_stride]
                                if sample.size:
                                    drift_sample_count += int(sample.shape[0])
                                    for feature_index, limits in drift_features:
                                        lower = float(limits["q01"])
                                        upper = float(limits["q99"])
                                        drift_outside_counts[feature_index] += int(
                                            np.count_nonzero((sample[:, feature_index] < lower) | (sample[:, feature_index] > upper))
                                        )
                        binary_2d = binary.reshape(int(window.height), int(window.width))
                        row_start = int(window.row_off)
                        row_end = row_start + int(window.height)
                        positive_pixels_by_row[row_start:row_end] += np.count_nonzero(binary_2d == 1, axis=1)
                        measured_at = time.monotonic()
                        probability_dst.write(probabilities.reshape(int(window.height), int(window.width)), 1, window=window)
                        binary_dst.write(binary_2d, 1, window=window)
                        operation_times["write_seconds"] += time.monotonic() - measured_at
                        if window_number == 1 or window_number == total_windows or window_number % progress_stride == 0:
                            report_progress(
                                0.05 + 0.65 * (window_number / total_windows),
                                f"Clasificando GeoTIFF · ventana {window_number} de {total_windows}",
                            )

            report_progress(0.72, "Convirtiendo detecciones a polígonos", force=True)

            def report_vectorization(fraction: float) -> None:
                report_progress(
                    0.72 + 0.16 * fraction,
                    f"Generando polígonos · {round(fraction * 100)}% de los bloques",
                )

            measured_at = time.monotonic()
            polygon_count, vector_bounds = _write_prediction_geojson(
                binary_path,
                vector_path,
                threshold,
                progress_callback=report_vectorization,
                cancellation_check=check_cancellation,
            )
            operation_times["vector_seconds"] += time.monotonic() - measured_at
            logger.info("prediction_binary_timing job_id=%s windows=%s valid_pixels=%s durations=%s", job_id, window_number, valid_pixels, operation_times)

        report_progress(0.89, "Calculando superficie y métricas", force=True)
        total_pixels = raster_width * raster_height
        detected_area_m2, area_is_approximate = _prediction_area_m2(
            raster_crs,
            raster_transform,
            positive_pixels_by_row,
            width=raster_width,
        )

        summary = {
            "raster_width": raster_width,
            "raster_height": raster_height,
            "raster_crs": raster_crs,
            "total_pixels": total_pixels,
            "features_count": len(required_features),
            "valid_pixels": valid_pixels,
            "invalid_pixels": invalid_pixels,
            "positive_pixels": positive_pixels,
            "coverage_percent": float(positive_pixels / valid_pixels * 100) if valid_pixels else 0.0,
            "valid_coverage_percent": float(valid_pixels / total_pixels * 100) if total_pixels else 0.0,
            "positive_coverage_percent": float(positive_pixels / total_pixels * 100) if total_pixels else 0.0,
            "detected_area_m2": detected_area_m2,
            "detected_area_ha": float(detected_area_m2 / 10_000) if detected_area_m2 is not None else None,
            "area_is_approximate": area_is_approximate,
            "probability_mean": float(probability_sum / valid_pixels) if valid_pixels else 0.0,
            "probability_min": probability_min,
            "probability_max": probability_max,
            "threshold": threshold,
            "threshold_source": (job.parameters or {}).get("threshold_source", "model_default"),
            "input_scale_check": (job.parameters or {}).get("input_scale_check", "unavailable"),
            "positive_class_label": getattr(model, "positive_class_label", 1),
            "model_artifact_id": prediction.model_artifact_id,
            "model_checksum_sha256": model_artifact_record.checksum_sha256 if model_artifact_record else None,
            "model_origin": (model_artifact_record.artifact_metadata or {}).get("origin", "studio_training") if model_artifact_record else "unknown",
            "input_layer_id": prediction.input_layer_id,
            "input_checksum_sha256": input_layer_record.checksum_sha256 if input_layer_record else None,
            "feature_names": required_features,
            "resolved_band_aliases": (job.parameters or {}).get("band_aliases", {}),
            "prediction_engine_version": os.environ.get("GEOCROPAI_VERSION", "studio-raster-v2"),
            "feature_distribution_check": {
                "method": "deterministic_stride_sample_vs_training_q01_q99",
                "sampled_pixels": drift_sample_count,
                "features": [
                    {
                        "feature": required_features[index],
                        "outside_training_range_fraction": float(drift_outside_counts[index] / drift_sample_count) if drift_sample_count else None,
                    }
                    for index, _limits in drift_features
                ],
            },
            "polygon_count": polygon_count,
            "vectorization_complete": True,
        }
        probability_metadata = {"prediction_id": prediction_id, "kind": "probability", **summary}
        binary_metadata = {"prediction_id": prediction_id, "kind": "binary", **summary}
        vector_metadata = {"prediction_id": prediction_id, "kind": "polygons", "feature_count": polygon_count, "crs": "EPSG:4326", "bounds": vector_bounds, **summary}
        report_progress(0.91, "Guardando capas de resultados", force=True)
        probability_layer = _register_prediction_layer(
            db, project_id=project_id, owner_id=owner_id, path=probability_path,
            name=f"Probabilidad · {prediction_id[:8]}", layer_type="raster",
            artifact_type="prediction_probability", mime_type="image/tiff", metadata=probability_metadata,
            cancellation_check=check_cancellation,
            progress_callback=lambda fraction: report_progress(
                0.91 + 0.025 * fraction, f"Guardando probabilidad · {round(fraction * 100)}%"
            ),
        )
        binary_layer = _register_prediction_layer(
            db, project_id=project_id, owner_id=owner_id, path=binary_path,
            name=f"Máscara · {prediction_id[:8]}", layer_type="raster",
            artifact_type="prediction_binary", mime_type="image/tiff", metadata=binary_metadata,
            cancellation_check=check_cancellation,
            progress_callback=lambda fraction: report_progress(
                0.935 + 0.025 * fraction, f"Guardando máscara · {round(fraction * 100)}%"
            ),
        )
        vector_layer = _register_prediction_layer(
            db, project_id=project_id, owner_id=owner_id, path=vector_path,
            name=f"Polígonos · {prediction_id[:8]}", layer_type="vector",
            artifact_type="prediction_vector", mime_type="application/geo+json", metadata=vector_metadata,
            cancellation_check=check_cancellation,
            progress_callback=lambda fraction: report_progress(
                0.96 + 0.035 * fraction, f"Guardando polígonos · {round(fraction * 100)}%"
            ),
        )
        # Serialize the final commit against a concurrent cancellation request.
        job = (
            db.query(StudioJob)
            .filter(StudioJob.id == job_id)
            .populate_existing()
            .with_for_update()
            .first()
        )
        if job is None or job.status == "cancelling" or (job.parameters or {}).get("cancel_requested"):
            raise PredictionCancelled("El usuario solicitó cancelar la predicción.")
        job.status = "succeeded"
        job.progress = 1.0
        job.parameters = {**(job.parameters or {}), "stage": "Predicción completada"}
        prediction.status = "succeeded"
        prediction.summary = summary
        prediction.probability_layer_id = probability_layer.id
        prediction.binary_layer_id = binary_layer.id
        prediction.vector_layer_id = vector_layer.id
        db.commit()
    except PredictionCancelled as exc:
        db.rollback()
        job = db.query(StudioJob).filter(StudioJob.id == job_id).first()
        prediction = db.query(StudioPrediction).filter(StudioPrediction.id == prediction_id).first()
        if job is not None and prediction is not None and job.status not in {"succeeded", "failed"}:
            job.status = "cancelled"
            job.error_code = None
            job.error_message = None
            job.parameters = {**(job.parameters or {}), "cancel_requested": True, "stage": "Predicción cancelada"}
            prediction.status = "cancelled"
            prediction.summary = {"cancelled": True, "message": str(exc)}
            db.commit()
        shutil.rmtree(output_root, ignore_errors=True)
    except Exception as exc:
        db.rollback()
        job = db.query(StudioJob).filter(StudioJob.id == job_id).first()
        prediction = db.query(StudioPrediction).filter(StudioPrediction.id == prediction_id).first()
        if job is not None:
            job.status = "failed"
            job.error_code = "PREDICTION_FAILED"
            job.error_message = str(exc)[:1000]
            job.parameters = {**(job.parameters or {}), "stage": "Predicción fallida"}
        if prediction is not None:
            prediction.status = "failed"
            prediction.summary = {"error": str(exc)[:1000]}
        db.commit()
        for path in (probability_path, binary_path, vector_path, probability_path.with_suffix(".preview.png"), binary_path.with_suffix(".preview.png")):
            path.unlink(missing_ok=True)
        shutil.rmtree(output_root, ignore_errors=True)
    finally:
        now = time.monotonic()
        logger.info("prediction_progress_interval job_id=%s stage=%s seconds=%.3f", job_id, timing_stage, now - timing_started_at)
        logger.info("prediction_total_timing job_id=%s seconds=%.3f", job_id, now - started_at)
        db.close()


def _resolve_gee_source(db: Session, project_id: int, user: StudioUser, asset_id: str | None, layer_id: int | None):
    if (asset_id is None) == (layer_id is None):
        raise gee_studio.GeeStudioError("GEE_SOURCE_INVALID", "Selecciona un asset GEE o una capa vectorial cargada.")
    if asset_id is not None:
        return gee_studio.validate_asset_id(asset_id), None
    layer = (
        db.query(StudioLayer)
        .join(StudioProjectMember, StudioProjectMember.project_id == StudioLayer.project_id)
        .filter(
            StudioLayer.id == layer_id,
            StudioLayer.project_id == project_id,
            StudioLayer.layer_type == "vector",
            StudioProjectMember.user_id == user.id,
        )
        .first()
    )
    if layer is None:
        raise gee_studio.GeeStudioError("GEE_LAYER_NOT_FOUND", "La capa vectorial no existe en este proyecto o no está disponible.")
    return None, layer


def _is_gee_aoi_layer(layer: StudioLayer) -> bool:
    return bool(re.fullmatch(r"gee-aoi-[\w-]+\.geojson", layer.source_filename or "", re.IGNORECASE))


def _gee_drive_export_prefix(
    *, source_name: str, reference_year: int, feature_contract: str, job_id: str,
    created_at: datetime | None = None,
) -> str:
    """Devuelve un nombre legible y único para los TIFF generados en Drive."""
    source_slug = re.sub(r"[^a-z0-9_-]+", "_", source_name.strip().lower()).strip("_-")
    source_slug = re.sub(r"[_-]+", "_", source_slug)[:32].strip("._-") or "zona"
    profile = "s2s1_60b" if feature_contract == "cerezo_sentinel2_sentinel1_60_v1" else "s2_50b"
    timestamp = created_at or datetime.now(timezone.utc)
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    timestamp = timestamp.astimezone(timezone.utc).strftime("%Y%m%d_%H%M")
    return f"geocropai_{source_slug}_{reference_year}_{profile}_{timestamp}_{job_id[:12]}"


def _gee_geojson_from_layer(layer: StudioLayer) -> dict:
    try:
        payload = json.loads(Path(layer.storage_path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise gee_studio.GeeStudioError("GEE_LAYER_INVALID", "No se pudo leer la geometría de la capa seleccionada.") from exc
    if payload.get("type") == "Feature":
        payload = {"type": "FeatureCollection", "features": [payload]}
    features = payload.get("features") if payload.get("type") == "FeatureCollection" else None
    if not isinstance(features, list) or not features:
        raise gee_studio.GeeStudioError("GEE_LAYER_EMPTY", "La capa vectorial no contiene polígonos para procesar.")
    geometry_types = {
        (feature.get("geometry") or {}).get("type")
        for feature in features
        if isinstance(feature, dict)
    }
    if not geometry_types or not geometry_types.issubset({"Polygon", "MultiPolygon"}):
        raise gee_studio.GeeStudioError("GEE_LAYER_NOT_POLYGON", "Para Sentinel-2 selecciona una capa formada solo por polígonos.")
    return payload


def _set_gee_job_stage(db: Session, job: StudioJob, *, progress: float, stage: str) -> None:
    current = (
        db.query(StudioJob)
        .filter(StudioJob.id == job.id)
        .populate_existing()
        .with_for_update()
        .first()
    )
    if current is None or current.status in {"cancelling", "cancelled"} or (current.parameters or {}).get("cancel_requested"):
        raise gee_studio.GeeOperationCancelled("El usuario solicitó cancelar la operación GEE.")
    current.progress = progress
    current.parameters = {**(current.parameters or {}), "stage": stage}
    db.commit()


def _gee_job_cancel_requested(job_id: str, owner_id: int) -> bool:
    check_db = SessionLocal()
    try:
        job = check_db.query(StudioJob).filter(StudioJob.id == job_id, StudioJob.owner_id == owner_id).first()
        return job is None or job.status in {"cancelling", "cancelled"} or bool((job.parameters or {}).get("cancel_requested"))
    finally:
        check_db.close()


def _finish_gee_job_cancelled(job_id: str, owner_id: int, *, stage: str = "Operación GEE cancelada") -> None:
    db = SessionLocal()
    try:
        job = (
            db.query(StudioJob)
            .filter(StudioJob.id == job_id, StudioJob.owner_id == owner_id)
            .populate_existing()
            .with_for_update()
            .first()
        )
        if job is not None and job.status not in {"succeeded", "failed"}:
            job.status = "cancelled"
            job.progress = 1.0
            job.error_code = None
            job.error_message = None
            job.parameters = {**(job.parameters or {}), "cancel_requested": True, "stage": stage}
            db.commit()
    finally:
        db.close()


def _cancel_gee_drive_job(*, job_id: str, owner_id: int) -> None:
    """Envía la cancelación a Earth Engine sin retrasar la respuesta HTTP."""

    db = SessionLocal()
    try:
        job = db.query(StudioJob).filter(StudioJob.id == job_id, StudioJob.owner_id == owner_id).first()
        if job is None or job.status != "cancelling" or job.job_type != "gee_stack_drive_export":
            return
        parameters = job.parameters or {}
        task_id = str(parameters.get("gee_task_id") or "")
        saved = _google_connection(db, job.project_id, owner_id)
        if saved is None or not _drive_identity_matches(saved, parameters):
            job.parameters = {**parameters, "stage": "Cancelación pendiente: reconecta la misma cuenta Google para detener la tarea"}
            db.commit()
            return
        connection = _drive_connection(db, job.project_id, owner_id, saved)
        if not task_id:
            prefix = str(parameters.get("file_name_prefix") or "")
            task_id = gee_studio.find_drive_task_by_description(connection, prefix) if prefix else None
            if task_id:
                job.parameters = {**(job.parameters or {}), "gee_task_id": task_id}
                db.commit()
        if not task_id:
            # The export-start worker observes cancel_requested before submitting,
            # or the normal reconciler will locate an ambiguously-started task.
            return
        remote_state = gee_studio.cancel_drive_task(connection, task_id)
        job = db.query(StudioJob).filter(StudioJob.id == job_id, StudioJob.owner_id == owner_id).populate_existing().first()
        if job is None or job.status != "cancelling":
            return
        parameters = {**(job.parameters or {}), "gee_task_state": remote_state}
        if remote_state in {"CANCELLED", "CANCELED"}:
            job.status = "cancelled"
            job.progress = 1.0
            job.error_code = None
            job.error_message = None
            parameters["stage"] = "Operación GEE cancelada"
        elif remote_state in {"COMPLETED", "SUCCEEDED"}:
            job.status = "succeeded"
            job.progress = 1.0
            parameters["stage"] = "Earth Engine completó la exportación antes de recibir la cancelación"
        elif remote_state == "FAILED":
            job.status = "failed"
            job.error_code = "GEE_DRIVE_TASK_FAILED"
            job.error_message = "Earth Engine reportó un error al procesar la exportación."
            parameters["stage"] = "La exportación falló en Earth Engine"
        else:
            parameters["stage"] = "Cancelación enviada a Earth Engine; esperando confirmación"
        job.parameters = parameters
        db.commit()
    except gee_studio.GeeStudioError as exc:
        db.rollback()
        job = db.query(StudioJob).filter(StudioJob.id == job_id, StudioJob.owner_id == owner_id).first()
        if job is not None and job.status == "cancelling":
            job.parameters = {**(job.parameters or {}), "stage": f"Cancelación pendiente; no se pudo confirmar con GEE: {exc.message}"}
            db.commit()
    except Exception:
        logger.exception("No se pudo cancelar la tarea GEE Drive %s", job_id)
        db.rollback()
        job = db.query(StudioJob).filter(StudioJob.id == job_id, StudioJob.owner_id == owner_id).first()
        if job is not None and job.status == "cancelling":
            job.parameters = {**(job.parameters or {}), "stage": "Cancelación enviada; GeoCrop volverá a consultar el estado de GEE"}
            db.commit()
    finally:
        db.close()


def _run_gee_drive_job(
    *, project_id: int, job_id: str, owner_id: int,
    asset_id: str | None, layer_id: int | None, reference_year: int,
    export_mode: str, buffer_m: int = 1000,
    feature_contract: str = "cerezo_sentinel2_50_v1",
    feature_suffix: str = "23", cloud_filter: float = 30, scale: int = 10,
) -> None:
    """Inicia una tarea EE corta; el GeoTIFF se procesa en GEE/Drive, no aquí."""

    db = SessionLocal()
    try:
        job = (
            db.query(StudioJob)
            .filter(StudioJob.id == job_id, StudioJob.owner_id == owner_id)
            .populate_existing()
            .with_for_update()
            .first()
        )
        user = db.query(StudioUser).filter(StudioUser.id == owner_id).first()
        if job is None or user is None or job.status != "queued":
            return
        job.status = "running"
        db.commit()
        _set_gee_job_stage(db, job, progress=0.1, stage="Validando polígono y conexión Google")
        saved = _google_connection(db, project_id, owner_id)
        if saved is None:
            raise gee_studio.GeeStudioError("GEE_DRIVE_AUTH_REQUIRED", "Conecta tu cuenta Google para exportar al Drive personal.")
        if not _drive_identity_matches(saved, job.parameters or {}):
            raise gee_studio.GeeStudioError("GEE_DRIVE_IDENTITY_CHANGED", "La cuenta Google o el proyecto GEE cambió desde que solicitaste la exportación. Revisa la conexión y solicita un trabajo nuevo.")
        source_geojson = None
        if layer_id is not None:
            _, layer = _resolve_gee_source(db, project_id, user, None, layer_id)
            source_geojson = _gee_geojson_from_layer(layer)
        parameters = job.parameters or {}
        source_name = str(parameters.get("source_name") or (asset_id.rsplit("/", 1)[-1] if asset_id else "zona"))
        prefix = str(parameters.get("file_name_prefix") or _gee_drive_export_prefix(
            source_name=source_name,
            reference_year=reference_year,
            feature_contract=feature_contract,
            job_id=job_id,
            created_at=job.created_at,
        ))
        job = db.query(StudioJob).filter(StudioJob.id == job_id, StudioJob.owner_id == owner_id).populate_existing().with_for_update().first()
        if job is None or job.status in {"cancelling", "cancelled"} or (job.parameters or {}).get("cancel_requested"):
            raise gee_studio.GeeOperationCancelled("El usuario solicitó cancelar la operación GEE.")
        job.parameters = {**(job.parameters or {}), "drive_folder_name": "EarthEngine", "file_name_prefix": prefix, "stage": "Preparando tarea Earth Engine"}
        db.commit()

        def persist_remote_id(task_id: str) -> None:
            current = db.query(StudioJob).filter(StudioJob.id == job_id, StudioJob.owner_id == owner_id).populate_existing().with_for_update().first()
            if current is None:
                return
            current.parameters = {**(current.parameters or {}), "gee_task_id": task_id, "drive_folder_name": "EarthEngine", "file_name_prefix": prefix, "stage": "Iniciando tarea en Earth Engine"}
            current.progress = 0.22
            db.commit()

        gee_studio.export_prediction_stack_to_drive(
            _drive_connection(db, project_id, owner_id, saved),
            asset_id=asset_id,
            source_geojson=source_geojson,
            reference_year=reference_year,
            export_mode=export_mode,
            feature_contract=feature_contract,
            feature_suffix=feature_suffix,
            cloud_filter=cloud_filter,
            scale=scale,
            buffer_m=buffer_m,
            file_name_prefix=prefix,
            on_task_created=persist_remote_id,
            cancel_check=lambda: _gee_job_cancel_requested(job_id, owner_id),
        )
        _set_gee_job_stage(db, job, progress=0.3, stage="Tarea enviada a Earth Engine; esperando turno de exportación")
    except gee_studio.GeeOperationCancelled:
        db.rollback()
        current = db.query(StudioJob).filter(StudioJob.id == job_id, StudioJob.owner_id == owner_id).populate_existing().first()
        if current is not None and current.status not in {"succeeded", "failed", "cancelled"}:
            if (current.parameters or {}).get("gee_task_id"):
                current.status = "cancelling"
                current.parameters = {**(current.parameters or {}), "cancel_requested": True, "stage": "Cancelación solicitada; esperando confirmación de Earth Engine"}
                db.commit()
                _cancel_gee_drive_job(job_id=job_id, owner_id=owner_id)
            else:
                _finish_gee_job_cancelled(job_id, owner_id, stage="Operación GEE cancelada antes de iniciar la exportación")
    except gee_studio.GeeStudioError as exc:
        db.rollback()
        job = db.query(StudioJob).filter(StudioJob.id == job_id).populate_existing().first()
        if job is not None:
            if job.status in {"cancelling", "cancelled"} or (job.parameters or {}).get("cancel_requested"):
                if (job.parameters or {}).get("gee_task_id"):
                    job.status = "cancelling"
                    job.parameters = {**(job.parameters or {}), "stage": "Cancelación solicitada; esperando confirmación de Earth Engine"}
                    db.commit()
                    _cancel_gee_drive_job(job_id=job_id, owner_id=owner_id)
                elif (job.parameters or {}).get("file_name_prefix") and exc.code in {"GEE_DRIVE_EXPORT_FAILED", "GEE_TASK_ID_MISSING"}:
                    job.status = "cancelling"
                    job.parameters = {**(job.parameters or {}), "stage": "Inicio ambiguo; buscando la tarea en Earth Engine antes de liberar el turno"}
                    db.commit()
                    _cancel_gee_drive_job(job_id=job_id, owner_id=owner_id)
                else:
                    _finish_gee_job_cancelled(job_id, owner_id)
            elif (job.parameters or {}).get("file_name_prefix") and exc.code in {"GEE_DRIVE_EXPORT_FAILED", "GEE_TASK_ID_MISSING"}:
                job.status = "running"
                job.parameters = {**(job.parameters or {}), "stage": "Inicio no confirmado; buscando la tarea en Earth Engine"}
            else:
                job.status = "failed"
                job.progress = 1.0
                job.error_code = exc.code
                job.error_message = exc.message
                job.parameters = {**(job.parameters or {}), "stage": "No se pudo iniciar la exportación"}
            db.commit()
    except Exception:
        logger.exception("Falló el inicio de exportación GEE Drive %s", job_id)
        db.rollback()
        job = db.query(StudioJob).filter(StudioJob.id == job_id).populate_existing().first()
        if job is not None:
            if job.status in {"cancelling", "cancelled"} or (job.parameters or {}).get("cancel_requested"):
                if (job.parameters or {}).get("gee_task_id"):
                    job.status = "cancelling"
                    job.parameters = {**(job.parameters or {}), "stage": "Cancelación solicitada; esperando confirmación de Earth Engine"}
                    db.commit()
                    _cancel_gee_drive_job(job_id=job_id, owner_id=owner_id)
                elif (job.parameters or {}).get("file_name_prefix"):
                    job.status = "cancelling"
                    job.parameters = {**(job.parameters or {}), "stage": "Inicio ambiguo; buscando la tarea en Earth Engine antes de liberar el turno"}
                    db.commit()
                    _cancel_gee_drive_job(job_id=job_id, owner_id=owner_id)
                else:
                    _finish_gee_job_cancelled(job_id, owner_id)
            elif (job.parameters or {}).get("file_name_prefix"):
                job.status = "running"
                job.parameters = {**(job.parameters or {}), "stage": "Inicio no confirmado; buscando la tarea en Earth Engine"}
            else:
                job.status = "failed"
                job.progress = 1.0
                job.error_code = "GEE_DRIVE_EXPORT_FAILED"
                job.error_message = "No se pudo iniciar la exportación. Revisa permisos de Earth Engine y vuelve a intentarlo."
                job.parameters = {**(job.parameters or {}), "stage": "No se pudo iniciar la exportación"}
            db.commit()
    finally:
        db.close()


def _run_gee_stack_job(
    *,
    project_id: int,
    job_id: str,
    owner_id: int,
    asset_id: str | None,
    layer_id: int | None,
    reference_year: int,
    feature_suffix: str,
    cloud_filter: float,
    scale: int,
    output_path: str,
) -> None:
    """Construye un stack desde GEE y lo publica como capa raster del proyecto."""

    db = SessionLocal()
    target = Path(output_path)
    try:
        job = db.query(StudioJob).filter(StudioJob.id == job_id).first()
        user = db.query(StudioUser).filter(StudioUser.id == owner_id).first()
        if job is None or user is None:
            return
        job.status = "running"
        _set_gee_job_stage(db, job, progress=0.08, stage="Validando conexión y geometría")
        connection = _gee_connection(db, project_id, user)
        if not connection.configured:
            raise gee_studio.GeeStudioError("GEE_NOT_CONFIGURED", "El proyecto no tiene una conexión GEE configurada.")
        source_geojson = None
        source_name = asset_id.rsplit("/", 1)[-1] if asset_id else ""
        if layer_id is not None:
            _, layer = _resolve_gee_source(db, project_id, user, None, layer_id)
            source_geojson = _gee_geojson_from_layer(layer)
            source_name = layer.name
        _set_gee_job_stage(db, job, progress=0.18, stage="Buscando escenas Sentinel-2 y calculando el stack")
        result = gee_studio.download_prediction_stack(
            connection,
            asset_id=asset_id,
            source_geojson=source_geojson,
            source_layer_id=layer_id,
            reference_year=reference_year,
            feature_suffix=feature_suffix,
            cloud_filter=cloud_filter,
            scale=scale,
            output_path=target,
        )
        _set_gee_job_stage(db, job, progress=0.82, stage="Descarga recibida; registrando el GeoTIFF en el mapa")
        target_layer = _register_prediction_layer(
            db,
            project_id=project_id,
            owner_id=owner_id,
            path=target,
            name=f"GEE · {source_name} · {reference_year}",
            layer_type="raster",
            artifact_type="gee_prediction_stack",
            mime_type="image/tiff",
            metadata=result["metadata"],
        )
        job.parameters = {
            **(job.parameters or {}),
            "layer_id": target_layer.id,
            "feature_count": len(result["feature_names"]),
            "download_size_bytes": result["size_bytes"],
            "stage": "Stack listo y agregado al mapa",
        }
        job.status = "succeeded"
        job.progress = 1.0
        db.commit()
    except gee_studio.GeeStudioError as exc:
        db.rollback()
        job = db.query(StudioJob).filter(StudioJob.id == job_id).first()
        if job is not None:
            job.status = "failed"
            job.progress = 1.0
            job.error_code = exc.code
            job.error_message = exc.message
            job.parameters = {**(job.parameters or {}), "error_code": exc.code, "stage": "La operación falló"}
        db.commit()
        target.unlink(missing_ok=True)
    except Exception:
        db.rollback()
        job = db.query(StudioJob).filter(StudioJob.id == job_id).first()
        if job is not None:
            job.status = "failed"
            job.progress = 1.0
            job.error_code = "GEE_STACK_FAILED"
            job.error_message = "No se pudo completar la operación GEE. Revisa el estado de la conexión y el tamaño del asset."
            job.parameters = {**(job.parameters or {}), "stage": "La operación falló"}
        db.commit()
        target.unlink(missing_ok=True)
    finally:
        db.close()


def _run_gee_dataset_job(
    *,
    project_id: int,
    job_id: str,
    owner_id: int,
    asset_id: str | None,
    layer_id: int | None,
    reference_year: int,
    feature_suffix: str,
    cloud_filter: float,
    scale: int,
    points_per_feature: int,
    label_property: str,
    positive_label: str,
    credential_mode: str,
    output_path: str,
    feature_contract: str = "cerezo_sentinel2_50_v1",
) -> None:
    """Genera un CSV etiquetado desde GEE y lo registra como dataset Studio."""

    db = SessionLocal()
    target = Path(output_path)
    try:
        job = db.query(StudioJob).filter(StudioJob.id == job_id, StudioJob.owner_id == owner_id).populate_existing().with_for_update().first()
        user = db.query(StudioUser).filter(StudioUser.id == owner_id).first()
        if job is None or user is None or job.status != "queued":
            return
        job.status = "running"
        db.commit()
        _set_gee_job_stage(db, job, progress=0.08, stage="Validando conexión, geometría y campo de clase")
        connection = _gee_connection(db, project_id, user, mode=credential_mode)
        if not connection.configured:
            raise gee_studio.GeeStudioError("GEE_NOT_CONFIGURED", "El proyecto no tiene una conexión GEE configurada.")
        source_geojson = None
        source_name = asset_id.rsplit("/", 1)[-1] if asset_id else ""
        if layer_id is not None:
            _, layer = _resolve_gee_source(db, project_id, user, None, layer_id)
            source_geojson = _gee_geojson_from_layer(layer)
            source_name = layer.name
        _set_gee_job_stage(db, job, progress=0.18, stage="Calculando Sentinel-2 y muestreando polígonos")
        result = gee_studio.download_training_dataset(
            connection,
            asset_id=asset_id,
            source_geojson=source_geojson,
            source_layer_id=layer_id,
            reference_year=reference_year,
            feature_suffix=feature_suffix,
            cloud_filter=cloud_filter,
            scale=scale,
            points_per_feature=points_per_feature,
            label_property=label_property,
            positive_label=positive_label,
            feature_contract=feature_contract,
            output_path=target,
            cancel_check=lambda: _gee_job_cancel_requested(job_id, owner_id),
            progress_callback=lambda done, total: _set_gee_job_stage(
                db, job, progress=0.18 + 0.55 * (done / total),
                stage=f"Generando dataset: lote {min(done + 1, total)} de {total}" if done < total else "Uniendo y validando los lotes del dataset",
            ),
        )
        _set_gee_job_stage(db, job, progress=0.78, stage="CSV recibido; validando y registrando el dataset")
        import pandas as pd

        frame = pd.read_csv(target, nrows=DATASET_PROFILE_MAX_ROWS)
        if frame.empty or len(frame.columns) == 0:
            raise ValueError("Earth Engine devolvió un CSV vacío")
        dataset_group_columns = {"polygon_id"}
        dataset_metadata_columns = {"system:index", "especie_original", ".geo"}
        numeric_features = [
            column for column in frame.select_dtypes(include="number").columns
            if column != "clase" and column not in (dataset_group_columns | dataset_metadata_columns)
        ]
        distribution = frame["clase"].value_counts(dropna=False).to_dict() if "clase" in frame.columns else {}
        profile = {
            **result["metadata"],
            "columns": [{"name": str(column), "dtype": str(frame[column].dtype), "nulls": int(frame[column].isna().sum())} for column in frame.columns],
            "row_count_sample": int(len(frame)),
            "profile_sampled": len(frame) >= DATASET_PROFILE_MAX_ROWS,
            "column_count": int(len(frame.columns)),
            "numeric_features": [str(column) for column in numeric_features],
            "feature_count": int(len(numeric_features)),
            "target_column": "clase" if "clase" in frame.columns else None,
            "class_distribution": {str(key): int(value) for key, value in distribution.items()},
        }
        if "polygon_id" in frame.columns:
            profile["group_column"] = "polygon_id"
            profile["group_count_sample"] = int(frame["polygon_id"].nunique(dropna=True))
            profile["grouped_validation_ready"] = bool(frame["polygon_id"].notna().all())
        if "especie_original" in frame.columns:
            profile["source_label_distribution"] = {str(key): int(value) for key, value in frame["especie_original"].value_counts().head(255).items()}
        digest = hashlib.sha256()
        size = 0
        with target.open("rb") as source:
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
                size += len(chunk)
        job = db.query(StudioJob).filter(StudioJob.id == job_id, StudioJob.owner_id == owner_id).populate_existing().with_for_update().first()
        if job is None or job.status in {"cancelling", "cancelled"} or (job.parameters or {}).get("cancel_requested"):
            raise gee_studio.GeeOperationCancelled("El usuario solicitó cancelar la operación GEE.")
        artifact_id = uuid.uuid4().hex
        db.add(StudioArtifact(
            id=artifact_id,
            project_id=project_id,
            owner_id=owner_id,
            artifact_type="gee_dataset_csv",
            storage_path=str(target),
            mime_type="text/csv",
            checksum_sha256=digest.hexdigest(),
            size_bytes=size,
            artifact_metadata=profile,
        ))
        dataset = StudioDataset(
            project_id=project_id,
            owner_id=owner_id,
            name=f"gee_{source_name}_{reference_year}",
            storage_path=str(target),
            checksum_sha256=digest.hexdigest(),
            size_bytes=size,
            schema=profile,
        )
        db.add(dataset)
        db.flush()
        job.parameters = {**(job.parameters or {}), "dataset_id": dataset.id, "row_count_sample": len(frame), "stage": "Dataset CSV creado y listo para entrenar"}
        job.status = "succeeded"
        job.progress = 1.0
        db.commit()
    except gee_studio.GeeOperationCancelled:
        db.rollback()
        target.unlink(missing_ok=True)
        _finish_gee_job_cancelled(job_id, owner_id)
    except gee_studio.GeeStudioError as exc:
        db.rollback()
        if _gee_job_cancel_requested(job_id, owner_id):
            target.unlink(missing_ok=True)
            _finish_gee_job_cancelled(job_id, owner_id)
        else:
            job = db.query(StudioJob).filter(StudioJob.id == job_id).populate_existing().first()
            if job is not None:
                job.status = "failed"
                job.progress = 1.0
                job.error_code = exc.code
                job.error_message = exc.message
                job.parameters = {**(job.parameters or {}), "stage": "La operación falló"}
            db.commit()
            target.unlink(missing_ok=True)
    except Exception:
        db.rollback()
        if _gee_job_cancel_requested(job_id, owner_id):
            target.unlink(missing_ok=True)
            _finish_gee_job_cancelled(job_id, owner_id)
        else:
            job = db.query(StudioJob).filter(StudioJob.id == job_id).populate_existing().first()
            if job is not None:
                job.status = "failed"
                job.progress = 1.0
                job.error_code = "GEE_DATASET_FAILED"
                job.error_message = "No se pudo completar la creación del dataset GEE. Revisa el asset y sus propiedades ESPECIE."
                job.parameters = {**(job.parameters or {}), "stage": "La operación falló"}
            db.commit()
            target.unlink(missing_ok=True)
    finally:
        db.close()


def _run_tessera_dataset_job(
    *,
    project_id: int,
    job_id: str,
    owner_id: int,
    asset_id: str | None,
    layer_id: int | None,
    reference_year: int,
    feature_suffix: str,
    cloud_filter: float,
    scale: int,
    points_per_feature: int,
    label_property: str,
    positive_label: str,
    classification_mode: str,
    credential_mode: str,
    feature_contract: str,
    output_path: str,
    consent_recorded_at: str,
) -> None:
    """Sample labeled GEE polygons, create TESSERA features, then register CSV."""
    db = SessionLocal()
    target = Path(output_path)
    raw_path = target.with_name(f"{job_id}.source.csv")

    def check_cancelled() -> None:
        if _gee_job_cancel_requested(job_id, owner_id):
            raise gee_studio.GeeOperationCancelled("El usuario solicitó cancelar la creación del dataset TESSERA.")

    try:
        job = db.query(StudioJob).filter(StudioJob.id == job_id, StudioJob.owner_id == owner_id).populate_existing().with_for_update().first()
        user = db.query(StudioUser).filter(StudioUser.id == owner_id).first()
        if job is None or user is None or job.status != "queued":
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        job.status = "running"
        db.commit()
        _set_gee_job_stage(db, job, progress=0.04, stage="Validando conexión GEE y polígonos etiquetados")
        connection = _gee_connection(db, project_id, user, mode=credential_mode)
        if not connection.configured:
            raise gee_studio.GeeStudioError("GEE_NOT_CONFIGURED", "Configura la conexión GEE antes de generar el dataset TESSERA.")
        source_geojson = None
        source_name = asset_id.rsplit("/", 1)[-1] if asset_id else ""
        if layer_id is not None:
            _, layer = _resolve_gee_source(db, project_id, user, None, layer_id)
            source_geojson = _gee_geojson_from_layer(layer)
            source_name = layer.name
        source_slug = SAFE_NAME.sub("-", source_name.strip().lower()).strip("-")[:72] or "source"
        dataset_name = f"gee_tessera_{source_slug}_{reference_year}_{job_id[:8]}"
        check_cancelled()
        from src.models.portable import COMBINED_TESSERA_FEATURE_CONTRACT

        geometry_only = feature_contract != COMBINED_TESSERA_FEATURE_CONTRACT
        _set_gee_job_stage(
            db, job, progress=0.12,
            stage="Generando puntos etiquetados en GEE" if geometry_only else "Calculando 60 variables Sentinel y muestreando puntos",
        )
        samples = gee_studio.download_training_dataset(
            connection,
            asset_id=asset_id,
            source_geojson=source_geojson,
            source_layer_id=layer_id,
            reference_year=reference_year,
            feature_suffix=feature_suffix,
            cloud_filter=cloud_filter,
            scale=scale,
            points_per_feature=points_per_feature,
            label_property=label_property,
            positive_label=positive_label,
            classification_mode=classification_mode,
            feature_contract="cerezo_sentinel2_sentinel1_60_v1",
            include_geometries=True,
            geometry_only=geometry_only,
            output_path=raw_path,
            cancel_check=check_cancelled,
            progress_callback=lambda done, total: _set_gee_job_stage(
                db, job, progress=0.12 + 0.38 * (done / max(total, 1)),
                stage=f"Muestreando polígonos GEE · lote {min(done + 1, total)} de {total}" if done < total else "Preparando muestras para Tessera",
            ),
        )
        check_cancelled()
        _set_gee_job_stage(db, job, progress=0.53, stage="Consultando bloques geográficos Tessera y limpiando muestras")
        _tessera_worker_request("POST", "/tasks", {
            "job_id": job_id,
            "project_id": project_id,
            "task_type": "build_dataset",
            "source_path": str(raw_path),
            "output_path": str(target),
            "feature_contract": feature_contract,
            "year": reference_year,
            "classification_mode": classification_mode,
            "allow_coordinate_transfer": True,
        })
        while True:
            check_cancelled()
            task = _tessera_worker_request("GET", f"/tasks/{job_id}")
            worker_status = str(task.get("status", "unknown"))
            if worker_status == "succeeded":
                check_cancelled()
                tessera_summary = task.get("result") or {}
                break
            if worker_status in {"cancelled", "failed"}:
                if worker_status == "cancelled":
                    raise gee_studio.GeeOperationCancelled("Se canceló la consulta pública de Tessera.")
                raise RuntimeError(str(task.get("error_message") or "No se pudo construir el CSV de Tessera."))
            fraction = float(task.get("progress") or 0.0)
            _persist_tessera_progress(job_id, 0.53 + 0.40 * fraction, str(task.get("stage") or "Generando variables Tessera"))
            time.sleep(2)

        if target.is_symlink() or not target.is_file() or target.stat().st_size <= 0:
            raise RuntimeError("El worker terminó sin crear un CSV TESSERA válido.")
        import pandas as pd

        frame = pd.read_csv(target, nrows=DATASET_PROFILE_MAX_ROWS)
        target_column = "clase" if classification_mode == "binary" else "especie_original"
        if frame.empty or target_column not in frame or "polygon_id" not in frame:
            raise RuntimeError("El CSV TESSERA no contiene muestras con clase y polygon_id.")
        feature_names = list(tessera_summary.get("feature_names") or [])
        if len(feature_names) not in {128, 188} or any(name not in frame.columns for name in feature_names):
            raise RuntimeError("El contrato o las columnas del CSV TESSERA no coinciden.")
        distribution = frame[target_column].value_counts(dropna=False).to_dict()
        profile = {
            **samples["metadata"],
            **tessera_summary,
            "name": dataset_name,
            "source": "google-earth-engine+tessera",
            "feature_contract": feature_contract,
            "feature_names": feature_names,
            "numeric_features": feature_names,
            "feature_count": len(feature_names),
            "classification_mode": classification_mode,
            "target_column": target_column,
            "class_names": sorted(str(label) for label in tessera_summary.get("class_names", [])),
            "class_distribution": {str(label): int(count) for label, count in tessera_summary.get("class_distribution", {}).items()},
            "source_label_distribution": {str(label): int(count) for label, count in tessera_summary.get("class_distribution", {}).items()},
            "group_column": "polygon_id",
            "group_count_sample": int(frame["polygon_id"].nunique(dropna=True)),
            "grouped_validation_ready": bool(frame["polygon_id"].notna().all()),
            "class_distribution_sample": {str(key): int(value) for key, value in distribution.items()},
            "row_count_sample": int(len(frame)),
            "profile_sampled": len(frame) >= DATASET_PROFILE_MAX_ROWS,
            "column_count": int(len(frame.columns)),
            "columns": [{"name": str(column), "dtype": str(frame[column].dtype), "nulls": int(frame[column].isna().sum())} for column in frame.columns],
            "coordinate_lookup_consent": {
                "authorized": True,
                "version": TESSERA_COORDINATE_CONSENT_VERSION,
                "recorded_at": consent_recorded_at,
                "scope": "Coordinates are processed within GeoCrop and used locally to select public Zarr chunks. HTTP requests may reveal accessed geographic chunks; labels, spectral values, CSV contents, and asset/file names are not uploaded.",
            },
        }
        digest = hashlib.sha256()
        size = 0
        with target.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
                size += len(chunk)
        check_cancelled()
        job = db.query(StudioJob).filter(StudioJob.id == job_id, StudioJob.owner_id == owner_id).populate_existing().with_for_update().first()
        if job is None or job.status in {"cancelling", "cancelled"}:
            raise gee_studio.GeeOperationCancelled("El usuario solicitó cancelar la creación del dataset TESSERA.")
        artifact_id = uuid.uuid4().hex
        db.add(StudioArtifact(
            id=artifact_id, project_id=project_id, owner_id=owner_id,
            artifact_type="gee_dataset_csv", storage_path=str(target),
            mime_type="text/csv", checksum_sha256=digest.hexdigest(),
            size_bytes=size, artifact_metadata=profile,
        ))
        dataset = StudioDataset(
            project_id=project_id, owner_id=owner_id,
            name=dataset_name,
            storage_path=str(target), checksum_sha256=digest.hexdigest(),
            size_bytes=size, schema=profile,
        )
        db.add(dataset)
        db.flush()
        job.status = "succeeded"
        job.progress = 1.0
        job.parameters = {**(job.parameters or {}), "dataset_id": dataset.id, "rows": tessera_summary.get("rows"), "stage": "Dataset TESSERA creado; ya puedes entrenar"}
        db.commit()
    except gee_studio.GeeOperationCancelled:
        db.rollback()
        _cancel_tessera_worker_task(job_id)
        raw_path.unlink(missing_ok=True)
        target.unlink(missing_ok=True)
        _finish_gee_job_cancelled(job_id, owner_id, stage="Creación del dataset TESSERA cancelada")
    except Exception as exc:
        db.rollback()
        raw_path.unlink(missing_ok=True)
        target.unlink(missing_ok=True)
        if _gee_job_cancel_requested(job_id, owner_id):
            _cancel_tessera_worker_task(job_id)
            _finish_gee_job_cancelled(job_id, owner_id, stage="Creación del dataset TESSERA cancelada")
        else:
            logger.exception("TESSERA dataset generation failed", extra={"job_id": job_id})
            _finish_tessera_job(
                job_id, status_value="failed", stage="Falló la creación del dataset TESSERA",
                error_code="TESSERA_DATASET_FAILED", error_message=str(exc)[:1000],
            )
    finally:
        raw_path.unlink(missing_ok=True)
        db.close()


@router.post("/projects/{project_id}/gee/stack", response_model=JobView, status_code=status.HTTP_202_ACCEPTED)
def create_gee_stack(
    project_id: int,
    request: GeeStackRequest,
    background_tasks: BackgroundTasks,
    user: StudioUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    _project_for_user(db, project_id, user)
    raise HTTPException(status_code=410, detail={"code": "GEE_DIRECT_STACK_DISABLED", "message": "La descarga directa del stack fue reemplazada por la exportación a Drive. Conecta tu cuenta Google y usa /gee/drive/exports."})


@router.post("/projects/{project_id}/gee/drive/exports", response_model=JobView, status_code=status.HTTP_202_ACCEPTED)
def create_gee_drive_export(
    project_id: int,
    request: GeeDriveExportRequest,
    background_tasks: BackgroundTasks,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    user: StudioUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    _project_for_user(db, project_id, user)
    drive_status = _drive_status(db, project_id, user)
    if not drive_status.connected:
        raise HTTPException(status_code=409, detail={"code": "GEE_DRIVE_AUTH_REQUIRED", "message": drive_status.message or "Conecta tu cuenta Google antes de exportar a tu Drive."})
    google_connection = _google_connection(db, project_id, user.id)
    assert google_connection is not None
    try:
        asset_id, source_layer = _resolve_gee_source(db, project_id, user, request.asset_id, request.layer_id)
    except gee_studio.GeeStudioError as exc:
        raise HTTPException(status_code=422, detail={"code": exc.code, "message": exc.message}) from exc
    if idempotency_key is not None and not (8 <= len(idempotency_key) <= 128 and re.fullmatch(r"[A-Za-z0-9_-]+", idempotency_key)):
        raise HTTPException(status_code=422, detail={"code": "IDEMPOTENCY_KEY_INVALID", "message": "Idempotency-Key debe tener 8-128 caracteres alfanuméricos, guion o guion bajo."})
    job_id = hashlib.sha256(f"gee_drive:{project_id}:{user.id}:{idempotency_key}".encode()).hexdigest() if idempotency_key else uuid.uuid4().hex
    existing = db.query(StudioJob).filter(StudioJob.id == job_id).first()
    requested_source = source_layer.id if source_layer else None
    buffer_m = request.buffer_m if request.buffer_m is not None else (0 if source_layer and _is_gee_aoi_layer(source_layer) else 1000)
    google_subject_sha256 = hashlib.sha256(google_connection.google_subject.encode("utf-8")).hexdigest()
    if existing is not None:
        if ((existing.parameters or {}).get("feature_contract", "cerezo_sentinel2_50_v1") != request.feature_contract
                or (existing.parameters or {}).get("feature_suffix", "23") != request.feature_suffix
                or (existing.parameters or {}).get("cloud_filter", 30) != request.cloud_filter
                or (existing.parameters or {}).get("scale", 10) != request.scale):
            raise HTTPException(status_code=409, detail={"code": "IDEMPOTENCY_KEY_REUSED", "message": "Esta clave de reintento ya se usó con otro perfil de bandas."})
        if existing.owner_id != user.id or existing.project_id != project_id or existing.job_type != "gee_stack_drive_export" or existing.parameters.get("asset_id") != asset_id or existing.parameters.get("layer_id") != requested_source or existing.parameters.get("reference_year") != request.reference_year or existing.parameters.get("export_mode", "automatic") != request.export_mode or existing.parameters.get("buffer_m", 1000) != buffer_m or existing.parameters.get("google_subject_sha256") != google_subject_sha256 or existing.parameters.get("gee_project_id") != google_connection.gee_project_id:
            raise HTTPException(status_code=409, detail={"code": "IDEMPOTENCY_KEY_REUSED", "message": "Esta clave de reintento ya se usó con otros parámetros."})
        return existing
    _lock_gee_project_and_check_slot(db, project_id, user)
    source_name = "AOI" if source_layer and _is_gee_aoi_layer(source_layer) else source_layer.name if source_layer else asset_id.rsplit("/", 1)[-1]
    file_name_prefix = _gee_drive_export_prefix(
        source_name=source_name,
        reference_year=request.reference_year,
        feature_contract=request.feature_contract,
        job_id=job_id,
    )
    job = StudioJob(
        id=job_id,
        project_id=project_id,
        owner_id=user.id,
        job_type="gee_stack_drive_export",
        status="queued",
        progress=0,
        parameters={
            "asset_id": asset_id,
            "layer_id": requested_source,
            "source_name": source_name,
            "reference_year": request.reference_year,
            "export_mode": request.export_mode,
            "feature_contract": request.feature_contract,
            "feature_suffix": request.feature_suffix,
            "cloud_filter": request.cloud_filter,
            "scale": request.scale,
            "buffer_m": buffer_m,
            "google_subject_sha256": google_subject_sha256,
            "google_email": google_connection.google_email,
            "gee_project_id": google_connection.gee_project_id,
            "drive_folder_name": "EarthEngine",
            "file_name_prefix": file_name_prefix,
            "stage": "Preparando exportación a Drive",
        },
    )
    db.add(job)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        existing = db.query(StudioJob).filter(StudioJob.id == job_id, StudioJob.owner_id == user.id).first()
        if existing is not None and existing.project_id == project_id and existing.job_type == "gee_stack_drive_export" and existing.parameters.get("asset_id") == asset_id and existing.parameters.get("layer_id") == requested_source and existing.parameters.get("reference_year") == request.reference_year and existing.parameters.get("export_mode", "automatic") == request.export_mode and existing.parameters.get("feature_contract", "cerezo_sentinel2_50_v1") == request.feature_contract and existing.parameters.get("feature_suffix", "23") == request.feature_suffix and existing.parameters.get("cloud_filter", 30) == request.cloud_filter and existing.parameters.get("scale", 10) == request.scale and existing.parameters.get("buffer_m", 1000) == buffer_m and existing.parameters.get("google_subject_sha256") == google_subject_sha256 and existing.parameters.get("gee_project_id") == google_connection.gee_project_id:
            return existing
        if existing is not None:
            raise HTTPException(status_code=409, detail={"code": "IDEMPOTENCY_KEY_REUSED", "message": "Esta clave de reintento ya se usó con otros parámetros."})
        raise
    background_tasks.add_task(
        _run_gee_drive_job,
        project_id=project_id,
        job_id=job_id,
        owner_id=user.id,
        asset_id=asset_id,
        layer_id=requested_source,
        reference_year=request.reference_year,
        export_mode=request.export_mode,
        buffer_m=buffer_m,
        feature_contract=request.feature_contract,
        feature_suffix=request.feature_suffix,
        cloud_filter=request.cloud_filter,
        scale=request.scale,
    )
    return job


@router.post("/projects/{project_id}/gee/dataset", response_model=JobView, status_code=status.HTTP_202_ACCEPTED)
def create_gee_dataset(
    project_id: int,
    request: GeeDatasetRequest,
    background_tasks: BackgroundTasks,
    user: StudioUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    try:
        connection = _gee_connection(db, project_id, user, mode=request.credential_mode)
    except gee_studio.GeeStudioError as exc:
        raise HTTPException(status_code=409, detail={"code": exc.code, "message": exc.message}) from exc
    if not connection.configured:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail={"code": "GEE_NOT_CONFIGURED", "message": "Configura las credenciales GEE antes de crear un dataset."})
    try:
        asset_id, source_layer = _resolve_gee_source(db, project_id, user, request.asset_id, request.layer_id)
        if source_layer is not None and _is_gee_aoi_layer(source_layer):
            raise gee_studio.GeeStudioError("GEE_DATASET_AOI_UNSUPPORTED", "Un AOI dibujado define el área de una imagen, pero no contiene etiquetas para generar un dataset. Selecciona un asset o una capa con polígonos etiquetados.")
        layer_id = source_layer.id if source_layer else None
        feature_suffix = gee_studio.validate_feature_suffix(request.feature_suffix)
        label_property = gee_studio.validate_property_name(request.label_property)
        positive_label = request.positive_label.strip()
        if not positive_label:
            raise gee_studio.GeeStudioError("GEE_LABEL_INVALID", "Indica el valor que identifica la clase positiva.")
    except gee_studio.GeeStudioError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail={"code": exc.code, "message": exc.message}) from exc
    _lock_gee_project_and_check_slot(db, project_id, user)
    job_id = uuid.uuid4().hex
    output_path = DATA_ROOT / "projects" / str(project_id) / "gee" / "datasets" / f"{job_id}.csv"
    parameters = {
        "asset_id": asset_id,
        "layer_id": layer_id,
        "source_name": source_layer.name if source_layer else asset_id.rsplit("/", 1)[-1],
        "reference_year": request.reference_year,
        "feature_contract": request.feature_contract,
        "feature_suffix": feature_suffix,
        "cloud_filter": request.cloud_filter,
        "scale": request.scale,
        "points_per_feature": request.points_per_feature,
        "label_property": label_property,
        "positive_label": positive_label,
        "credential_mode": request.credential_mode,
        "download_mode": "getDownloadURL",
        "stage": "En cola",
    }
    job = StudioJob(
        id=job_id,
        project_id=project_id,
        owner_id=user.id,
        job_type="gee_dataset_download",
        status="queued",
        progress=0.0,
        parameters=parameters,
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    background_tasks.add_task(
        _run_gee_dataset_job,
        project_id=project_id,
        job_id=job_id,
        owner_id=user.id,
        asset_id=asset_id,
        layer_id=layer_id,
        reference_year=request.reference_year,
        feature_suffix=feature_suffix,
        cloud_filter=request.cloud_filter,
        scale=request.scale,
        points_per_feature=request.points_per_feature,
        label_property=label_property,
        positive_label=positive_label,
        credential_mode=request.credential_mode,
        output_path=str(output_path),
        feature_contract=request.feature_contract,
    )
    return job


@router.post(
    "/projects/{project_id}/tessera-datasets",
    response_model=JobView,
    status_code=status.HTTP_202_ACCEPTED,
)
def create_tessera_dataset(
    project_id: int,
    request: TesseraDatasetRequest,
    background_tasks: BackgroundTasks,
    user: StudioUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    """Create training data from labeled GEE polygons and TESSERA embeddings."""
    _project_for_user(db, project_id, user)
    if not request.allow_coordinate_transfer:
        raise HTTPException(
            status_code=422,
            detail="Confirma la consulta de bloques geográficos al catálogo público TESSERA para crear este dataset.",
        )
    try:
        connection = _gee_connection(db, project_id, user, mode=request.credential_mode)
        if not connection.configured:
            raise gee_studio.GeeStudioError("GEE_NOT_CONFIGURED", "Configura la conexión GEE antes de generar el dataset TESSERA.")
        asset_id, source_layer = _resolve_gee_source(db, project_id, user, request.asset_id, request.layer_id)
        if source_layer is not None and _is_gee_aoi_layer(source_layer):
            raise gee_studio.GeeStudioError(
                "GEE_DATASET_AOI_UNSUPPORTED",
                "Un AOI no contiene etiquetas. Para crear un dataset selecciona polígonos etiquetados en un asset o capa vectorial.",
            )
        feature_suffix = gee_studio.validate_feature_suffix(request.feature_suffix)
        label_property = gee_studio.validate_property_name(request.label_property)
        positive_label = request.positive_label.strip()
        if request.classification_mode == "binary" and not positive_label:
            raise gee_studio.GeeStudioError("GEE_LABEL_INVALID", "Indica la etiqueta positiva, por ejemplo CEREZO.")
    except gee_studio.GeeStudioError as exc:
        raise HTTPException(status_code=422, detail={"code": exc.code, "message": exc.message}) from exc

    _reserve_tessera_worker_slot(db)
    _lock_gee_project_and_check_slot(db, project_id, user)
    job_id = uuid.uuid4().hex
    source_name = source_layer.name if source_layer else asset_id.rsplit("/", 1)[-1]
    output_dir = DATA_ROOT / "projects" / str(project_id) / "gee" / "datasets"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"tessera_{job_id}.csv"
    consent_recorded_at = datetime.now(timezone.utc).isoformat()
    parameters = {
        "asset_id": asset_id,
        "layer_id": source_layer.id if source_layer else None,
        "source_name": source_name,
        "feature_contract": request.feature_contract,
        "reference_year": request.reference_year,
        "feature_suffix": feature_suffix,
        "cloud_filter": request.cloud_filter,
        "scale": request.scale,
        "points_per_feature": request.points_per_feature,
        "label_property": label_property,
        "positive_label": positive_label,
        "classification_mode": request.classification_mode,
        "credential_mode": request.credential_mode,
        "coordinate_lookup_authorized": True,
        "coordinate_lookup_consent_version": TESSERA_COORDINATE_CONSENT_VERSION,
        "coordinate_lookup_consent_recorded_at": consent_recorded_at,
        "coordinate_lookup_scope": "Coordinates are processed within GeoCrop and used locally to select public Zarr chunks. HTTP requests may reveal accessed geographic chunks; labels, spectral values, CSV contents, and asset/file names are not uploaded.",
        "stage": "Creación del dataset TESSERA en cola",
    }
    job = StudioJob(
        id=job_id,
        project_id=project_id,
        owner_id=user.id,
        job_type="tessera_dataset_generation",
        status="queued",
        progress=0.0,
        parameters=parameters,
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    background_tasks.add_task(
        _run_tessera_dataset_job,
        project_id=project_id,
        job_id=job_id,
        owner_id=user.id,
        asset_id=asset_id,
        layer_id=source_layer.id if source_layer else None,
        reference_year=request.reference_year,
        feature_suffix=feature_suffix,
        cloud_filter=request.cloud_filter,
        scale=request.scale,
        points_per_feature=request.points_per_feature,
        label_property=label_property,
        positive_label=positive_label,
        classification_mode=request.classification_mode,
        credential_mode=request.credential_mode,
        feature_contract=request.feature_contract,
        output_path=str(output_path),
        consent_recorded_at=consent_recorded_at,
    )
    return job


@router.post("/projects/{project_id}/layers", response_model=LayerView, status_code=status.HTTP_201_CREATED)
async def upload_layer(
    project_id: int,
    file: UploadFile = File(...),
    user: StudioUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    _project_for_user(db, project_id, user)
    filename = Path(file.filename or "").name
    suffix = Path(filename).suffix.lower()
    if suffix not in {".geojson", ".json", ".tif", ".tiff", ".zip"}:
        raise HTTPException(status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail="Aceptamos GeoJSON, GeoTIFF y shapefiles empaquetados en ZIP")

    layer_id = uuid.uuid4().hex
    layer_dir = DATA_ROOT / "projects" / str(project_id) / "layers"
    layer_dir.mkdir(parents=True, exist_ok=True)
    safe_filename = SAFE_NAME.sub("_", filename) or f"layer{suffix}"
    upload_path = layer_dir / f"{layer_id}_{safe_filename}"
    storage_path = upload_path
    digest = hashlib.sha256()
    size = 0
    try:
        with upload_path.open("wb") as target:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_LAYER_BYTES:
                    raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail="La capa supera el límite permitido")
                digest.update(chunk)
                target.write(chunk)

        if suffix == ".zip":
            try:
                payload = _shapefile_zip_to_geojson(upload_path)
                geojson_bytes = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                storage_path = upload_path.with_suffix(".geojson")
                storage_path.write_bytes(geojson_bytes)
                digest = hashlib.sha256(geojson_bytes)
                size = len(geojson_bytes)
                upload_path.unlink(missing_ok=True)
            except HTTPException:
                raise
            except Exception as exc:
                raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=f"Shapefile ZIP inválido: {exc}") from exc

        layer_type = "vector" if suffix in {".geojson", ".json", ".zip"} else "raster"
        if layer_type == "vector":
            try:
                payload = json.loads(storage_path.read_text(encoding="utf-8"))
                if payload.get("type") not in {"FeatureCollection", "Feature"}:
                    raise ValueError("El JSON no es GeoJSON")
                features = payload.get("features", []) if payload.get("type") == "FeatureCollection" else [payload]
                property_names = sorted({
                    str(key)
                    for feature in features if isinstance(feature, dict)
                    for key in (feature.get("properties") or {})
                })
                geometry_types = sorted({
                    str(geometry.get("type"))
                    for feature in features if isinstance(feature, dict)
                    for geometry in [feature.get("geometry") or {}]
                    if geometry.get("type")
                })
                metadata = {
                    "geojson_type": payload.get("type"),
                    "feature_count": len(features),
                    "bounds": _json_bounds(features),
                    "crs": "EPSG:4326 (GeoJSON)",
                    "properties": property_names,
                    "geometry_types": geometry_types,
                }
                preview_path = None
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=f"GeoJSON inválido: {exc}") from exc
        else:
            try:
                metadata, preview_path = _normalize_raster_metadata(storage_path)
            except Exception as exc:
                raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=f"GeoTIFF inválido o ilegible: {exc}") from exc

        artifact_id = uuid.uuid4().hex
        db.add(StudioArtifact(
            id=artifact_id,
            project_id=project_id,
            owner_id=user.id,
            artifact_type="source_layer",
            storage_path=str(storage_path),
            mime_type="application/geo+json" if layer_type == "vector" else "image/tiff",
            checksum_sha256=digest.hexdigest(),
            size_bytes=size,
            artifact_metadata=metadata,
        ))
        layer = StudioLayer(
            project_id=project_id,
            owner_id=user.id,
            artifact_id=artifact_id,
            name=Path(filename).stem,
            layer_type=layer_type,
            source_filename=filename,
            storage_path=str(storage_path),
            preview_path=preview_path,
            checksum_sha256=digest.hexdigest(),
            size_bytes=size,
            layer_metadata=metadata,
        )
        db.add(layer)
        db.commit()
        db.refresh(layer)
        return _layer_view(layer)
    except HTTPException:
        storage_path.unlink(missing_ok=True)
        if upload_path != storage_path:
            upload_path.unlink(missing_ok=True)
        raise
    except Exception:
        storage_path.unlink(missing_ok=True)
        if upload_path != storage_path:
            upload_path.unlink(missing_ok=True)
        raise
    finally:
        await file.close()


@router.post("/projects/{project_id}/rasters", response_model=LayerView, status_code=status.HTTP_201_CREATED)
async def upload_raster_stream(
    project_id: int,
    request: Request,
    file_name: str = Header(..., alias="X-File-Name"),
    user: StudioUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    """Ingesta TIFF por streaming; evita multipart y admite archivos >2 GiB."""

    _project_for_user(db, project_id, user)
    filename = Path(unquote(file_name)).name
    if len(filename) > 255 or Path(filename).suffix.lower() not in {".tif", ".tiff"}:
        raise HTTPException(status_code=415, detail="La carga grande acepta solo archivos .tif o .tiff")
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() not in {"image/tiff", "application/octet-stream"}:
        raise HTTPException(status_code=415, detail="Usa Content-Type: image/tiff")
    layer_dir = DATA_ROOT / "projects" / str(project_id) / "layers"
    layer_dir.mkdir(parents=True, exist_ok=True)
    safe_filename = SAFE_NAME.sub("_", filename)
    path = layer_dir / f"{uuid.uuid4().hex}_{safe_filename}"
    preview_path: str | None = None
    digest = hashlib.sha256()
    size = 0
    try:
        with path.open("wb") as target:
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_RASTER_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="El GeoTIFF supera el límite de carga grande configurado")
                digest.update(chunk)
                target.write(chunk)
        if size == 0:
            raise HTTPException(status_code=422, detail="El GeoTIFF está vacío")
        try:
            metadata, preview_path = _normalize_raster_metadata(path)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"GeoTIFF inválido o ilegible: {exc}") from exc
        artifact = StudioArtifact(
            id=uuid.uuid4().hex,
            project_id=project_id,
            owner_id=user.id,
            artifact_type="source_layer",
            storage_path=str(path),
            mime_type="image/tiff",
            checksum_sha256=digest.hexdigest(),
            size_bytes=size,
            artifact_metadata=metadata,
        )
        db.add(artifact)
        layer = StudioLayer(
            project_id=project_id,
            owner_id=user.id,
            artifact_id=artifact.id,
            name=Path(filename).stem,
            layer_type="raster",
            source_filename=filename,
            storage_path=str(path),
            preview_path=preview_path,
            checksum_sha256=digest.hexdigest(),
            size_bytes=size,
            layer_metadata=metadata,
        )
        db.add(layer)
        db.commit()
        db.refresh(layer)
        return _layer_view(layer)
    except Exception:
        db.rollback()
        path.unlink(missing_ok=True)
        if preview_path:
            Path(preview_path).unlink(missing_ok=True)
        raise


@router.post("/projects/{project_id}/rasters/mosaic", response_model=LayerView, status_code=status.HTTP_201_CREATED)
async def upload_raster_mosaic(
    project_id: int,
    request: Request,
    file_name: str = Header(..., alias="X-File-Name"),
    user: StudioUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    """Importa las teselas GeoTIFF de una exportación GEE como un raster lógico."""

    _project_for_user(db, project_id, user)
    filename = Path(unquote(file_name)).name
    if len(filename) > 255 or Path(filename).suffix.lower() != ".zip":
        raise HTTPException(status_code=415, detail="El mosaico requiere un archivo ZIP de teselas GeoTIFF")
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() not in {
        "application/zip", "application/x-zip-compressed", "application/octet-stream",
    }:
        raise HTTPException(status_code=415, detail="Usa Content-Type: application/zip")

    mosaic_root = DATA_ROOT / "projects" / str(project_id) / "mosaics"
    bundle_dir = mosaic_root / uuid.uuid4().hex
    bundle_dir.mkdir(parents=True, exist_ok=False)
    archive_path = bundle_dir / "source.zip"
    preview_path: str | None = None
    archive_size = 0
    try:
        with archive_path.open("wb") as target:
            async for chunk in request.stream():
                archive_size += len(chunk)
                if archive_size > MAX_MOSAIC_UPLOAD_BYTES:
                    max_mb = MAX_MOSAIC_UPLOAD_BYTES // (1024 * 1024)
                    raise HTTPException(status_code=413, detail=f"El mosaico ZIP supera el límite de {max_mb} MB configurado")
                target.write(chunk)
        if archive_size == 0:
            raise HTTPException(status_code=422, detail="El ZIP está vacío")

        try:
            mosaic = build_raster_mosaic(
                archive_path,
                bundle_dir / "raster",
                max_uncompressed_bytes=MAX_MOSAIC_UNCOMPRESSED_BYTES,
                max_members=256,
            )
            raster_metadata, preview_path = _normalize_raster_metadata(mosaic.vrt_path)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"Mosaico GeoTIFF inválido: {exc}") from exc
        # The helper's native-CRS bounds must not replace the WGS84 bounds
        # expected by the map and prediction UI.
        metadata = {**mosaic.metadata, **raster_metadata}
        metadata.update({
            "mosaic_tile_count": len(mosaic.tile_paths),
            "mosaic_source": "gee_drive_tiles",
            "source_archive_bytes": archive_size,
        })
        vrt_path = mosaic.vrt_path
        vrt_digest = hashlib.sha256(vrt_path.read_bytes()).hexdigest()
        vrt_size = vrt_path.stat().st_size
        artifact = StudioArtifact(
            id=uuid.uuid4().hex,
            project_id=project_id,
            owner_id=user.id,
            artifact_type="source_layer",
            storage_path=str(vrt_path),
            mime_type="application/x-vrt",
            checksum_sha256=vrt_digest,
            size_bytes=vrt_size,
            artifact_metadata=metadata,
        )
        db.add(artifact)
        layer = StudioLayer(
            project_id=project_id,
            owner_id=user.id,
            artifact_id=artifact.id,
            name=Path(filename).stem,
            layer_type="raster",
            source_filename=filename,
            storage_path=str(vrt_path),
            preview_path=preview_path,
            checksum_sha256=vrt_digest,
            size_bytes=vrt_size,
            layer_metadata=metadata,
        )
        db.add(layer)
        db.commit()
        db.refresh(layer)
        return _layer_view(layer)
    except Exception:
        db.rollback()
        shutil.rmtree(bundle_dir)
        raise


def _layer_for_user(db: Session, layer_id: int, user: StudioUser) -> StudioLayer:
    layer = (
        db.query(StudioLayer)
        .join(StudioProjectMember, StudioProjectMember.project_id == StudioLayer.project_id)
        .filter(StudioLayer.id == layer_id, StudioProjectMember.user_id == user.id)
        .first()
    )
    if layer is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Capa no encontrada")
    return layer


def _get_raster_tile_service() -> RasterTileService:
    global _raster_tile_service
    if _raster_tile_service is None:
        with _raster_tile_service_lock:
            if _raster_tile_service is None:
                _raster_tile_service = RasterTileService(DATA_ROOT / "raster_tile_cache")
    return _raster_tile_service


def _delete_layers_for_user(db: Session, layer_ids: list[int], user: StudioUser) -> list[int]:
    unique_ids = list(dict.fromkeys(layer_ids))
    layers = (
        db.query(StudioLayer)
        .join(StudioProjectMember, StudioProjectMember.project_id == StudioLayer.project_id)
        .filter(StudioLayer.id.in_(unique_ids), StudioProjectMember.user_id == user.id)
        .all()
    )
    if len(layers) != len(unique_ids):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Una o más capas no existen o no están disponibles para este usuario.")
    project_ids = {layer.project_id for layer in layers}
    if len(project_ids) != 1:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Solo se pueden eliminar capas de un mismo proyecto a la vez.")
    project_id = next(iter(project_ids))

    names_by_id = {layer.id: layer.name for layer in layers}
    active_gee_jobs = db.query(StudioJob).filter(
        StudioJob.project_id == project_id,
        StudioJob.job_type.in_(("gee_stack_drive_export", "gee_dataset_download")),
        StudioJob.status.in_(("queued", "running")),
    ).all()
    in_use_by_gee = {
        layer_id
        for job in active_gee_jobs
        if (layer_id := (job.parameters or {}).get("layer_id")) in unique_ids
    }
    if in_use_by_gee:
        names = ", ".join(names_by_id[layer_id] for layer_id in unique_ids if layer_id in in_use_by_gee)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"No se eliminaron las capas: {names}. Una tarea de Earth Engine todavía las está usando; espera a que termine y vuelve a intentarlo.",
        )

    protected_ids = {
        row[0]
        for row in db.query(StudioPrediction.input_layer_id)
        .filter(StudioPrediction.input_layer_id.in_(unique_ids))
        .all()
    }
    if protected_ids:
        protected_names = ", ".join(names_by_id[layer_id] for layer_id in unique_ids if layer_id in protected_ids)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"No se eliminaron capas. Estas son raster de entrada de predicciones guardadas y deben conservarse: {protected_names}.",
        )

    project_root = (DATA_ROOT / "projects" / str(project_id)).resolve()
    mosaic_root = (project_root / "mosaics").resolve()
    paths_to_delete = {layer.preview_path for layer in layers if layer.preview_path}
    mosaic_dirs_to_delete: set[Path] = set()
    artifact_ids = {layer.artifact_id for layer in layers if layer.artifact_id}
    storage_candidates = {layer.storage_path for layer in layers if layer.storage_path and not layer.artifact_id}
    for layer in layers:
        db.delete(layer)
    db.flush()

    for artifact_id in artifact_ids:
        artifact = db.query(StudioArtifact).filter(StudioArtifact.id == artifact_id).first()
        if artifact is None:
            continue
        other_layer = db.query(StudioLayer.id).filter(StudioLayer.artifact_id == artifact_id).first()
        experiment_reference = db.query(StudioExperiment.id).filter(StudioExperiment.model_artifact_id == artifact_id).first()
        prediction_reference = db.query(StudioPrediction.id).filter(StudioPrediction.model_artifact_id == artifact_id).first()
        if not other_layer and not experiment_reference and not prediction_reference:
            paths_to_delete.add(artifact.storage_path)
            if any(layer.artifact_id == artifact_id and (layer.layer_metadata or {}).get("mosaic_source") == "gee_drive_tiles" for layer in layers):
                candidate = Path(artifact.storage_path)
                raster_dir = candidate.parent
                bundle = raster_dir.parent
                if (candidate.name == "mosaic.vrt" and raster_dir.name == "raster"
                        and not raster_dir.is_symlink() and not bundle.is_symlink()
                        and re.fullmatch(r"[0-9a-f]{32}", bundle.name)
                        and bundle.resolve(strict=False).parent == mosaic_root):
                    mosaic_dirs_to_delete.add(bundle)
            db.delete(artifact)

    for storage_path in storage_candidates:
        shared_storage = db.query(StudioLayer.id).filter(StudioLayer.storage_path == storage_path).first()
        if not shared_storage:
            paths_to_delete.add(storage_path)

    db.commit()

    # Remove only the exact registered files, and only when they live under
    # this project's managed data directory. The database change is durable
    # before filesystem cleanup so a cleanup issue cannot restore a dead row.
    for raw_path in paths_to_delete:
        try:
            target = Path(raw_path).resolve(strict=False)
            target.relative_to(project_root)
            if target.is_file():
                target.unlink()
        except ValueError:
            logger.warning("Se omitió la limpieza de un archivo fuera del proyecto %s", project_id)
        except OSError:
            logger.exception("No se pudo limpiar un archivo de capa eliminada (proyecto %s)", project_id)
    for bundle in mosaic_dirs_to_delete:
        try:
            shutil.rmtree(bundle)
        except OSError:
            logger.exception("No se pudo limpiar el mosaico eliminado (proyecto %s)", project_id)
    return unique_ids


@router.post("/layers/bulk-delete", response_model=BulkLayerDeleteView)
def bulk_delete_layers(
    request: BulkLayerDeleteRequest,
    user: StudioUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    if len(set(request.layer_ids)) != len(request.layer_ids):
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="La selección contiene capas repetidas.")
    deleted_ids = _delete_layers_for_user(db, request.layer_ids, user)
    return BulkLayerDeleteView(deleted_layer_ids=deleted_ids)


@router.delete("/layers/{layer_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_layer(layer_id: int, user: StudioUser = Depends(current_user), db: Session = Depends(get_db)):
    _delete_layers_for_user(db, [layer_id], user)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.patch("/layers/{layer_id}", response_model=LayerView)
def rename_layer(
    layer_id: int,
    request: LayerRenameRequest,
    user: StudioUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    name = request.name.strip()
    if not name:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="El nombre de la capa no puede quedar vacío.")

    layer = _layer_for_user(db, layer_id, user)
    layer.name = name
    try:
        db.commit()
        db.refresh(layer)
    except Exception:
        db.rollback()
        raise
    return _layer_view(layer)


@router.get("/projects/{project_id}/predictions", response_model=list[PredictionView])
def list_predictions(project_id: int, user: StudioUser = Depends(current_user), db: Session = Depends(get_db)):
    _project_for_user(db, project_id, user)
    rows = db.query(StudioPrediction).filter(StudioPrediction.project_id == project_id).order_by(StudioPrediction.created_at.desc()).all()
    job_ids = [row.job_id for row in rows]
    job_statuses = dict(
        db.query(StudioJob.id, StudioJob.status)
        .filter(StudioJob.id.in_(job_ids))
        .all()
    ) if job_ids else {}
    return [
        _prediction_view(row, status_override="cancelling" if job_statuses.get(row.job_id) == "cancelling" else None)
        for row in rows
    ]


@router.get("/projects/{project_id}/model-evaluations", response_model=list[JobView])
def list_model_evaluations(project_id: int, user: StudioUser = Depends(current_user), db: Session = Depends(get_db)):
    _project_for_user(db, project_id, user)
    return (
        db.query(StudioJob)
        .filter(
            StudioJob.project_id == project_id,
            StudioJob.owner_id == user.id,
            StudioJob.job_type == "model_spatial_evaluation",
        )
        .order_by(StudioJob.created_at.desc())
        .limit(25)
        .all()
    )


@router.post("/projects/{project_id}/model-evaluations", response_model=JobView, status_code=status.HTTP_202_ACCEPTED)
def create_model_evaluation(
    project_id: int,
    request: ModelEvaluationRequest,
    background_tasks: BackgroundTasks,
    user: StudioUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    _project_for_user(db, project_id, user)
    label_field = request.label_field.strip()
    positive_label = request.positive_label.strip()
    negative_label = request.negative_label.strip() if request.negative_label else None
    if not label_field or not positive_label or (not request.all_other_labels_negative and not negative_label):
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Indica el campo, la etiqueta positiva y una negativa o selecciona todas las demás etiquetas como negativas.")
    if not request.labels_independent:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Confirma que estas etiquetas no se usaron para entrenar, ajustar el umbral ni seleccionar el modelo.",
        )
    if not request.all_other_labels_negative and positive_label == negative_label:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Las etiquetas positiva y negativa deben ser distintas.")
    prediction = db.query(StudioPrediction).filter(
        StudioPrediction.id == request.prediction_id,
        StudioPrediction.project_id == project_id,
        StudioPrediction.status == "succeeded",
    ).first()
    if prediction is not None and (prediction.summary or {}).get("classification_mode") == "multiclass":
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="La evaluación espacial binaria no se aplica a una predicción multiclase.")
    if prediction is None or prediction.probability_layer_id is None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Selecciona una predicción completada que tenga raster de probabilidades.")
    probability_layer = db.query(StudioLayer).filter(
        StudioLayer.id == prediction.probability_layer_id,
        StudioLayer.project_id == project_id,
        StudioLayer.layer_type == "raster",
    ).first()
    reference_layer = db.query(StudioLayer).filter(
        StudioLayer.id == request.reference_layer_id,
        StudioLayer.project_id == project_id,
        StudioLayer.layer_type == "vector",
    ).first()
    if probability_layer is None or not Path(probability_layer.storage_path).is_file():
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="El raster de probabilidades de la predicción ya no está disponible.")
    if reference_layer is None or not Path(reference_layer.storage_path).is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="La capa vectorial de referencia no está disponible en el proyecto.")

    job_id = uuid.uuid4().hex
    job = StudioJob(
        id=job_id,
        project_id=project_id,
        owner_id=user.id,
        job_type="model_spatial_evaluation",
        status="queued",
        progress=0.0,
        parameters={
            "prediction_id": prediction.id,
            "reference_layer_id": reference_layer.id,
            "reference_checksum_sha256": reference_layer.checksum_sha256,
            "probability_layer_id": probability_layer.id,
            "model_artifact_id": prediction.model_artifact_id,
            "label_field": label_field,
            "positive_label": positive_label,
            "negative_label": negative_label,
            "all_other_labels_negative": request.all_other_labels_negative,
            "independence_attested": True,
            "stage": "En cola para evaluar",
        },
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    background_tasks.add_task(
        _run_model_evaluation_job,
        project_id=project_id,
        job_id=job_id,
        owner_id=user.id,
        prediction_id=prediction.id,
        probability_path=probability_layer.storage_path,
        reference_path=reference_layer.storage_path,
        label_field=label_field,
        positive_label=positive_label,
        negative_label=negative_label,
        all_other_labels_negative=request.all_other_labels_negative,
        threshold=float(prediction.threshold),
    )
    return job


@router.delete("/projects/{project_id}/model-evaluations/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_model_evaluation(
    project_id: int,
    job_id: str,
    user: StudioUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    _project_for_user(db, project_id, user)
    job = db.query(StudioJob).filter(
        StudioJob.id == job_id,
        StudioJob.project_id == project_id,
        StudioJob.owner_id == user.id,
        StudioJob.job_type == "model_spatial_evaluation",
    ).with_for_update().first()
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Registro de evaluación no encontrado")
    if job.status in {"queued", "running", "cancelling"}:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Espera a que termine la evaluación antes de eliminar su registro.")
    db.delete(job)
    db.commit()
    return None


@router.get("/projects/{project_id}/tessera-preparations", response_model=list[JobView])
def list_tessera_preparations(
    project_id: int,
    user: StudioUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    _project_for_user(db, project_id, user)
    return db.query(StudioJob).filter(
        StudioJob.project_id == project_id,
        StudioJob.owner_id == user.id,
        StudioJob.job_type == "tessera_preparation",
    ).order_by(StudioJob.created_at.desc()).limit(10).all()


@router.post(
    "/projects/{project_id}/tessera-preparations",
    response_model=JobView,
    status_code=status.HTTP_202_ACCEPTED,
)
def create_tessera_preparation(
    project_id: int,
    request: TesseraPreparationRequest,
    background_tasks: BackgroundTasks,
    user: StudioUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    """Build a model-compatible TESSERA TIFF after per-operation consent."""
    _project_for_user(db, project_id, user)
    if not request.allow_coordinate_transfer:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Confirma la consulta de bloques geográficos públicos TESSERA. GeoCrop procesa localmente las coordenadas; las solicitudes HTTP pueden revelar qué bloques se consultan.",
        )

    source_layer = db.query(StudioLayer).filter(
        StudioLayer.id == request.input_layer_id,
        StudioLayer.project_id == project_id,
        StudioLayer.layer_type == "raster",
    ).first()
    if source_layer is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="El GeoTIFF de entrada no existe en este proyecto")
    source_path = Path(source_layer.storage_path)
    if source_path.is_symlink() or not source_path.is_file():
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="El GeoTIFF de entrada ya no está disponible")

    model_artifact = db.query(StudioArtifact).filter(
        StudioArtifact.id == request.model_artifact_id,
        StudioArtifact.project_id == project_id,
        StudioArtifact.artifact_type == "model_checkpoint",
    ).first()
    model_metadata = dict(model_artifact.artifact_metadata or {}) if model_artifact else {}
    from src.models.portable import FEATURE_CONTRACTS, TESSERA_RASTER_CONTRACTS

    feature_contract = str(model_metadata.get("feature_contract") or "")
    model_origin = model_metadata.get("origin")
    is_studio_model = bool(model_metadata.get("experiment_id")) and model_origin is None
    classification_mode = str(model_metadata.get("classification_mode", "binary"))
    model_metrics = model_metadata.get("metrics") if isinstance(model_metadata.get("metrics"), dict) else {}
    raw_class_names = model_metadata.get("class_names") or model_metrics.get("class_names") or []
    class_names = [str(label) for label in raw_class_names if isinstance(label, str) and label.strip()]
    if (
        model_artifact is None
        or not (model_origin == "uploaded_portable_bundle" or is_studio_model)
        or classification_mode not in {"binary", "multiclass"}
        or (classification_mode == "multiclass" and len(class_names) < 2)
        or feature_contract not in TESSERA_RASTER_CONTRACTS
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Selecciona un modelo binario o multiclase TESSERA v1.1/dClimate 2024 entrenado en GeoCrop o importado como paquete portable.",
        )
    model_path = Path(model_artifact.storage_path)
    expected_model_suffix = ".pkl" if is_studio_model else ".zip"
    if model_path.is_symlink() or not model_path.is_file() or model_path.suffix.casefold() != expected_model_suffix:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="El archivo del modelo no está disponible")
    feature_names = [str(name) for name in model_metadata.get("feature_names", [])]
    if len(feature_names) != FEATURE_CONTRACTS.get(feature_contract) or len(set(feature_names)) != len(feature_names):
        raise HTTPException(status_code=422, detail="El modelo no tiene una lista válida de variables Tessera para preparar la imagen.")

    source_width = source_height = 0
    try:
        with rasterio.open(source_path) as source:
            if source.crs is None:
                raise HTTPException(status_code=422, detail="El GeoTIFF debe declarar un CRS válido.")
            if source.count != 60:
                raise HTTPException(
                    status_code=422,
                    detail="La preparación TESSERA requiere el TIFF Sentinel‑2 + Sentinel‑1 de 60 bandas. Los perfiles de 50 bandas siguen usando la predicción normal.",
                )
            if source.width <= 0 or source.height <= 0:
                raise HTTPException(status_code=422, detail="El GeoTIFF de entrada está vacío.")
            source_width, source_height = source.width, source.height
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=422, detail="No se pudo leer el GeoTIFF de entrada.") from exc

    expected_output_bands = FEATURE_CONTRACTS[feature_contract]
    estimated_output_bytes = source_width * source_height * expected_output_bands * 4
    if estimated_output_bytes > 3 * 1024 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"El GeoTIFF TESSERA resultante superaría el límite estimado de 3 GiB ({estimated_output_bytes / (1024 ** 3):.2f} GiB sin compresión). Divide la zona en imágenes menores.",
        )

    # The worker can process one TESSERA task globally, including dataset jobs.
    _reserve_tessera_worker_slot(db)
    db.query(StudioProject.id).filter(StudioProject.id == project_id).with_for_update().first()

    job_id = uuid.uuid4().hex
    consent_recorded_at = datetime.now(timezone.utc).isoformat()
    output_dir = DATA_ROOT / "projects" / str(project_id) / "layers"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"tessera_{job_id}.tif"
    job = StudioJob(
        id=job_id,
        project_id=project_id,
        owner_id=user.id,
        job_type="tessera_preparation",
        status="queued",
        progress=0.0,
        parameters={
            "input_layer_id": source_layer.id,
            "model_artifact_id": model_artifact.id,
            "feature_contract": feature_contract,
            "classification_mode": classification_mode,
            "class_names": class_names,
            "tessera_dataset_version": "1.1-dclimate",
            "tessera_year": 2024,
            "coordinate_transfer_authorized": True,
            "coordinate_transfer_consent_version": TESSERA_COORDINATE_CONSENT_VERSION,
            "coordinate_transfer_consent_recorded_at": consent_recorded_at,
            "coordinate_transfer_scope": "Coordinates are processed within GeoCrop to select public Zarr chunks. HTTP requests may reveal accessed geographic chunks; raster pixels, labels, CSV contents, and file names are not uploaded.",
            "stage": "Preparación TESSERA en cola",
        },
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    background_tasks.add_task(
        _run_tessera_preparation_job,
        job_id=job_id,
        project_id=project_id,
        owner_id=user.id,
        source_path=str(source_path),
        source_layer_id=source_layer.id,
        source_checksum=source_layer.checksum_sha256,
        model_path=str(model_path),
        model_artifact_id=model_artifact.id,
        model_checksum=model_artifact.checksum_sha256,
        model_name=str(model_metadata.get("display_name") or "Modelo TESSERA"),
        feature_contract=feature_contract,
        feature_names=feature_names,
        classification_mode=classification_mode,
        class_names=class_names,
        output_path=str(output_path),
        consent_recorded_at=consent_recorded_at,
    )
    return job


@router.post("/projects/{project_id}/predictions", response_model=PredictionView, status_code=status.HTTP_202_ACCEPTED)
def create_prediction(
    project_id: int,
    request: PredictionRequest,
    background_tasks: BackgroundTasks,
    user: StudioUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    _project_for_user(db, project_id, user)
    input_layer = db.query(StudioLayer).filter(
        StudioLayer.id == request.input_layer_id,
        StudioLayer.project_id == project_id,
        StudioLayer.layer_type == "raster",
    ).first()
    if input_layer is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="La capa raster no existe en el proyecto")
    if bool(request.experiment_id) == bool(request.model_artifact_id):
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Indica exactamente un experimento o un modelo importado")

    experiment = None
    if request.experiment_id:
        experiment = db.query(StudioExperiment).filter(
            StudioExperiment.id == request.experiment_id,
            StudioExperiment.project_id == project_id,
            StudioExperiment.status == "succeeded",
        ).first()
        if experiment is None or not experiment.model_artifact_id:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="El experimento no tiene un modelo exitoso disponible")
        artifact_id = experiment.model_artifact_id
    else:
        artifact_id = str(request.model_artifact_id)
    model_artifact = db.query(StudioArtifact).filter(
        StudioArtifact.id == artifact_id,
        StudioArtifact.project_id == project_id,
        StudioArtifact.artifact_type == "model_checkpoint",
    ).first()
    if request.model_artifact_id and (model_artifact is None or (model_artifact.artifact_metadata or {}).get("origin") != "uploaded_portable_bundle"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="El modelo portable no existe en este proyecto")
    if model_artifact is None or not Path(model_artifact.storage_path).is_file():
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="El checkpoint del modelo no está disponible")

    compatibility = _validate_prediction_raster(Path(input_layer.storage_path), Path(model_artifact.storage_path))
    classification_mode = compatibility.get("classification_mode", "binary")
    if classification_mode == "multiclass" and request.threshold is not None:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="La clasificación multiclase no utiliza un umbral binario.")

    prediction_id = uuid.uuid4().hex
    job_id = uuid.uuid4().hex
    output_dir = DATA_ROOT / "projects" / str(project_id) / "predictions" / prediction_id
    resolved_threshold = request.threshold
    threshold_source = "user_override" if request.threshold is not None else "model_default"
    if classification_mode == "multiclass":
        # The legacy DB field is non-nullable; the value is not used in multiclass inference.
        resolved_threshold = 0.5
        threshold_source = "not_applicable"
    if resolved_threshold is None:
        if experiment is not None:
            metrics = experiment.metrics or {}
            resolved_threshold = float(metrics.get("decision_threshold", metrics.get("optimal_threshold", 0.5)))
            threshold_source = "experiment_report" if "decision_threshold" in metrics or "optimal_threshold" in metrics else "default_0_5"
        else:
            resolved_threshold = float((model_artifact.artifact_metadata or {}).get("threshold", 0.5))
            threshold_source = "portable_manifest"

    job = StudioJob(
        id=job_id,
        project_id=project_id,
        owner_id=user.id,
        job_type="raster_prediction",
        status="queued",
        progress=0.0,
        parameters={
            "prediction_id": prediction_id,
            "input_layer_id": input_layer.id,
            "experiment_id": experiment.id if experiment else None,
            "model_artifact_id": model_artifact.id,
            "threshold": resolved_threshold,
            "threshold_source": threshold_source,
            "classification_mode": classification_mode,
            "band_aliases": compatibility["aliases"],
            "input_scale_check": compatibility["scale_check"],
        },
    )
    prediction = StudioPrediction(
        id=prediction_id,
        project_id=project_id,
        owner_id=user.id,
        job_id=job_id,
        model_artifact_id=model_artifact.id,
        input_layer_id=input_layer.id,
        threshold=resolved_threshold,
        status="queued",
        summary={"classification_mode": classification_mode} if classification_mode == "multiclass" else {},
    )
    db.add(job)
    db.flush()
    db.add(prediction)
    db.commit()
    db.refresh(prediction)
    background_tasks.add_task(
        _run_prediction_job,
        project_id=project_id,
        prediction_id=prediction_id,
        job_id=job_id,
        owner_id=user.id,
        input_path=input_layer.storage_path,
        model_path=model_artifact.storage_path,
        threshold=resolved_threshold,
        output_dir=str(output_dir),
    )
    return _prediction_view(prediction)


@router.get("/predictions/{prediction_id}", response_model=PredictionView)
def get_prediction(prediction_id: str, user: StudioUser = Depends(current_user), db: Session = Depends(get_db)):
    prediction = db.query(StudioPrediction).filter(StudioPrediction.id == prediction_id).first()
    if prediction is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Predicción no encontrada")
    _project_for_user(db, prediction.project_id, user)
    job_status = db.query(StudioJob.status).filter(StudioJob.id == prediction.job_id).scalar()
    return _prediction_view(prediction, status_override="cancelling" if job_status == "cancelling" else None)


@router.post(
    "/predictions/{prediction_id}/cancel",
    response_model=PredictionView,
    status_code=status.HTTP_202_ACCEPTED,
)
def cancel_prediction(
    prediction_id: str,
    user: StudioUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    prediction = db.query(StudioPrediction).filter(StudioPrediction.id == prediction_id).first()
    if prediction is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Predicción no encontrada")
    _project_for_user(db, prediction.project_id, user)
    if prediction.owner_id != user.id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Solo quien inició la predicción puede cancelarla")

    job = (
        db.query(StudioJob)
        .filter(
            StudioJob.id == prediction.job_id,
            StudioJob.project_id == prediction.project_id,
            StudioJob.owner_id == user.id,
            StudioJob.job_type == "raster_prediction",
        )
        .with_for_update()
        .first()
    )
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Tarea de predicción no encontrada")
    if job.status == "cancelled":
        return _prediction_view(prediction)
    if job.status in {"succeeded", "failed"}:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="La predicción ya terminó y no se puede cancelar")
    if job.status != "cancelling":
        if job.status not in {"queued", "running"}:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="La predicción no está en ejecución")
        if job.status == "queued":
            job.status = "cancelled"
            job.error_code = None
            job.error_message = None
            job.parameters = {**(job.parameters or {}), "cancel_requested": True, "stage": "Predicción cancelada antes de iniciar"}
            prediction.status = "cancelled"
            prediction.summary = {"cancelled": True, "message": "El usuario canceló la predicción antes de iniciar."}
        else:
            job.status = "cancelling"
            job.parameters = {
                **(job.parameters or {}),
                "cancel_requested": True,
                "stage": "Cancelación solicitada; GeoCrop se detendrá en el siguiente punto seguro",
            }
        # Commit the worker-visible signal first. Updating the prediction row
        # here could wait behind a long raster transaction and hide the signal.
        db.commit()
    return _prediction_view(prediction, status_override="cancelling" if job.status == "cancelling" else None)


@router.delete("/predictions/{prediction_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_prediction(
    prediction_id: str,
    user: StudioUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    prediction = (
        db.query(StudioPrediction)
        .filter(StudioPrediction.id == prediction_id)
        .with_for_update()
        .first()
    )
    if prediction is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Predicción no encontrada")
    _project_for_user(db, prediction.project_id, user)
    if prediction.owner_id != user.id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Solo quien inició la predicción puede eliminarla")

    job = db.query(StudioJob).filter(StudioJob.id == prediction.job_id).with_for_update().first()
    if prediction.status in {"queued", "running", "cancelling"} or (job is not None and job.status in {"queued", "running", "cancelling"}):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Cancela la predicción y espera a que termine antes de eliminarla.")

    project_id = prediction.project_id
    project_root = DATA_ROOT / "projects" / str(project_id)
    output_layer_ids = {
        layer_id
        for layer_id in (prediction.probability_layer_id, prediction.binary_layer_id, prediction.vector_layer_id)
        if layer_id is not None
    }
    output_layers = db.query(StudioLayer).filter(StudioLayer.project_id == project_id).all()
    output_layers = [
        layer for layer in output_layers
        if layer.id in output_layer_ids or (layer.layer_metadata or {}).get("prediction_id") == prediction_id
    ]
    output_artifact_ids: set[str] = set()
    managed_paths: set[str] = set()
    for layer in output_layers:
        if layer.storage_path:
            managed_paths.add(layer.storage_path)
        if layer.preview_path:
            managed_paths.add(layer.preview_path)
        if layer.artifact_id:
            output_artifact_ids.add(layer.artifact_id)
        db.delete(layer)
    db.flush()

    for artifact_id in output_artifact_ids:
        artifact = db.query(StudioArtifact).filter(
            StudioArtifact.id == artifact_id,
            StudioArtifact.project_id == project_id,
        ).first()
        if artifact is None:
            continue
        artifact_meta = artifact.artifact_metadata or {}
        if artifact_meta.get("prediction_id") != prediction_id:
            continue
        still_referenced = (
            db.query(StudioLayer.id).filter(StudioLayer.artifact_id == artifact_id).first() is not None
            or db.query(StudioExperiment.id).filter(StudioExperiment.model_artifact_id == artifact_id).first() is not None
            or db.query(StudioPrediction.id).filter(StudioPrediction.model_artifact_id == artifact_id).first() is not None
        )
        if not still_referenced:
            managed_paths.add(artifact.storage_path)
            db.delete(artifact)

    output_dir = project_root / "predictions" / prediction_id
    job_id = prediction.job_id
    db.delete(prediction)
    db.flush()
    if job is not None and db.query(StudioPrediction.id).filter(StudioPrediction.job_id == job_id).first() is None:
        db.delete(job)
    db.commit()

    for raw_path in managed_paths:
        managed_file = _managed_file_for_removal(raw_path, project_root)
        if managed_file is not None:
            try:
                managed_file.unlink(missing_ok=True)
            except OSError:
                logger.exception("No se pudo limpiar un archivo de predicción %s", prediction_id)
    try:
        resolved_project_root = project_root.resolve(strict=False)
        resolved_prediction_dir = output_dir.resolve(strict=False)
        if (
            not output_dir.is_symlink()
            and re.fullmatch(r"[0-9a-f]{32}", prediction_id)
            and resolved_prediction_dir.parent == (resolved_project_root / "predictions").resolve(strict=False)
            and resolved_prediction_dir.is_dir()
        ):
            shutil.rmtree(resolved_prediction_dir)
    except OSError:
        logger.exception("No se pudo limpiar el directorio de predicción %s", prediction_id)
    logger.info("prediction_deleted project_id=%s prediction_id=%s user_id=%s", project_id, prediction_id, user.id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


def _build_viewport_cache(path: Path, directory: Path, key: str) -> None:
    try:
        vector_viewport.prepare_cache(path, directory)
    except vector_viewport.CacheBusyError:
        pass
    except Exception:
        logger.exception("No se pudo indexar la capa para el mapa")
        with _viewport_lock:
            _viewport_errors[key] = (time.monotonic(), "No se pudo preparar la capa para el mapa. Vuelve a intentarlo más tarde.")
    finally:
        with _viewport_lock:
            _viewport_pending.discard(key)


def _build_vector_overview(path: Path, index_path: Path, directory: Path, layer_id: int,
                           checksum: str, field: str, values: list[str] | None,
                           color: str, category_field: str, category_colors: dict[str, str] | None,
                           key: str) -> None:
    try:
        vector_overview.build_overview(
            index_path, path, directory, layer_id=layer_id, checksum=checksum,
            field=field, values=values, color=color,
            category_field=category_field, category_colors=category_colors,
        )
    except Exception:
        logger.exception("No se pudo preparar la vista general vectorial de la capa %s", layer_id)
        with _vector_overview_lock:
            _vector_overview_errors[key] = (time.monotonic(), "No se pudo preparar la vista general completa de esta capa.")
    finally:
        with _vector_overview_lock:
            _vector_overview_pending.discard(key)


@router.get("/layers/{layer_id}/viewport")
def layer_viewport(
    layer_id: int,
    bbox: str = Query(max_length=120),
    user: StudioUser = Depends(current_user),
    db: Session = Depends(get_db),
    limit: int = 2_000,
    max_bytes: int = 2 * 1024 * 1024,
):
    layer = _layer_for_user(db, layer_id, user)
    if layer.layer_type != "vector":
        raise HTTPException(status_code=400, detail="La capa seleccionada no es vectorial.")
    try:
        values = tuple(float(value) for value in bbox.split(","))
        if len(values) != 4 or not all(np.isfinite(values)) or not (-180 <= values[0] < values[2] <= 180 and -90 <= values[1] < values[3] <= 90):
            raise ValueError
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="La extensión del mapa no es válida.") from exc
    if isinstance(limit, bool) or not 1 <= limit <= vector_viewport.MAX_RESULTS:
        raise HTTPException(status_code=422, detail=f"El límite de geometrías debe estar entre 1 y {vector_viewport.MAX_RESULTS}.")
    if isinstance(max_bytes, bool) or not 32 * 1024 <= max_bytes <= vector_viewport.MAX_RESPONSE_BYTES:
        raise HTTPException(status_code=422, detail="El presupuesto de datos del mapa no es válido.")
    path = Path(layer.storage_path)
    directory = DATA_ROOT / "viewport_cache"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    key = str(path.resolve())
    try:
        cache = vector_viewport.cache_status(path, directory)
        if cache.state != "ready":
            with _viewport_lock:
                error = _viewport_errors.get(key)
                if error and time.monotonic() - error[0] < 60:
                    raise HTTPException(status_code=503, detail=error[1])
                _viewport_errors.pop(key, None)
                if cache.state == "missing" and key not in _viewport_pending:
                    if len(_viewport_pending) >= 8:
                        return JSONResponse(status_code=202, content={"message": "Esperando turno para preparar la capa…"})
                    used = sum(item.stat().st_size for item in directory.glob("*.gpkg") if item.is_file())
                    estimated_space = max(path.stat().st_size * 3, 512 * 1024**2)
                    if used + estimated_space > 6 * 1024**3 or shutil.disk_usage(directory).free < estimated_space:
                        raise HTTPException(status_code=503, detail="No hay espacio suficiente para preparar el índice del mapa.")
                    _viewport_pending.add(key)
                    _viewport_executor.submit(_build_viewport_cache, path, directory, key)
            return JSONResponse(status_code=202, content={"message": f"Preparando índice espacial · {cache.features_processed:,} geometrías revisadas…"})
        west, south, east, north = values
        latitude_scale = max(math.cos(math.radians((south + north) / 2)), 0.01)
        # Simplify to roughly half a screen pixel for display only. The source
        # GeoJSON and all analysis/export paths continue to use exact geometry.
        simplify_tolerance = max(0.0, min((east - west) * latitude_scale, north - south) / 2400)
        result = vector_viewport.query_viewport(
            path,
            values,
            limit,
            cache_dir=directory,
            response_byte_limit=max_bytes,
            simplify_tolerance=simplify_tolerance,
        )
        count = len(result.geojson.get("features", []))
        return Response(
            content=json.dumps(result.geojson, ensure_ascii=False, separators=(",", ":")),
            media_type="application/geo+json",
            headers={
                "X-GeoCrop-Partial": "true" if result.exceeded else "false",
                "X-GeoCrop-Rendered-Features": str(count),
            },
        )
    except vector_viewport.ResourceLimitError as exc:
        raise HTTPException(status_code=413, detail="Esta vista contiene demasiados datos. Acerca el mapa para mostrarlos.") from exc
    except (vector_viewport.CacheNotReadyError, vector_viewport.SourceChangedError) as exc:
        raise HTTPException(status_code=409, detail="La capa cambió mientras se preparaba. Mueve el mapa para volver a cargarla.") from exc
    except OSError as exc:
        logger.exception("No se pudo leer la capa para el mapa")
        raise HTTPException(status_code=503, detail="No se pudo leer la capa para el mapa.") from exc


@router.get("/layers/{layer_id}/overview.png")
def layer_vector_overview(
    layer_id: int,
    color: str = Query(default="#35d09a", max_length=7),
    field: str = Query(default="", max_length=128),
    filter_values: str | None = Query(default=None, max_length=16_000),
    category_field: str = Query(default="", max_length=128),
    category_colors_json: str | None = Query(default=None, alias="category_colors", max_length=4_096),
    user: StudioUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    """Serve a cached, complete-coverage image for a large vector layer."""
    layer = _layer_for_user(db, layer_id, user)
    if layer.layer_type != "vector":
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="La capa seleccionada no es vectorial.")
    try:
        source = Path(layer.storage_path).resolve(strict=True)
        source.relative_to(DATA_ROOT.resolve(strict=True))
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="El archivo de la capa no está disponible.") from exc
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="El color de la capa no es válido.")
    if filter_values is None:
        values = None
        if field:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Faltan los valores del filtro de la capa.")
    else:
        if not field:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Se requiere el campo del filtro de la capa.")
        try:
            parsed = json.loads(filter_values)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Los valores del filtro no son válidos.") from exc
        if not isinstance(parsed, list) or len(parsed) > 100 or any(not isinstance(item, str) or len(item) > 512 for item in parsed):
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="El filtro supera el límite admitido.")
        values = parsed

    if category_colors_json is None:
        category_colors = None
        if category_field:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Falta la paleta de colores de las clases.")
    else:
        if not category_field:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Se requiere el campo de clasificación de la capa.")
        try:
            parsed_colors = json.loads(category_colors_json)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="La paleta de colores no es válida.") from exc
        if not isinstance(parsed_colors, dict) or len(parsed_colors) > 100 or any(
            not isinstance(key, str) or not re.fullmatch(r"\d{1,6}", key)
            or not isinstance(value, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", value)
            for key, value in parsed_colors.items()
        ):
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="La paleta de colores supera el límite admitido.")
        category_colors = parsed_colors

    viewport_directory = DATA_ROOT / "viewport_cache"
    viewport_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    source_key = str(source)
    try:
        cache_status = vector_viewport.cache_status(source, viewport_directory)
        if cache_status.state != "ready":
            with _viewport_lock:
                error = _viewport_errors.get(source_key)
                if error and time.monotonic() - error[0] < 60:
                    raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=error[1])
                if cache_status.state == "missing" and source_key not in _viewport_pending:
                    if len(_viewport_pending) >= 8:
                        return JSONResponse(status_code=status.HTTP_202_ACCEPTED, content={"message": "Esperando turno para preparar el índice espacial…"})
                    used = sum(item.stat().st_size for item in viewport_directory.glob("*.gpkg") if item.is_file())
                    estimated_space = max(source.stat().st_size * 3, 512 * 1024**2)
                    if used + estimated_space > 6 * 1024**3 or shutil.disk_usage(viewport_directory).free < estimated_space:
                        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="No hay espacio suficiente para preparar el índice espacial.")
                    _viewport_pending.add(source_key)
                    _viewport_executor.submit(_build_viewport_cache, source, viewport_directory, source_key)
            return JSONResponse(status_code=status.HTTP_202_ACCEPTED, content={"message": f"Preparando índice espacial · {cache_status.features_processed:,} geometrías revisadas…"})

        index_path = vector_viewport._paths(source, viewport_directory)[0]
        overview_directory = DATA_ROOT / "vector_overview_cache"
        overview_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        key, _mask_path, image_path = vector_overview.overview_paths(
            overview_directory, layer.id, source, str(layer.checksum_sha256 or ""), field, values, color,
            category_field, category_colors,
        )
        if not image_path.is_file():
            with _vector_overview_lock:
                error = _vector_overview_errors.get(key)
                if error and time.monotonic() - error[0] < 60:
                    raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=error[1])
                _vector_overview_errors.pop(key, None)
                if key not in _vector_overview_pending:
                    if len(_vector_overview_pending) >= 4:
                        return JSONResponse(status_code=status.HTTP_202_ACCEPTED, content={"message": "La vista general espera turno; la cobertura detallada sigue disponible…"})
                    _vector_overview_pending.add(key)
                    _vector_overview_executor.submit(
                        _build_vector_overview, source, index_path, overview_directory, layer.id,
                        str(layer.checksum_sha256 or ""), field, values, color,
                        category_field, category_colors, key,
                    )
            return JSONResponse(status_code=status.HTTP_202_ACCEPTED, content={"message": "Preparando la cobertura completa de la capa…"})
        bounds = vector_overview.overview_bounds(index_path)
        return FileResponse(
            image_path,
            media_type="image/png",
            headers={
                "Cache-Control": "private, max-age=300",
                "Vary": "Authorization",
                "X-GeoCrop-Bounds": ",".join(f"{value:.8f}" for value in bounds),
            },
        )
    except vector_overview.VectorOverviewError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except (vector_viewport.CacheNotReadyError, vector_viewport.SourceChangedError) as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="La capa cambió mientras se preparaba. Vuelve a activar su visibilidad.") from exc
    except OSError as exc:
        logger.exception("No se pudo servir la vista general de la capa %s", layer_id)
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="No se pudo preparar la vista general de la capa.") from exc


@router.get("/layers/{layer_id}/content")
def layer_content(layer_id: int, user: StudioUser = Depends(current_user), db: Session = Depends(get_db)):
    layer = _layer_for_user(db, layer_id, user)
    if (layer.layer_metadata or {}).get("mosaic_source") == "gee_drive_tiles":
        archive = Path(layer.storage_path).parent.parent / "source.zip"
        if not archive.is_file():
            raise HTTPException(status_code=404, detail="El ZIP original del mosaico no está disponible")
        return FileResponse(archive, media_type="application/zip", filename=layer.source_filename)
    media_type = "application/geo+json" if layer.layer_type == "vector" else "image/tiff"
    return FileResponse(layer.storage_path, media_type=media_type, filename=layer.source_filename)


@router.get("/layers/{layer_id}/tiles/{z}/{x}/{y}.png")
def layer_raster_tile(
    layer_id: int,
    z: int,
    x: int,
    y: int,
    bands: str | None = Query(default=None, max_length=80),
    user: StudioUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    """Render one authorized raster window as a bounded Web Mercator tile."""
    layer = _layer_for_user(db, layer_id, user)
    if layer.layer_type != "raster":
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="La capa seleccionada no es raster.")
    try:
        source = Path(layer.storage_path).resolve(strict=True)
        source.relative_to(DATA_ROOT.resolve(strict=True))
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="El raster de la capa no está disponible.") from exc

    if bands is not None:
        try:
            band_indexes = [int(value.strip()) for value in bands.split(",")]
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Las bandas RGB deben ser índices numéricos.") from exc
        if len(band_indexes) != 3 or any(index < 1 for index in band_indexes):
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Selecciona tres bandas válidas para los canales RGB.")
    else:
        configured = (layer.layer_metadata or {}).get("preview_band_indexes")
        if isinstance(configured, list) and configured and all(isinstance(value, int) and not isinstance(value, bool) and value > 0 for value in configured):
            band_indexes = configured[:3]
        else:
            try:
                with rasterio.open(source) as dataset:
                    band_indexes = _default_preview_band_indexes(dataset)
            except Exception as exc:
                logger.exception("No se pudieron consultar las bandas del raster %s", layer_id)
                raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="No se pudieron consultar las bandas del GeoTIFF.") from exc
        if len(band_indexes) == 1:
            band_indexes = band_indexes * 3
        elif len(band_indexes) != 3:
            band_indexes = (band_indexes + [band_indexes[-1]] * 3)[:3]

    try:
        body = _get_raster_tile_service().render_tile(
            source,
            layer_id=layer.id,
            source_checksum=layer.checksum_sha256,
            bands=tuple(band_indexes),
            zoom=z,
            x=x,
            y=y,
        )
    except RasterTileError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except OSError as exc:
        logger.exception("No se pudo leer el raster %s para generar una tesela", layer_id)
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="No se pudo leer el GeoTIFF para generar la tesela.") from exc
    return Response(
        content=body,
        media_type="image/png",
        headers={"Cache-Control": "private, max-age=300", "Vary": "Authorization"},
    )


@router.get("/layers/{layer_id}/preview")
def layer_preview(
    layer_id: int,
    bands: str | None = Query(default=None, max_length=80),
    user: StudioUser = Depends(current_user),
    db: Session = Depends(get_db),
):
    layer = _layer_for_user(db, layer_id, user)
    if not layer.preview_path:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="La capa no tiene preview raster")
    if bands is not None:
        try:
            band_indexes = [int(value.strip()) for value in bands.split(",")]
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Las bandas RGB deben ser índices numéricos.") from exc
        if len(band_indexes) != 3 or any(index < 1 for index in band_indexes):
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Selecciona tres bandas válidas para los canales RGB.")
        try:
            with rasterio.open(layer.storage_path) as dataset:
                if any(index > dataset.count for index in band_indexes):
                    raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Una banda seleccionada no existe en este GeoTIFF.")
                image = _render_raster_preview(dataset, band_indexes)
            from PIL import Image

            buffer = io.BytesIO()
            Image.fromarray(image, mode="RGB").save(buffer, format="PNG")
            return Response(content=buffer.getvalue(), media_type="image/png")
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("No se pudo generar la composición RGB de la capa %s", layer_id)
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="No se pudo renderizar la composición RGB solicitada.") from exc
    return FileResponse(layer.preview_path, media_type="image/png")
