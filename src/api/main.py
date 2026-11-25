"""
FastAPI Application - API REST para Detección de Cerezos.

Endpoints para:
- Búsqueda y consulta de parcelas detectadas
- Análisis y comparación de datos espectrales
- Ejecución de inferencia del modelo
- Estadísticas agregadas
"""

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

import logging
import json
from src.api.auth import require_api_key
from src.api.routes import analisis, estadisticas, modelo, parcelas, studio, upload
from src.api.database import SessionLocal
from src.api.models_orm import StudioExperiment, StudioJob, StudioPrediction, StudioUser
from src.api.studio_auth import hash_password, normalize_email
import os
import re
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

# Límite de tamaño para requests de subida (el RF de producción ronda ~110 MB,
# ver docker-compose.yml/maxUploadSize del dashboard) — sin esto, un cliente
# podía mandar un body arbitrariamente grande y agotar la memoria del proceso
# antes de que el endpoint alcanzara a validar nada.
MAX_UPLOAD_BYTES = 200 * 1024 * 1024  # 200 MB
MAX_RASTER_UPLOAD_BYTES = int(os.environ.get("GEOCROPAI_MAX_RASTER_UPLOAD_BYTES", str(3 * 1024 * 1024 * 1024)))
MAX_MOSAIC_UPLOAD_BYTES = int(os.environ.get("GEOCROPAI_MAX_MOSAIC_UPLOAD_BYTES", str(2 * 1024 * 1024 * 1024)))


class _RequestBodyTooLarge(Exception):
    pass


class LimitUploadSizeMiddleware:
    """Apply request-size limits before multipart parsing and while streaming."""

    def __init__(self, app):
        self.app = app

    @staticmethod
    def _limit_for_path(path: str) -> int:
        if re.fullmatch(r"/api/v1/projects/\d+/rasters", path):
            return MAX_RASTER_UPLOAD_BYTES
        if re.fullmatch(r"/api/v1/projects/\d+/rasters/mosaic", path):
            return MAX_MOSAIC_UPLOAD_BYTES
        return MAX_UPLOAD_BYTES

    @staticmethod
    def _oversize_response(limit: int) -> JSONResponse:
        return JSONResponse(
            status_code=413,
            content={"detail": f"Archivo demasiado grande (máximo {limit // (1024 * 1024)} MB)."},
        )

    async def dispatch(self, request, call_next):
        """Keep a small adapter for existing middleware-level callers."""
        limit = self._limit_for_path(request.url.path)
        content_length = request.headers.get("content-length")
        if content_length and (not content_length.isdecimal() or int(content_length) > limit):
            return self._oversize_response(limit)
        return await call_next(request)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        limit = self._limit_for_path(scope.get("path", ""))
        content_length = next(
            (value.decode("latin-1") for name, value in scope.get("headers", ()) if name.lower() == b"content-length"),
            None,
        )
        if content_length is not None and (
            not content_length.isdecimal() or int(content_length) > limit
        ):
            await self._send_oversize(send, limit)
            return

        received_bytes = 0
        response_started = False

        async def receive_limited():
            nonlocal received_bytes
            message = await receive()
            if message["type"] == "http.request":
                received_bytes += len(message.get("body", b""))
                if received_bytes > limit:
                    raise _RequestBodyTooLarge
            return message

        async def track_response(message):
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, receive_limited, track_response)
        except _RequestBodyTooLarge:
            if not response_started:
                await self._send_oversize(send, limit)

    @staticmethod
    async def _send_oversize(send, limit: int) -> None:
        body = json.dumps(
            {"detail": f"Archivo demasiado grande (máximo {limit // (1024 * 1024)} MB)."},
            ensure_ascii=False,
        ).encode("utf-8")
        await send({
            "type": "http.response.start",
            "status": 413,
            "headers": [
                (b"content-type", b"application/json; charset=utf-8"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        })
        await send({"type": "http.response.body", "body": body})


TRAINING_INTERRUPTION_REASON = (
    "El API se reinició antes de completar el entrenamiento. El trabajo "
    "no se reanuda automáticamente; inicia un nuevo entrenamiento."
)


def _mark_training_interrupted(job: StudioJob, experiment: StudioExperiment | None) -> None:
    """Cierra el estado durable de un entrenamiento que no sobrevivió al API."""
    now = datetime.now(timezone.utc)
    cancelled = job.status == "cancelling" or bool((job.parameters or {}).get("cancel_requested"))
    job.status = "cancelled" if cancelled else "failed"
    job.error_code = None if cancelled else "TRAINING_INTERRUPTED"
    job.error_message = None if cancelled else TRAINING_INTERRUPTION_REASON
    job.parameters = {
        **(job.parameters or {}),
        "stage": "Entrenamiento cancelado" if cancelled else "Interrumpido por reinicio del API",
    }
    job.updated_at = now
    if experiment is not None and experiment.status in {"queued", "running", "cancelling"}:
        experiment.status = "cancelled" if cancelled else "failed"
        experiment.metrics = {
            **(experiment.metrics or {}),
            "interruption_reason": "Entrenamiento cancelado por el usuario." if cancelled else TRAINING_INTERRUPTION_REASON,
        }
        experiment.updated_at = now


app = FastAPI(
    title="🌸 Cherry Orchard Detection API",
    description=(
        "API REST para detección de plantaciones de cerezos "
        "mediante análisis de imágenes satelitales multiespectrales."
    ),
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(LimitUploadSizeMiddleware)

# CORS: sin auth basada en cookies, allow_credentials no aporta valor y solo
# amplía la superficie — methods/headers restringidos a lo que el dashboard
# realmente usa.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:8501",
        "http://dashboard:8501",
    ] + ([os.environ["GEOCROPAI_WEB_ORIGIN"].strip().rstrip("/")] if os.environ.get("GEOCROPAI_WEB_ORIGIN", "").strip() else []),
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["Content-Type", "Authorization", "X-API-Key", "Idempotency-Key", "X-File-Name"],
)

# Registrar routers. /upload y /modelo escriben/administran estado del
# sistema (incluyendo entrenar, importar y promover modelos a producción) y
# requieren API key; /parcelas, /analisis, /estadisticas son de solo lectura.
app.include_router(parcelas.router, prefix="/parcelas", tags=["Parcelas"])
app.include_router(analisis.router, prefix="/analisis", tags=["Análisis"])
app.include_router(estadisticas.router, prefix="/estadisticas", tags=["Estadísticas"])
app.include_router(
    upload.router, prefix="/upload", tags=["Upload"], dependencies=[Depends(require_api_key)]
)
app.include_router(
    modelo.router, prefix="/modelo", tags=["Modelo"], dependencies=[Depends(require_api_key)]
)
app.include_router(studio.router)


@app.on_event("startup")
def ensure_bootstrap_admin():
    """Recupera trabajos interrumpidos y crea el admin inicial si se configuró."""
    email = os.environ.get("GEOCROPAI_ADMIN_EMAIL", "").strip()
    password = os.environ.get("GEOCROPAI_ADMIN_PASSWORD", "")
    db = SessionLocal()
    try:
        interrupted_jobs = (
            db.query(StudioJob)
            .filter(
                StudioJob.job_type.in_((
                    "gee_stack_download",
                    "gee_dataset_download",
                    "tessera_preparation",
                    "tessera_dataset_generation",
                )),
                StudioJob.status.in_(("queued", "running", "cancelling")),
            )
            .all()
        )
        for job in interrupted_jobs:
            cancellation_requested = job.status == "cancelling" or bool((job.parameters or {}).get("cancel_requested"))
            if job.job_type in {"tessera_preparation", "tessera_dataset_generation"}:
                studio._cancel_tessera_worker_task(job.id)
            if job.job_type == "tessera_preparation":
                partial_tiff = studio.DATA_ROOT / "projects" / str(job.project_id) / "layers" / f"tessera_{job.id}.tif"
                try:
                    partial_tiff.unlink(missing_ok=True)
                    partial_tiff.with_suffix(".preview.png").unlink(missing_ok=True)
                    for temporary in partial_tiff.parent.glob(f".{partial_tiff.name}.*.partial.tif"):
                        temporary.unlink(missing_ok=True)
                except OSError:
                    logger.warning("No se pudo limpiar el TIFF TESSERA incompleto %s", job.id, exc_info=True)
            job.status = "cancelled" if cancellation_requested else "failed"
            job.progress = 1.0
            job.error_code = None if cancellation_requested else (
                "TESSERA_JOB_INTERRUPTED" if job.job_type == "tessera_preparation" else "GEE_JOB_INTERRUPTED"
            )
            job.error_message = None if cancellation_requested else (
                "La API se reinició antes de terminar la preparación TESSERA. Vuelve a iniciarla; el trabajo interrumpido no se reanuda automáticamente."
                if job.job_type == "tessera_preparation"
                else "La API se reinició antes de terminar la operación. Inicia nuevamente el stack o el dataset; el trabajo interrumpido no se reanuda automáticamente."
            )
            job.parameters = {
                **(job.parameters or {}),
                "stage": "Cancelada por reinicio de la API" if cancellation_requested else "Interrumpida por reinicio de la API",
            }
            job.updated_at = datetime.now(timezone.utc)
            if job.job_type == "gee_dataset_download":
                partial_csv = studio.DATA_ROOT / "projects" / str(job.project_id) / "gee" / "datasets" / f"{job.id}.csv"
                try:
                    partial_csv.unlink(missing_ok=True)
                except OSError:
                    logger.warning("No se pudo limpiar el CSV parcial del trabajo GEE %s", job.id, exc_info=True)
            elif job.job_type == "tessera_dataset_generation":
                dataset_dir = studio.DATA_ROOT / "projects" / str(job.project_id) / "gee" / "datasets"
                for partial_csv in (
                    dataset_dir / f"tessera_{job.id}.csv",
                    dataset_dir / f"{job.id}.source.csv",
                    dataset_dir / f".tessera_{job.id}.csv.partial",
                ):
                    try:
                        partial_csv.unlink(missing_ok=True)
                    except OSError:
                        logger.warning("No se pudo limpiar el CSV incompleto del trabajo TESSERA %s", job.id, exc_info=True)

        # El entrenamiento se ejecuta como BackgroundTask dentro del proceso
        # API, no en una cola durable. Si el proceso se reinició, los trabajos
        # pendientes/activos anteriores no pueden reanudarse y no deben quedar
        # mostrando "running" indefinidamente.
        interrupted_training_jobs = (
            db.query(StudioJob)
            .filter(
                StudioJob.job_type == "model_training",
                StudioJob.status.in_(("queued", "running", "cancelling")),
            )
            .all()
        )
        for job in interrupted_training_jobs:
            experiment = (
                db.query(StudioExperiment)
                .filter(StudioExperiment.job_id == job.id)
                .first()
            )
            _mark_training_interrupted(job, experiment)

        # Las predicciones también se ejecutan como BackgroundTasks dentro
        # del proceso API. Al reiniciarse Uvicorn, el trabajo local se pierde:
        # cerrar el estado durable evita que la UI lo muestre eternamente.
        interrupted_prediction_jobs = (
            db.query(StudioJob)
            .filter(
                StudioJob.job_type == "raster_prediction",
                StudioJob.status.in_(("queued", "running", "cancelling")),
            )
            .all()
        )
        interrupted_prediction_dirs: list[tuple[int, str]] = []
        for job in interrupted_prediction_jobs:
            prediction_id = (job.parameters or {}).get("prediction_id")
            prediction = (
                db.query(StudioPrediction)
                .filter(StudioPrediction.job_id == job.id)
                .first()
            )
            cancellation_requested = (
                job.status == "cancelling"
                or bool((job.parameters or {}).get("cancel_requested"))
            )
            terminal_status = "cancelled" if cancellation_requested else "failed"
            message = (
                "La predicción se canceló porque la API se reinició."
                if cancellation_requested
                else "La API se reinició antes de completar la predicción. Iníciala nuevamente."
            )
            job.status = terminal_status
            job.progress = 1.0
            job.error_code = None if cancellation_requested else "PREDICTION_INTERRUPTED"
            job.error_message = None if cancellation_requested else message
            job.parameters = {
                **(job.parameters or {}),
                "stage": "Cancelada por reinicio de la API" if cancellation_requested else "Interrumpida por reinicio de la API",
            }
            job.updated_at = datetime.now(timezone.utc)
            if isinstance(prediction_id, str) and re.fullmatch(r"[0-9a-f]{32}", prediction_id):
                interrupted_prediction_dirs.append((job.project_id, prediction_id))
            if prediction is not None:
                prediction.status = terminal_status
                prediction.summary = {
                    **(prediction.summary or {}),
                    "cancelled": True,
                    "message": message,
                } if cancellation_requested else {
                    **(prediction.summary or {}),
                    "error": message,
                }
                prediction.updated_at = datetime.now(timezone.utc)

        # Los workers registran sus capas en la misma transacción que marca la
        # predicción como exitosa. Para jobs que siguen activos al arrancar,
        # se eliminan únicamente sus directorios parciales, tras validar que
        # son hijos directos de predictions/ y no enlaces simbólicos.
        if interrupted_prediction_jobs:
            db.commit()
            for project_id, prediction_id in interrupted_prediction_dirs:
                output_dir = studio.DATA_ROOT / "projects" / str(project_id) / "predictions" / prediction_id
                try:
                    if output_dir.is_symlink():
                        continue
                    resolved = output_dir.resolve(strict=False)
                    expected_parent = (studio.DATA_ROOT / "projects" / str(project_id) / "predictions").resolve(strict=False)
                    if resolved.parent == expected_parent and resolved.is_dir():
                        import shutil
                        shutil.rmtree(resolved)
                except OSError:
                    logger.warning("No se pudo limpiar salida parcial de predicción %s", prediction_id, exc_info=True)

        if interrupted_jobs or interrupted_training_jobs or interrupted_prediction_jobs:
            db.commit()

        # Las exportaciones Drive se reconcilian al consultar el job. Aun si
        # falta el ID por una caída entre Task.start() y commit, se recuperan
        # por el prefijo único guardado antes de start().

        if email and password:
            normalized = normalize_email(email)
            user = db.query(StudioUser).filter(StudioUser.email == normalized).first()
            if user is None:
                db.add(StudioUser(email=normalized, display_name=os.environ.get("GEOCROPAI_ADMIN_NAME", "Administrador GeoCrop"), password_hash=hash_password(password), role="admin"))
                db.commit()
            elif user.role != "admin":
                user.role = "admin"
                db.commit()
    finally:
        db.close()


@app.get("/", tags=["Root"])
async def root():
    """Endpoint raíz con información de la API."""
    return {
        "name": "Cherry Orchard Detection API",
        "version": "0.1.0",
        "description": "API para detección de plantaciones de cerezos",
        "docs": "/docs",
        "endpoints": {
            "parcelas": "/parcelas",
            "analisis": "/analisis",
            "estadisticas": "/estadisticas",
        },
    }


@app.get("/health", tags=["Health"])
async def health_check():
    """Health check del servicio."""
    return {"status": "healthy", "service": "cherry-detection-api"}
