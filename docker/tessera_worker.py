"""Private job service for TESSERA stack preparation (Python 3.12 runtime)."""

from __future__ import annotations

import hmac
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, status
from pydantic import BaseModel, Field


DATA_ROOT = Path(os.getenv("GEOCROPAI_DATA_ROOT", "/app/data")).resolve()
MODEL_ROOT = Path(os.getenv("GEOCROPAI_MODEL_ROOT", "/app/models")).resolve()
WORKER_TOKEN = os.getenv("TESSERA_WORKER_TOKEN", "")
SCRIPT_PATH = Path("/app/tessera_stack.py")
DATASET_SCRIPT_PATH = Path("/app/tessera_dataset.py")
EXPECTED_CONTRACTS = {
    "cerezo_tessera_v1_1_dclimate_2024_128_v1": 128,
    "cerezo_s2s1_tessera_v1_1_dclimate_2024_188_v1": 188,
}
MAX_SOURCE_CSV_BYTES = 300 * 1024 * 1024
MAX_TESSERA_DATASET_BYTES = 1024 * 1024 * 1024

app = FastAPI(title="GeoCrop TESSERA Worker", docs_url=None, redoc_url=None, openapi_url=None)
_lock = threading.RLock()
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tessera-worker")
_tasks: dict[str, dict[str, Any]] = {}
_processes: dict[str, subprocess.Popen[str]] = {}


class TaskRequest(BaseModel):
    job_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    project_id: int = Field(gt=0)
    source_path: str
    model_path: str | None = None
    output_path: str
    feature_contract: str
    allow_coordinate_transfer: bool
    task_type: str = Field(default="prepare_stack", pattern="^(prepare_stack|build_dataset)$")
    classification_mode: Literal["binary", "multiclass"] = "binary"
    year: int = 2024
    feature_names: list[str] = Field(default_factory=list, max_length=188)


def authorize(x_worker_token: str = Header(default="", alias="X-Worker-Token")) -> None:
    if not WORKER_TOKEN or not hmac.compare_digest(x_worker_token, WORKER_TOKEN):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="No autorizado")


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve(strict=False).relative_to(root)
        return True
    except (OSError, ValueError):
        return False


def _validate_paths(request: TaskRequest) -> tuple[Path, Path | None, Path]:
    source = Path(request.source_path)
    model = Path(request.model_path) if request.model_path else None
    output = Path(request.output_path)
    project_root = (DATA_ROOT / "projects" / str(request.project_id)).resolve()
    allowed_dir = project_root / ("gee/datasets" if request.task_type == "build_dataset" else "layers")
    if not request.allow_coordinate_transfer:
        raise HTTPException(status_code=422, detail="Se requiere consentimiento explícito para consultar bloques geográficos públicos de TESSERA.")
    if request.feature_contract not in EXPECTED_CONTRACTS:
        raise HTTPException(status_code=422, detail="Contrato TESSERA no habilitado en este piloto.")
    if request.year != 2024:
        raise HTTPException(status_code=422, detail="Este piloto solo admite TESSERA v1.1/dClimate 2024.")
    if request.task_type == "build_dataset":
        if model is not None or source.is_symlink() or not source.is_file() or not _inside(source, project_root / "gee/datasets") or source.suffix.casefold() != ".csv":
            raise HTTPException(status_code=422, detail="CSV temporal de muestras no válido para este proyecto.")
        if source.stat().st_size > MAX_SOURCE_CSV_BYTES:
            raise HTTPException(status_code=413, detail="El CSV temporal de GEE supera el límite permitido para procesarlo.")
        if output.exists() or output.is_symlink() or not _inside(output, allowed_dir) or output.suffix.casefold() != ".csv":
            raise HTTPException(status_code=422, detail="La ruta del CSV Tessera de salida no está permitida.")
        if not allowed_dir.is_dir():
            raise HTTPException(status_code=422, detail="Directorio de datasets del proyecto no disponible.")
        return source.resolve(), None, output
    if source.is_symlink() or not source.is_file() or not _inside(source, project_root) or source.suffix.casefold() not in {".tif", ".tiff"}:
        raise HTTPException(status_code=422, detail="Raster de origen no válido para este proyecto.")
    if model is None or model.is_symlink() or not model.is_file() or not _inside(model, MODEL_ROOT) or model.suffix.casefold() not in {".zip", ".pkl"}:
        raise HTTPException(status_code=422, detail="Modelo TESSERA no disponible.")
    if output.exists() or output.is_symlink() or not _inside(output, allowed_dir) or output.suffix.casefold() != ".tif":
        raise HTTPException(status_code=422, detail="Ruta de salida no permitida.")
    if not allowed_dir.is_dir():
        raise HTTPException(status_code=422, detail="Directorio de capas del proyecto no disponible.")
    expected_feature_count = EXPECTED_CONTRACTS.get(request.feature_contract)
    if expected_feature_count is None or len(request.feature_names) != expected_feature_count or len(set(request.feature_names)) != len(request.feature_names):
        raise HTTPException(status_code=422, detail="Las variables del modelo no coinciden con el contrato TESSERA.")
    return source.resolve(), model.resolve(), output


def _stamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _set_state(job_id: str, **values: Any) -> None:
    with _lock:
        task = _tasks.get(job_id)
        if task is not None:
            task.update(values)
            task["updated_at"] = _stamp()


def _cleanup_output(output: Path) -> None:
    output.unlink(missing_ok=True)
    output.with_name(f".{output.name}.partial").unlink(missing_ok=True)
    if output.parent.exists():
        for partial in output.parent.glob(f".{output.name}.*.partial*"):
            partial.unlink(missing_ok=True)


def _run_task(request: TaskRequest, source: Path, model: Path | None, output: Path) -> None:
    job_id = request.job_id
    process: subprocess.Popen[str] | None = None
    try:
        with _lock:
            if _tasks[job_id].get("cancel_requested"):
                _set_state(job_id, status="cancelled", progress=1.0, stage="Preparación cancelada")
                return
        scratch_root = DATA_ROOT / "tessera-scratch" / job_id
        if request.task_type == "build_dataset":
            command = [
                sys.executable, str(DATASET_SCRIPT_PATH),
                "--source-csv", str(source),
                "--output-csv", str(output),
                "--feature-contract", request.feature_contract,
                "--year", str(request.year),
                "--classification-mode", request.classification_mode,
                "--scratch-root", str(scratch_root),
                "--allow-public-lookup",
            ]
        else:
            assert model is not None
            scratch_root.mkdir(parents=True, exist_ok=True)
            manifest_path = scratch_root / "model-manifest.json"
            manifest_path.write_text(json.dumps({
                "feature_contract": request.feature_contract,
                "feature_names": request.feature_names,
                "classification_mode": request.classification_mode,
            }), encoding="utf-8")
            command = [
                sys.executable, str(SCRIPT_PATH),
                "--source-tiff", str(source),
                "--feature-manifest", str(manifest_path),
                "--output", str(output),
                "--scratch-root", str(scratch_root),
                "--year", str(request.year),
                "--allow-coordinate-transfer",
            ]
        process = subprocess.Popen(
            command,
            cwd="/app",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        with _lock:
            _processes[job_id] = process
            cancelled = bool(_tasks[job_id].get("cancel_requested"))
        if cancelled:
            process.terminate()
        _set_state(
            job_id,
            status="running",
            progress=0.01,
            stage="Generando dataset TESSERA" if request.task_type == "build_dataset" else "Iniciando preparación TESSERA",
        )
        assert process.stdout is not None
        task_result: dict[str, Any] | None = None
        output_tail: list[str] = []
        for line in process.stdout:
            line = line.strip()
            if line and not line.startswith(("GEOCROP_RESULT:", "GEOCROP_PROGRESS:")):
                output_tail.append(line[:1200])
                del output_tail[:-8]
            if line.startswith("GEOCROP_RESULT:"):
                try:
                    parsed = json.loads(line.removeprefix("GEOCROP_RESULT:"))
                    if isinstance(parsed, dict):
                        task_result = parsed
                except (ValueError, json.JSONDecodeError):
                    continue
            if line.startswith("GEOCROP_PROGRESS:"):
                try:
                    event = json.loads(line.removeprefix("GEOCROP_PROGRESS:"))
                    _set_state(
                        job_id,
                        progress=max(0.01, min(0.98, float(event["progress"]))),
                        stage=str(event["stage"])[:180],
                    )
                except (ValueError, TypeError, KeyError, json.JSONDecodeError):
                    continue
        return_code = process.wait()
        with _lock:
            cancelled = bool(_tasks[job_id].get("cancel_requested"))
        if cancelled:
            _cleanup_output(output)
            _set_state(job_id, status="cancelled", progress=1.0, stage="Preparación cancelada")
        elif return_code != 0:
            _cleanup_output(output)
            detail = output_tail[-1].replace("/app/", "") if output_tail else ""
            _set_state(
                job_id,
                status="failed",
                progress=1.0,
                stage="Falló la creación del dataset TESSERA" if request.task_type == "build_dataset" else "Falló la preparación TESSERA",
                error_code="TESSERA_DATASET_FAILED" if request.task_type == "build_dataset" else "TESSERA_PREPARATION_FAILED",
                error_message=(detail or "No se pudo generar el dataset TESSERA. Revisa las etiquetas, el CSV de muestras y la consulta al catálogo público.") if request.task_type == "build_dataset" else "No se pudo construir el GeoTIFF TESSERA. Revisa el CRS, las 60 bandas, el tamaño y que el área quede en una sola zona UTM.",
            )
        elif not output.is_file() or output.stat().st_size == 0:
            _set_state(
                job_id,
                status="failed",
                progress=1.0,
                stage="No se recibió el dataset de salida" if request.task_type == "build_dataset" else "No se recibió el GeoTIFF de salida",
                error_code="TESSERA_OUTPUT_MISSING",
                error_message="El worker terminó sin crear un CSV de dataset válido." if request.task_type == "build_dataset" else "El worker terminó sin crear un GeoTIFF válido.",
            )
        else:
            if request.task_type == "build_dataset" and output.stat().st_size > MAX_TESSERA_DATASET_BYTES:
                _cleanup_output(output)
                _set_state(job_id, status="failed", progress=1.0, stage="El dataset TESSERA supera el límite permitido", error_code="TESSERA_DATASET_TOO_LARGE", error_message="El CSV TESSERA supera el límite de 1 GiB.")
                return
            _set_state(
                job_id,
                status="succeeded",
                progress=1.0,
                stage="Dataset TESSERA listo" if request.task_type == "build_dataset" else "GeoTIFF TESSERA listo",
                result=task_result,
            )
    except Exception:
        _cleanup_output(output)
        _set_state(
            job_id,
            status="failed",
            progress=1.0,
            stage="Falló la creación del dataset TESSERA" if request.task_type == "build_dataset" else "Falló la preparación TESSERA",
            error_code="TESSERA_WORKER_ERROR",
            error_message="El servicio de creación del dataset TESSERA encontró un error inesperado." if request.task_type == "build_dataset" else "El servicio de preparación TESSERA encontró un error inesperado.",
        )
    finally:
        with _lock:
            _processes.pop(job_id, None)
        shutil.rmtree(DATA_ROOT / "tessera-scratch" / job_id, ignore_errors=True)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.on_event("startup")
def clean_interrupted_scratch() -> None:
    scratch_root = DATA_ROOT / "tessera-scratch"
    scratch_root.mkdir(parents=True, exist_ok=True)
    for child in scratch_root.iterdir():
        if child.is_dir() and len(child.name) == 32 and all(char in "0123456789abcdef" for char in child.name):
            shutil.rmtree(child, ignore_errors=True)
    for partial in DATA_ROOT.glob("projects/*/layers/.tessera_*.partial.tif"):
        partial.unlink(missing_ok=True)
    for partial in DATA_ROOT.glob("projects/*/gee/datasets/.tessera_*.csv.partial"):
        partial.unlink(missing_ok=True)


@app.post("/tasks", status_code=status.HTTP_202_ACCEPTED, dependencies=[Depends(authorize)])
def submit_task(request: TaskRequest) -> dict[str, str]:
    source, model, output = _validate_paths(request)
    with _lock:
        existing = _tasks.get(request.job_id)
        if existing is not None:
            return {"job_id": request.job_id, "status": existing["status"]}
        if any(task.get("status") in {"queued", "running", "cancelling"} for task in _tasks.values()):
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="El servicio TESSERA está procesando otra preparación.")
        _tasks[request.job_id] = {
            "job_id": request.job_id,
            "task_type": request.task_type,
            "status": "queued",
            "progress": 0.0,
            "stage": "En cola en el servicio TESSERA",
            "error_code": None,
            "error_message": None,
            "created_at": _stamp(),
            "updated_at": _stamp(),
            "cancel_requested": False,
            "output_path": str(output),
        }
        _executor.submit(_run_task, request, source, model, output)
    return {"job_id": request.job_id, "status": "queued"}


@app.get("/tasks/{job_id}", dependencies=[Depends(authorize)])
def get_task(job_id: str) -> dict[str, Any]:
    with _lock:
        task = _tasks.get(job_id)
        if task is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Tarea no encontrada")
        return {key: value for key, value in task.items() if key not in {"cancel_requested", "output_path"}}


@app.post("/tasks/{job_id}/cancel", dependencies=[Depends(authorize)])
def cancel_task(job_id: str) -> dict[str, str]:
    with _lock:
        task = _tasks.get(job_id)
        if task is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Tarea no encontrada")
        if task["status"] in {"succeeded", "failed", "cancelled"}:
            return {"job_id": job_id, "status": task["status"]}
        task["cancel_requested"] = True
        task["status"] = "cancelling"
        task["stage"] = "Cancelando preparación TESSERA"
        task["updated_at"] = _stamp()
        process = _processes.get(job_id)
        output = Path(task.get("output_path", "")) if task.get("output_path") else None
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
    if output is not None:
        _cleanup_output(output)
    shutil.rmtree(DATA_ROOT / "tessera-scratch" / job_id, ignore_errors=True)
    return {"job_id": job_id, "status": "cancelling"}
