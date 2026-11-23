"""Networkless, resource-limited converter for trusted GeoCropAI pickle models.

The supervisor never deserializes a pickle. It copies each upload to a private
tmpfs directory and runs the existing portable exporter as an unprivileged
child. The container has no network, credentials, application data, or model
storage mounted. It handles one conversion per container lifetime so detached
child processes are removed when Docker restarts the worker.
"""

from __future__ import annotations

import json
import os
import re
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

QUEUE_ROOT = Path(os.environ.get("GEOCROPAI_MODEL_IMPORT_QUEUE_DIR", "/app/model_import_queue"))
API_UID = 1000
API_GID = 1000
RUNNER_UID = 1001
RUNNER_GID = 1001
MAX_OUTPUT_BYTES = 320 * 1024 * 1024
CONVERSION_TIMEOUT_SECONDS = 180
JOB_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")


def _write_status(job_dir: Path, state: str, *, message: str | None = None, size_bytes: int | None = None) -> None:
    payload: dict[str, Any] = {"state": state}
    if message:
        payload["message"] = message[:240]
    if size_bytes is not None:
        payload["size_bytes"] = int(size_bytes)
    temporary = job_dir / ".status.tmp"
    temporary.write_text(json.dumps(payload), encoding="utf-8")
    os.chmod(temporary, 0o600)
    os.chown(temporary, API_UID, API_GID)
    os.replace(temporary, job_dir / "status.json")


def _drop_to_runner() -> None:
    os.setgroups([])
    os.setgid(RUNNER_GID)
    os.setuid(RUNNER_UID)
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CPU, (165, 180))
    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_OUTPUT_BYTES + 32 * 1024 * 1024,) * 2)
    resource.setrlimit(resource.RLIMIT_NOFILE, (128, 128))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _read_request(job_dir: Path) -> dict[str, Any]:
    request_path = job_dir / "request.json"
    if request_path.is_symlink() or not request_path.is_file():
        raise ValueError("Solicitud inválida")
    request = json.loads(request_path.read_text(encoding="utf-8"))
    if not isinstance(request, dict):
        raise ValueError("Solicitud inválida")
    display_name = request.get("display_name")
    if not isinstance(display_name, str) or not display_name.strip():
        raise ValueError("Nombre de modelo inválido")
    return {"display_name": display_name.strip()[:180]}


def _convert_job(job_dir: Path) -> None:
    source = job_dir / "model.pkl"
    if source.is_symlink() or not source.is_file():
        _write_status(job_dir, "failed", message="No se encontró el archivo .pkl de la solicitud.")
        return

    try:
        request = _read_request(job_dir)
        _write_status(job_dir, "processing")
        with tempfile.TemporaryDirectory(prefix="geocrop-model-", dir="/tmp") as directory:
            work_dir = Path(directory)
            os.chmod(work_dir, 0o700)
            os.chown(work_dir, RUNNER_UID, RUNNER_GID)
            model_path = work_dir / "model.pkl"
            portable_path = work_dir / "model.zip"
            shutil.copyfile(source, model_path)
            os.chmod(model_path, 0o400)
            os.chown(model_path, RUNNER_UID, RUNNER_GID)

            command = [
                sys.executable,
                "/app/scripts/export_portable_model.py",
                "--model",
                str(model_path),
                "--name",
                request["display_name"],
                "--output",
                str(portable_path),
            ]
            environment = {
                "PATH": "/usr/local/bin:/usr/bin:/bin",
                "PYTHONPATH": "/app",
                "PYTHONDONTWRITEBYTECODE": "1",
                "HOME": str(work_dir),
                "TMPDIR": str(work_dir),
            }
            process = subprocess.Popen(
                command,
                cwd=work_dir,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
                start_new_session=True,
                preexec_fn=_drop_to_runner,
            )
            try:
                return_code = process.wait(timeout=CONVERSION_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
                _write_status(job_dir, "failed", message="La conversión superó el límite de tiempo de 180 segundos.")
                return

            # The worker exits after this job; Docker then stops any child
            # process the converter may have detached from its process group.
            if return_code != 0 or portable_path.is_symlink() or not portable_path.is_file():
                _write_status(
                    job_dir,
                    "failed",
                    message="Modelo incompatible o metadatos insuficientes: declare el perfil de bandas, clases y nombres para modelos multiclase.",
                )
                return
            size_bytes = portable_path.stat().st_size
            if size_bytes <= 0 or size_bytes > MAX_OUTPUT_BYTES:
                _write_status(job_dir, "failed", message="El modelo convertido supera el límite permitido.")
                return

            staged_output = job_dir / ".converted.tmp"
            shutil.copyfile(portable_path, staged_output)
            os.chmod(staged_output, 0o600)
            os.chown(staged_output, API_UID, API_GID)
            os.replace(staged_output, job_dir / "converted.zip")
            _write_status(job_dir, "succeeded", size_bytes=size_bytes)
    except Exception:
        # Do not return exception text or pickle-controlled strings to the API.
        try:
            _write_status(job_dir, "failed", message="No se pudo convertir el modelo .pkl.")
        except OSError:
            pass


def _safe_job_dirs() -> list[Path]:
    try:
        candidates = list(QUEUE_ROOT.iterdir())
    except OSError:
        return []
    return sorted(
        (
            path for path in candidates
            if JOB_ID_PATTERN.fullmatch(path.name) and not path.is_symlink() and path.is_dir()
        ),
        key=lambda path: path.name,
    )


def main() -> None:
    if os.geteuid() != 0:
        raise RuntimeError("El supervisor aislado requiere privilegios mínimos de cambio de UID.")
    QUEUE_ROOT.mkdir(parents=True, exist_ok=True)
    os.chown(QUEUE_ROOT, API_UID, API_GID)

    while True:
        for job_dir in _safe_job_dirs():
            status_path = job_dir / "status.json"
            try:
                status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() and not status_path.is_symlink() else {}
            except (OSError, json.JSONDecodeError):
                status = {}
            state = status.get("state") if isinstance(status, dict) else None
            if state == "processing":
                _write_status(job_dir, "failed", message="La conversión se interrumpió y debe volver a intentarse.")
            elif state == "queued":
                _convert_job(job_dir)
                # Exit after one conversion. Compose restarts this isolated
                # service, killing any detached child processes from the job.
                return
        time.sleep(0.5)


if __name__ == "__main__":
    main()
