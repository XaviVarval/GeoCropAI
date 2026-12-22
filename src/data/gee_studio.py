"""Integración segura de Google Earth Engine para GeoCrop Studio.

El módulo separa tres responsabilidades que antes estaban mezcladas en los
scripts de entrenamiento:

* resolver credenciales de entorno o de un proyecto del Studio;
* validar/inspeccionar assets GEE sin exponer secretos;
* construir un dataset CSV local y exportar un stack grande a Drive.

La ruta histórica de descarga TIFF pequeña se conserva como función interna,
pero la API pública ahora usa ``Export.image.toDrive`` para imágenes grandes.
"""

from __future__ import annotations

import contextlib
import copy
import csv
import hashlib
import io
import json
import logging
import os
import re
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

import httpx
import rasterio

logger = logging.getLogger(__name__)

from src.data.gee_common import (
    GEE_OPERATION_LOCK,
    SENTINEL2_FEATURE_CONTRACT,
    NoSentinel1ScenesError,
    NoSentinelScenesError,
    build_multitemporal_stack,
    feature_contract_band_count,
)

ASSET_ID_PATTERN = re.compile(r"^projects/[A-Za-z0-9-]+/assets/[A-Za-z0-9._/-]+$")
PROJECT_ID_PATTERN = re.compile(r"^[a-z][a-z0-9-]{4,28}[a-z0-9]$")
FEATURE_SUFFIX_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,16}$")
PROPERTY_NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]{0,63}$")
MAX_CREDENTIAL_BYTES = 128 * 1024
MAX_DOWNLOAD_BYTES = int(os.environ.get("GEOCROPAI_MAX_GEE_DOWNLOAD_BYTES", str(32 * 1024 * 1024)))
MAX_DATASET_BYTES = int(os.environ.get("GEOCROPAI_MAX_DATASET_BYTES", str(300 * 1024 * 1024)))
DOWNLOAD_TIMEOUT_SECONDS = float(os.environ.get("GEOCROPAI_GEE_DOWNLOAD_TIMEOUT", "900"))
DATASET_POLYGONS_PER_BATCH = 500
DATASET_DOWNLOAD_ATTEMPTS = 4
SOURCE_POLYGON_ID_PROPERTY = "geocrop_source_polygon_id"

class GeeStudioError(RuntimeError):
    """Error controlado de integración GEE que puede mostrarse al usuario."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


class GeeOperationCancelled(RuntimeError):
    """Señal cooperativa para detener un trabajo GEE solicitado por el usuario."""


def _contract_band_count(feature_contract: str) -> int:
    try:
        return feature_contract_band_count(feature_contract)
    except ValueError as exc:
        raise GeeStudioError("GEE_FEATURE_CONTRACT_INVALID", str(exc)) from exc


def _check_cancelled(cancel_check: Callable[[], bool] | None) -> None:
    if cancel_check is not None and cancel_check():
        raise GeeOperationCancelled("El usuario solicitó cancelar la operación GEE.")


def _download_dataset_part(samples, selectors, filename: str, part, *, downloaded_bytes: int,
                           cancel_check: Callable[[], bool] | None) -> int:
    """Retry transient download failures without appending partial responses."""
    for attempt in range(DATASET_DOWNLOAD_ATTEMPTS):
        _check_cancelled(cancel_check)
        part.seek(0)
        part.truncate(0)
        size = 0
        try:
            url = samples.getDownloadURL("csv", selectors=selectors, filename=filename)
            _check_cancelled(cancel_check)
            if not isinstance(url, str) or not url.startswith(("https://", "http://")):
                raise GeeStudioError("GEE_DOWNLOAD_URL_INVALID", "Earth Engine no entregó una URL CSV válida.")
            with httpx.stream("GET", url, follow_redirects=True, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
                response.raise_for_status()
                declared_size = int(response.headers.get("content-length") or 0)
                if downloaded_bytes + declared_size > MAX_DATASET_BYTES:
                    raise GeeStudioError("GEE_DOWNLOAD_TOO_LARGE", "El dataset supera el límite local configurado.")
                for chunk in response.iter_bytes(1024 * 1024):
                    _check_cancelled(cancel_check)
                    size += len(chunk)
                    if downloaded_bytes + size > MAX_DATASET_BYTES:
                        raise GeeStudioError("GEE_DOWNLOAD_TOO_LARGE", "El dataset supera el límite local configurado.")
                    part.write(chunk)
            return size
        except httpx.HTTPError as exc:
            retryable = isinstance(exc, httpx.TransportError) or (
                isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in {429, 500, 502, 503, 504}
            )
            if not retryable or attempt + 1 >= DATASET_DOWNLOAD_ATTEMPTS:
                raise
            logger.warning("Descarga temporalmente no disponible; reintentando lote (%s/%s)", attempt + 1, DATASET_DOWNLOAD_ATTEMPTS)
            for _ in range(2 ** (attempt + 1)):
                _check_cancelled(cancel_check)
                time.sleep(1)
    raise AssertionError("unreachable")


def _get_asset_info(ee_module, asset_id: str) -> dict:
    """Get an asset and translate the common IAM/not-found response for UI users."""
    try:
        info = ee_module.data.getAsset(asset_id)
        if not info:
            raise GeeStudioError(
                "GEE_ASSET_UNAVAILABLE",
                "Earth Engine no devolvió información del asset. Verifica el ID y que la conexión configurada tenga acceso.",
            )
        return info
    except GeeStudioError:
        raise
    except Exception as exc:
        message = str(exc).lower()
        access_failure = any(
            marker in message
            for marker in (
                "does not exist or doesn't allow this operation",
                "does not exist or does not allow this operation",
                "asset not found",
                "permission denied",
                "permissiondenied",
                "403",
                "404",
            )
        )
        if access_failure:
            raise GeeStudioError(
                "GEE_ASSET_UNAVAILABLE",
                "La conexión actual de Earth Engine no puede leer este asset. Verifica el ID y concede acceso a la cuenta Google o de servicio que esté activa en GeoCrop.",
            ) from exc
        raise


@dataclass(frozen=True)
class GeeConnection:
    project_id: str
    service_account_email: str | None
    key_path: Path | None
    source: str
    oauth_refresh_token: str | None = field(default=None, repr=False)
    oauth_client_id: str | None = None
    oauth_client_secret: str | None = field(default=None, repr=False)

    @property
    def configured(self) -> bool:
        return bool(self.project_id and (self.key_path is not None or self.source == "local_user" or self.oauth_refresh_token))


@contextlib.contextmanager
def gee_operation_lock() -> Iterator[None]:
    """Serializa operaciones GEE en el proceso, que mantiene estado global."""

    with GEE_OPERATION_LOCK:
        yield


def validate_project_id(value: str) -> str:
    project_id = str(value or "").strip()
    if not PROJECT_ID_PATTERN.fullmatch(project_id):
        raise GeeStudioError("GEE_PROJECT_INVALID", "El proyecto GCP no tiene un formato válido.")
    return project_id


def validate_asset_id(value: str) -> str:
    asset_id = str(value or "").strip()
    if re.fullmatch(r"users/[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*", asset_id):
        asset_id = f"projects/earthengine-legacy/assets/{asset_id}"
    if not ASSET_ID_PATTERN.fullmatch(asset_id):
        raise GeeStudioError(
            "GEE_ASSET_INVALID",
            "Usa el ID projects/<proyecto>/assets/<ruta> o un ID legado users/<usuario>/<ruta>.",
        )
    return asset_id


def validate_feature_suffix(value: str) -> str:
    suffix = str(value or "").strip()
    if not FEATURE_SUFFIX_PATTERN.fullmatch(suffix):
        raise GeeStudioError("GEE_FEATURE_SUFFIX_INVALID", "El sufijo de features no tiene un formato válido.")
    return suffix


def validate_property_name(value: str) -> str:
    name = str(value or "").strip()
    if not PROPERTY_NAME_PATTERN.fullmatch(name):
        raise GeeStudioError("GEE_PROPERTY_INVALID", "El nombre del campo de clase no tiene un formato válido.")
    return name


def _validate_source_id_values(values: list, *, strict_padding: bool = False) -> list[str]:
    """Reject IDs that cannot produce an unambiguous stable sample key."""
    normalized: list[str] = []
    for value in values:
        if value is None:
            raise GeeStudioError("GEE_SOURCE_ID_MISSING", "El campo ID estable contiene valores vacíos.")
        source_id = str(value).strip()
        if not source_id:
            raise GeeStudioError("GEE_SOURCE_ID_MISSING", "El campo ID estable contiene valores vacíos.")
        if strict_padding and source_id != str(value):
            raise GeeStudioError(
                "GEE_SOURCE_ID_INVALID",
                "El campo ID estable contiene espacios al inicio o al final; normalízalo antes de exportar.",
            )
        normalized.append(source_id)
    if len(set(normalized)) != len(normalized):
        raise GeeStudioError("GEE_SOURCE_ID_DUPLICATE", "El campo ID estable debe ser único después de normalizarlo.")
    return normalized


def _validate_asset_source_ids(values: list, expected_count: int, property_name: str) -> list[str]:
    if not isinstance(values, list) or len(values) != int(expected_count):
        raise GeeStudioError(
            "GEE_SOURCE_ID_MISSING",
            f"El campo ID '{property_name}' debe identificar cada uno de los {expected_count} polígonos.",
        )
    return _validate_source_id_values(values, strict_padding=True)


def _prepare_geojson_source_ids(
    source_geojson: dict,
    source_id_property: str | None = None,
) -> tuple[dict, str]:
    """Add durable source polygon IDs to a local GeoJSON collection."""
    prepared = copy.deepcopy(source_geojson)
    if prepared.get("type") == "FeatureCollection":
        features = prepared.get("features")
    elif prepared.get("type") == "Feature":
        features = [prepared]
    else:
        raise GeeStudioError("GEE_LAYER_INVALID", "La capa no contiene entidades GeoJSON válidas.")
    if not isinstance(features, list) or not features:
        raise GeeStudioError("GEE_LAYER_EMPTY", "La capa vectorial no contiene entidades para identificar.")

    property_name = validate_property_name(source_id_property) if source_id_property else None
    strategy = f"property:{property_name}" if property_name else "geometry_sha256"
    identifiers: list[str] = []
    for feature in features:
        if not isinstance(feature, dict) or not isinstance(feature.get("geometry"), dict):
            raise GeeStudioError("GEE_LAYER_INVALID", "Cada entidad necesita una geometría GeoJSON para generar su ID estable.")
        properties = feature.setdefault("properties", {})
        if not isinstance(properties, dict):
            raise GeeStudioError("GEE_LAYER_INVALID", "Las propiedades GeoJSON deben ser un objeto.")
        if property_name:
            raw_value = properties.get(property_name)
            if raw_value is None or not str(raw_value).strip():
                raise GeeStudioError("GEE_SOURCE_ID_MISSING", f"El campo ID '{property_name}' está vacío en una entidad.")
            source_id = str(raw_value).strip()
        else:
            geometry_bytes = json.dumps(
                feature["geometry"], sort_keys=True, ensure_ascii=True, separators=(",", ":"),
            ).encode("utf-8")
            source_id = f"geom_{hashlib.sha256(geometry_bytes).hexdigest()}"
        identifiers.append(source_id)
        properties[SOURCE_POLYGON_ID_PROPERTY] = source_id
    _validate_source_id_values(identifiers)
    return prepared, strategy


def _feature_collection_source(ee_module, asset_id: str | None, source_geojson: dict | None, service_account_email: str | None):
    if (asset_id is None) == (source_geojson is None):
        raise GeeStudioError("GEE_SOURCE_INVALID", "Selecciona un asset GEE o una capa vectorial, pero no ambos.")
    if asset_id is not None:
        asset_id = validate_asset_id(asset_id)
        try:
            info = _get_asset_info(ee_module, asset_id)
        except GeeStudioError as exc:
            if exc.code == "GEE_ASSET_UNAVAILABLE" and service_account_email:
                raise GeeStudioError(
                    exc.code,
                    f"{exc.message} Identidad activa: {service_account_email}.",
                ) from exc
            raise
        if str(info.get("type") or "") not in {"TABLE", "TABLE_COLLECTION"}:
            raise GeeStudioError("GEE_ASSET_NOT_VECTOR", "El asset seleccionado debe ser una FeatureCollection.")
        return ee_module.FeatureCollection(asset_id)
    if not isinstance(source_geojson, dict) or source_geojson.get("type") not in {"Feature", "FeatureCollection"}:
        raise GeeStudioError("GEE_LAYER_INVALID", "La capa cargada no contiene un GeoJSON FeatureCollection válido.")
    return ee_module.FeatureCollection(source_geojson)


def parse_service_account(raw: bytes) -> dict[str, str]:
    if len(raw) > MAX_CREDENTIAL_BYTES:
        raise GeeStudioError("GEE_CREDENTIALS_TOO_LARGE", "El archivo de credenciales supera el límite permitido.")
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GeeStudioError("GEE_CREDENTIALS_INVALID", "El archivo no es un JSON válido.") from exc
    if not isinstance(payload, dict) or payload.get("type") != "service_account":
        raise GeeStudioError("GEE_CREDENTIALS_INVALID", "Se requiere un JSON de cuenta de servicio de Google.")
    required = ("client_email", "private_key", "project_id")
    if any(not isinstance(payload.get(key), str) or not payload[key].strip() for key in required):
        raise GeeStudioError("GEE_CREDENTIALS_INVALID", "Faltan campos requeridos en la cuenta de servicio.")
    if "private_key_id" not in payload or "client_id" not in payload:
        raise GeeStudioError("GEE_CREDENTIALS_INVALID", "El JSON no parece una credencial completa de servicio.")
    return {str(key): str(value) for key, value in payload.items() if isinstance(value, (str, int, float, bool))}


def project_credentials_path(data_root: Path, project_id: int, owner_id: int | None = None) -> Path:
    base = data_root / "projects" / str(project_id) / "gee"
    return base / (str(owner_id) if owner_id is not None else "") / "service_account.json"


def save_service_account(data_root: Path, project_id: int, raw: bytes, owner_id: int | None = None) -> tuple[Path, dict[str, str], str]:
    payload = parse_service_account(raw)
    target = project_credentials_path(data_root, project_id, owner_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".json.tmp")
    try:
        temporary.write_bytes(raw)
        os.chmod(temporary, 0o600)
        temporary.replace(target)
        os.chmod(target, 0o600)
    finally:
        temporary.unlink(missing_ok=True)
    digest = hashlib.sha256(raw).hexdigest()
    return target, payload, digest


def resolve_connection(*, data_root: Path, project_id: int, metadata: dict | None = None) -> GeeConnection:
    """Resuelve la conexión del proyecto, con fallback explícito a entorno."""

    project_metadata = metadata or {}
    project_gcp_id = str(project_metadata.get("project_id") or "").strip()
    saved_path_value = str(project_metadata.get("credential_path") or "").strip()
    saved_path = Path(saved_path_value) if saved_path_value else (project_credentials_path(data_root, project_id) if metadata else None)
    if saved_path is not None and saved_path.is_file():
        email = str(project_metadata.get("service_account_email") or "").strip() or None
        if not email:
            try:
                email = str(json.loads(saved_path.read_text(encoding="utf-8")).get("client_email") or "").strip() or None
            except (OSError, json.JSONDecodeError):
                email = None
        if project_gcp_id:
            validate_project_id(project_gcp_id)
        return GeeConnection(project_gcp_id or str(os.environ.get("GEE_PROJECT_ID") or "").strip(), email, saved_path, "project")

    key_path_value = str(os.environ.get("GEE_SERVICE_ACCOUNT_KEY_PATH") or "").strip()
    email = str(os.environ.get("GEE_SERVICE_ACCOUNT_EMAIL") or "").strip() or None
    env_project = project_gcp_id or str(os.environ.get("GEE_PROJECT_ID") or "").strip()
    if key_path_value:
        key_path = Path(key_path_value)
        if key_path.is_file():
            try:
                payload = json.loads(key_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                payload = {}
            resolved_email = email or str(payload.get("client_email") or "").strip() or None
            resolved_project = env_project or str(payload.get("project_id") or "").strip()
            if resolved_email and resolved_project:
                return GeeConnection(validate_project_id(resolved_project), resolved_email, key_path, "environment")
    if env_project:
        return GeeConnection(validate_project_id(env_project), email, None, "local_user")
    return GeeConnection("", email, None, "unconfigured")


def initialize(connection: GeeConnection) -> None:
    if not connection.project_id:
        raise GeeStudioError("GEE_NOT_CONFIGURED", "Configura un proyecto de Google Earth Engine primero.")
    try:
        import ee

        if connection.oauth_refresh_token:
            from google.oauth2.credentials import Credentials as GoogleCredentials

            credentials = GoogleCredentials(
                token=None,
                refresh_token=connection.oauth_refresh_token,
                token_uri="https://oauth2.googleapis.com/token",
                client_id=connection.oauth_client_id or os.environ.get("GEE_OAUTH_CLIENT_ID"),
                client_secret=connection.oauth_client_secret or os.environ.get("GEE_OAUTH_CLIENT_SECRET"),
                scopes=["https://www.googleapis.com/auth/earthengine", "https://www.googleapis.com/auth/drive"],
            )
            ee.Initialize(credentials, project=connection.project_id)
        elif connection.key_path and connection.service_account_email:
            credentials = ee.ServiceAccountCredentials(connection.service_account_email, str(connection.key_path))
            ee.Initialize(credentials, project=connection.project_id)
        else:
            ee.Initialize(project=connection.project_id)
    except GeeStudioError:
        raise
    except Exception as exc:
        raise GeeStudioError("GEE_INITIALIZATION_FAILED", "No se pudo inicializar Google Earth Engine.") from exc


def export_prediction_stack_to_drive(
    connection: GeeConnection,
    *,
    asset_id: str | None,
    source_geojson: dict | None,
    reference_year: int,
    export_mode: str = "automatic",
    file_name_prefix: str,
    on_task_created,
    buffer_m: int = 1000,
    cancel_check: Callable[[], bool] | None = None,
    feature_contract: str = SENTINEL2_FEATURE_CONTRACT,
    feature_suffix: str = "23",
    cloud_filter: float = 30,
    scale: int = 10,
) -> str:
    """Encola el composite del perfil elegido en el Drive del usuario OAuth.

    Para comparar con CSV deben coincidir sufijo, nubes y escala; no se fija
    CRS ni transformación, por lo que la alineación no está garantizada.
    """

    if connection.source != "user_oauth" or not connection.oauth_refresh_token:
        raise GeeStudioError("GEE_DRIVE_AUTH_REQUIRED", "Conecta tu cuenta Google para exportar al Drive personal.")
    if not 2015 <= int(reference_year) <= 2100:
        raise GeeStudioError("GEE_YEAR_INVALID", "El año de referencia está fuera de rango.")
    if export_mode not in {"automatic", "single_file"}:
        raise GeeStudioError("GEE_EXPORT_MODE_INVALID", "La modalidad de exportación no es válida.")
    if not 0 <= int(buffer_m) <= 10000:
        raise GeeStudioError("GEE_BUFFER_INVALID", "El buffer debe estar entre 0 y 10.000 metros.")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", file_name_prefix):
        raise GeeStudioError("GEE_EXPORT_NAME_INVALID", "El nombre de la exportación no es válido.")
    feature_suffix = validate_feature_suffix(feature_suffix)
    expected_count = _contract_band_count(feature_contract)
    with gee_operation_lock():
        _check_cancelled(cancel_check)
        initialize(connection)
        try:
            import ee

            _check_cancelled(cancel_check)
            collection = _feature_collection_source(ee, asset_id, source_geojson, None)
            geometry = collection.geometry()
            # Mantiene los 1 km históricos por defecto; 0 m conserva el AOI exacto.
            aoi = geometry.buffer(int(buffer_m)) if int(buffer_m) else geometry
            stack, feature_names = build_multitemporal_stack(
                aoi, int(reference_year), feature_suffix=feature_suffix, max_cloud_pct=float(cloud_filter),
                feature_contract=feature_contract,
            )
            if len(feature_names) != expected_count:
                raise GeeStudioError("GEE_STACK_INVALID", f"El composite tiene {len(feature_names)} bandas; se esperaban {expected_count}.")
            nodata_value = -9999
            export_options = {"formatOptions": {"noData": nodata_value}}
            if export_mode == "single_file":
                # Pide un COG de una tesela hasta el límite de dimensiones de GEE.
                # Earth Engine aún puede fallar o dividirlo si excede sus límites.
                export_options = {
                    "fileDimensions": 131072,
                    "formatOptions": {"cloudOptimized": True, "noData": nodata_value},
                }
            task = ee.batch.Export.image.toDrive(
                image=stack.unmask(nodata_value, sameFootprint=False).toFloat(),
                description=file_name_prefix,
                folder="EarthEngine",
                fileNamePrefix=file_name_prefix,
                region=aoi,
                scale=int(scale),
                maxPixels=1e13,
                fileFormat="GeoTIFF",
                **export_options,
            )
            _check_cancelled(cancel_check)
            # earthengine-api 1.7.x no asigna Task.id hasta start(). El caller
            # guarda antes una descripción única para recuperar una caída aquí.
            task.start()
            task_id = str(task.id or "").strip()
            if not task_id:
                raise GeeStudioError("GEE_TASK_ID_MISSING", "Earth Engine no entregó un ID de tarea para seguir la exportación.")
            on_task_created(task_id)
            if cancel_check is not None and cancel_check():
                task.cancel()
                raise GeeOperationCancelled("El usuario solicitó cancelar la operación GEE.")
            return task_id
        except GeeOperationCancelled:
            raise
        except GeeStudioError:
            raise
        except NoSentinel1ScenesError as exc:
            raise GeeStudioError("GEE_NO_SENTINEL1_SCENES", str(exc)) from exc
        except NoSentinelScenesError as exc:
            raise GeeStudioError("GEE_NO_SENTINEL_SCENES", str(exc)) from exc
        except Exception as exc:
            raise GeeStudioError("GEE_DRIVE_EXPORT_FAILED", "Earth Engine no pudo iniciar la exportación. Revisa permisos, geometría y cuota.") from exc


def find_drive_task_by_description(connection: GeeConnection, description: str) -> str | None:
    """Recupera una tarea enviada antes de que la API guardara su ID."""

    if connection.source != "user_oauth" or not connection.oauth_refresh_token:
        raise GeeStudioError("GEE_DRIVE_AUTH_REQUIRED", "La conexión Google del dueño ya no está disponible.")
    with gee_operation_lock():
        initialize(connection)
        try:
            import ee

            for operation in ee.data.listOperations():
                if (operation.get("metadata") or {}).get("description") == description:
                    name = str(operation.get("name") or "")
                    return name.rsplit("operations/", 1)[-1] if name else None
            return None
        except Exception as exc:
            raise GeeStudioError("GEE_TASK_LOOKUP_FAILED", "No se pudo buscar la tarea en Earth Engine.") from exc


def drive_task_status(connection: GeeConnection, task_id: str) -> dict:
    if connection.source != "user_oauth" or not connection.oauth_refresh_token:
        raise GeeStudioError("GEE_DRIVE_AUTH_REQUIRED", "La conexión Google del dueño ya no está disponible.")
    with gee_operation_lock():
        initialize(connection)
        try:
            import ee

            results = ee.data.getTaskStatus([task_id])
            if not results or not isinstance(results[0], dict):
                raise GeeStudioError("GEE_TASK_UNAVAILABLE", "Earth Engine no encontró la tarea remota.")
            return results[0]
        except GeeStudioError:
            raise
        except Exception as exc:
            raise GeeStudioError("GEE_TASK_STATUS_FAILED", "No se pudo consultar el estado de la tarea en Earth Engine.") from exc


def cancel_drive_task(connection: GeeConnection, task_id: str) -> str:
    """Solicita cancelar una tarea de exportación y devuelve su estado remoto."""

    if connection.source != "user_oauth" or not connection.oauth_refresh_token:
        raise GeeStudioError("GEE_DRIVE_AUTH_REQUIRED", "La conexión Google del dueño ya no está disponible.")
    with gee_operation_lock():
        initialize(connection)
        try:
            import ee

            results = ee.data.getTaskStatus([task_id])
            if not results or not isinstance(results[0], dict):
                raise GeeStudioError("GEE_TASK_UNAVAILABLE", "Earth Engine no encontró la tarea remota para cancelarla.")
            remote_state = str(results[0].get("state") or "UNKNOWN").upper()
            if remote_state in {"READY", "PENDING", "RUNNING"}:
                operation = next(
                    (
                        item
                        for item in ee.data.listOperations()
                        if str(item.get("name") or "").rsplit("/", 1)[-1] == task_id
                    ),
                    None,
                )
                operation_name = str((operation or {}).get("name") or "").strip()
                if not operation_name:
                    raise GeeStudioError(
                        "GEE_TASK_UNAVAILABLE",
                        "Earth Engine encontró la tarea, pero no entregó el nombre de operación necesario para cancelarla.",
                    )
                # earthengine-api cancels using the server-assigned operation name.
                ee.data.cancelOperation(operation_name)
                return "CANCEL_REQUESTED"
            return remote_state
        except GeeStudioError:
            raise
        except Exception as exc:
            raise GeeStudioError("GEE_TASK_CANCEL_FAILED", "Earth Engine no pudo confirmar la cancelación de la exportación.") from exc


def test_connection(connection: GeeConnection) -> dict[str, str | None]:
    with gee_operation_lock():
        initialize(connection)
        try:
            import ee

            ee.Number(1).getInfo()
        except Exception as exc:
            raise GeeStudioError("GEE_CONNECTION_FAILED", "Las credenciales no permiten consultar Earth Engine.") from exc
    return {
        "status": "connected",
        "project_id": connection.project_id,
        "source": connection.source,
        "service_account_email": connection.service_account_email,
    }


def _bounds_from_geojson(payload: object) -> list[float] | None:
    coordinates: list[tuple[float, float]] = []

    def visit(value: object):
        if isinstance(value, (list, tuple)):
            if len(value) >= 2 and all(isinstance(item, (int, float)) for item in value[:2]):
                coordinates.append((float(value[0]), float(value[1])))
            else:
                for child in value:
                    visit(child)

    if isinstance(payload, dict):
        visit(payload.get("coordinates"))
    if not coordinates:
        return None
    xs, ys = zip(*coordinates)
    return [min(xs), min(ys), max(xs), max(ys)]


def inspect_asset(connection: GeeConnection, asset_id: str) -> dict:
    asset_id = validate_asset_id(asset_id)
    with gee_operation_lock():
        initialize(connection)
        try:
            import ee

            info = _get_asset_info(ee, asset_id)
            asset_type = str(info.get("type") or "UNKNOWN")
            result = {
                "asset_id": asset_id,
                "type": asset_type,
                "title": str(info.get("id") or asset_id).split("/")[-1],
                "feature_count": None,
                "band_names": [],
                "bounds": None,
            }
            if asset_type in {"TABLE", "TABLE_COLLECTION"}:
                collection = ee.FeatureCollection(asset_id)
                result["feature_count"] = int(collection.size().getInfo())
                result["bounds"] = _bounds_from_geojson(collection.geometry().bounds(1).getInfo())
            elif asset_type == "IMAGE":
                image_info = ee.Image(asset_id).getInfo() or {}
                result["band_names"] = [str(item.get("id")) for item in image_info.get("bands", []) if isinstance(item, dict) and item.get("id")]
                result["bounds"] = _bounds_from_geojson(ee.Image(asset_id).geometry().bounds(1).getInfo())
            return result
        except GeeStudioError as exc:
            if exc.code == "GEE_ASSET_UNAVAILABLE" and connection.service_account_email:
                raise GeeStudioError(
                    exc.code,
                    f"{exc.message} Identidad activa: {connection.service_account_email}.",
                ) from exc
            raise
        except Exception as exc:
            raise GeeStudioError("GEE_ASSET_UNAVAILABLE", "No se pudo consultar el asset GEE indicado.") from exc


def download_prediction_stack(
    connection: GeeConnection,
    *,
    asset_id: str | None,
    source_geojson: dict | None = None,
    source_layer_id: int | None = None,
    reference_year: int,
    feature_suffix: str,
    cloud_filter: float,
    scale: int,
    output_path: Path,
) -> dict:
    """Construye 50 features y descarga un GeoTIFF compatible con el predictor."""

    if asset_id is not None:
        asset_id = validate_asset_id(asset_id)
    feature_suffix = validate_feature_suffix(feature_suffix)
    if not 2015 <= int(reference_year) <= 2100:
        raise GeeStudioError("GEE_YEAR_INVALID", "El año de referencia está fuera de rango.")
    with gee_operation_lock():
        initialize(connection)
        try:
            import ee

            collection = _feature_collection_source(ee, asset_id, source_geojson, connection.service_account_email)
            aoi = collection.geometry()
            stack, feature_names = build_multitemporal_stack(
                aoi,
                int(reference_year),
                feature_suffix=feature_suffix,
                max_cloud_pct=float(cloud_filter),
            )
            if len(feature_names) != 50:
                raise GeeStudioError("GEE_STACK_INVALID", f"El stack generado tiene {len(feature_names)} bandas; se esperaban 50.")
            # Earth Engine's download endpoint can materialize masked pixels
            # as ordinary numeric cells. Preserve an explicit sentinel so the
            # prediction reader can exclude cloud/NoData areas even when GDAL
            # does not expose a dataset mask for them.
            export_stack = stack.unmask(-9999, sameFootprint=False)
            url = export_stack.getDownloadURL({
                "name": output_path.stem,
                "bands": feature_names,
                "region": aoi,
                "scale": int(scale),
                "format": "GEO_TIFF",
                "filePerBand": False,
            })
            if isinstance(url, dict):
                url = url.get("url")
            if not isinstance(url, str) or not url.startswith(("https://", "http://")):
                raise GeeStudioError("GEE_DOWNLOAD_URL_INVALID", "Earth Engine no entregó una URL de descarga válida.")
            output_path.parent.mkdir(parents=True, exist_ok=True)
            size = 0
            with httpx.stream("GET", url, follow_redirects=True, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
                response.raise_for_status()
                declared_size = int(response.headers.get("content-length") or 0)
                if declared_size > MAX_DOWNLOAD_BYTES:
                    raise GeeStudioError("GEE_DOWNLOAD_TOO_LARGE", "La descarga supera el límite local configurado.")
                with output_path.open("wb") as target:
                    for chunk in response.iter_bytes(1024 * 1024):
                        size += len(chunk)
                        if size > MAX_DOWNLOAD_BYTES:
                            raise GeeStudioError("GEE_DOWNLOAD_TOO_LARGE", "La descarga supera el límite local configurado.")
                        target.write(chunk)
            with rasterio.open(output_path, "r+") as dataset:
                if dataset.count != len(feature_names):
                    raise GeeStudioError("GEE_STACK_BAND_COUNT", "El GeoTIFF descargado no contiene las 50 bandas esperadas.")
                dataset.nodata = -9999.0
                for index, name in enumerate(feature_names, start=1):
                    dataset.set_band_description(index, name)
                bounds = [float(value) for value in dataset.bounds]
                crs = dataset.crs.to_string() if dataset.crs else None
                width = int(dataset.width)
                height = int(dataset.height)
            return {
                "path": output_path,
                "size_bytes": size,
                "feature_names": feature_names,
                "metadata": {
                    "source": "google-earth-engine",
                    "gee_asset_id": asset_id,
                    "gee_source_layer_id": source_layer_id,
                    "gee_project_id": connection.project_id,
                    "date_reference_year": int(reference_year),
                    "feature_suffix": feature_suffix,
                    "cloud_filter_percent": float(cloud_filter),
                    "scale_meters": int(scale),
                    "download_mode": "getDownloadURL",
                    "count": len(feature_names),
                    "width": width,
                    "height": height,
                    "crs": crs,
                    "bounds": bounds,
                    "bands": feature_names,
                },
            }
        except GeeStudioError:
            output_path.unlink(missing_ok=True)
            raise
        except NoSentinelScenesError as exc:
            output_path.unlink(missing_ok=True)
            raise GeeStudioError("GEE_NO_SENTINEL_SCENES", str(exc)) from exc
        except httpx.HTTPError as exc:
            output_path.unlink(missing_ok=True)
            raise GeeStudioError("GEE_DOWNLOAD_FAILED", "No se pudo descargar el GeoTIFF desde Earth Engine.") from exc
        except Exception as exc:
            output_path.unlink(missing_ok=True)
            raise GeeStudioError("GEE_STACK_FAILED", "No se pudo construir el stack multitemporal en Earth Engine.") from exc


def download_training_dataset(
    connection: GeeConnection,
    *,
    asset_id: str | None,
    source_geojson: dict | None = None,
    source_layer_id: int | None = None,
    reference_year: int,
    feature_suffix: str,
    cloud_filter: float,
    scale: int,
    points_per_feature: int,
    label_property: str = "ESPECIE",
    positive_label: str = "CEREZO",
    output_path: Path,
    cancel_check: Callable[[], bool] | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    feature_contract: str = SENTINEL2_FEATURE_CONTRACT,
    include_spatial_metadata: bool = False,
    source_id_property: str | None = None,
) -> dict:
    """Muestrea un CSV; la escala no fija el CRS ni la cuadrícula del raster Drive."""

    if asset_id is not None:
        asset_id = validate_asset_id(asset_id)
    feature_suffix = validate_feature_suffix(feature_suffix)
    label_property = validate_property_name(label_property)
    positive_label = str(positive_label or "").strip()
    if not positive_label:
        raise GeeStudioError("GEE_LABEL_INVALID", "Indica el valor que identifica la clase positiva.")
    if not 2015 <= int(reference_year) <= 2100:
        raise GeeStudioError("GEE_YEAR_INVALID", "El año de referencia está fuera de rango.")
    expected_count = _contract_band_count(feature_contract)
    include_spatial_metadata = bool(include_spatial_metadata)
    source_id_property = validate_property_name(source_id_property) if source_id_property else None
    source_id_strategy = "not_included"
    if include_spatial_metadata and source_geojson is not None:
        source_geojson, source_id_strategy = _prepare_geojson_source_ids(source_geojson, source_id_property)
    with gee_operation_lock():
        _check_cancelled(cancel_check)
        initialize(connection)
        try:
            import ee

            _check_cancelled(cancel_check)
            collection = _feature_collection_source(ee, asset_id, source_geojson, connection.service_account_email)
            if source_geojson is not None:
                features = source_geojson.get("features", []) if source_geojson.get("type") == "FeatureCollection" else [source_geojson]
                if any(not isinstance(feature.get("properties"), dict) or feature["properties"].get(label_property) is None for feature in features):
                    raise GeeStudioError(
                        "GEE_LABEL_PROPERTY_MISSING",
                        f"El campo '{label_property}' falta o está vacío en una o más entidades del shapefile.",
                    )
            source_count = collection.size()
            source_count_value = int(source_count.getInfo() or 0)
            if not source_count_value:
                raise GeeStudioError("GEE_LAYER_EMPTY", "La capa vectorial no contiene entidades para muestrear.")
            if include_spatial_metadata and asset_id is not None:
                if source_id_property:
                    first_properties = ee.Feature(collection.first()).propertyNames()
                    if not first_properties.contains(source_id_property).getInfo():
                        raise GeeStudioError(
                            "GEE_SOURCE_ID_MISSING",
                            f"El asset no contiene el campo ID '{source_id_property}'.",
                        )
                    source_id_values = collection.aggregate_array(source_id_property).getInfo() or []
                    _validate_asset_source_ids(source_id_values, source_count_value, source_id_property)
                    source_id_strategy = f"property:{source_id_property}"
                else:
                    source_id_values = collection.aggregate_array("system:index").getInfo() or []
                    _validate_asset_source_ids(source_id_values, source_count_value, "system:index")
                    source_id_strategy = "earth_engine_system_index"
            _check_cancelled(cancel_check)
            if not ee.Feature(collection.first()).propertyNames().contains(label_property).getInfo():
                raise GeeStudioError(
                    "GEE_LABEL_PROPERTY_MISSING",
                    f"La capa no tiene el campo '{label_property}'. Indica un campo existente para crear el dataset.",
                )
            _check_cancelled(cancel_check)
            labeled_count = int(collection.filter(ee.Filter.notNull([label_property])).size().getInfo() or 0)
            if labeled_count != source_count_value:
                raise GeeStudioError(
                    "GEE_LABEL_PROPERTY_MISSING",
                    f"El campo '{label_property}' está vacío en {source_count_value - labeled_count} entidad(es). Corrige las etiquetas antes de generar el dataset.",
                )
            source_polygon_label_counts = collection.aggregate_histogram(label_property).getInfo() or {}
            source_polygon_label_counts = {
                str(label): int(count) for label, count in source_polygon_label_counts.items()
            }
            if positive_label not in source_polygon_label_counts:
                available_labels = ", ".join(sorted(source_polygon_label_counts)[:12]) or "ninguna"
                raise GeeStudioError(
                    "GEE_POSITIVE_LABEL_NOT_FOUND",
                    f"No se encontró la etiqueta positiva exacta '{positive_label}' en '{label_property}'. Etiquetas disponibles: {available_labels}.",
                )
            source_features = collection.toList(source_count)

            def set_class(index):
                feature = ee.Feature(source_features.get(index))
                original_label = ee.String(feature.get(label_property))
                clase = ee.Algorithms.If(original_label.compareTo(positive_label).eq(0), 1, 0)
                tagged = (
                    feature
                    .set("clase", clase)
                    .set("especie_original", original_label)
                    .set("polygon_id", ee.Number(index))
                )
                if include_spatial_metadata:
                    if source_geojson is not None:
                        source_id = feature.get(SOURCE_POLYGON_ID_PROPERTY)
                    elif source_id_property:
                        source_id = feature.get(source_id_property)
                    else:
                        source_id = feature.id()
                    tagged = tagged.set("source_polygon_id", ee.String(source_id))
                return tagged

            def random_points(feature):
                points = ee.FeatureCollection.randomPoints(
                    region=feature.geometry(),
                    points=int(points_per_feature),
                    seed=42,
                )

                def attach_properties(point):
                    copied = ee.Feature(point).copyProperties(
                        feature,
                        ["clase", "especie_original", "polygon_id"]
                        + (["source_polygon_id"] if include_spatial_metadata else []),
                    )
                    if not include_spatial_metadata:
                        return copied
                    coordinates = copied.geometry().transform("EPSG:4326", 1).coordinates()
                    longitude = ee.Number(coordinates.get(0))
                    latitude = ee.Number(coordinates.get(1))
                    stable_sample_id = (
                        ee.String(feature.get("source_polygon_id"))
                        .cat("|").cat(longitude.format("%.10f"))
                        .cat("|").cat(latitude.format("%.10f"))
                    )
                    return copied.set({
                        "sample_id": stable_sample_id,
                        "longitude": longitude,
                        "latitude": latitude,
                    })

                return points.map(attach_properties)

            output_path.parent.mkdir(parents=True, exist_ok=True)
            batch_count = (source_count_value + DATASET_POLYGONS_PER_BATCH - 1) // DATASET_POLYGONS_PER_BATCH
            feature_names = []
            first_header = None
            downloaded_bytes = 0
            with output_path.open("w", encoding="utf-8", newline="") as target:
                writer = csv.writer(target)
                for batch in range(batch_count):
                    _check_cancelled(cancel_check)
                    start = batch * DATASET_POLYGONS_PER_BATCH
                    stop = min(source_count_value, start + DATASET_POLYGONS_PER_BATCH) - 1
                    # Use indices in the original collection, not batch-relative IDs.
                    labeled = ee.FeatureCollection(ee.List.sequence(start, stop).map(set_class))
                    aoi = collection.bounds(100) if batch_count == 1 else labeled.bounds(100)
                    stack, batch_features = build_multitemporal_stack(
                        aoi, int(reference_year), feature_suffix=feature_suffix,
                        max_cloud_pct=float(cloud_filter), feature_contract=feature_contract,
                    )
                    if len(batch_features) != expected_count:
                        raise GeeStudioError("GEE_STACK_INVALID", f"El stack generado tiene {len(batch_features)} bandas; se esperaban {expected_count}.")
                    if feature_names and batch_features != feature_names:
                        raise GeeStudioError("GEE_STACK_INVALID", "Las bandas generadas cambiaron entre lotes.")
                    feature_names = batch_features
                    points = labeled.map(random_points).flatten()
                    sample_properties = ["clase", "especie_original", "polygon_id"]
                    if include_spatial_metadata:
                        sample_properties.extend(["source_polygon_id", "sample_id", "longitude", "latitude"])
                    samples = stack.sampleRegions(collection=points,
                        properties=sample_properties, scale=int(scale),
                        geometries=False, tileScale=8)
                    selectors = feature_names + sample_properties
                    _check_cancelled(cancel_check)
                    if progress_callback is not None:
                        progress_callback(batch, batch_count)
                    with tempfile.TemporaryFile(mode="w+b") as part:
                        downloaded_bytes += _download_dataset_part(samples, selectors, output_path.stem, part,
                                                                   downloaded_bytes=downloaded_bytes,
                                                                   cancel_check=cancel_check)
                        part.seek(0)
                        with io.TextIOWrapper(part, encoding="utf-8-sig", newline="") as text_part:
                            reader = csv.reader(text_part)
                            header = next(reader, None)
                            if not header or (first_header is not None and header != first_header):
                                raise GeeStudioError("GEE_DATASET_COLUMNS_MISMATCH", "Los lotes CSV no tienen las mismas columnas; no se guardó un dataset incompleto.")
                            if first_header is None:
                                first_header = header
                                writer.writerow(header)
                            for row in reader:
                                writer.writerow(row)
                    _check_cancelled(cancel_check)
                    target.flush()
                    if output_path.stat().st_size > MAX_DATASET_BYTES:
                        raise GeeStudioError("GEE_DOWNLOAD_TOO_LARGE", "El dataset supera el límite local configurado.")
                    if progress_callback is not None:
                        progress_callback(batch + 1, batch_count)
            size = output_path.stat().st_size
            return {
                "path": output_path,
                "size_bytes": size,
                "feature_names": feature_names,
                "metadata": {
                    "source": "google-earth-engine",
                    "gee_asset_id": asset_id,
                    "gee_source_layer_id": source_layer_id,
                    "gee_project_id": connection.project_id,
                    "date_reference_year": int(reference_year),
                    "feature_suffix": feature_suffix,
                    "feature_contract": feature_contract,
                    "cloud_filter_percent": float(cloud_filter),
                    "scale_meters": int(scale),
                    "points_per_feature": int(points_per_feature),
                    "random_seed": 42,
                    "include_spatial_metadata": include_spatial_metadata,
                    "source_id_property": source_id_property,
                    "source_id_strategy": source_id_strategy,
                    "sample_id_coordinate_crs": "EPSG:4326" if include_spatial_metadata else None,
                    "sample_id_coordinate_precision": 10 if include_spatial_metadata else None,
                    "label_property": label_property,
                    "positive_label": positive_label,
                    "source_polygon_label_counts": source_polygon_label_counts,
                    "target_column": "clase",
                    "feature_count": len(feature_names),
                    "feature_names": feature_names,
                    "batch_count": batch_count,
                },
            }
        except GeeOperationCancelled:
            output_path.unlink(missing_ok=True)
            raise
        except GeeStudioError:
            output_path.unlink(missing_ok=True)
            raise
        except NoSentinel1ScenesError as exc:
            output_path.unlink(missing_ok=True)
            raise GeeStudioError("GEE_NO_SENTINEL1_SCENES", str(exc)) from exc
        except NoSentinelScenesError as exc:
            output_path.unlink(missing_ok=True)
            raise GeeStudioError("GEE_NO_SENTINEL_SCENES", str(exc)) from exc
        except httpx.HTTPError as exc:
            output_path.unlink(missing_ok=True)
            logger.error("Error al descargar dataset GEE (%s): %s", type(exc).__name__, re.sub(r"https?://\S+", "[URL omitida]", str(exc))[:600])
            raise GeeStudioError("GEE_DOWNLOAD_FAILED", "No se pudo descargar el dataset desde Earth Engine.") from exc
        except Exception as exc:
            output_path.unlink(missing_ok=True)
            logger.error("Error al construir dataset GEE (%s): %s", type(exc).__name__, re.sub(r"https?://\S+", "[URL omitida]", str(exc))[:600])
            if type(exc).__name__ == "EEException" and "computation timed out" in str(exc).lower():
                raise GeeStudioError(
                    "GEE_COMPUTATION_TIMEOUT",
                    "Earth Engine agotó el tiempo disponible para esta descarga interactiva. "
                    "El asset o el cálculo pueden ser demasiado grandes; prueba con un área menor. "
                    "Reducir los puntos por polígono no siempre resuelve este límite.",
                ) from exc
            raise GeeStudioError("GEE_DATASET_FAILED", "No se pudo construir el dataset en Earth Engine.") from exc
