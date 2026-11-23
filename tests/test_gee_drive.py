"""Contrato de autorización Google y exportación batch sin llamadas reales a GEE."""

from __future__ import annotations

import sys
import asyncio
import hashlib
import json
from datetime import datetime, timedelta, timezone
from types import ModuleType
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import pytest
from cryptography.fernet import Fernet

from src.data import gee_common, gee_oauth, gee_studio
from src.api.routes import studio as studio_routes
from src.api.v1_schemas import GeeDriveCompleteRequest
from fastapi import HTTPException


@pytest.fixture
def oauth_env(monkeypatch):
    monkeypatch.setenv("GEE_OAUTH_CLIENT_ID", "client-id.apps.googleusercontent.com")
    monkeypatch.setenv("GEE_OAUTH_CLIENT_SECRET", "server-only-secret")
    monkeypatch.setenv("GEE_OAUTH_REDIRECT_URI", "http://localhost:3000/")
    monkeypatch.setenv("GEE_OAUTH_TOKEN_KEY", Fernet.generate_key().decode())


def test_oauth_authorization_uses_pkce_state_offline_and_drive_scope(oauth_env):
    state, verifier, url = gee_oauth.new_authorization("cerezos-503113")
    query = parse_qs(urlparse(url).query)
    assert len(state) >= 32
    assert len(verifier) >= 43
    assert query["access_type"] == ["offline"]
    assert query["prompt"] == ["consent select_account"]
    assert query["code_challenge_method"] == ["S256"]
    assert "https://www.googleapis.com/auth/earthengine" in query["scope"][0]
    assert "https://www.googleapis.com/auth/drive" in query["scope"][0]
    assert query["state"] == [state]
    assert "server-only-secret" not in url


def test_user_oauth_web_json_requires_the_exact_system_callback(oauth_env):
    payload = {"web": {
        "client_id": "personal-client.apps.googleusercontent.com",
        "client_secret": "personal-client-secret",
        "redirect_uris": ["http://localhost:3000/"],
    }}
    client = gee_oauth.parse_user_client_json(json.dumps(payload).encode())
    assert client.source == "user"
    assert client.client_id == payload["web"]["client_id"]
    assert client.redirect_uri == "http://localhost:3000/"
    encrypted = gee_oauth.encrypt_client_secret(client.client_secret)
    assert client.client_secret not in encrypted
    assert gee_oauth.decrypt_client_secret(encrypted) == client.client_secret

    payload["web"]["redirect_uris"] = ["https://wrong.example/callback"]
    with pytest.raises(gee_studio.GeeStudioError) as error:
        gee_oauth.parse_user_client_json(json.dumps(payload).encode())
    assert error.value.code == "GEE_OAUTH_REDIRECT_MISSING"
    assert "http://localhost:3000/" in error.value.message


def test_platform_oauth_environment_override_must_include_id_and_secret(oauth_env, monkeypatch):
    monkeypatch.delenv("GEE_OAUTH_CLIENT_SECRET")
    with pytest.raises(gee_studio.GeeStudioError) as error:
        gee_oauth.platform_client_configuration()
    assert error.value.code == "GEE_OAUTH_NOT_CONFIGURED"
    assert "juntos" in error.value.message


def test_user_oauth_upload_rejects_service_account_and_desktop_json(oauth_env):
    for payload in (
        {"type": "service_account"},
        {"installed": {"client_id": "client", "client_secret": "secret"}},
        [],
    ):
        with pytest.raises(gee_studio.GeeStudioError) as error:
            gee_oauth.parse_user_client_json(json.dumps(payload).encode())
        assert error.value.code == "GEE_OAUTH_CLIENT_TYPE_INVALID"


def test_custom_oauth_client_is_used_for_authorization_and_code_exchange(oauth_env, monkeypatch):
    custom = gee_oauth.user_client_configuration(
        "personal-client.apps.googleusercontent.com", "personal-secret", "http://localhost:3000/"
    )
    _, _, authorization_url = gee_oauth.new_authorization("cerezos-503113", custom)
    authorization_query = parse_qs(urlparse(authorization_url).query)
    assert authorization_query["client_id"] == [custom.client_id]
    assert authorization_query["redirect_uri"] == [custom.redirect_uri]
    assert custom.client_secret not in authorization_url

    token_request = {}

    class Response:
        def __init__(self, payload):
            self.payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            return self.payload

    class Client:
        def __init__(self, **kwargs):
            return None

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def post(self, url, data):
            token_request.update(data)
            return Response({"access_token": "access", "refresh_token": "refresh", "scope": " ".join(gee_oauth.SCOPES[2:])})

        def get(self, url, headers):
            return Response({"sub": "google-subject", "email": "person@example.com", "email_verified": True})

    monkeypatch.setattr(gee_oauth.httpx, "Client", Client)
    identity = gee_oauth.exchange_code("one-time-code", "pkce-verifier", custom)
    assert identity == ("google-subject", "person@example.com", "refresh")
    assert token_request["client_id"] == custom.client_id
    assert token_request["client_secret"] == custom.client_secret
    assert token_request["redirect_uri"] == custom.redirect_uri


def test_earth_engine_refresh_uses_the_selected_oauth_client(monkeypatch):
    initialized = {}

    class Credentials:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    google_module = ModuleType("google")
    google_module.__path__ = []
    oauth_module = ModuleType("google.oauth2")
    oauth_module.__path__ = []
    credentials_module = ModuleType("google.oauth2.credentials")
    credentials_module.Credentials = Credentials
    monkeypatch.setitem(sys.modules, "google", google_module)
    monkeypatch.setitem(sys.modules, "google.oauth2", oauth_module)
    monkeypatch.setitem(sys.modules, "google.oauth2.credentials", credentials_module)
    monkeypatch.setitem(sys.modules, "ee", SimpleNamespace(Initialize=lambda credentials, project: initialized.update(credentials=credentials, project=project)))
    connection = gee_studio.GeeConnection(
        "cerezos-503113", None, None, "user_oauth", "refresh-token",
        "personal-client.apps.googleusercontent.com", "personal-secret",
    )

    gee_studio.initialize(connection)

    assert initialized["project"] == "cerezos-503113"
    assert initialized["credentials"].kwargs["client_id"] == connection.oauth_client_id
    assert initialized["credentials"].kwargs["client_secret"] == connection.oauth_client_secret


def test_oauth_client_resolution_isolated_by_user_and_project(oauth_env, monkeypatch):
    custom_secret = gee_oauth.encrypt_client_secret("user-seven-secret")
    saved_client = SimpleNamespace(
        client_id="user-seven.apps.googleusercontent.com",
        client_secret_ciphertext=custom_secret,
        redirect_uri="http://localhost:3000/",
    )
    monkeypatch.setattr(
        studio_routes,
        "_user_oauth_client",
        lambda _db, project_id, user_id: saved_client if (project_id, user_id) == (4, 7) else None,
    )

    custom = studio_routes._effective_oauth_client(object(), 4, 7)
    platform = studio_routes._effective_oauth_client(object(), 4, 8)

    assert custom.client_id == saved_client.client_id
    assert custom.client_secret == "user-seven-secret"
    assert custom.source == "user"
    assert platform.client_id == "client-id.apps.googleusercontent.com"
    assert platform.source == "platform"


def test_oauth_client_fingerprint_detects_client_rotation():
    original = gee_oauth.user_client_configuration("client-id", "secret-one", "https://studio.example/callback")
    rotated = gee_oauth.user_client_configuration("client-id", "secret-two", "https://studio.example/callback")
    assert gee_oauth.client_fingerprint(original) != gee_oauth.client_fingerprint(rotated)


def test_oauth_callback_clears_pkce_verifier_and_persists_client_fingerprint(oauth_env, monkeypatch):
    client_config = gee_oauth.user_client_configuration(
        "personal-client.apps.googleusercontent.com", "personal-secret", "http://localhost:3000/"
    )
    original_verifier = "v" * 64
    pending = SimpleNamespace(
        project_id=4,
        user_id=7,
        gee_project_id="cerezos-503113",
        oauth_client_id=client_config.client_id,
        oauth_client_fingerprint=gee_oauth.client_fingerprint(client_config),
        code_verifier=original_verifier,
        consumed_at=None,
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
    )

    class Query:
        def filter(self, *_args):
            return self

        def with_for_update(self):
            return self

        def first(self):
            return pending

    added = []
    captured = {}
    db = SimpleNamespace(query=lambda _model: Query(), commit=lambda: None, add=added.append)
    monkeypatch.setattr(studio_routes, "_project_for_user", lambda *_args: None)
    monkeypatch.setattr(studio_routes, "_effective_oauth_client", lambda *_args: client_config)
    monkeypatch.setattr(studio_routes, "_google_connection", lambda *_args: None)
    monkeypatch.setattr(studio_routes, "_drive_status", lambda *_args: "status")
    monkeypatch.setattr(gee_oauth, "exchange_code", lambda code, verifier, config: (captured.update(code=code, verifier=verifier, config=config) or ("subject", "person@example.com", "refresh")))
    monkeypatch.setattr(gee_oauth, "encrypt_refresh_token", lambda _token: "encrypted-refresh")

    result = studio_routes.complete_gee_drive_authorization(
        4,
        GeeDriveCompleteRequest(code="one-time-code", state="s" * 40),
        user=SimpleNamespace(id=7),
        db=db,
    )

    assert result == "status"
    assert pending.code_verifier == ""
    assert captured["verifier"] == original_verifier
    saved = added[0]
    assert saved.oauth_client_id == client_config.client_id
    assert saved.oauth_client_source == "user"
    assert saved.oauth_client_fingerprint == gee_oauth.client_fingerprint(client_config)


def test_refresh_token_is_encrypted_and_key_rotation_is_detected(oauth_env, monkeypatch):
    ciphertext = gee_oauth.encrypt_refresh_token("refresh-secret")
    assert "refresh-secret" not in ciphertext
    assert gee_oauth.decrypt_refresh_token(ciphertext) == "refresh-secret"
    monkeypatch.setenv("GEE_OAUTH_TOKEN_KEY", Fernet.generate_key().decode())
    with pytest.raises(gee_studio.GeeStudioError) as error:
        gee_oauth.decrypt_refresh_token(ciphertext)
    assert error.value.code == "GEE_OAUTH_TOKEN_UNREADABLE"


def test_service_account_files_are_isolated_per_user(tmp_path, monkeypatch):
    monkeypatch.delenv("GEE_PROJECT_ID", raising=False)
    monkeypatch.delenv("GEE_SERVICE_ACCOUNT_KEY_PATH", raising=False)
    raw = (
        b'{"type":"service_account","project_id":"cerezos-503113","private_key_id":"a",'
        b'"private_key":"key","client_email":"one@example.com","client_id":"1"}'
    )
    first, _, _ = gee_studio.save_service_account(tmp_path, 4, raw, owner_id=7)
    second, _, _ = gee_studio.save_service_account(tmp_path, 4, raw.replace(b"one@example.com", b"two@example.com"), owner_id=8)
    assert first != second
    assert first.read_bytes() != second.read_bytes()
    assert gee_studio.resolve_connection(data_root=tmp_path, project_id=4, metadata={"project_id": "cerezos-503113", "credential_path": str(first)}).key_path == first
    assert gee_studio.resolve_connection(data_root=tmp_path, project_id=4, metadata=None).configured is False


def test_drive_export_starts_remote_task_and_then_persists_id(monkeypatch):
    events: list[str] = []

    class Task:
        id = None

        def start(self):
            events.append("start")
            self.id = "task-123"

    task = Task()
    exports = []
    def to_drive(**kwargs):
        exports.append(kwargs)
        return task

    fake_collection = SimpleNamespace(geometry=lambda: SimpleNamespace(buffer=lambda meters: ("aoi", meters)))
    fake_ee = SimpleNamespace(batch=SimpleNamespace(Export=SimpleNamespace(image=SimpleNamespace(toDrive=to_drive))))
    monkeypatch.setitem(sys.modules, "ee", fake_ee)
    monkeypatch.setattr(gee_studio, "initialize", lambda connection: None)
    monkeypatch.setattr(gee_studio, "_feature_collection_source", lambda *args: fake_collection)
    fake_stack = SimpleNamespace(unmask=lambda *args, **kwargs: SimpleNamespace(toFloat=lambda: "float-image"))
    monkeypatch.setattr(gee_studio, "build_multitemporal_stack", lambda aoi, year, **kwargs: (fake_stack, [f"band{i}" for i in range(50)]))
    connection = gee_studio.GeeConnection("cerezos-503113", None, None, "user_oauth", "refresh-secret")
    result = gee_studio.export_prediction_stack_to_drive(
        connection,
        asset_id="projects/cerezos-503113/assets/sector",
        source_geojson=None,
        reference_year=2023,
        file_name_prefix="geocropai_p1_2023_a",
        on_task_created=lambda task_id: events.append(f"persist:{task_id}"),
    )
    assert result == "task-123"
    assert events == ["start", "persist:task-123"]
    assert exports[0]["folder"] == "EarthEngine"
    assert exports[0]["region"] == ("aoi", 1000)
    assert exports[0]["scale"] == 10
    assert exports[0]["fileFormat"] == "GeoTIFF"


def test_drive_export_rejects_service_account():
    with pytest.raises(gee_studio.GeeStudioError) as error:
        gee_studio.export_prediction_stack_to_drive(
            gee_studio.GeeConnection("cerezos-503113", "service@example.com", None, "environment"),
            asset_id="projects/cerezos-503113/assets/sector",
            source_geojson=None,
            reference_year=2023,
            file_name_prefix="test",
            on_task_created=lambda _: None,
        )
    assert error.value.code == "GEE_DRIVE_AUTH_REQUIRED"


def test_drive_task_status_reads_ee_without_claiming_completion(monkeypatch):
    fake_ee = SimpleNamespace(data=SimpleNamespace(getTaskStatus=lambda ids: [{"id": ids[0], "state": "RUNNING"}]))
    monkeypatch.setitem(sys.modules, "ee", fake_ee)
    monkeypatch.setattr(gee_studio, "initialize", lambda connection: None)
    connection = gee_studio.GeeConnection("cerezos-503113", None, None, "user_oauth", "refresh-secret")
    assert gee_studio.drive_task_status(connection, "task-123")["state"] == "RUNNING"


def test_legacy_gee_connection_reinitializes_after_oauth(monkeypatch):
    initialized = []
    fake_ee = SimpleNamespace(Initialize=lambda **kwargs: initialized.append(kwargs))
    monkeypatch.setitem(sys.modules, "ee", fake_ee)
    monkeypatch.delenv("GEE_SERVICE_ACCOUNT_KEY_PATH", raising=False)
    monkeypatch.delenv("GEE_SERVICE_ACCOUNT_EMAIL", raising=False)
    gee_common.ensure_initialized("cerezos-503113")
    gee_common.ensure_initialized("cerezos-503113")
    assert initialized == [{"project": "cerezos-503113"}, {"project": "cerezos-503113"}]


def test_drive_task_recovery_uses_unique_description(monkeypatch):
    fake_ee = SimpleNamespace(data=SimpleNamespace(listOperations=lambda: [
        {"name": "projects/p/operations/task-other", "metadata": {"description": "other"}},
        {"name": "projects/p/operations/task-123", "metadata": {"description": "geocropai_p1_2023_a"}},
    ]))
    monkeypatch.setitem(sys.modules, "ee", fake_ee)
    monkeypatch.setattr(gee_studio, "initialize", lambda connection: None)
    connection = gee_studio.GeeConnection("cerezos-503113", None, None, "user_oauth", "refresh-secret")
    assert gee_studio.find_drive_task_by_description(connection, "geocropai_p1_2023_a") == "task-123"


@pytest.mark.parametrize("remote_state,expected_status", [
    ("READY", "running"), ("RUNNING", "running"),
    ("COMPLETED", "succeeded"), ("FAILED", "failed"),
])
def test_job_reconciliation_uses_remote_state(monkeypatch, remote_state, expected_status):
    now = datetime.now(timezone.utc)
    subject = "google-user-7"
    job = SimpleNamespace(
        id="job-1", project_id=4, owner_id=7, status="running", progress=0.3,
        parameters={"gee_task_id": "task-123", "google_subject_sha256": hashlib.sha256(subject.encode()).hexdigest(), "gee_project_id": "cerezos-503113"}, updated_at=now - timedelta(seconds=15),
        created_at=now - timedelta(minutes=2), error_code=None, error_message=None,
    )
    commits: list[bool] = []
    class Query:
        def filter(self, *args): return self
        def populate_existing(self): return self
        def with_for_update(self): return self
        def first(self): return job
    db = SimpleNamespace(query=lambda *args: Query(), commit=lambda: commits.append(True), rollback=lambda: None)
    monkeypatch.setattr(studio_routes, "_google_connection", lambda session, project_id, user_id: SimpleNamespace(google_subject=subject, gee_project_id="cerezos-503113"))
    monkeypatch.setattr(studio_routes, "_drive_connection", lambda *args: "user-connection")
    monkeypatch.setattr(gee_studio, "drive_task_status", lambda connection, task_id: {"state": remote_state, "error_message": "Fallo remoto"})
    studio_routes._reconcile_gee_drive_job(db, job)
    assert job.status == expected_status
    assert job.parameters["gee_task_state"] == remote_state
    assert bool(commits)
    if remote_state == "FAILED":
        assert job.error_message == "Fallo remoto"
    if remote_state == "COMPLETED":
        assert "Drive" in job.parameters["stage"]


def test_job_reconciliation_pauses_when_google_identity_changes(monkeypatch):
    job = SimpleNamespace(
        id="job-1", project_id=4, owner_id=7, status="running", progress=0.3,
        parameters={"gee_task_id": "task-123", "google_subject_sha256": hashlib.sha256(b"original").hexdigest(), "gee_project_id": "cerezos-503113"},
        updated_at=datetime.now(timezone.utc) - timedelta(seconds=20), created_at=datetime.now(timezone.utc) - timedelta(minutes=2),
    )
    class Query:
        def filter(self, *args): return self
        def populate_existing(self): return self
        def with_for_update(self): return self
        def first(self): return job
    db = SimpleNamespace(query=lambda *args: Query(), commit=lambda: None, rollback=lambda: None)
    monkeypatch.setattr(studio_routes, "_google_connection", lambda *args: SimpleNamespace(google_subject="another-user", gee_project_id="cerezos-503113"))
    monkeypatch.setattr(gee_studio, "drive_task_status", lambda *args: pytest.fail("Never query task under another identity"))
    studio_routes._reconcile_gee_drive_job(db, job)
    assert job.status == "running"
    assert job.parameters["monitoring_status"] == "authorization_required"


def test_streamed_raster_upload_registers_layer_without_multipart(tmp_path, monkeypatch):
    class FakeRequest:
        headers = {"content-type": "image/tiff"}

        async def stream(self):
            yield b"TI"
            yield b"FF"

    added = []
    db = SimpleNamespace(add=added.append, commit=lambda: None, refresh=lambda _: None, rollback=lambda: None)
    monkeypatch.setattr(studio_routes, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(studio_routes, "_project_for_user", lambda *args: None)
    monkeypatch.setattr(studio_routes, "_normalize_raster_metadata", lambda path: ({"width": 1, "height": 1}, None))
    monkeypatch.setattr(studio_routes, "_layer_view", lambda layer: layer)
    layer = asyncio.run(studio_routes.upload_raster_stream(
        4, FakeRequest(), file_name="sentinel.tif", user=SimpleNamespace(id=7), db=db,
    ))
    assert layer.storage_path.startswith(str(tmp_path))
    assert layer.size_bytes == 4
    assert layer.checksum_sha256 == hashlib.sha256(b"TIFF").hexdigest()
    assert len(added) == 2
    assert open(layer.storage_path, "rb").read() == b"TIFF"


def test_streamed_raster_upload_removes_partial_file_over_limit(tmp_path, monkeypatch):
    class FakeRequest:
        headers = {"content-type": "image/tiff"}

        async def stream(self):
            yield b"12345678901"

    db = SimpleNamespace(rollback=lambda: None)
    monkeypatch.setattr(studio_routes, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(studio_routes, "MAX_RASTER_UPLOAD_BYTES", 10)
    monkeypatch.setattr(studio_routes, "_project_for_user", lambda *args: None)
    with pytest.raises(HTTPException) as error:
        asyncio.run(studio_routes.upload_raster_stream(
            4, FakeRequest(), file_name="too-large.tif", user=SimpleNamespace(id=7), db=db,
        ))
    assert error.value.status_code == 413
    assert list(tmp_path.rglob("*.tif")) == []


def test_oauth_callback_rejects_state_from_another_user(monkeypatch):
    pending = SimpleNamespace(
        project_id=4, user_id=8, consumed_at=None,
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
    )
    query = SimpleNamespace(filter=lambda *args: SimpleNamespace(with_for_update=lambda: SimpleNamespace(first=lambda: pending)))
    db = SimpleNamespace(query=lambda model: query)
    monkeypatch.setattr(studio_routes, "_project_for_user", lambda session, project_id, user: None)
    monkeypatch.setattr(gee_oauth, "exchange_code", lambda code, verifier: pytest.fail("Must not exchange unauthorized code"))
    with pytest.raises(HTTPException) as error:
        studio_routes.complete_gee_drive_authorization(
            4, GeeDriveCompleteRequest(code="code", state="s" * 40),
            user=SimpleNamespace(id=7), db=db,
        )
    assert error.value.status_code == 400
