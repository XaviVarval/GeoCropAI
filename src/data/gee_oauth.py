"""OAuth de usuario para que Earth Engine exporte al Drive de esa identidad."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlencode, urlparse

import httpx
from cryptography.fernet import Fernet, InvalidToken

from src.data.gee_studio import GeeStudioError

SCOPES = (
    "openid",
    "email",
    "https://www.googleapis.com/auth/earthengine",
    "https://www.googleapis.com/auth/drive",
)
TOKEN_URL = "https://oauth2.googleapis.com/token"
USERINFO_URL = "https://openidconnect.googleapis.com/v1/userinfo"
MAX_OAUTH_CLIENT_BYTES = 128 * 1024


@dataclass(frozen=True)
class OAuthClientConfiguration:
    client_id: str
    client_secret: str = field(repr=False)
    redirect_uri: str
    source: str = "platform"


def oauth_configured() -> bool:
    try:
        platform_client_configuration()
        return True
    except GeeStudioError:
        return False


def _redirect_is_valid(redirect_uri: str) -> bool:
    parsed = urlparse(redirect_uri)
    valid_scheme = parsed.scheme == "https" or (parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1"})
    return bool(valid_scheme and parsed.netloc and not parsed.fragment and not parsed.username and not parsed.password)


def _platform_json() -> dict:
    config_path = os.environ.get("GEE_OAUTH_CLIENT_CONFIG_PATH", "").strip()
    if not config_path:
        return {}
    try:
        payload = json.loads(Path(config_path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("OAuth client configuration must be a JSON object")
        client = payload.get("web") or payload.get("installed") or {}
        if not isinstance(client, dict):
            raise ValueError("OAuth client configuration must be an object")
        return client
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise GeeStudioError("GEE_OAUTH_NOT_CONFIGURED", "No se pudo leer el JSON del cliente OAuth configurado en el servidor.") from exc


def configured_redirect_uri() -> str:
    redirect_uri = os.environ.get("GEE_OAUTH_REDIRECT_URI", "").strip()
    if not redirect_uri:
        redirect_uris = _platform_json().get("redirect_uris") or []
        redirect_uri = str(redirect_uris[0]).strip() if redirect_uris else ""
    if not redirect_uri or not _redirect_is_valid(redirect_uri):
        raise GeeStudioError("GEE_OAUTH_REDIRECT_INVALID", "Configura una URI de redirección HTTPS válida para GeoCrop (localhost se admite en desarrollo).")
    return redirect_uri


def platform_client_configuration() -> OAuthClientConfiguration:
    env_client_id = os.environ.get("GEE_OAUTH_CLIENT_ID", "").strip()
    env_client_secret = os.environ.get("GEE_OAUTH_CLIENT_SECRET", "").strip()
    if bool(env_client_id) != bool(env_client_secret):
        raise GeeStudioError("GEE_OAUTH_NOT_CONFIGURED", "Configura juntos GEE_OAUTH_CLIENT_ID y GEE_OAUTH_CLIENT_SECRET, o usa el JSON OAuth del servidor.")
    if env_client_id:
        client_id, client_secret = env_client_id, env_client_secret
    else:
        client_config = _platform_json()
        client_id = str(client_config.get("client_id") or "").strip()
        client_secret = str(client_config.get("client_secret") or "").strip()
    redirect_uri = configured_redirect_uri()
    if not client_id or not client_secret:
        raise GeeStudioError("GEE_OAUTH_NOT_CONFIGURED", "Configura un cliente OAuth de Google y una URI de redirección HTTPS (localhost se admite en desarrollo).")
    return OAuthClientConfiguration(client_id, client_secret, redirect_uri)


def client_fingerprint(client: OAuthClientConfiguration) -> str:
    """Fingerprint no reversible para detectar rotación del cliente OAuth."""
    material = "\0".join((client.source, client.client_id, client.redirect_uri, client.client_secret))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def user_client_configuration(client_id: str, client_secret: str, redirect_uri: str, *, source: str = "user") -> OAuthClientConfiguration:
    client_id = str(client_id or "").strip()
    client_secret = str(client_secret or "").strip()
    redirect_uri = str(redirect_uri or "").strip()
    if not client_id or len(client_id) > 512 or "\n" in client_id or not client_secret or len(client_secret) > 2048:
        raise GeeStudioError("GEE_OAUTH_CLIENT_INVALID", "El cliente OAuth no contiene un ID y secreto válidos.")
    if not redirect_uri or not _redirect_is_valid(redirect_uri):
        raise GeeStudioError("GEE_OAUTH_REDIRECT_INVALID", "La URI de retorno del cliente OAuth no es válida.")
    return OAuthClientConfiguration(client_id, client_secret, redirect_uri, source)


def parse_user_client_json(raw: bytes) -> OAuthClientConfiguration:
    if len(raw) > MAX_OAUTH_CLIENT_BYTES:
        raise GeeStudioError("GEE_OAUTH_CLIENT_TOO_LARGE", "El JSON del cliente OAuth supera el límite permitido de 128 KB.")
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GeeStudioError("GEE_OAUTH_CLIENT_INVALID", "El archivo no contiene un JSON OAuth válido.") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("web"), dict):
        raise GeeStudioError("GEE_OAUTH_CLIENT_TYPE_INVALID", "Sube el JSON de un cliente OAuth de tipo Aplicación web; no una cuenta de servicio ni un cliente de escritorio.")
    client_data = payload["web"]
    redirect_uri = configured_redirect_uri()
    registered_uris = client_data.get("redirect_uris")
    if not isinstance(registered_uris, list) or not all(isinstance(item, str) for item in registered_uris):
        raise GeeStudioError("GEE_OAUTH_REDIRECT_MISSING", f"Agrega esta URI en las URI de redirección autorizadas del cliente OAuth: {redirect_uri}")
    if redirect_uri not in registered_uris:
        raise GeeStudioError("GEE_OAUTH_REDIRECT_MISSING", f"La URI de redirección del sistema no aparece en el JSON. Agrégala en Google Cloud Console: {redirect_uri}")
    try:
        return user_client_configuration(client_data.get("client_id"), client_data.get("client_secret"), redirect_uri, source="user")
    except GeeStudioError as exc:
        raise GeeStudioError("GEE_OAUTH_CLIENT_INVALID", "Al JSON le falta el ID o el secreto del cliente OAuth web.") from exc


def token_cipher() -> Fernet:
    key = os.environ.get("GEE_OAUTH_TOKEN_KEY", "").strip()
    key_path = os.environ.get("GEE_OAUTH_TOKEN_KEY_FILE", "").strip()
    if not key and key_path:
        path = Path(key_path)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            except FileExistsError:
                key = path.read_text(encoding="ascii").strip()
            else:
                with os.fdopen(descriptor, "w", encoding="ascii") as output:
                    key = Fernet.generate_key().decode("ascii")
                    output.write(key)
        except (OSError, UnicodeDecodeError) as exc:
            raise GeeStudioError("GEE_OAUTH_NOT_CONFIGURED", "No se pudo leer o generar la llave persistente para cifrar los tokens OAuth.") from exc
    try:
        return Fernet(key.encode("ascii"))
    except (ValueError, TypeError, UnicodeEncodeError) as exc:
        raise GeeStudioError("GEE_OAUTH_NOT_CONFIGURED", "La llave GEE_OAUTH_TOKEN_KEY no es una llave Fernet válida.") from exc


def configuration() -> tuple[str, str, str, Fernet]:
    """Compatibilidad para lectores del cliente OAuth global de plataforma."""
    client = platform_client_configuration()
    return client.client_id, client.client_secret, client.redirect_uri, token_cipher()


def new_authorization(gee_project_id: str, client: OAuthClientConfiguration | None = None) -> tuple[str, str, str]:
    client = client or platform_client_configuration()
    state = secrets.token_urlsafe(32)
    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).rstrip(b"=").decode("ascii")
    query = urlencode({
        "client_id": client.client_id,
        "redirect_uri": client.redirect_uri,
        "response_type": "code",
        "scope": " ".join(SCOPES),
        "access_type": "offline",
        "prompt": "consent select_account",
        "state": state,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
    })
    return state, verifier, f"https://accounts.google.com/o/oauth2/v2/auth?{query}"


def state_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def exchange_code(code: str, verifier: str, client_config: OAuthClientConfiguration | None = None) -> tuple[str, str, str]:
    client_config = client_config or platform_client_configuration()
    try:
        with httpx.Client(timeout=30) as client:
            response = client.post(TOKEN_URL, data={
                "code": code,
                "client_id": client_config.client_id,
                "client_secret": client_config.client_secret,
                "redirect_uri": client_config.redirect_uri,
                "grant_type": "authorization_code",
                "code_verifier": verifier,
            })
            response.raise_for_status()
            payload = response.json()
            access_token = payload.get("access_token")
            refresh_token = payload.get("refresh_token")
            if not access_token or not refresh_token:
                raise GeeStudioError("GEE_OAUTH_NO_REFRESH_TOKEN", "Google no entregó acceso sin conexión. Desconecta la aplicación en Google y autoriza de nuevo.")
            granted = set(str(payload.get("scope") or "").split())
            if granted and not set(SCOPES[2:]).issubset(granted):
                raise GeeStudioError("GEE_OAUTH_SCOPE_MISSING", "No se concedieron todos los permisos de Earth Engine y Drive.")
            identity_response = client.get(USERINFO_URL, headers={"Authorization": f"Bearer {access_token}"})
            identity_response.raise_for_status()
            identity = identity_response.json()
            subject = str(identity.get("sub") or "").strip()
            email = str(identity.get("email") or "").strip()
            if not subject or not email or identity.get("email_verified") is False:
                raise GeeStudioError("GEE_OAUTH_IDENTITY_INVALID", "Google no confirmó la identidad de la cuenta.")
            return subject, email, str(refresh_token)
    except GeeStudioError:
        raise
    except (httpx.HTTPError, ValueError, TypeError) as exc:
        raise GeeStudioError("GEE_OAUTH_EXCHANGE_FAILED", "No se pudo completar la autorización de Google. Intenta conectarte de nuevo.") from exc


def encrypt_refresh_token(token: str) -> str:
    return token_cipher().encrypt(token.encode("utf-8")).decode("ascii")


def encrypt_client_secret(secret: str) -> str:
    return token_cipher().encrypt(secret.encode("utf-8")).decode("ascii")


def decrypt_client_secret(ciphertext: str) -> str:
    try:
        return token_cipher().decrypt(ciphertext.encode("ascii")).decode("utf-8")
    except (InvalidToken, UnicodeDecodeError, UnicodeEncodeError) as exc:
        raise GeeStudioError("GEE_OAUTH_CLIENT_UNREADABLE", "No se pudo descifrar el cliente OAuth guardado; vuelve a cargar el JSON.") from exc


def decrypt_refresh_token(ciphertext: str) -> str:
    try:
        return token_cipher().decrypt(ciphertext.encode("ascii")).decode("utf-8")
    except (InvalidToken, UnicodeDecodeError, UnicodeEncodeError) as exc:
        raise GeeStudioError("GEE_OAUTH_TOKEN_UNREADABLE", "No se pudo leer la autorización Google guardada; vuelve a conectar tu cuenta.") from exc
