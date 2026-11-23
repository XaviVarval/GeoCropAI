"""Autenticación humana mínima y segura para GeoCrop Studio.

Las sesiones usan tokens opacos: el navegador recibe el token, pero la base de
datos sólo conserva su SHA-256. La API key existente no se mezcla con esta
identidad y queda reservada para compatibilidad servicio-a-servicio.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import secrets
from datetime import datetime, timedelta, timezone

from fastapi import Depends, Header, HTTPException, status
from sqlalchemy.orm import Session

from src.api.database import get_db
from src.api.models_orm import StudioSession, StudioUser

try:
    SESSION_TTL_HOURS = int(os.environ.get("GEOCROPAI_SESSION_TTL_HOURS", "12"))
except ValueError as exc:
    raise RuntimeError("GEOCROPAI_SESSION_TTL_HOURS debe ser un entero positivo") from exc
if SESSION_TTL_HOURS <= 0:
    raise RuntimeError("GEOCROPAI_SESSION_TTL_HOURS debe ser un entero positivo")


def normalize_email(email: str) -> str:
    return email.strip().lower()


def hash_password(password: str) -> str:
    """Hash password con scrypt de la biblioteca estándar."""
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1)
    return "scrypt$16384$8$1${}${}".format(
        base64.urlsafe_b64encode(salt).decode("ascii"),
        base64.urlsafe_b64encode(digest).decode("ascii"),
    )


def verify_password(password: str, encoded: str) -> bool:
    try:
        scheme, n, r, p, salt_b64, digest_b64 = encoded.split("$", 5)
        if scheme != "scrypt" or (int(n), int(r), int(p)) != (2**14, 8, 1):
            return False
        salt = base64.urlsafe_b64decode(salt_b64.encode("ascii"))
        expected = base64.urlsafe_b64decode(digest_b64.encode("ascii"))
        if len(salt) != 16 or len(expected) != 64:
            return False
        actual = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1)
        return hmac.compare_digest(actual, expected)
    except (ValueError, TypeError):
        return False


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_session(db: Session, user: StudioUser) -> tuple[str, datetime]:
    token = secrets.token_urlsafe(48)
    expires_at = datetime.now(timezone.utc) + timedelta(hours=SESSION_TTL_HOURS)
    db.add(StudioSession(token_hash=_hash_token(token), user_id=user.id, expires_at=expires_at))
    db.commit()
    return token, expires_at


def _bearer_token(authorization: str | None) -> str | None:
    if not authorization:
        return None
    scheme, _, value = authorization.partition(" ")
    if scheme.lower() != "bearer" or not value:
        return None
    return value.strip()


def current_user(
    authorization: str | None = Header(default=None),
    db: Session = Depends(get_db),
) -> StudioUser:
    token = _bearer_token(authorization)
    if not token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Sesión requerida")

    session = db.query(StudioSession).filter(StudioSession.token_hash == _hash_token(token)).first()
    now = datetime.now(timezone.utc)
    if session is None or session.revoked_at is not None or session.expires_at <= now:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Sesión inválida o expirada")

    user = db.query(StudioUser).filter(StudioUser.id == session.user_id, StudioUser.is_active.is_(True)).first()
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Usuario inactivo")
    return user


def admin_user(user: StudioUser = Depends(current_user)) -> StudioUser:
    if user.role != "admin":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Se requiere rol administrador")
    return user


def revoke_session(db: Session, authorization: str | None) -> None:
    token = _bearer_token(authorization)
    if not token:
        return
    session = db.query(StudioSession).filter(StudioSession.token_hash == _hash_token(token)).first()
    if session is not None:
        session.revoked_at = datetime.now(timezone.utc)
        db.commit()
