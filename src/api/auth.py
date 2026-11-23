"""
Autenticación por API key para los endpoints de escritura/administración
(subida de archivos, entrenamiento y gestión de modelos).

Se usa `secrets.compare_digest` para evitar timing attacks al comparar la
key recibida contra la configurada. Si `API_KEY` no está definida en el
entorno, se rechaza toda request (fail-closed) en vez de caer de vuelta a
una clave débil o dejar el endpoint abierto. Configura esta variable en `.env`;
los instaladores PowerShell de la etapa anterior fueron archivados.
"""

import os
import secrets

from fastapi import Header, HTTPException, status

API_KEY = os.environ.get("API_KEY", "")


async def require_api_key(x_api_key: str = Header(default="")) -> None:
    if not API_KEY or not secrets.compare_digest(x_api_key, API_KEY):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key inválida o ausente (header 'X-API-Key').",
        )
