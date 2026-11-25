"""Regression coverage for the streamed TIFF and mosaic upload limits."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from starlette.responses import Response

from src.api import main


def _dispatch(path: str, content_length: int):
    request = SimpleNamespace(
        headers={"content-length": str(content_length)},
        url=SimpleNamespace(path=path),
    )
    middleware = main.LimitUploadSizeMiddleware(app=object())

    async def call_next(_request):
        return Response(status_code=204)

    return asyncio.run(middleware.dispatch(request, call_next))


def test_mosaic_route_uses_its_own_large_upload_limit(monkeypatch) -> None:
    monkeypatch.setattr(main, "MAX_MOSAIC_UPLOAD_BYTES", 300)
    monkeypatch.setattr(main, "MAX_RASTER_UPLOAD_BYTES", 400)

    response = _dispatch("/api/v1/projects/17/rasters/mosaic", 250)

    assert response.status_code == 204


def test_mosaic_route_rejects_content_over_its_own_limit(monkeypatch) -> None:
    monkeypatch.setattr(main, "MAX_MOSAIC_UPLOAD_BYTES", 300)
    monkeypatch.setattr(main, "MAX_RASTER_UPLOAD_BYTES", 400)

    response = _dispatch("/api/v1/projects/17/rasters/mosaic", 301)

    assert response.status_code == 413


def test_other_upload_routes_keep_the_historical_limit(monkeypatch) -> None:
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 200)
    monkeypatch.setattr(main, "MAX_MOSAIC_UPLOAD_BYTES", 300)

    response = _dispatch("/api/v1/projects/17/datasets", 201)

    assert response.status_code == 413


def test_chunked_mosaic_upload_over_200_mib_is_rejected_without_buffering(monkeypatch) -> None:
    """The ASGI middleware must count streamed bytes without Content-Length."""
    monkeypatch.setattr(main, "MAX_MOSAIC_UPLOAD_BYTES", 200 * 1024 * 1024)
    chunk = b"x" * (1024 * 1024)
    message_count = 0
    sent = []

    async def receive():
        nonlocal message_count
        message_count += 1
        if message_count <= 201:
            return {"type": "http.request", "body": chunk, "more_body": message_count < 201}
        return {"type": "http.disconnect"}

    async def app(scope, receive_limited, send):
        while True:
            message = await receive_limited()
            if not message.get("more_body", False):
                break
        await send({"type": "http.response.start", "status": 204, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    async def send(message):
        sent.append(message)

    middleware = main.LimitUploadSizeMiddleware(app)
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/projects/17/rasters/mosaic",
        "headers": [],
    }

    asyncio.run(middleware(scope, receive, send))

    assert message_count == 201
    assert sent[0]["type"] == "http.response.start"
    assert sent[0]["status"] == 413
    assert b"200 MB" in sent[1]["body"]


def test_interrupted_training_is_marked_failed_with_a_clear_reason() -> None:
    job = SimpleNamespace(status="running", progress=0.05, error_code=None, error_message=None, parameters={}, updated_at=None)
    experiment = SimpleNamespace(status="running", metrics={}, updated_at=None)

    main._mark_training_interrupted(job, experiment)

    assert job.status == experiment.status == "failed"
    assert job.progress == 0.05
    assert job.error_code == "TRAINING_INTERRUPTED"
    assert job.parameters["stage"] == "Interrumpido por reinicio del API"
    assert experiment.metrics["interruption_reason"] == job.error_message
    assert job.updated_at == experiment.updated_at


def test_cancelled_training_stays_cancelled_after_api_restart() -> None:
    job = SimpleNamespace(status="cancelling", progress=0.5, error_code=None, error_message=None,
                          parameters={"cancel_requested": True}, updated_at=None)
    experiment = SimpleNamespace(status="cancelling", metrics={}, updated_at=None)

    main._mark_training_interrupted(job, experiment)

    assert job.status == experiment.status == "cancelled"
    assert job.error_code is None
    assert experiment.metrics["interruption_reason"] == "Entrenamiento cancelado por el usuario."
