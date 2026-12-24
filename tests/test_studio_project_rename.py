from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from src.api.routes import studio
from src.api.v1_schemas import ProjectRenameRequest


class _FakeDB:
    def __init__(self):
        self.commits = 0

    def commit(self):
        self.commits += 1

    def refresh(self, _project):
        pass

    def rollback(self):
        pass


def _project():
    return SimpleNamespace(
        id=8,
        name="Nombre anterior",
        slug="nombre-anterior-a1b2c3d4",
        description="Datos del proyecto",
        owner_id=5,
        created_at=datetime.now(timezone.utc),
    )


def test_rename_project_preserves_identity_and_data(monkeypatch):
    project = _project()
    db = _FakeDB()
    monkeypatch.setattr(studio, "_project_for_user", lambda *_args: project)

    result = studio.rename_project(
        project_id=8,
        request=ProjectRenameRequest(name="  Proyecto WV-3  "),
        user=SimpleNamespace(id=5),
        db=db,
    )

    assert result.name == "Proyecto WV-3"
    assert result.id == 8
    assert result.slug == "nombre-anterior-a1b2c3d4"
    assert result.description == "Datos del proyecto"
    assert db.commits == 1


def test_rename_project_requires_owner(monkeypatch):
    project = _project()
    db = _FakeDB()
    monkeypatch.setattr(studio, "_project_for_user", lambda *_args: project)

    with pytest.raises(HTTPException) as error:
        studio.rename_project(
            project_id=8,
            request=ProjectRenameRequest(name="Nombre nuevo"),
            user=SimpleNamespace(id=6),
            db=db,
        )

    assert error.value.status_code == 403
    assert project.name == "Nombre anterior"
    assert db.commits == 0


def test_rename_project_rejects_whitespace_name(monkeypatch):
    db = _FakeDB()
    monkeypatch.setattr(studio, "_project_for_user", lambda *_args: _project())

    with pytest.raises(HTTPException) as error:
        studio.rename_project(
            project_id=8,
            request=ProjectRenameRequest(name="   "),
            user=SimpleNamespace(id=5),
            db=db,
        )

    assert error.value.status_code == 422
    assert db.commits == 0
