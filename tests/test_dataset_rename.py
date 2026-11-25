"""Dataset display names may change without touching their training artifacts."""

from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from src.api.routes import studio
from src.api.v1_schemas import DatasetRenameRequest


def test_rename_dataset_keeps_artifact_and_project_scope(monkeypatch):
    dataset = SimpleNamespace(id=7, project_id=3, name="Original", storage_path="datasets/original.csv")
    checked = []
    filters = []
    commits = []

    class Query:
        def filter(self, *conditions):
            filters.extend(conditions)
            return self

        def first(self):
            return dataset

    db = SimpleNamespace(query=lambda model: Query(), commit=lambda: commits.append(True), refresh=lambda row: None)
    monkeypatch.setattr(studio, "_project_for_user", lambda db, project_id, user: checked.append(project_id))
    monkeypatch.setattr(studio, "_dataset_view", lambda row: (row.id, row.name, row.storage_path))

    result = studio.rename_dataset(3, 7, DatasetRenameRequest(name="  Cerezos 2024  "), SimpleNamespace(id=1), db)

    assert result == (7, "Cerezos 2024", "datasets/original.csv")
    assert checked == [3]
    assert commits == [True]
    assert len(filters) == 2
    assert {str(condition.compile(compile_kwargs={"literal_binds": True})) for condition in filters} == {
        "studio_datasets.id = 7", "studio_datasets.project_id = 3"
    }


def test_rename_dataset_rejects_blank_name(monkeypatch):
    monkeypatch.setattr(studio, "_project_for_user", lambda *args: None)
    db = SimpleNamespace()
    with pytest.raises(HTTPException) as error:
        studio.rename_dataset(3, 7, DatasetRenameRequest(name="   "), SimpleNamespace(id=1), db)
    assert error.value.status_code == 422
    with pytest.raises(ValidationError):
        DatasetRenameRequest(name="x" * 181)


def test_rename_dataset_returns_not_found_for_other_project(monkeypatch):
    monkeypatch.setattr(studio, "_project_for_user", lambda *args: None)

    class Query:
        def filter(self, *conditions):
            return self

        def first(self):
            return None

    db = SimpleNamespace(query=lambda model: Query())
    with pytest.raises(HTTPException) as error:
        studio.rename_dataset(3, 7, DatasetRenameRequest(name="Otro"), SimpleNamespace(id=1), db)
    assert error.value.status_code == 404
