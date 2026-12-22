from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from src.api.routes import studio
from src.api.v1_schemas import DatasetRenameRequest


class _DatasetQuery:
    def __init__(self, dataset):
        self.dataset = dataset

    def filter(self, *_conditions):
        return self

    def with_for_update(self):
        return self

    def first(self):
        return self.dataset


class _FakeDB:
    def __init__(self, dataset):
        self.dataset = dataset
        self.commit_count = 0
        self.rollback_count = 0

    def query(self, _model):
        return _DatasetQuery(self.dataset)

    def commit(self):
        self.commit_count += 1

    def refresh(self, _dataset):
        pass

    def rollback(self):
        self.rollback_count += 1


def _dataset():
    return SimpleNamespace(
        id=21,
        project_id=8,
        name="gee_original.csv",
        size_bytes=1234,
        checksum_sha256="a" * 64,
        schema={"feature_count": 60, "target_column": "clase"},
        created_at=datetime.now(timezone.utc),
        storage_path="/data/projects/8/datasets/source.csv",
    )


def test_rename_dataset_changes_only_display_name(monkeypatch):
    dataset = _dataset()
    db = _FakeDB(dataset)
    checked_projects = []
    monkeypatch.setattr(studio, "_project_for_user", lambda _db, project_id, user: checked_projects.append((project_id, user.id)))

    result = studio.rename_dataset(
        project_id=8,
        dataset_id=21,
        request=DatasetRenameRequest(name="  Cerezas O'Higgins 2024  "),
        user=SimpleNamespace(id=5),
        db=db,
    )

    assert result.name == "Cerezas O'Higgins 2024"
    assert result.id == 21
    assert result.dataset_schema == {"feature_count": 60, "target_column": "clase"}
    assert dataset.storage_path == "/data/projects/8/datasets/source.csv"
    assert dataset.checksum_sha256 == "a" * 64
    assert db.commit_count == 1
    assert db.rollback_count == 0
    assert checked_projects == [(8, 5)]


def test_rename_dataset_rejects_blank_name_without_saving(monkeypatch):
    db = _FakeDB(_dataset())
    monkeypatch.setattr(studio, "_project_for_user", lambda *_args: None)

    with pytest.raises(HTTPException) as error:
        studio.rename_dataset(
            project_id=8,
            dataset_id=21,
            request=DatasetRenameRequest(name="   "),
            user=SimpleNamespace(id=5),
            db=db,
        )

    assert error.value.status_code == 422
    assert db.commit_count == 0


def test_rename_dataset_returns_404_when_dataset_is_not_in_project(monkeypatch):
    db = _FakeDB(None)
    monkeypatch.setattr(studio, "_project_for_user", lambda *_args: None)

    with pytest.raises(HTTPException) as error:
        studio.rename_dataset(
            project_id=8,
            dataset_id=21,
            request=DatasetRenameRequest(name="Nuevo nombre"),
            user=SimpleNamespace(id=5),
            db=db,
        )

    assert error.value.status_code == 404
    assert db.commit_count == 0
