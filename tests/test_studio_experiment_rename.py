from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from src.api.routes import studio
from src.api.v1_schemas import ExperimentRenameRequest


class _ExperimentQuery:
    def __init__(self, experiment):
        self.experiment = experiment

    def filter(self, *_conditions):
        return self

    def with_for_update(self):
        return self

    def first(self):
        return self.experiment


class _FakeDB:
    def __init__(self, experiment):
        self.experiment = experiment
        self.commit_count = 0
        self.rollback_count = 0

    def query(self, _model):
        return _ExperimentQuery(self.experiment)

    def commit(self):
        self.commit_count += 1

    def refresh(self, _experiment):
        pass

    def rollback(self):
        self.rollback_count += 1


def _experiment(*, status="succeeded", model_artifact_id="artifact-1"):
    now = datetime.now(timezone.utc)
    return SimpleNamespace(
        id="exp-1",
        project_id=8,
        dataset_id=21,
        job_id="job-1",
        algorithm_id="lightgbm",
        status=status,
        parameters={"hyperparams": {"num_leaves": 20}},
        metrics={"f1_score": 0.78},
        model_artifact_id=model_artifact_id,
        promoted=False,
        created_at=now,
        updated_at=now,
    )


def test_rename_experiment_changes_only_visible_name(monkeypatch):
    experiment = _experiment()
    db = _FakeDB(experiment)
    checked_projects = []
    monkeypatch.setattr(studio, "_project_for_user", lambda _db, project_id, user: checked_projects.append((project_id, user.id)))

    result = studio.rename_experiment_model(
        project_id=8,
        experiment_id="exp-1",
        request=ExperimentRenameRequest(name="  Cerezo · LightGBM v1  "),
        user=SimpleNamespace(id=5),
        db=db,
    )

    assert result.display_name == "Cerezo · LightGBM v1"
    assert result.algorithm_id == "lightgbm"
    assert result.parameters == {"hyperparams": {"num_leaves": 20}, "display_name": "Cerezo · LightGBM v1"}
    assert result.metrics == {"f1_score": 0.78}
    assert result.model_artifact_id == "artifact-1"
    assert db.commit_count == 1
    assert db.rollback_count == 0
    assert checked_projects == [(8, 5)]


def test_rename_experiment_rejects_blank_name_without_saving(monkeypatch):
    db = _FakeDB(_experiment())
    monkeypatch.setattr(studio, "_project_for_user", lambda *_args: None)

    with pytest.raises(HTTPException) as error:
        studio.rename_experiment_model(
            project_id=8,
            experiment_id="exp-1",
            request=ExperimentRenameRequest(name="   "),
            user=SimpleNamespace(id=5),
            db=db,
        )

    assert error.value.status_code == 422
    assert db.commit_count == 0


def test_rename_experiment_rejects_running_or_missing_model(monkeypatch):
    db = _FakeDB(_experiment(status="running", model_artifact_id=None))
    monkeypatch.setattr(studio, "_project_for_user", lambda *_args: None)

    with pytest.raises(HTTPException) as error:
        studio.rename_experiment_model(
            project_id=8,
            experiment_id="exp-1",
            request=ExperimentRenameRequest(name="Cerezo experimental"),
            user=SimpleNamespace(id=5),
            db=db,
        )

    assert error.value.status_code == 409
    assert db.commit_count == 0


def test_rename_experiment_returns_404_for_other_project(monkeypatch):
    db = _FakeDB(None)
    monkeypatch.setattr(studio, "_project_for_user", lambda *_args: None)

    with pytest.raises(HTTPException) as error:
        studio.rename_experiment_model(
            project_id=8,
            experiment_id="exp-1",
            request=ExperimentRenameRequest(name="Cerezo experimental"),
            user=SimpleNamespace(id=5),
            db=db,
        )

    assert error.value.status_code == 404
    assert db.commit_count == 0
