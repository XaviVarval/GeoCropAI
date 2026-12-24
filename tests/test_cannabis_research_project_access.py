from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from src.api.routes import cannabis_research


class _ProjectQuery:
    def __init__(self, project):
        self.project = project

    def join(self, *_args):
        return self

    def filter(self, *_args):
        return self

    def first(self):
        return self.project


class _FakeDB:
    def __init__(self, project):
        self.project = project

    def query(self, _model):
        return _ProjectQuery(self.project)


def test_research_accepts_authorized_project_with_other_name():
    project = SimpleNamespace(id=8, name="WV-3 Matros-Montesinho")
    result = cannabis_research._authorized_project(_FakeDB(project), 8, SimpleNamespace(id=5))
    assert result is project


def test_research_rejects_project_outside_membership():
    with pytest.raises(HTTPException) as error:
        cannabis_research._authorized_project(_FakeDB(None), 8, SimpleNamespace(id=5))
    assert error.value.status_code == 404
