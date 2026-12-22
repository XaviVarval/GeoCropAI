"""Historical checks for the archived V1/V2 shadow validation evidence."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src import operational_pipeline as operational_module  # noqa: E402


def test_runtime_shadow_validation_result_remains_documented() -> None:
    """The historical V1/V2 compatibility result remains available as evidence."""

    result_doc = (
        PROJECT_ROOT
        / "legacy"
        / "documentation"
        / "history"
        / "sprint_4"
        / "SPRINT_4_RUNTIME_SHADOW_VALIDATION_RESULT.md"
    )

    if not result_doc.exists():
        pytest.skip("Historical shadow validation document was not supplied")
    text = result_doc.read_text(encoding="utf-8")

    assert "Decision del runner:" in text
    assert "compatible" in text
    assert "initial_polygon_count: 1667" in text
    assert "final_polygon_count: 1530" in text


def test_runtime_shadow_validation_artifact_remains_readable_if_present() -> None:
    """The saved comparison artifact is historical evidence, not an active runtime contract."""

    comparison_path = (
        PROJECT_ROOT
        / "resultados"
        / "vectores"
        / "shadow_validation"
        / "shadow_validation_comparison.json"
    )

    if not comparison_path.exists():
        return

    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))

    assert comparison["comparison"]["decision"] == "compatible"
    assert comparison["runs"]["v1"]["runtime"] == "v1"
    assert comparison["runs"]["v2"]["runtime"] == "v2"


def test_runtime_shadow_validation_no_longer_implies_active_v1_runtime() -> None:
    """Sprint 5 closure keeps V2 only despite historical shadow evidence."""

    assert config.VECTORIZER_RUNTIME == "v2"

    operational_module.VECTORIZER_RUNTIME = "v1"
    try:
        pipeline = operational_module.OperationalPipeline(run_inference_stage=False)
        try:
            pipeline._create_vectorizer()
        except ValueError as error:
            assert "PredictionVectorizer V1 fue archivado a legacy" in str(error)
        else:
            raise AssertionError("Expected archived V1 runtime to fail.")
    finally:
        operational_module.VECTORIZER_RUNTIME = config.VECTORIZER_RUNTIME
