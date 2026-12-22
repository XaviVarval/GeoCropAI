import sys
from types import ModuleType, SimpleNamespace

import pytest
import rasterio
from rasterio.transform import from_origin

from src.api.routes import studio
from src.models import feature_contracts


def _raster(path, names):
    with rasterio.open(path, "w", driver="GTiff", width=1, height=1,
                       count=len(names), dtype="float32", crs="EPSG:32619",
                       transform=from_origin(0, 10, 10, 10)) as dst:
        dst.descriptions = names


def test_prepares_then_validates_in_worker(tmp_path, monkeypatch):
    source = tmp_path / "sentinel.tif"
    _raster(source, ("B2",))
    manifest = {"example": True}
    model = SimpleNamespace(feature_contract=feature_contracts.CHERRY_S2_50_TESSERA_128,
                            feature_contract_metadata={"dataset_manifest": manifest})
    monkeypatch.setattr(feature_contracts, "validate_tessera_dataset_manifest", lambda value: value)
    events = []
    module = ModuleType("experiments.cherry_tessera.auto_inference")
    def prepare(path, training_manifest, output_dir):
        events.append(("prepare", path, training_manifest, output_dir))
        return output_dir / "combined.tif"
    module.prepare_tessera_inference = prepare
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(studio, "_validate_prediction_raster", lambda path, model_path: events.append(("validate", path)))
    result = studio._prepare_prediction_input(source, "model", model, tmp_path,
        lambda **kw: events.append(("cancel",)), lambda *args, **kw: None)
    assert result == str(tmp_path / "tessera_input" / "combined.tif")
    assert [event[0] for event in events] == ["cancel", "prepare", "cancel", "validate", "cancel"]
    assert events[1][2] is manifest


def test_combined_without_sidecar_is_validated_not_rebuilt(tmp_path, monkeypatch):
    source = tmp_path / "combined.tif"
    _raster(source, ("B2", "tessera_000"))
    model = SimpleNamespace(feature_contract=feature_contracts.CHERRY_S2_50_TESSERA_128,
                            feature_contract_metadata={"dataset_manifest": {}})
    monkeypatch.setattr(feature_contracts, "validate_tessera_dataset_manifest", lambda value: value)
    def reject(*args):
        raise studio.HTTPException(status_code=409, detail={"message": "sidecar requerido"})
    monkeypatch.setattr(studio, "_validate_prediction_raster", reject)
    with pytest.raises(ValueError, match="sidecar requerido"):
        studio._prepare_prediction_input(source, "model", model, tmp_path, lambda **kw: None, lambda *a, **kw: None)


def test_cancellation_after_preparation_prevents_validation(tmp_path, monkeypatch):
    source = tmp_path / "sentinel.tif"
    _raster(source, ("B2",))
    model = SimpleNamespace(feature_contract=feature_contracts.CHERRY_S2_50_TESSERA_128,
                            feature_contract_metadata={"dataset_manifest": {}})
    monkeypatch.setattr(feature_contracts, "validate_tessera_dataset_manifest", lambda value: value)
    module = ModuleType("experiments.cherry_tessera.auto_inference")
    module.prepare_tessera_inference = lambda *args: tmp_path / "combined.tif"
    monkeypatch.setitem(sys.modules, module.__name__, module)
    checks = iter((None, studio.PredictionCancelled("cancelada")))
    def cancel(**kwargs):
        result = next(checks)
        if result:
            raise result
    monkeypatch.setattr(studio, "_validate_prediction_raster", lambda *args: pytest.fail("validated after cancellation"))
    with pytest.raises(studio.PredictionCancelled):
        studio._prepare_prediction_input(source, "model", model, tmp_path, cancel, lambda *a, **kw: None)
