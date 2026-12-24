from __future__ import annotations

import json
import pickle
import zipfile

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from scripts.export_portable_model import export_bundle
from src.models.feature_contracts import (
    WORLDVIEW3_VNIR_MULTI8,
    WORLDVIEW3_VNIR_MULTI8_FEATURE_NAMES,
    resolve_feature_names,
)
from src.models.portable import load_portable_model


def _checkpoint(path, feature_names=None):
    features = np.random.default_rng(17).random((48, 8), dtype=np.float32)
    estimator = RandomForestClassifier(n_estimators=5, max_depth=4, random_state=11).fit(
        features, np.arange(len(features)) % 2,
    )
    metadata = {
        "model": estimator,
        "model_type": "random_forest",
        "feature_names": list(feature_names or WORLDVIEW3_VNIR_MULTI8_FEATURE_NAMES),
        "feature_contract": WORLDVIEW3_VNIR_MULTI8,
        "positive_class_label": 1,
        "class_names": ["Otras especies (Montesinho)", "Cannabis sativa (Matros)"],
        "decision_threshold": 0.5,
    }
    with path.open("wb") as output:
        pickle.dump(metadata, output)
    return estimator, features


def test_worldview3_binary_checkpoint_roundtrips_through_portable_bundle(tmp_path):
    checkpoint = tmp_path / "wv3.pkl"
    bundle = tmp_path / "wv3.zip"
    estimator, features = _checkpoint(checkpoint)

    export_bundle(checkpoint, bundle, display_name="WV-3 demostración")
    imported = load_portable_model(bundle)

    assert imported.feature_contract == WORLDVIEW3_VNIR_MULTI8
    assert imported.feature_names == list(WORLDVIEW3_VNIR_MULTI8_FEATURE_NAMES)
    assert imported.classes == [0, 1]
    assert imported.class_names == ["Otras especies (Montesinho)", "Cannabis sativa (Matros)"]
    np.testing.assert_allclose(imported.predict_class_proba(features), estimator.predict_proba(features), atol=1e-6)


@pytest.mark.parametrize(
    "names",
    [
        [f"Band {index}" for index in range(1, 9)],
        list(reversed(WORLDVIEW3_VNIR_MULTI8_FEATURE_NAMES)),
    ],
    ids=["generic-band-names", "wrong-band-order"],
)
def test_worldview3_export_rejects_unverified_band_names(tmp_path, names):
    checkpoint = tmp_path / "wv3-invalid.pkl"
    bundle = tmp_path / "wv3-invalid.zip"
    _checkpoint(checkpoint, feature_names=names)

    with pytest.raises(ValueError, match="contrato WV-3"):
        export_bundle(checkpoint, bundle)


def test_worldview3_loader_rejects_forged_band_order(tmp_path):
    checkpoint = tmp_path / "wv3.pkl"
    bundle = tmp_path / "wv3.zip"
    forged = tmp_path / "wv3-forged.zip"
    _checkpoint(checkpoint)
    export_bundle(checkpoint, bundle)
    with zipfile.ZipFile(bundle) as original:
        manifest = json.loads(original.read("manifest.json"))
        model_member = manifest["model_member"]
        model = original.read(model_member)
    manifest["feature_names"] = list(reversed(WORLDVIEW3_VNIR_MULTI8_FEATURE_NAMES))
    with zipfile.ZipFile(forged, "w", compression=zipfile.ZIP_DEFLATED) as output:
        output.writestr("manifest.json", json.dumps(manifest))
        output.writestr(model_member, model)

    with pytest.raises(ValueError, match="contrato WV-3"):
        load_portable_model(forged)


def test_worldview3_dataset_resolution_is_exact_and_ordered():
    columns = [*WORLDVIEW3_VNIR_MULTI8_FEATURE_NAMES, "target", "polygon_id"]
    resolved = resolve_feature_names(
        columns,
        feature_contract=WORLDVIEW3_VNIR_MULTI8,
        target_column="target",
    )
    assert resolved == list(WORLDVIEW3_VNIR_MULTI8_FEATURE_NAMES)
    with pytest.raises(ValueError, match="perfil WV-3"):
        resolve_feature_names(
            [*reversed(WORLDVIEW3_VNIR_MULTI8_FEATURE_NAMES), "target", "polygon_id"],
            feature_contract=WORLDVIEW3_VNIR_MULTI8,
            target_column="target",
        )
