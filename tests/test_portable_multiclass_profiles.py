import json
import pickle
import zipfile

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from scripts.export_portable_model import export_bundle
from src.models.portable import CHERRY_FEATURE_CONTRACT, RADAR_FEATURE_CONTRACT, load_portable_model


@pytest.fixture(params=["random_forest", "xgboost", "catboost", "lightgbm"])
def classifier(request):
    if request.param == "random_forest":
        return RandomForestClassifier(n_estimators=4, max_depth=3, random_state=3)
    if request.param == "xgboost":
        xgb = pytest.importorskip("xgboost")
        return xgb.XGBClassifier(n_estimators=4, max_depth=2, n_jobs=1, verbosity=0)
    if request.param == "catboost":
        cb = pytest.importorskip("catboost")
        return cb.CatBoostClassifier(iterations=4, depth=2, verbose=False, thread_count=1, allow_writing_files=False)
    lgb = pytest.importorskip("lightgbm")
    return lgb.LGBMClassifier(n_estimators=4, num_leaves=4, verbosity=-1, n_jobs=1)


def write_checkpoint(path, estimator, **metadata):
    with path.open("wb") as file:
        pickle.dump({"model": estimator, **metadata}, file)


def rewrite_manifest(path, dest, change):
    with zipfile.ZipFile(path) as source:
        manifest = json.loads(source.read("manifest.json"))
        member = manifest["model_member"]
        content = source.read(member)
    change(manifest)
    with zipfile.ZipFile(dest, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        archive.writestr(member, content)


@pytest.mark.parametrize("contract,count", [(CHERRY_FEATURE_CONTRACT, 50), (RADAR_FEATURE_CONTRACT, 60)])
def test_multiclass_roundtrip(classifier, tmp_path, contract, count):
    rng = np.random.default_rng(123)
    X = rng.random((60, count), dtype=np.float32)
    y = np.arange(60) % 3
    classifier.fit(X, y)
    names = ["suelo", "cerezo", "otro"]
    checkpoint, bundle = tmp_path / "model.pkl", tmp_path / "model.zip"
    write_checkpoint(checkpoint, classifier, feature_names=[f"band_{i}" for i in range(count)],
                     feature_contract=contract, classification_mode="multiclass", class_names=names)
    export_bundle(checkpoint, bundle)
    loaded = load_portable_model(bundle)
    assert loaded.feature_contract == contract
    assert loaded.classification_mode == "multiclass"
    assert loaded.classes == list(classifier.classes_)
    assert loaded.class_names == names
    np.testing.assert_allclose(loaded.predict_class_proba(X), classifier.predict_proba(X), atol=1e-6)
    with pytest.raises(ValueError, match="predict_class_proba"):
        loaded.predict_proba(X)


@pytest.fixture
def binary_bundle(tmp_path):
    X = np.random.default_rng(4).random((30, 50), dtype=np.float32)
    model = RandomForestClassifier(n_estimators=2, random_state=2).fit(X, np.arange(30) % 2)
    checkpoint, bundle = tmp_path / "binary.pkl", tmp_path / "binary.zip"
    write_checkpoint(checkpoint, model, feature_names=[f"band_{i}" for i in range(50)],
                     feature_contract=CHERRY_FEATURE_CONTRACT)
    export_bundle(checkpoint, bundle)
    return bundle, X, model


def test_legacy_binary_probability_and_matrix(binary_bundle):
    bundle, X, estimator = binary_bundle
    model = load_portable_model(bundle)
    np.testing.assert_allclose(model.predict_proba(X), estimator.predict_proba(X)[:, 1])
    np.testing.assert_allclose(model.predict_class_proba(X), estimator.predict_proba(X))


def test_multiclass_mode_with_two_selected_species_roundtrips(classifier, tmp_path):
    X = np.random.default_rng(8).random((30, 50), dtype=np.float32)
    classifier.fit(X, np.arange(30) % 2)
    checkpoint, bundle = tmp_path / "two.pkl", tmp_path / "two.zip"
    write_checkpoint(checkpoint, classifier, feature_names=[f"band_{i}" for i in range(50)],
                     feature_contract=CHERRY_FEATURE_CONTRACT, classification_mode="multiclass",
                     class_names=["CEREZO", "NOGAL"])
    export_bundle(checkpoint, bundle)
    loaded = load_portable_model(bundle)
    assert loaded.class_names == ["CEREZO", "NOGAL"]
    np.testing.assert_allclose(loaded.predict_class_proba(X), classifier.predict_proba(X), atol=1e-6)


@pytest.mark.parametrize("field", ["feature_contract", "classes"])
def test_old_manifest_missing_required_information_is_rejected(binary_bundle, tmp_path, field):
    bundle, _, _ = binary_bundle
    invalid = tmp_path / "invalid.zip"
    rewrite_manifest(bundle, invalid, lambda m: m.pop(field))
    with pytest.raises(ValueError, match="feature_contract|clases"):
        load_portable_model(invalid)


def test_sixty_bands_and_multiclass_require_explicit_metadata(tmp_path):
    X = np.random.default_rng(1).random((30, 60), dtype=np.float32)
    estimator = RandomForestClassifier(n_estimators=2, random_state=2).fit(X, np.arange(30) % 3)
    checkpoint, bundle = tmp_path / "model.pkl", tmp_path / "model.zip"
    write_checkpoint(checkpoint, estimator, feature_names=[f"b{i}" for i in range(60)])
    with pytest.raises(ValueError, match="feature_contract"):
        export_bundle(checkpoint, bundle)
    with pytest.raises(ValueError, match="binario"):
        export_bundle(checkpoint, bundle, feature_contract=RADAR_FEATURE_CONTRACT)
    with pytest.raises(ValueError, match="class_names"):
        export_bundle(checkpoint, bundle, feature_contract=RADAR_FEATURE_CONTRACT, classification_mode="multiclass")


def test_rejects_forged_multiclass_manifest(binary_bundle, tmp_path):
    bundle, _, _ = binary_bundle
    invalid = tmp_path / "invalid.zip"
    def change(manifest):
        manifest.update(classification_mode="multiclass", classes=[0, 1, 2], class_names=["a", "b", "c"])
    rewrite_manifest(bundle, invalid, change)
    with pytest.raises(ValueError, match="clase"):
        load_portable_model(invalid)


def test_multiclass_noncontiguous_ids_and_missing_metadata(tmp_path):
    X = np.random.default_rng(5).random((30, 60), dtype=np.float32)
    estimator = RandomForestClassifier(n_estimators=3, random_state=3).fit(X, np.tile([2, 5, 9], 10))
    checkpoint, bundle = tmp_path / "model.pkl", tmp_path / "model.zip"
    names = ["a", "b", "c"]
    write_checkpoint(checkpoint, estimator, feature_names=[f"b{i}" for i in range(60)],
                     feature_contract=RADAR_FEATURE_CONTRACT, classification_mode="multiclass", class_names=names)
    export_bundle(checkpoint, bundle)
    loaded = load_portable_model(bundle)
    assert loaded.classes == [2, 5, 9]
    np.testing.assert_allclose(loaded.predict_class_proba(X), estimator.predict_proba(X))
    for field in ("classification_mode", "class_names"):
        invalid = tmp_path / f"missing-{field}.zip"
        rewrite_manifest(bundle, invalid, lambda manifest: manifest.pop(field))
        with pytest.raises(ValueError, match="clases|class_names"):
            load_portable_model(invalid)


def test_binary_sixty_bands_with_explicit_contract(tmp_path):
    X = np.random.default_rng(7).random((30, 60), dtype=np.float32)
    estimator = RandomForestClassifier(n_estimators=3, random_state=3).fit(X, np.arange(30) % 2)
    checkpoint, bundle = tmp_path / "model.pkl", tmp_path / "model.zip"
    write_checkpoint(checkpoint, estimator, feature_names=[f"b{i}" for i in range(60)])
    export_bundle(checkpoint, bundle, feature_contract=RADAR_FEATURE_CONTRACT)
    loaded = load_portable_model(bundle)
    np.testing.assert_allclose(loaded.predict_proba(X), estimator.predict_proba(X)[:, 1])


def test_zip_rejects_extra_member(binary_bundle, tmp_path):
    bundle, _, _ = binary_bundle
    invalid = tmp_path / "extra.zip"
    with zipfile.ZipFile(bundle) as source, zipfile.ZipFile(invalid, "w") as dest:
        for entry in source.infolist():
            dest.writestr(entry.filename, source.read(entry))
        dest.writestr("../extra", b"bad")
    with pytest.raises(ValueError, match="solo el manifiesto"):
        load_portable_model(invalid)
