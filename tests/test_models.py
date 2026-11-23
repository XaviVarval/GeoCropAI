"""
Tests para modelos de ML: capa base, Random Forest, XGBoost y el registry.
"""

import numpy as np
import pytest


class TestRandomForest:
    """Tests para el modelo Random Forest (vía módulo legado baseline_rf)."""

    def test_synthetic_data_generation(self):
        """Datos sintéticos deben tener formato correcto."""
        from src.models.baseline_rf import generate_synthetic_training_data

        X, y, features = generate_synthetic_training_data(n_samples=100)

        assert X.shape == (100, 13)
        assert y.shape == (100,)
        assert len(features) == 13
        assert set(y) == {0.0, 1.0}

    def test_model_train_and_predict(self):
        """Modelo debe poder entrenarse y predecir."""
        from src.models.baseline_rf import CherryRandomForest, generate_synthetic_training_data

        X, y, features = generate_synthetic_training_data(n_samples=200)
        model = CherryRandomForest(n_estimators=10)
        model.train(X, y, feature_names=features)

        predictions = model.predict(X[:5])
        assert len(predictions) == 5
        assert all(p in [0, 1] for p in predictions)

    def test_model_predict_proba(self):
        """Probabilidades deben estar entre 0 y 1."""
        from src.models.baseline_rf import CherryRandomForest, generate_synthetic_training_data

        X, y, features = generate_synthetic_training_data(n_samples=200)
        model = CherryRandomForest(n_estimators=10)
        model.train(X, y)

        probas = model.predict_proba(X[:10])
        assert all(0 <= p <= 1 for p in probas)

    def test_model_evaluate(self):
        """Evaluación debe retornar métricas válidas."""
        from src.models.baseline_rf import CherryRandomForest, generate_synthetic_training_data

        X, y, features = generate_synthetic_training_data(n_samples=200)
        model = CherryRandomForest(n_estimators=10)
        model.train(X[:150], y[:150])

        metrics = model.evaluate(X[150:], y[150:])

        assert "accuracy" in metrics
        assert "f1_score" in metrics
        assert "roc_auc" in metrics
        assert "confusion_matrix" in metrics
        assert 0 <= metrics["accuracy"] <= 1
        assert 0 <= metrics["f1_score"] <= 1

    def test_model_save_load(self, tmp_path):
        """Modelo debe poder guardarse y cargarse."""
        from src.models.baseline_rf import CherryRandomForest, generate_synthetic_training_data

        X, y, features = generate_synthetic_training_data(n_samples=100)
        model = CherryRandomForest(n_estimators=5)
        model.train(X, y, feature_names=features)

        # Guardar
        model_path = tmp_path / "test_model.pkl"
        model.save(model_path)

        # Cargar
        loaded = CherryRandomForest.load(model_path)
        pred_original = model.predict(X[:5])
        pred_loaded = loaded.predict(X[:5])

        assert np.array_equal(pred_original, pred_loaded)


class TestXGBoost:
    """Tests para el modelo XGBoost."""

    def test_model_train_and_predict(self):
        from src.models.baseline_rf import generate_synthetic_training_data
        from src.models.xgboost_model import XGBoostCherryModel

        X, y, features = generate_synthetic_training_data(n_samples=200)
        model = XGBoostCherryModel(n_estimators=10, max_depth=3)
        model.train(X, y, feature_names=features)

        predictions = model.predict(X[:5])
        assert len(predictions) == 5
        assert all(p in [0, 1] for p in predictions)

    def test_model_evaluate(self):
        from src.models.baseline_rf import generate_synthetic_training_data
        from src.models.xgboost_model import XGBoostCherryModel

        X, y, features = generate_synthetic_training_data(n_samples=200)
        model = XGBoostCherryModel(n_estimators=10, max_depth=3)
        model.train(X[:150], y[:150], feature_names=features)

        metrics = model.evaluate(X[150:], y[150:])
        assert 0 <= metrics["accuracy"] <= 1
        assert 0 <= metrics["f1_score"] <= 1

    def test_max_depth_none_defaults_to_six(self):
        """XGBoost no soporta max_depth=None (a diferencia de RandomForestClassifier)."""
        from src.models.xgboost_model import XGBoostCherryModel

        model = XGBoostCherryModel(max_depth=None)
        assert model.model.max_depth == 6

    def test_save_load(self, tmp_path):
        from src.models.baseline_rf import generate_synthetic_training_data
        from src.models.xgboost_model import XGBoostCherryModel

        X, y, features = generate_synthetic_training_data(n_samples=100)
        model = XGBoostCherryModel(n_estimators=5, max_depth=3)
        model.train(X, y, feature_names=features)

        model_path = tmp_path / "test_xgb.pkl"
        model.save(model_path)

        loaded = XGBoostCherryModel.load(model_path)
        assert np.array_equal(model.predict(X[:5]), loaded.predict(X[:5]))


class TestRegistry:
    """Tests para src.models.registry (creación/carga agnóstica al algoritmo)."""

    def test_available_model_types(self):
        from src.models.registry import available_model_types

        types = available_model_types()
        assert "random_forest" in types
        assert "xgboost" in types

    def test_create_model_random_forest(self):
        from src.models.random_forest_model import RandomForestCherryModel
        from src.models.registry import create_model

        model = create_model("random_forest", n_estimators=7)
        assert isinstance(model, RandomForestCherryModel)
        assert model.model.n_estimators == 7

    def test_create_model_xgboost(self):
        from src.models.registry import create_model
        from src.models.xgboost_model import XGBoostCherryModel

        model = create_model("xgboost", n_estimators=7)
        assert isinstance(model, XGBoostCherryModel)

    def test_create_model_invalid_type_raises(self):
        from src.models.registry import create_model

        with pytest.raises(ValueError):
            create_model("modelo_inexistente")

    def test_load_model_dispatches_by_type(self, tmp_path):
        """load_model debe reconstruir la subclase correcta según la metadata guardada."""
        from src.models.baseline_rf import generate_synthetic_training_data
        from src.models.registry import create_model, load_model
        from src.models.xgboost_model import XGBoostCherryModel

        X, y, features = generate_synthetic_training_data(n_samples=100)
        model = create_model("xgboost", n_estimators=5, max_depth=3)
        model.train(X, y, feature_names=features)

        model_path = tmp_path / "candidato.pkl"
        model.save(model_path)

        loaded = load_model(model_path)
        assert isinstance(loaded, XGBoostCherryModel)
        assert np.array_equal(model.predict(X[:5]), loaded.predict(X[:5]))

