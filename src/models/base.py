"""
Clase base para los modelos de detección de cerezos.

Define la interfaz común (entrenar, evaluar, predecir, guardar/cargar) que
implementan los distintos algoritmos soportados (Random Forest, XGBoost, ...).
Los modelos concretos solo definen cómo se construye el estimador subyacente
(`_build_estimator`); el resto de la lógica (cálculo de métricas,
serialización) vive acá para no duplicarla en cada algoritmo — ver
`src/models/registry.py` para el punto único de creación/carga.
"""

from __future__ import annotations

import os
import pickle
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, ClassVar, Optional

import numpy as np
from loguru import logger


def resolve_n_jobs() -> int:
    """
    Núcleos de CPU a usar por Random Forest/XGBoost durante entrenamiento.

    Por defecto usa todos los núcleos disponibles (`-1`, comportamiento
    histórico), pero es configurable vía la variable de entorno `ML_N_JOBS`
    para no saturar máquinas modestas (ej. `ML_N_JOBS=2` en un portátil
    donde no se quiere que el entrenamiento deje el equipo inutilizable
    mientras corre en segundo plano).
    """
    raw = os.environ.get("ML_N_JOBS")
    if not raw:
        return -1
    try:
        return int(raw)
    except ValueError:
        logger.warning(f"ML_N_JOBS='{raw}' no es un entero válido; usando -1 (todos los núcleos).")
        return -1


class BaseCherryModel(ABC):
    """
    Interfaz común para clasificadores de detección de cerezos.

    Subclases deben definir:
        - `model_type` (ClassVar[str]): identificador único (ej. "random_forest").
        - `HYPERPARAM_KEYS` (ClassVar[tuple[str, ...]]): hiperparámetros que
          el algoritmo realmente usa (se usa para filtrar overrides al entrenar).
        - `_build_estimator(hyperparams)`: construye el estimador scikit-learn-
          compatible (debe soportar `.fit`, `.predict`, `.predict_proba`, `.score`
          e idealmente `.feature_importances_`).
    """

    model_type: ClassVar[str] = "base"
    HYPERPARAM_KEYS: ClassVar[tuple[str, ...]] = ()

    def __init__(self, **hyperparams: Any) -> None:
        self.hyperparams: dict[str, Any] = dict(hyperparams)
        self.model = self._build_estimator(self.hyperparams)
        self.feature_names: list[str] = []
        self.is_fitted: bool = False
        self.trained_at: Optional[str] = None
        # The threshold is learned on a calibration split by the shared
        # training pipeline.  Legacy models keep the historical 0.50 default.
        self.decision_threshold: float = 0.5
        self.tuning_metadata: dict[str, Any] = {}
        self.positive_class_label: Any = 1
        self.training_feature_quantiles: dict[str, dict[str, float]] = {}
        self.class_names: list[str] = []
        self.feature_contract: str | None = None
        self.classification_mode: str = "binary"
        self.selected_classes: list[str] | None = None
        self.class_distribution: dict[str, dict[str, int]] = {}
        self.feature_contract_metadata: dict[str, Any] = {}

    @abstractmethod
    def _build_estimator(self, hyperparams: dict[str, Any]) -> Any:
        """Construye el estimador scikit-learn-compatible subyacente."""
        raise NotImplementedError

    # --- Entrenamiento / evaluación (comunes a todos los algoritmos) ---

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        feature_names: Optional[list[str]] = None,
    ) -> dict:
        """
        Entrena el modelo.

        Args:
            X_train: Features de entrenamiento (n_samples, n_features).
            y_train: Labels (n_samples,) - 1=cerezo, 0=no-cerezo.
            feature_names: Nombres de las features.

        Returns:
            Diccionario con métricas de entrenamiento.
        """
        if feature_names:
            self.feature_names = list(feature_names)

        logger.info(
            f"Entrenando {self.model_type}: {X_train.shape[0]} muestras, "
            f"{X_train.shape[1]} features"
        )

        self.model.fit(X_train, y_train)
        self.is_fitted = True
        self.trained_at = datetime.now(timezone.utc).isoformat()

        train_accuracy = float(self.model.score(X_train, y_train))
        logger.info(f"Accuracy en entrenamiento: {train_accuracy:.4f}")

        importances = self._raw_feature_importances()
        feature_importances: dict[str, float] = {}
        if self.feature_names and importances is not None:
            feature_importances = dict(zip(self.feature_names, np.asarray(importances).tolist()))
            sorted_imp = sorted(feature_importances.items(), key=lambda x: x[1], reverse=True)
            logger.info("Top 5 features más importantes:")
            for name, imp in sorted_imp[:5]:
                logger.info(f"  {name}: {imp:.4f}")

        return {
            "train_accuracy": train_accuracy,
            "model_type": self.model_type,
            "feature_importances": feature_importances,
        }

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        """
        Evalúa el modelo en datos de test.

        Args:
            X_test: Features de test.
            y_test: Labels de test.

        Returns:
            Diccionario con accuracy, precision, recall, f1_score, roc_auc,
            confusion_matrix y classification_report.
        """
        from sklearn.metrics import (
            accuracy_score,
            classification_report,
            confusion_matrix,
            f1_score,
            precision_score,
            recall_score,
            roc_auc_score,
        )

        if not self.is_fitted:
            raise RuntimeError(f"El modelo ({self.model_type}) no ha sido entrenado. Llamar train() primero.")

        y_pred = self.predict(X_test)
        y_prob = self.predict_proba(X_test)

        metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        }
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_test, y_prob))
        except ValueError:
            # Ocurre si y_test tiene una sola clase presente (dataset de test degenerado).
            metrics["roc_auc"] = None

        logger.info(f"Evaluación ({self.model_type}) en test:")
        logger.info(f"  Accuracy:  {metrics['accuracy']:.4f}")
        logger.info(f"  Precision: {metrics['precision']:.4f}")
        logger.info(f"  Recall:    {metrics['recall']:.4f}")
        logger.info(f"  F1-Score:  {metrics['f1_score']:.4f}")
        if metrics["roc_auc"] is not None:
            logger.info(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")

        report = classification_report(y_test, y_pred, target_names=["No-Cerezo", "Cerezo"])
        logger.info(f"\n{report}")
        metrics["classification_report"] = report

        return metrics

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predice clases (0 o 1)."""
        if not self.is_fitted:
            raise RuntimeError(f"El modelo ({self.model_type}) no ha sido entrenado.")
        probabilities = self.predict_proba(X)
        return (probabilities >= float(self.decision_threshold)).astype(int)

    def predict_class_proba(self, X: np.ndarray) -> np.ndarray:
        """Return all class probabilities in persisted label/estimator class order."""
        if not self.is_fitted:
            raise RuntimeError(f"El modelo ({self.model_type}) no ha sido entrenado.")
        values = np.asarray(X)
        if values.ndim == 1:
            values = values.reshape(1, -1)
        probabilities = np.asarray(self.model.predict_proba(values))
        classes = np.asarray(getattr(self.model, "classes_", [])).reshape(-1)
        if probabilities.ndim != 2 or probabilities.shape != (len(values), len(classes)):
            raise ValueError("El modelo devolvio probabilidades incompatibles con sus clases")
        labels = getattr(self, "class_names", [])
        if labels:
            indexes = []
            for class_id in range(len(labels)):
                matches = np.flatnonzero(classes == class_id)
                if matches.size != 1:
                    raise ValueError("Las clases del estimador no coinciden con la metadata")
                indexes.append(int(matches[0]))
            if len(classes) != len(labels):
                raise ValueError("Las clases del estimador no coinciden con la metadata")
            probabilities = probabilities[:, indexes]
        if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
            raise ValueError("El modelo devolvio probabilidades invalidas")
        return probabilities

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predice probabilidades de la clase positiva (cerezo)."""
        if getattr(self, "classification_mode", "binary") == "multiclass":
            raise ValueError("Modelo multiclase: usa predict_class_proba().")
        if not self.is_fitted:
            raise RuntimeError(f"El modelo ({self.model_type}) no ha sido entrenado.")
        if X.ndim == 1:
            X = X.reshape(1, -1)
        class_names = np.asarray(getattr(self.model, "classes_", []), dtype=object)
        matches = np.flatnonzero(class_names == self.positive_class_label)
        if matches.size != 1:
            raise ValueError(
                "La clase positiva configurada no aparece exactamente una vez en "
                f"model.classes_: {self.positive_class_label!r}"
            )
        probabilities = np.asarray(self.model.predict_proba(X))
        if probabilities.ndim != 2 or probabilities.shape[1] != class_names.size:
            raise ValueError("El modelo devolvió probabilidades incompatibles con sus clases")
        return probabilities[:, int(matches[0])]

    def get_feature_importances(self) -> dict[str, float]:
        """Importancia de features nombre→valor (vacío si el modelo no las soporta)."""
        importances = self._raw_feature_importances()
        if importances is None or not self.feature_names:
            return {}
        return dict(zip(self.feature_names, np.asarray(importances).tolist()))

    def _raw_feature_importances(self):
        return getattr(self.model, "feature_importances_", None)

    # --- Serialización ---

    def save(self, filepath: str | Path) -> None:
        """Guarda el modelo entrenado (incluye metadata: tipo, hiperparámetros, features)."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        model_data = {
            "model_type": self.model_type,
            "model": self.model,
            "feature_names": self.feature_names,
            "is_fitted": self.is_fitted,
            "hyperparams": self.hyperparams,
            "trained_at": self.trained_at,
            "decision_threshold": self.decision_threshold,
            "tuning_metadata": self.tuning_metadata,
            "positive_class_label": self.positive_class_label,
            "training_feature_quantiles": self.training_feature_quantiles,
        }
        if getattr(self, "class_names", []):
            model_data["class_names"] = list(self.class_names)
            model_data["classification_mode"] = self.classification_mode
            model_data["selected_classes"] = self.selected_classes
            model_data["class_distribution"] = self.class_distribution
        if getattr(self, "feature_contract", None) is not None:
            model_data["feature_contract"] = self.feature_contract
        if getattr(self, "feature_contract_metadata", None):
            model_data["feature_contract_metadata"] = dict(self.feature_contract_metadata)
        with open(filepath, "wb") as f:
            pickle.dump(model_data, f)

        logger.info(f"Modelo ({self.model_type}) guardado en {filepath}")

    @classmethod
    def load(cls, filepath: str | Path) -> "BaseCherryModel":
        """
        Carga un modelo desde archivo.

        Nota: este `load()` asume que `cls` es la subclase correcta (ej.
        `RandomForestCherryModel.load(path)`). Para cargar sin saber de
        antemano el algoritmo, usar `src.models.registry.load_model(path)`.
        """
        from src.models.safe_pickle import safe_pickle_load

        model_data = safe_pickle_load(filepath)

        instance = cls.__new__(cls)
        instance.model = model_data["model"]
        # El n_jobs serializado refleja la máquina donde se ENTRENÓ (ej. -1 =
        # todos los núcleos de un workstation); se re-resuelve aquí para que
        # ML_N_JOBS también limite la inferencia/evaluación en esta máquina.
        if hasattr(instance.model, "n_jobs"):
            try:
                instance.model.n_jobs = resolve_n_jobs()
            except Exception:
                pass
        instance.feature_names = model_data.get("feature_names", [])
        instance.is_fitted = model_data.get("is_fitted", True)
        instance.hyperparams = model_data.get("hyperparams", {})
        instance.trained_at = model_data.get("trained_at")
        instance.decision_threshold = float(model_data.get("decision_threshold", 0.5))
        instance.tuning_metadata = model_data.get("tuning_metadata", {})
        instance.positive_class_label = model_data.get("positive_class_label", 1)
        instance.training_feature_quantiles = model_data.get("training_feature_quantiles", {})
        instance.class_names = list(model_data.get("class_names", []))
        instance.classification_mode = model_data.get("classification_mode", "binary")
        instance.feature_contract = model_data.get("feature_contract")
        instance.feature_contract_metadata = dict(model_data.get("feature_contract_metadata") or {})
        instance.selected_classes = model_data.get("selected_classes")
        instance.class_distribution = model_data.get("class_distribution", {})

        logger.info(f"Modelo ({getattr(cls, 'model_type', '?')}) cargado desde {filepath}")
        return instance
