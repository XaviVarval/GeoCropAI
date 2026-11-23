"""
Modelo XGBoost para clasificación de parcelas (cerezo / no-cerezo).

Alternativa a Random Forest: en datasets tabulares con features espectrales
multitemporales suele igualar o superar el F1-Score de un RF con menos
árboles, a costa de ser más sensible a la elección de hiperparámetros
(learning_rate, max_depth). Ver `src/models/registry.py` para comparar
candidatos de ambos algoritmos antes de promover uno a producción.
"""

from __future__ import annotations

from typing import Any, ClassVar

from src.models.base import BaseCherryModel, resolve_n_jobs


class XGBoostCherryModel(BaseCherryModel):
    """XGBoost (gradient boosting) para detección de plantaciones de cerezos."""

    model_type: ClassVar[str] = "xgboost"
    HYPERPARAM_KEYS: ClassVar[tuple[str, ...]] = (
        "n_estimators",
        "max_depth",
        "learning_rate",
        "subsample",
        "colsample_bytree",
        "min_samples_leaf",  # se mapea a min_child_weight (nombre común con RF en la UI/API)
        "random_state",
    )

    def _build_estimator(self, hyperparams: dict[str, Any]):
        from xgboost import XGBClassifier

        # XGBoost no soporta max_depth=None (a diferencia de RandomForestClassifier);
        # si viene vacío (ej. usuario reutilizó hiperparámetros de un RF) se usa 6.
        max_depth = hyperparams.get("max_depth")
        if max_depth is None:
            max_depth = 6

        return XGBClassifier(
            n_estimators=hyperparams.get("n_estimators", 500),
            max_depth=max_depth,
            learning_rate=hyperparams.get("learning_rate", 0.1),
            subsample=hyperparams.get("subsample", 0.8),
            colsample_bytree=hyperparams.get("colsample_bytree", 0.8),
            min_child_weight=hyperparams.get("min_samples_leaf", 1),
            random_state=hyperparams.get("random_state", 42),
            n_jobs=resolve_n_jobs(),
            eval_metric="logloss",
        )
