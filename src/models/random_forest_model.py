"""
Modelo Random Forest para clasificación de parcelas (cerezo / no-cerezo).

Utiliza features estadísticas/espectrales (NDVI, NDRE, SAVI, EVI, GNDVI,
bandas Sentinel-2, ...) para clasificar parcelas agrícolas.
"""

from __future__ import annotations

from typing import Any, ClassVar

from src.models.base import BaseCherryModel, resolve_n_jobs


class RandomForestCherryModel(BaseCherryModel):
    """Random Forest (scikit-learn) para detección de plantaciones de cerezos."""

    model_type: ClassVar[str] = "random_forest"
    HYPERPARAM_KEYS: ClassVar[tuple[str, ...]] = (
        "n_estimators",
        "max_depth",
        "min_samples_split",
        "min_samples_leaf",
        "max_features",
        "bootstrap",
        "class_weight",
        "random_state",
    )

    def _build_estimator(self, hyperparams: dict[str, Any]):
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(
            n_estimators=hyperparams.get("n_estimators", 500),
            max_depth=hyperparams.get("max_depth"),
            min_samples_split=hyperparams.get("min_samples_split", 2),
            min_samples_leaf=hyperparams.get("min_samples_leaf", 1),
            max_features=hyperparams.get("max_features", "sqrt"),
            bootstrap=hyperparams.get("bootstrap", True),
            random_state=hyperparams.get("random_state", 42),
            n_jobs=resolve_n_jobs(),
            class_weight=hyperparams.get("class_weight", "balanced"),
        )


# Alias legado: mantenido temporalmente para código/tests que aún importen
# `CherryRandomForest` directamente desde este módulo. Preferir
# `RandomForestCherryModel` o `src.models.registry.create_model("random_forest")`.
CherryRandomForest = RandomForestCherryModel
