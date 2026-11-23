"""LightGBM classifier adapter for the shared GeoCropAI model contract."""

from __future__ import annotations

from typing import Any, ClassVar

from src.models.base import BaseCherryModel, resolve_n_jobs


class LightGBMCherryModel(BaseCherryModel):
    """LightGBM for fast gradient boosting over tabular raster features."""

    model_type: ClassVar[str] = "lightgbm"
    HYPERPARAM_KEYS: ClassVar[tuple[str, ...]] = (
        "n_estimators",
        "num_leaves",
        "max_depth",
        "learning_rate",
        "subsample",
        "colsample_bytree",
        "min_child_samples",
        "reg_alpha",
        "reg_lambda",
        "class_weight",
        "verbosity",
        "n_jobs",
        "random_state",
    )

    def _build_estimator(self, hyperparams: dict[str, Any]):
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=hyperparams.get("n_estimators", 500),
            num_leaves=hyperparams.get("num_leaves", 31),
            max_depth=hyperparams.get("max_depth", -1),
            learning_rate=hyperparams.get("learning_rate", 0.1),
            subsample=hyperparams.get("subsample", 0.8),
            colsample_bytree=hyperparams.get("colsample_bytree", 0.8),
            min_child_samples=hyperparams.get("min_child_samples", 20),
            reg_alpha=hyperparams.get("reg_alpha", 0.0),
            reg_lambda=hyperparams.get("reg_lambda", 0.0),
            random_state=hyperparams.get("random_state", 42),
            n_jobs=hyperparams.get("n_jobs", resolve_n_jobs()),
            class_weight=hyperparams.get("class_weight", "balanced"),
            verbosity=hyperparams.get("verbosity", -1),
        )
