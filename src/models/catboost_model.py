"""CatBoost classifier adapter for the shared GeoCropAI model contract."""

from __future__ import annotations

from typing import Any, ClassVar

from src.models.base import BaseCherryModel, resolve_n_jobs


class CatBoostCherryModel(BaseCherryModel):
    """CatBoost for tabular spectral features with the same API as RF/XGBoost."""

    model_type: ClassVar[str] = "catboost"
    HYPERPARAM_KEYS: ClassVar[tuple[str, ...]] = (
        "iterations",
        "depth",
        "learning_rate",
        "l2_leaf_reg",
        "random_strength",
        "auto_class_weights",
        "thread_count",
        "random_state",
    )

    def _build_estimator(self, hyperparams: dict[str, Any]):
        from catboost import CatBoostClassifier

        return CatBoostClassifier(
            iterations=hyperparams.get("iterations", 500),
            depth=hyperparams.get("depth", 6),
            learning_rate=hyperparams.get("learning_rate", 0.1),
            l2_leaf_reg=hyperparams.get("l2_leaf_reg", 3.0),
            random_strength=hyperparams.get("random_strength", 1.0),
            random_seed=hyperparams.get("random_state", 42),
            thread_count=hyperparams.get("thread_count", resolve_n_jobs()),
            auto_class_weights=hyperparams.get("auto_class_weights", "Balanced"),
            verbose=False,
            allow_writing_files=False,
        )
