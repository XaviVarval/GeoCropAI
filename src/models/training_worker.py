"""Isolated training entrypoint; the API owns persistence and cancellation."""

from __future__ import annotations

import os
from multiprocessing.queues import Queue
from typing import Any


def run_training_process(events: Queue, options: dict[str, Any]) -> None:
    """Run one model fit in its own process group and report events to the API."""

    # A separate group lets cancellation stop native ML threads and any
    # subprocesses started by a search without signalling the API process.
    if hasattr(os, "setsid"):
        os.setsid()

    def progress(value: float, stage: str) -> None:
        events.put(("progress", float(value), str(stage)))

    try:
        if options["classification_mode"] == "multiclass":
            from src.models.multiclass import train_multiclass_model as train
        else:
            from src.models.train import train_model as train

        metrics = train(
            model_type=options["algorithm_id"],
            config_path=options["config_path"],
            dataset_path=options["dataset_path"],
            model_output=options["model_output"],
            target_column=options["target_column"],
            test_size=options["test_size"],
            auto_tune=options["auto_tune"],
            cv_folds=options["cv_folds"],
            search_iterations=options["search_iterations"],
            optimize_threshold=options["optimize_threshold"],
            tuning_metric=options["tuning_metric"],
            progress_callback=progress,
            feature_contract=options["feature_contract"],
            **({"selected_classes": options["selected_classes"]} if options["classification_mode"] == "multiclass" else {}),
            **options["hyperparams"],
        )
        events.put(("result", metrics))
    except Exception as exc:
        events.put(("error", f"{type(exc).__name__}: {exc}"[:1000]))
