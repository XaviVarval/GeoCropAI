"""The training fit must be isolated so an in-flight estimator can be stopped."""

import multiprocessing
import os
import time
from queue import Empty

import pandas as pd

from src.api.routes.studio import _stop_training_process
from src.models.training_worker import run_training_process


def _idle_training(events):
    os.setsid()
    events.put(("ready", os.getpid()))
    time.sleep(30)


def test_training_process_can_be_stopped_during_fit():
    context = multiprocessing.get_context("spawn")
    events = context.Queue()
    process = context.Process(target=_idle_training, args=(events,))
    process.start()
    try:
        assert events.get(timeout=10)[0] == "ready"
        _stop_training_process(process)
        assert not process.is_alive()
        assert process.exitcode != 0
    finally:
        _stop_training_process(process)
        events.close()


def test_isolated_training_returns_model_and_progress(tmp_path):
    dataset = tmp_path / "samples.csv"
    rows = [
        {"band_a": float(group // 12) + sample * 0.001,
         "band_b": float(group // 12) * 0.5 + sample * 0.001,
         "clase": group // 12, "polygon_id": f"parcel-{group}"}
        for group in range(24) for sample in range(3)
    ]
    pd.DataFrame(rows).to_csv(dataset, index=False)
    model_path = tmp_path / "model.pkl"
    context = multiprocessing.get_context("spawn")
    events = context.Queue()
    process = context.Process(target=run_training_process, args=(events, {
        "algorithm_id": "random_forest", "classification_mode": "binary",
        "config_path": "config/model_config.yaml", "dataset_path": str(dataset),
        "model_output": str(model_path), "target_column": "clase",
        "test_size": 0.3, "auto_tune": False, "cv_folds": 3,
        "search_iterations": 1, "optimize_threshold": False,
        "tuning_metric": "f1", "feature_contract": None,
        "selected_classes": None, "hyperparams": {"n_estimators": 10, "random_state": 42},
    }))
    process.start()
    messages = []
    try:
        for _ in range(30):
            try:
                message = events.get(timeout=1)
                messages.append(message)
                if message[0] in {"result", "error"}:
                    break
            except Empty:
                if not process.is_alive():
                    break
        process.join(timeout=5)
        assert process.exitcode == 0, messages
        assert any(message[0] == "progress" for message in messages)
        assert any(message[0] == "result" for message in messages), messages
        assert model_path.is_file()
    finally:
        _stop_training_process(process)
        events.close()
