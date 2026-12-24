"""Group-aware holdouts for samples generated from labelled polygons."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def groups_per_class(y: Any, groups: Any, *, allow_mixed_groups: bool = False) -> dict[int, int]:
    labels = np.asarray(y).reshape(-1)
    group_ids = np.asarray(groups, dtype=object).reshape(-1)
    if labels.size != group_ids.size:
        raise ValueError("Las etiquetas y los identificadores de polígono deben tener la misma cantidad de filas.")
    classes_by_group: dict[str, set[int]] = {}
    for label, group_id in zip(labels, group_ids):
        classes_by_group.setdefault(str(group_id), set()).add(int(label))
    mixed_groups = [group_id for group_id, classes in classes_by_group.items() if len(classes) > 1]
    if mixed_groups and not allow_mixed_groups:
        raise ValueError(
            "Un mismo polygon_id contiene etiquetas positivas y negativas. "
            "Revisa la asignación de clase o, si el identificador representa una zona espacial, "
            "habilita explícitamente grupos con clases mixtas."
        )
    result: dict[int, set[str]] = {}
    for group_id, classes in classes_by_group.items():
        for label in classes:
            result.setdefault(label, set()).add(group_id)
    return {label: len(values) for label, values in result.items()}


def stratified_group_holdout_indices(
    y: Any,
    groups: Any,
    *,
    test_size: float,
    random_state: int,
    max_splits: int = 5,
    allow_mixed_groups: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Split whole polygon or spatial groups while keeping both classes represented.

    Mixed labels are valid only for broad spatial blocks, never polygon IDs.
    Every row in a group remains in the same partition.
    """

    labels = np.asarray(y).reshape(-1)
    group_ids = np.asarray(groups, dtype=object).reshape(-1)
    if labels.size == 0 or labels.size != group_ids.size:
        raise ValueError("No se puede separar el dataset: etiquetas o grupos vacíos/incompatibles.")
    if not 0.0 < float(test_size) < 1.0:
        raise ValueError("La proporción de prueba debe estar entre 0 y 1.")
    if np.unique(labels).size != 2:
        raise ValueError("La separación por polígono requiere las dos clases del dataset.")

    support = groups_per_class(labels, group_ids, allow_mixed_groups=allow_mixed_groups)
    available = min(support.values(), default=0)
    if available < 2:
        raise ValueError(
            "La validación por polígono necesita al menos dos polígonos distintos por clase. "
            "Añade polígonos positivos y negativos al dataset."
        )

    target_splits = max(2, min(int(max_splits), int(round(1.0 / float(test_size))), available))
    overall_positive_fraction = float(np.mean(labels == 1))
    for n_splits in range(target_splits, 1, -1):
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        candidates: list[tuple[float, np.ndarray, np.ndarray]] = []
        for train_indexes, test_indexes in splitter.split(np.zeros(labels.size), labels, group_ids):
            if np.unique(labels[train_indexes]).size != 2 or np.unique(labels[test_indexes]).size != 2:
                continue
            fraction = len(test_indexes) / labels.size
            positive_fraction = float(np.mean(labels[test_indexes] == 1))
            score = abs(fraction - float(test_size)) + 0.25 * abs(positive_fraction - overall_positive_fraction)
            candidates.append((score, train_indexes, test_indexes))
        if candidates:
            _, train_indexes, test_indexes = min(candidates, key=lambda item: item[0])
            train_groups = set(group_ids[train_indexes].tolist())
            test_groups = set(group_ids[test_indexes].tolist())
            if train_groups.intersection(test_groups):
                raise RuntimeError("La partición por polígono filtró grupos entre train y test.")
            return train_indexes, test_indexes, {
                "protocol": (
                    "stratified_group_holdout_by_spatial_block"
                    if allow_mixed_groups
                    else "stratified_group_holdout_by_polygon"
                ),
                "requested_test_fraction": float(test_size),
                "actual_test_fraction": float(len(test_indexes) / labels.size),
                "folds_used": int(n_splits),
                "total_groups": int(len(set(group_ids.tolist()))),
                "train_groups": int(len(train_groups)),
                "test_groups": int(len(test_groups)),
            }

    raise ValueError(
        "No se pudo formar una partición por polígono que mantenga ambas clases en train y test. "
        "Añade más polígonos positivos y negativos o revisa sus etiquetas."
    )
