"""Pixel-level evaluation against independently labeled reference polygons."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.windows import Window, bounds as window_bounds, transform as window_transform
from shapely.geometry import box


def _classification_metrics(tp: int, fp: int, fn: int, tn: int) -> dict[str, float | None]:
    total = tp + fp + fn + tn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / total if total else None
    return {
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "accuracy": accuracy,
        "balanced_accuracy": (recall + specificity) / 2,
    }


def _histogram_curves(positive_hist: np.ndarray, negative_hist: np.ndarray) -> dict[str, Any]:
    positive_total = int(positive_hist.sum())
    negative_total = int(negative_hist.sum())
    if not positive_total or not negative_total:
        return {"roc_auc": None, "average_precision": None, "roc": [], "precision_recall": []}

    tp = np.cumsum(positive_hist[::-1], dtype=np.int64)
    fp = np.cumsum(negative_hist[::-1], dtype=np.int64)
    tpr = tp / positive_total
    fpr = fp / negative_total
    precision = tp / np.maximum(tp + fp, 1)
    recall = tpr
    roc_auc = float(np.trapezoid(np.concatenate(([0.0], tpr)), np.concatenate(([0.0], fpr)))
                    if hasattr(np, "trapezoid") else np.trapz(np.concatenate(([0.0], tpr)), np.concatenate(([0.0], fpr))))
    average_precision = float(np.sum(np.diff(np.concatenate(([0.0], recall))) * precision))
    stride = max(1, int(np.ceil(len(tpr) / 100)))
    roc = [{"x": float(fpr[index]), "y": float(tpr[index])} for index in range(0, len(tpr), stride)]
    if not roc or roc[-1]["x"] != 1.0 or roc[-1]["y"] != 1.0:
        roc.append({"x": float(fpr[-1]), "y": float(tpr[-1])})
    precision_recall = [{"x": float(recall[index]), "y": float(precision[index])} for index in range(0, len(tpr), stride)]
    return {
        "roc_auc": roc_auc,
        "average_precision": average_precision,
        "roc": roc,
        "precision_recall": precision_recall,
    }


def evaluate_probability_raster(
    probability_path: str | Path,
    reference_path: str | Path,
    *,
    label_field: str,
    positive_label: str,
    negative_label: str | None,
    threshold: float,
    all_other_labels_negative: bool = False,
    progress: Callable[[float, str], None] | None = None,
    window_size: int = 512,
    histogram_bins: int = 1000,
) -> dict[str, Any]:
    """Evaluate labeled polygons; optionally group every other nonblank class as negative."""

    label_field = label_field.strip()
    positive_label = positive_label.strip()
    negative_label = negative_label.strip() if isinstance(negative_label, str) else ""
    if not label_field:
        raise ValueError("Indica el campo que contiene las etiquetas de referencia.")
    if not positive_label or (not all_other_labels_negative and not negative_label):
        raise ValueError("La etiqueta positiva y, en modo de etiqueta específica, la negativa no pueden quedar vacías.")
    if not all_other_labels_negative and positive_label == negative_label:
        raise ValueError("Las etiquetas positiva y negativa deben ser distintas.")
    if not 0 <= threshold <= 1:
        raise ValueError("El umbral debe estar entre 0 y 1.")

    references = gpd.read_file(reference_path)
    if references.empty:
        raise ValueError("La capa de referencia no contiene entidades.")
    if references.crs is None:
        raise ValueError("La capa de referencia no declara CRS; así no se puede comparar con el raster.")
    if label_field not in references.columns:
        available = ", ".join(str(column) for column in references.columns if column != references.geometry.name)
        raise ValueError(f"No existe el campo '{label_field}' en la capa de referencia. Campos: {available or 'ninguno'}")

    raw_labels = references[label_field]
    missing_label_rows = raw_labels.isna()
    labels = raw_labels.map(lambda value: None if pd.isna(value) else str(value).strip())
    missing_label_rows |= labels.eq("")
    positive_rows = labels.eq(positive_label) & ~missing_label_rows
    negative_rows = (~positive_rows & ~missing_label_rows) if all_other_labels_negative else labels.eq(negative_label) & ~missing_label_rows
    if not positive_rows.any() or not negative_rows.any():
        available_labels = sorted({str(value) for value in labels[~missing_label_rows].tolist()}, key=str.casefold)
        available_summary = ", ".join(available_labels[:12]) or "ninguna"
        if len(available_labels) > 12:
            available_summary += f", … ({len(available_labels)} etiquetas en total)"
        missing_classes = []
        if not positive_rows.any():
            missing_classes.append(f"positiva '{positive_label}'")
        if not negative_rows.any():
            missing_classes.append("alguna etiqueta negativa distinta" if all_other_labels_negative else f"negativa '{negative_label}'")
        raise ValueError(
            f"No se encontró {' ni '.join(missing_classes)} en el campo '{label_field}'. "
            f"Valores disponibles: {available_summary}."
        )
    selected = references.loc[positive_rows | negative_rows, [references.geometry.name]].copy().reset_index(drop=True)
    selected["_class"] = np.where(positive_rows[positive_rows | negative_rows].to_numpy(), 1, 0)
    if selected.geometry.isna().any() or selected.geometry.is_empty.any():
        raise ValueError("Las entidades etiquetadas contienen geometrías vacías.")
    if not selected.geometry.is_valid.all():
        raise ValueError("Las entidades etiquetadas contienen geometrías inválidas; corrígelas antes de evaluar.")
    if not selected.geom_type.isin(("Polygon", "MultiPolygon")).all():
        raise ValueError("La validación requiere polígonos para las clases positiva y negativa.")

    positive_hist = np.zeros(histogram_bins, dtype=np.int64)
    negative_hist = np.zeros(histogram_bins, dtype=np.int64)
    counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    labeled_pixels = 0
    invalid_probability_pixels = 0
    conflicting_label_pixels = 0
    total_windows = 0

    with rasterio.open(probability_path) as source:
        if source.count != 1:
            raise ValueError("La evaluación requiere el raster de probabilidad de una sola banda, no el GeoTIFF multibanda de entrada.")
        if source.crs is None:
            raise ValueError("El raster de probabilidad no declara CRS.")
        selected = selected.set_geometry(selected.geometry.name).to_crs(source.crs)
        spatial_index = selected.sindex
        windows = [
            Window(col, row, min(window_size, source.width - col), min(window_size, source.height - row))
            for row in range(0, source.height, window_size)
            for col in range(0, source.width, window_size)
        ]
        total_windows = len(windows)
        for window_number, window in enumerate(windows, start=1):
            bounds = window_bounds(window, source.transform)
            candidate_positions = spatial_index.query(box(*bounds), predicate="intersects")
            candidates = selected.iloc[np.asarray(candidate_positions, dtype=int)] if len(candidate_positions) else selected.iloc[0:0]
            positive_shapes = [(geometry, 1) for geometry in candidates.loc[candidates["_class"] == 1, selected.geometry.name]]
            negative_shapes = [(geometry, 1) for geometry in candidates.loc[candidates["_class"] == 0, selected.geometry.name]]
            shape = (int(window.height), int(window.width))
            transform = window_transform(window, source.transform)
            positive_mask = rasterize(positive_shapes, out_shape=shape, transform=transform, fill=0, dtype="uint8") if positive_shapes else np.zeros(shape, dtype="uint8")
            negative_mask = rasterize(negative_shapes, out_shape=shape, transform=transform, fill=0, dtype="uint8") if negative_shapes else np.zeros(shape, dtype="uint8")
            conflict = (positive_mask == 1) & (negative_mask == 1)
            conflicting_label_pixels += int(conflict.sum())
            known = ((positive_mask == 1) ^ (negative_mask == 1)) & ~conflict
            if known.any():
                values = source.read(1, window=window, masked=True)
                probability = np.asarray(values.data, dtype=np.float32)
                valid = ~np.ma.getmaskarray(values) & np.isfinite(probability) & (probability >= 0) & (probability <= 1)
                invalid_probability_pixels += int((known & ~valid).sum())
                evaluated = known & valid
                if evaluated.any():
                    truth_positive = positive_mask[evaluated] == 1
                    scores = probability[evaluated]
                    predicted_positive = scores >= threshold
                    counts["tp"] += int(np.count_nonzero(truth_positive & predicted_positive))
                    counts["fp"] += int(np.count_nonzero(~truth_positive & predicted_positive))
                    counts["fn"] += int(np.count_nonzero(truth_positive & ~predicted_positive))
                    counts["tn"] += int(np.count_nonzero(~truth_positive & ~predicted_positive))
                    labeled_pixels += int(scores.size)
                    bins = np.minimum((scores * histogram_bins).astype(np.int64), histogram_bins - 1)
                    positive_hist += np.bincount(bins[truth_positive], minlength=histogram_bins)
                    negative_hist += np.bincount(bins[~truth_positive], minlength=histogram_bins)
            if progress and (window_number == 1 or window_number == total_windows or window_number % max(1, total_windows // 100) == 0):
                progress(window_number / max(1, total_windows), f"Comparando referencia · ventana {window_number} de {total_windows}")

    positive_pixels = int(positive_hist.sum())
    negative_pixels = int(negative_hist.sum())
    evaluable = positive_pixels > 0 and negative_pixels > 0
    curves = _histogram_curves(positive_hist, negative_hist)
    report: dict[str, Any] = {
        "status": "evaluable" if evaluable else "not_evaluable",
        "evaluation_protocol": "positive_vs_all_other_labels" if all_other_labels_negative else "explicit_independent_polygon_labels",
        "pixel_rule": "pixel_center",
        "threshold": float(threshold),
        "labels": {
            "field": label_field,
            "positive": positive_label,
            "negative": f"Todas las clases distintas de {positive_label}" if all_other_labels_negative else negative_label,
            "negative_mode": "all_other_nonblank_labels" if all_other_labels_negative else "explicit_label",
        },
        "labelled_features": {
            "positive": int(positive_rows.sum()),
            "negative": int(negative_rows.sum()),
            "unlabeled_excluded": int(missing_label_rows.sum()),
            "other_labels_excluded": 0 if all_other_labels_negative else int((~positive_rows & ~negative_rows & ~missing_label_rows).sum()),
        },
        "pixels": {
            "evaluated": labeled_pixels,
            "positive_reference": positive_pixels,
            "negative_reference": negative_pixels,
            "invalid_probability_in_labeled_area": invalid_probability_pixels,
            "overlap_excluded": conflicting_label_pixels,
            "unlabeled_area_excluded": True,
        },
        "confusion": counts,
        "metrics": _classification_metrics(**counts) if evaluable else None,
        "curves": curves if evaluable else {"roc_auc": None, "average_precision": None, "roc": [], "precision_recall": []},
        "curve_resolution": {"method": "probability_histogram", "bins": histogram_bins},
        "limitations": [
            "La evaluación solo representa los polígonos etiquetados que se seleccionaron; el resto del raster se excluye.",
            "En modo 'todas las demás etiquetas', cada etiqueta no vacía distinta de la positiva se considera negativa, aunque reúna especies diversas.",
            "Las métricas de curvas ROC y precisión-recall se aproximan con un histograma de probabilidades.",
            "La independencia de las etiquetas respecto del entrenamiento y ajuste del umbral es una declaración del usuario.",
        ],
    }
    if not evaluable:
        report["message"] = "No hay píxeles válidos de ambas clases dentro de la extensión evaluable; no se informa una métrica de desempeño."
    return report
